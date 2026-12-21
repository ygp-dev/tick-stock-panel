"""AI 精选推荐结果跟踪: 快照记录与前瞻收益验证。"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl

from app.services import ai_pick, ai_pick_tracking as tracking


def _seed_prices(tmp_path: Path, base_date: date, n: int = 15, symbol: str | list[str] = "000001.SZ") -> None:
    rows = []
    symbols = [symbol] if isinstance(symbol, str) else list(symbol)
    for sym in symbols:
        for i in range(n):
            d = base_date + timedelta(days=i)
            c = 10.0 + i  # 每交易日 +1 元
            rows.append({"symbol": sym, "date": d, "close": c,
                         "high": c + 0.5, "low": c - 0.5, "raw_close": c})
    pdir = tmp_path / "kline_daily_enriched" / "date=2026-12-01"
    pdir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(pdir / "part.parquet")


def _payload(score: float = 85.0, opportunity: str = "成熟") -> dict:
    return {
        "generated_at": "2026-12-02T10:00:00",
        "prompt_version": ai_pick.PROMPT_VERSION,
        "facts": [{"symbol": "000001.SZ", "name": "甲", "close": 10.0, "raw_close": 10.0,
                   "ma25_price": 9.5, "ma60_price": 9.0, "hh20_prev_price": 10.2}],
        "picks": [{"symbol": "000001.SZ", "name": "甲", "score": score,
                   "scores": {"trend": 22, "volume_price": 18, "fundamental": 22, "risk": 23},
                   "verdict": "重点关注", "opportunity": opportunity,
                   "raw_close": 10.0, "ma25_bias": 0.05, "ret20": 0.1, "sig_age": 1,
                   "breakout_status": "突破确认",
                   "trade_levels": {"rr": 1.8, "status": "可计算"},
                   "hit_strategies": []}],
    }


def test_record_snapshot_and_idempotent(tmp_path):
    snap = tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), _payload(), "")
    assert snap["total"] == 1
    assert snap["entries"][0]["entry_close"] == 10.0
    assert snap["entries"][0]["opportunity"] == "成熟"
    path = tracking.snapshot_path(tmp_path, "__all__", date(2026, 12, 2), "")
    assert path.is_file()
    # refresh 不应覆盖首次快照
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2),
                             _payload(score=50, opportunity="不适合"), "")
    import json
    again = json.loads(path.read_text(encoding="utf-8"))
    assert again["entries"][0]["quality_score"] == 85.0


def test_build_report_forward_returns_and_buckets(tmp_path):
    _seed_prices(tmp_path, date(2026, 12, 1))
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), _payload(), "")
    rep = tracking.build_report(tmp_path, "__all__", None)
    assert rep["snapshot_count"] == 1
    assert rep["evaluated_count"] == 1
    # 基准 entry_close=10(首日); 推荐日 12-02 是第 2 个交易日(close=11);
    # 但收益以快照 entry_close 为基准: 1 日后 close=12 => +20%; 5 日后 close=17 => +60%
    d1 = rep["by_horizon"]["1"]
    d5 = rep["by_horizon"]["5"]
    assert d1["count"] == 1 and abs(d1["avg_return"] - 0.2) < 1e-6
    assert d5["count"] == 1 and abs(d5["avg_return"] - 0.6) < 1e-6
    assert d5["win_rate"] == 1.0
    assert d5["avg_mfe"] is not None and d5["avg_mae"] is not None
    assert "80-89分" in rep["by_quality"]
    assert "成熟" in rep["by_opportunity"]


def test_build_report_scope_isolated(tmp_path):
    _seed_prices(tmp_path, date(2026, 12, 1))
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), _payload(), "")
    tracking.record_snapshot(tmp_path, "__all__", "选股筛选", date(2026, 12, 2), _payload(), "sabc123")
    assert len(tracking.list_snapshots(tmp_path, "__all__", "")) == 1
    assert len(tracking.list_snapshots(tmp_path, "__all__", "sabc123")) == 1


def test_group_stats_pl_ratio_and_invalid_rate():
    rows = [
        {"returns": {1: 0.10}, "mfe": {1: 0.12}, "mae": {1: -0.02}, "invalid": {1: False}},
        {"returns": {1: -0.05}, "mfe": {1: 0.01}, "mae": {1: -0.08}, "invalid": {1: True}},
        {"returns": {1: 0.20}, "mfe": {1: 0.22}, "mae": {1: -0.01}, "invalid": {1: False}},
    ]
    st = tracking._group_stats(rows, 1)
    assert st["count"] == 3
    assert st["win_rate"] == round(2 / 3, 4)
    # 平均盈利 0.15 / 平均亏损 0.05 = 3.0
    assert st["pl_ratio"] == 3.0
    assert st["invalid_rate"] == round(1 / 3, 4)


def test_build_report_groups_by_strategy_and_verdict_with_invalid(tmp_path):
    _seed_prices(tmp_path, date(2026, 12, 1))
    payload = _payload()
    payload["picks"][0]["hit_strategies"] = ["倍量阳", "贴MA25"]
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), payload, "")
    rep = tracking.build_report(tmp_path, "__all__", None)
    assert "重点关注" in rep["by_verdict"]
    assert "倍量阳" in rep["by_strategy"] and "贴MA25" in rep["by_strategy"]
    # 上涨序列始终在快照 MA60(9.0) 上方 -> 失效触发率 0
    assert rep["by_horizon"]["1"]["invalid_rate"] == 0.0
    assert rep["by_strategy"]["倍量阳"]["count"] == 1


def test_build_report_breakout_pl_ratio_and_upgrade(tmp_path):
    _seed_prices(tmp_path, date(2026, 12, 1))
    # 12-02 待确认, 12-03 同标的升级为成熟
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2),
                             _payload(opportunity="待确认"), "")
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 3),
                             _payload(opportunity="成熟"), "")
    rep = tracking.build_report(tmp_path, "__all__", None)
    assert "突破确认" in rep["by_breakout"]
    assert "盈亏比≥1.5" in rep["by_pl_ratio"]
    up = rep["opportunity_upgrades"]
    assert up["pending_total"] == 1
    assert up["upgraded_to_mature"] == 1
    assert up["rate"] == 1.0


def test_v10_snapshot_summary_batches_and_t1_breakout_confirm(tmp_path):
    """每批分布摘要、实际满足条件数、T+1 突破确认率都进跟踪报告。"""
    _seed_prices(tmp_path, date(2026, 12, 1))
    payload = _payload(opportunity="待确认")
    payload["picks"][0]["breakout_status"] = "初步突破"
    payload["picks"][0]["breakout_level"] = 10.0
    payload["picks"][0]["breakout_buffer_price"] = 10.05
    payload["picks"][0]["breakout_volume_ok"] = True
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), payload, "")
    snap_path = tracking.snapshot_path(tmp_path, "__all__", date(2026, 12, 2), "")
    snap = __import__("json").loads(snap_path.read_text(encoding="utf-8"))
    assert snap["summary"]["focus_count"] == 1
    assert snap["summary"]["pending_count"] == 1
    assert snap["summary"]["mature_count"] == 0
    assert snap["entries"][0]["breakout_buffer_price"] == 10.05

    rep = tracking.build_report(tmp_path, "__all__", None)
    bo = rep["batch_outcome"]
    assert bo["batch_count"] == 1 and bo["total_candidates"] == 1
    assert bo["focus_count"] == 1 and bo["pending_count"] == 1
    assert bo["actually_qualified"] == 0 and bo["mature_share"] == 0.0
    assert rep["by_batch"][0]["as_of"] == "2026-12-02"
    assert rep["by_batch"][0]["pending_count"] == 1
    # 次日收盘 12.0 >= 确认线 10.05 -> T+1 突破确认
    assert rep["breakout_t1"]["sample_count"] == 1
    assert rep["breakout_t1"]["confirmed"] == 1
    assert rep["breakout_t1"]["rate"] == 1.0


def test_v11_snapshot_audit_fields_and_breakout_layer_report(tmp_path):
    """快照保存评分审计字段/信号日期/突破三层, 报告按层分组且质量分档更细。"""
    _seed_prices(tmp_path, date(2026, 12, 1))
    payload = _payload(score=95.0, opportunity="待确认")
    payload["score_rule_version"] = ai_pick.SCORE_RULE_VERSION
    payload["data_as_of"] = "2026-12-02"
    payload["scored_at"] = "2026-12-02T10:05:00"
    pick = payload["picks"][0]
    pick.update({
        "score_rule_version": ai_pick.SCORE_RULE_VERSION,
        "score_input_digest": "abcd1234efgh5678",
        "data_as_of": "2026-12-02",
        "signal_trigger_date": "2026-11-28",
        "breakout_trigger_date": "2026-12-01",
        "breakout_layers": {
            "price_confirmed": True, "volume_price_confirmed": False,
            "trade_mature": False, "status": "突破确认",
        },
    })
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), payload, "")
    snap_path = tracking.snapshot_path(tmp_path, "__all__", date(2026, 12, 2), "")
    snap = __import__("json").loads(snap_path.read_text(encoding="utf-8"))
    assert snap["score_rule_version"] == ai_pick.SCORE_RULE_VERSION
    assert snap["scored_at"] == "2026-12-02T10:05:00"
    e = snap["entries"][0]
    assert e["signal_trigger_date"] == "2026-11-28"
    assert e["breakout_trigger_date"] == "2026-12-01"
    assert e["score_rule_version"] == ai_pick.SCORE_RULE_VERSION
    assert e["score_input_digest"] == "abcd1234efgh5678"
    assert e["breakout_layers"]["price_confirmed"] is True

    rep = tracking.build_report(tmp_path, "__all__", None)
    assert "90分以上" in rep["by_quality"]
    assert rep["by_breakout_layer"]["价格突破确认(量价未确认)"]["count"] == 1
    assert rep["score_rule_versions"] == [ai_pick.SCORE_RULE_VERSION]
    # 盈利样本占比仍按正收益统计, MFE/MAE 保留
    d1 = rep["by_horizon"]["1"]
    assert d1["win_rate"] is not None and d1["avg_mfe"] is not None and d1["avg_mae"] is not None


def test_v11_snapshot_version_change_archives_old_and_replaces(tmp_path):
    """同版本不覆盖; 提示词/评分规则换版时归档旧快照并写入新版本。"""
    _seed_prices(tmp_path, date(2026, 12, 1))
    old_payload = _payload(score=80.0, opportunity="待确认")
    old_payload["prompt_version"] = "v10-old"
    old_payload["score_rule_version"] = "score-v3-old"
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), old_payload, "")

    new_payload = _payload(score=91.0, opportunity="待确认")
    new_payload["score_rule_version"] = ai_pick.SCORE_RULE_VERSION
    snap = tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), new_payload, "")
    assert snap["entries"][0]["quality_score"] == 91.0
    assert snap["prompt_version"] == ai_pick.PROMPT_VERSION
    assert snap["score_rule_version"] == ai_pick.SCORE_RULE_VERSION
    history = list((tmp_path / "user_data" / "ai_pick" / "tracking" / "history").glob("*.json"))
    assert len(history) == 1
    old = __import__("json").loads(history[0].read_text(encoding="utf-8"))
    assert old["entries"][0]["quality_score"] == 80.0

    # 同版本重复记录(即使分数不同)不覆盖
    tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2),
                             _payload(score=50.0, opportunity="不适合"), "")
    snap_path = tracking.snapshot_path(tmp_path, "__all__", date(2026, 12, 2), "")
    again = __import__("json").loads(snap_path.read_text(encoding="utf-8"))
    assert again["entries"][0]["quality_score"] == 91.0


def test_v12_tracking_entry_path_stop_take_and_t20(tmp_path):
    """跟踪快照记录规则哈希/入场路径, 新增 T+20、入场路径分组与止损止盈触发率。"""
    _seed_prices(tmp_path, date(2026, 12, 1), n=25)
    payload = _payload(score=91.0, opportunity="成熟")
    payload["score_rule_hash"] = ai_pick.SCORE_RULE_HASH
    pick = payload["picks"][0]
    pick.update({
        "score_rule_hash": ai_pick.SCORE_RULE_HASH,
        "entry_path": "pullback",
        "amount_ratio_20d": 1.55,
        "volume_ratio": 0.9,
        "opportunity_checks": {
            "entry_path": "pullback", "pullback_confirmed": True,
            "price_breakout_confirmed": False, "volume_price_breakout_confirmed": False,
        },
        "trade_levels": {"rr": 1.8, "status": "可计算", "support1": 11.2, "target1": 12.0},
    })
    snap = tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), payload, "")
    assert snap["score_rule_hash"] == ai_pick.SCORE_RULE_HASH
    e = snap["entries"][0]
    assert e["entry_path"] == "pullback"
    assert e["pullback_confirmed"] is True
    assert e["amount_ratio_20d"] == 1.55 and e["volume_ratio"] == 0.9
    assert e["score_rule_hash"] == ai_pick.SCORE_RULE_HASH

    rep = tracking.build_report(tmp_path, "__all__", None)
    assert "20" in rep["by_horizon"]
    assert rep["by_horizon"]["20"]["count"] == 1
    assert rep["score_rule_hashes"] == [ai_pick.SCORE_RULE_HASH]
    assert "回踩路径" in rep["by_entry_path"]
    st = rep["by_entry_path"]["回踩路径"]["d1"]
    # 窗口最低价 11.5 <= 第一防守位 11.2? 否; 用 support1=11.6 才触发 -> 这里 11.2 应不触发
    assert st["stop_hit_rate"] == 0.0
    assert st["take_hit_rate"] == 1.0  # 窗口最高 12.5 >= 第一目标位 12.0
    assert st["stop_hit_rate"] is not None

    # 再验证触及止损的样本: support1 提高到 11.6
    payload2 = _payload(score=80.0, opportunity="待确认")
    payload2["picks"][0].update({
        "symbol": "000002.SZ", "name": "乙", "raw_close": 10.0,
        "trade_levels": {"rr": 1.2, "status": "可计算", "support1": 11.6, "target1": 12.0},
        "opportunity_checks": {"entry_path": "none"},
    })
    payload2["facts"][0]["symbol"] = "000002.SZ"
    _seed_prices(tmp_path, date(2026, 12, 1), n=25, symbol="000002.SZ")
    tracking.record_snapshot(tmp_path, "__other__", "另一策略", date(2026, 12, 2), payload2, "")
    rep2 = tracking.build_report(tmp_path, None, None)
    assert "无入场路径" in rep2["by_entry_path"]
    assert rep2["by_entry_path"]["无入场路径"]["d1"]["stop_hit_rate"] == 1.0




def test_v13_snapshot_records_historical_vs_current_entry_and_plan_mode(tmp_path):
    """跟踪快照分开记录历史突破信号与当前入场条件及交易计划模式, 并按新分层分组。"""
    _seed_prices(tmp_path, date(2026, 12, 1))
    payload = _payload(score=91.0, opportunity="待确认")
    payload["score_rule_hash"] = ai_pick.SCORE_RULE_HASH
    pick = payload["picks"][0]
    pick.update({
        "score_rule_hash": ai_pick.SCORE_RULE_HASH,
        "entry_path": "none",
        "historical_breakout_confirmed": True,
        "historical_confirm_line": 19.04,
        "current_breakout_level": 20.25,
        "current_price_breakout_ready": False,
        "current_volume_price_breakout_ready": False,
        "current_breakout_entry_ready": False,
        "pullback_entry_ready": False,
        "plan_mode": "当前不属于有效突破入场状态, 优先观察方案A回踩确认",
        "breakout_layers": {
            "historical_price_confirmed": True, "historical_volume_ok": True,
            "historical_breakout_confirmed": True,
            "current_price_breakout_ready": False,
            "current_volume_price_breakout_ready": False,
            "current_breakout_entry_ready": False,
            "pullback_entry_ready": False,
            "price_confirmed": True, "volume_price_confirmed": False,
            "trade_mature": False, "status": "突破确认",
        },
        "opportunity_checks": {"entry_path": "none", "current_breakout_entry_ready": False},
    })
    snap = tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), payload, "")
    e = snap["entries"][0]
    assert e["historical_breakout_confirmed"] is True
    assert e["historical_confirm_line"] == 19.04
    assert e["current_breakout_level"] == 20.25
    assert e["current_breakout_entry_ready"] is False
    assert e["plan_mode"].startswith("当前不属于有效突破入场状态")
    rep = tracking.build_report(tmp_path, "__all__", None)
    assert "历史突破确认(当前未成立)" in rep["by_breakout_layer"]
    assert "无入场路径" in rep["by_entry_path"]

def test_v14_snapshot_records_buy_decision_and_groups(tmp_path):
    """波段 v6: 快照落盘买入状态/档位/门槛/等待条件, 报告按买入状态与档位分组, 批次统计可买入候选数。"""
    _seed_prices(tmp_path, date(2026, 12, 1), symbol=["000001.SZ", "000002.SZ"])
    payload = _payload(score=78.0)
    payload["picks"].append({
        "symbol": "000002.SZ", "name": "乙", "score": 88.0,
        "scores": {"trend_structure": 25, "entry_position": 13, "volume_price": 15,
                   "rr_space": 20, "fundamental_risk": 15},
        "verdict": "重点关注", "opportunity": "成熟",
        "raw_close": 10.0, "ma25_bias": 0.02, "ret20": 0.05, "sig_age": 1,
        "breakout_status": "突破确认",
        "trade_levels": {"rr": 2.0, "status": "可计算"},
        "hit_strategies": [],
    })
    payload["facts"].append({"symbol": "000002.SZ", "name": "乙", "close": 10.0, "raw_close": 10.0})
    payload["picks"][0].update({
        "buy_grade": "等待机会", "buy_status": "等待突破", "buyable": False,
        "hard_gates_ok": False,
        "hard_gates": {"entry_path": {"ok": False, "label": "有效入场路径", "detail": "未站上观察突破位"}},
        "failed_gates": ["entry_path"], "entry_method": "等待突破",
        "wait_for": "等待收盘站上观察突破位20.25元",
        "buy_decision": {"grade": "等待机会", "status": "等待突破", "buyable": False,
                         "hard_gates_ok": False, "entry_method": "等待突破",
                         "wait_for": "等待收盘站上观察突破位20.25元"},
    })
    payload["picks"][1].update({
        "buy_grade": "可买入候选", "buy_status": "当前可买入候选", "buyable": True,
        "hard_gates_ok": True, "hard_gates": {}, "failed_gates": [],
        "entry_method": "平台突破",
        "wait_for": "当前入场条件已满足(平台放量突破)",
        "buy_decision": {"grade": "可买入候选", "status": "当前可买入候选", "buyable": True,
                         "hard_gates_ok": True, "entry_method": "平台突破",
                         "wait_for": "当前入场条件已满足(平台放量突破)"},
    })
    snap = tracking.record_snapshot(tmp_path, "__all__", "全部策略", date(2026, 12, 2), payload, "")
    e0 = next(e for e in snap["entries"] if e["symbol"] == "000001.SZ")
    assert e0["buy_grade"] == "等待机会" and e0["buy_status"] == "等待突破"
    assert e0["buyable"] is False and e0["hard_gates_ok"] is False
    assert e0["failed_gates"] == ["entry_path"]
    assert e0["entry_method"] == "等待突破" and "观察突破位" in e0["wait_for"]
    assert e0["buy_decision"]["grade"] == "等待机会"
    e1 = next(e for e in snap["entries"] if e["symbol"] == "000002.SZ")
    assert e1["buyable"] is True and e1["entry_method"] == "平台突破"
    assert e1["buy_grade"] == "可买入候选"
    assert snap["summary"]["buyable_count"] == 1
    assert snap["summary"]["statuses"]["当前可买入候选"] == 1
    assert snap["summary"]["statuses"]["等待突破"] == 1

    rep = tracking.build_report(tmp_path, "__all__", None)
    assert rep["by_buy_status"]["当前可买入候选"]["count"] == 1
    assert rep["by_buy_status"]["等待突破"]["count"] == 1
    assert rep["by_buy_grade"]["可买入候选"]["count"] == 1
    assert rep["by_buy_grade"]["等待机会"]["count"] == 1
    assert rep["batch_outcome"]["buyable_count"] == 1
    assert rep["by_batch"][0]["buyable_count"] == 1
