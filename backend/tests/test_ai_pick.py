"""AI 精选: 事实包与排序合并逻辑的单测 (不触网, 模型调用被 monkeypatch)。"""
from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from app.services import ai_pick


def _panel(symbol: str, closes: list[float], volumes: list[float] | None = None) -> pl.DataFrame:
    start = date(2026, 6, 1)
    n = len(closes)
    vols = volumes or [1_000_000.0] * n
    return pl.DataFrame({
        "symbol": [symbol] * n,
        "date": [start + timedelta(days=i) for i in range(n)],
        "open": [c * 0.99 for c in closes],
        "high": [c * 1.01 for c in closes],
        "low": [c * 0.98 for c in closes],
        "close": closes,
        "raw_close": closes,
        "volume": vols,
        "amount": [v * c for v, c in zip(vols, closes)],
        "turnover_rate": [2.0] * n,
        "consecutive_limit_ups": [0] * n,
        "consecutive_limit_downs": [0] * n,
    })


def test_extract_json_handles_fence_and_trailing_comma():
    text = '```json\n{"market": "ok", "picks": [{"symbol": "000001.SZ",}],}\n```'
    data = ai_pick._extract_json(text)
    assert data["market"] == "ok"
    assert data["picks"][0]["symbol"] == "000001.SZ"


def test_panel_metrics_basic_shape():
    closes = [10 + i * 0.1 for i in range(80)]
    panel = _panel("000001.SZ", closes)
    metrics = ai_pick._panel_metrics(panel, panel["date"][-1])
    row = metrics.to_dicts()[0]
    assert row["symbol"] == "000001.SZ"
    assert row["ma25"] == pytest.approx(sum(closes[-25:]) / 25, rel=1e-6)
    # 20 日涨幅 = 最新收盘 / 20 根之前的收盘 - 1
    assert row["ret20"] == pytest.approx(closes[-1] / closes[-21] - 1, rel=1e-6)
    assert row["vma20"] == pytest.approx(1_000_000.0)


async def test_rank_fills_missing_and_sorts(monkeypatch):
    facts = [
        {"symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "float_cap_yi": 50.0,
         "ma25_bias": 0.01, "ret20": 0.02, "score": 6.0, "dy_age": 0},
        {"symbol": "000002.SZ", "name": "乙", "raw_close": 20.0, "float_cap_yi": 80.0,
         "ma25_bias": 0.02, "ret20": -0.03, "score": 5.0, "dy_age": 3},
    ]

    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        # 只给一只结论, 另一只必须被补到末尾
        return '{"market": "震荡", "picks": [{"symbol": "000002.SZ", "score": 81, ' \
               '"verdict": "重点关注", "thesis": "量能配合", "top_risk": "位置偏高"}]}'

    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank(facts, date(2026, 12, 8), "测试策略")

    assert out["coverage"] == 1
    assert [p["symbol"] for p in out["picks"]] == ["000002.SZ", "000001.SZ"]
    # 评分由程序扣分规则计算, 不采信模型自报的 81 分
    expected = float(ai_pick.compute_score_breakdown(facts[1])["total"])
    assert out["picks"][0]["score"] == expected
    assert out["picks"][0]["score"] != 81.0
    assert out["picks"][0]["score_breakdown"]["total"] == expected
    assert out["picks"][1]["verdict"] == "观望"


async def test_rank_rejects_unknown_verdict(monkeypatch):
    facts = [{"symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "float_cap_yi": 50.0,
              "ma25_bias": 0.01, "ret20": 0.02, "score": 6.0, "dy_age": 0}]

    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        return '{"market": "", "picks": [{"symbol": "000001.SZ", "score": 10, "verdict": "买入"}]}'

    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank(facts, date(2026, 12, 8), "测试策略")
    assert out["picks"][0]["verdict"] == "可跟踪"


def test_filtered_scope_is_stable_and_isolated_from_full_result(tmp_path):
    day = date(2026, 6, 20)
    sid = "__all__"
    scope = ai_pick.scope_for_symbols(["000002.SZ", "000001.SZ"])
    assert scope == ai_pick.scope_for_symbols(["000001.SZ", "000002.SZ"])
    assert scope == ai_pick.scope_for_symbols(["000001.SZ", "000002.SZ", "000001.SZ"])
    assert scope.startswith("s") and len(scope) == 13

    full = {"as_of": str(day), "total": 51, "picks": [], "details": {}}
    filtered = {"as_of": str(day), "total": 25, "picks": [], "details": {}}
    ai_pick.save_result(tmp_path, sid, day, full)
    ai_pick.save_result(tmp_path, sid, day, filtered, scope)

    assert ai_pick.load_result(tmp_path, sid, day)["total"] == 51
    assert ai_pick.load_result(tmp_path, sid, day, scope)["total"] == 25
    assert [x["total"] for x in ai_pick.list_results(tmp_path, sid)] == [51]
    assert [x["total"] for x in ai_pick.list_results(tmp_path, sid, scope)] == [25]
    assert ai_pick.result_path(tmp_path, sid, day).name == f"{sid}_{day}.json"
    assert ai_pick.result_path(tmp_path, sid, day, scope).name == f"{sid}_{day}__{scope}.json"


def test_empty_scope_keeps_legacy_path_and_no_scope_symbols(tmp_path):
    day = date(2026, 6, 20)
    assert ai_pick.scope_for_symbols(None) == ""
    assert ai_pick.scope_for_symbols([]) == ""
    assert ai_pick.scope_for_symbols(["  "]) == ""
    ai_pick.save_result(tmp_path, "daily", day, {"total": 2}, "")
    assert ai_pick.load_result(tmp_path, "daily", day)["total"] == 2
    assert ai_pick.result_path(tmp_path, "daily", day).name == f"daily_{day}.json"


def test_parse_scores_clamps_and_handles_bad_values():
    parsed = ai_pick._parse_scores({
        "trend_structure": 99, "entry_position": -5, "volume_price": "11.6",
        "rr_space": 18.4, "fundamental_risk": None,
    })
    assert parsed["trend_structure"] == 25
    assert parsed["entry_position"] == 0
    assert parsed["volume_price"] == 12
    assert parsed["rr_space"] == 18
    assert parsed["fundamental_risk"] is None
    assert set(parsed) == set(ai_pick.SCORE_MAX)


async def test_rank_keeps_scores_and_falls_back_total_from_scores(monkeypatch):
    facts = [
        {"symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "float_cap_yi": 50.0,
         "ma25_bias": 0.01, "ret20": 0.02, "dy_age": 0},
    ]

    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        # 不给 score, 只给五维分项 -> 总分应由程序五维评分兜底
        return (
            '{"market": "", "picks": [{"symbol": "000001.SZ", '
            '"scores": {"trend_structure": 20, "entry_position": 15, "volume_price": 11, '
            '"rr_space": 12, "fundamental_risk": 9}, '
            '"verdict": "重点关注", "thesis": "t", "top_risk": "r"}]}'
        )

    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank(facts, date(2026, 12, 8), "测试策略")
    pick = out["picks"][0]
    # 模型自报的 scores 不采用; 分数=程序扣分规则计算结果
    bd = ai_pick.compute_score_breakdown(facts[0])
    assert pick["score"] == float(bd["total"])
    assert pick["scores"] == {
        k: bd[k]["score"] for k in ai_pick.SCORE_MAX
    }


def test_prompt_uses_five_dimension_weights_and_no_fabrication():
    rank_prompt = ai_pick._rank_user_prompt(
        [{"symbol": "000001.SZ", "name": "甲", "hit_strategies": []}],
        date(2026, 12, 8), "测试策略",
    )
    for token in ("趋势结构 25", "买入位置 25", "量价配合 15", "盈亏比与空间 20",
                  "基本面与风险 15", "不要输出 score / scores", "系统五维"):
        assert token in rank_prompt, token

    one_prompt = ai_pick._one_user_prompt(
        {"symbol": "000001.SZ", "name": "甲"}, None, date(2026, 12, 8), ""
    )
    for section in ("## 一句话结论", "## 核心财务亮点", "## 估值与市场情绪",
                    "## 机构观点与风险", "## 潜在看点与风险",
                    "## 交易计划", "## 交易机会评估", "## 与批量排序结论的一致性"):
        assert section in one_prompt, section
    for removed in ("## 技术形态", "## 命中策略信号验证", "## 量价活跃度",
                    "## 基本面质量", "## 位置与风险"):
        assert removed not in one_prompt, removed


def test_payload_and_detail_version_helpers():
    assert ai_pick.payload_is_current({"prompt_version": ai_pick.PROMPT_VERSION}) is True
    assert ai_pick.payload_is_current({"prompt_version": "old"}) is False
    assert ai_pick.payload_is_current({"total": 1}) is False
    assert ai_pick.payload_is_current(None) is False
    assert ai_pick.detail_is_current({"prompt_version": ai_pick.PROMPT_VERSION, "content": "x"}) is True
    assert ai_pick.detail_is_current({"content": "x"}) is False


def test_ocf_to_rev_is_normalized_to_percentage(tmp_path):
    """parquet 里 operating_cash_to_revenue 是小数(0.44), 事实包应转成百分数(44)。"""
    sym = "002034.SZ"
    day = date(2026, 12, 18)
    fin_dir = tmp_path / "financials" / "metrics"
    fin_dir.mkdir(parents=True)
    pl.DataFrame({
        "symbol": [sym],
        "announce_date": ["2026-10-30"],
        "period_end": ["2026-09-30"],
        "revenue": [2.6e9],
        "net_income_attributable": [4.0e8],
        "deducted_net_income": [3.8e8],
        "net_operating_cash_flow": [1.15e9],
        "operating_cash_to_revenue": [0.4405],  # 小数口径
        "revenue_yoy": [2.6], "net_income_yoy": [17.4],
        "deducted_net_income_yoy": [22.8], "roe": [8.5],
        "gross_margin": [44.7], "net_margin": [25.1], "deducted_net_margin": [25.6],
        "debt_to_asset_ratio": [34.3],
    }).write_parquet(fin_dir / "part.parquet")

    panel = _panel(sym, [10.0 + i * 0.1 for i in range(80)])
    facts = ai_pick.build_facts(panel, [sym], day, tmp_path)
    assert facts, "应产出一条事实"
    assert facts[0]["ocf_to_rev"] == pytest.approx(44.05, rel=1e-3)


def test_one_prompt_has_actionable_trade_plan_and_consistency():
    one = ai_pick._one_user_prompt(
        {"symbol": "000001.SZ", "name": "甲"},
        {"score": 70, "verdict": "重点关注", "thesis": "t", "top_risk": "r",
         "scores": {"trend_structure": 20, "entry_position": 15, "volume_price": 11,
                    "rr_space": 12, "fundamental_risk": 9}},
        date(2026, 12, 8), "",
    )
    for token in ("【模式判断】", "【方案A 回踩确认】", "【方案B 放量突破】", "【不介入条件】",
                  "【失效条件分层】", "高开", "平开", "低开", "财务数据异常", "波段评分"):
        assert token in one, token
    # 上一轮五维分项应带入提示, 便于模型对齐口径
    assert "趋势结构20/25" in one


def test_panel_metrics_has_20day_high_low():
    """关键价位: 面板需产出 20 日高/低价, 供交易计划落到具体位置。"""
    closes = [10 + i * 0.1 for i in range(60)]
    panel = _panel("000001.SZ", closes)
    metrics = ai_pick._panel_metrics(panel, panel["date"][-1])
    row = metrics.to_dicts()[0]
    assert row["hh20"] == pytest.approx(max(closes[-20:]), rel=1e-6)
    assert row["ll20"] == pytest.approx(min(closes[-20:]), rel=1e-6)


def test_build_facts_exposes_key_levels(tmp_path):
    """事实包要带均线/高低的绝对价位(复权口径), 与距MA25%同源。"""
    sym = "000001.SZ"
    closes = [10 + i * 0.1 for i in range(60)]
    panel = _panel(sym, closes)
    day = panel["date"][-1]
    facts = ai_pick.build_facts(panel, [sym], day, tmp_path)
    assert facts
    f = facts[0]
    assert f["ma25_price"] == pytest.approx(sum(closes[-25:]) / 25, rel=1e-6)
    assert f["ma60_price"] is not None
    assert f["hh20_price"] == pytest.approx(max(closes[-20:]), rel=1e-6)
    assert f["ll60_price"] is not None
    assert f["ma25_bias"] == pytest.approx(closes[-1] / f["ma25_price"] - 1, rel=1e-6)


def test_signal_snapshot_backtracks_age_and_zero_age(tmp_path):
    """信号日快照: 用 sig_age 回溯触发日价格/偏离/累计涨幅, age=0 不能当成缺失。"""
    sym = "000001.SZ"
    closes = [10 + i * 0.1 for i in range(60)]
    panel = _panel(sym, closes)
    day = panel["date"][-1]

    # age=2: 信号日为倒数第 3 根
    snap = ai_pick._signal_snapshot(panel, sym, day, 2, {"_dy_3d": True})
    assert snap["sig_close"] == pytest.approx(closes[-3], rel=1e-6)
    assert snap["sig_ret_since"] == pytest.approx(closes[-1] / closes[-3] - 1, rel=1e-6)
    assert snap["sig_valid"] is True
    assert snap["sig_date"] == str(panel["date"][-3])[:10]

    # age=0 是当日信号, 必须保留且判为有效
    snap0 = ai_pick._signal_snapshot(panel, sym, day, 0, {})
    assert snap0["sig_close"] == pytest.approx(closes[-1], rel=1e-6)
    assert snap0["sig_valid"] is True

    # 超出窗口且无标志 -> 失效
    snap_old = ai_pick._signal_snapshot(panel, sym, day, 8, {})
    assert snap_old["sig_valid"] is False


def test_v4_prompt_has_financial_caliber_and_opportunity_layer():
    """v4: 财务口径待确认、相对量能 1.3 倍、交易机会独立层。"""
    rank_prompt = ai_pick._rank_user_prompt(
        [{"symbol": "000001.SZ", "name": "甲", "hit_strategies": []}],
        date(2026, 12, 18), "测试策略",
    )
    for token in ("口径待确认", "20日均额1.3倍", "同期间同单位", "MA25价"):
        assert token in rank_prompt, token
    assert "财务数据异常" in rank_prompt

    fact = {"symbol": "000001.SZ", "name": "甲",
            "ma5_price": 24.0, "ma25_price": 23.68, "ma60_price": 22.1,
            "hh20_price": 26.5, "hh60_price": 28.0, "ll20_price": 21.0, "ll60_price": 19.0,
            "sig_date": "2026-12-16", "sig_close": 23.5, "sig_ma25_bias": 0.005,
            "sig_ret_since": 0.098, "sig_valid": True, "sig_age": 2}
    one = ai_pick._one_user_prompt(fact, None, date(2026, 12, 18), "")
    for token in ("## 交易机会评估", "是否追高", "是否接近支撑", "盈亏比", "信号有效性",
                  "系统统一交易机会判定", "必须与批量列表一致", "口径待确认", "23.68", "26.50"):
        assert token in one, token
    # 结论行的机会等级写死为系统统一判定的那一个, 不再是三选一占位串
    expected_level = ai_pick.compute_opportunity(fact)["level"]
    assert f"交易机会：{expected_level}" in one


def test_panel_metrics_has_ma120_and_prev20high():
    """MA120 与前20日高(不含当日): 供贴MA120策略验证与真突破判断。"""
    closes = [10 + i * 0.1 for i in range(150)]
    panel = _panel("000001.SZ", closes)
    metrics = ai_pick._panel_metrics(panel, panel["date"][-1])
    row = metrics.to_dicts()[0]
    assert row["ma120"] == pytest.approx(sum(closes[-120:]) / 120, rel=1e-6)
    assert row["ma120_prev5"] == pytest.approx(sum(closes[-125:-5]) / 120, rel=1e-6)
    # hh20_prev 是截至昨天的前20日高, 不应包含当日最高价
    assert row["hh20_prev"] == pytest.approx(max(closes[-21:-1]), rel=1e-6)
    assert row["hh20_prev"] != pytest.approx(max(closes[-20:]), rel=1e-6)


def test_build_facts_exposes_ma120_and_hh20_prev(tmp_path):
    sym = "000001.SZ"
    closes = [10 + i * 0.1 for i in range(150)]
    panel = _panel(sym, closes)
    facts = ai_pick.build_facts(panel, [sym], panel["date"][-1], tmp_path)
    f = facts[0]
    assert f["ma120_price"] == pytest.approx(sum(closes[-120:]) / 120, rel=1e-6)
    assert f["ma120_bias"] == pytest.approx(closes[-1] / f["ma120_price"] - 1, rel=1e-6)
    assert f["ma120_trend"] == "上升"  # 单调递增序列
    assert f["hh20_prev_price"] == pytest.approx(max(closes[-21:-1]), rel=1e-6)


def test_signal_snapshot_includes_ma120_bias():
    sym = "000001.SZ"
    closes = [10 + i * 0.1 for i in range(150)]
    panel = _panel(sym, closes)
    snap = ai_pick._signal_snapshot(panel, sym, panel["date"][-1], 2, {})
    sig_close = closes[-3]
    sig_ma120 = sum(closes[-122:-2]) / 120
    assert snap["sig_ma120_bias"] == pytest.approx(sig_close / sig_ma120 - 1, rel=1e-6)


def test_v5_prompt_has_strategy_verify_split_plan_and_opportunity():
    rank_prompt = ai_pick._rank_user_prompt(
        [{"symbol": "000001.SZ", "name": "甲", "hit_strategies": []}],
        date(2026, 12, 18), "测试策略",
    )
    assert "当日量比" in rank_prompt
    assert "量能分档" in rank_prompt
    assert "不要输出 opportunity" in rank_prompt
    assert "前20日高(不含当日)" in rank_prompt or "前20日高" in rank_prompt

    fact = {"symbol": "000001.SZ", "name": "甲", "ma5_price": 24.0, "ma25_price": 23.68,
            "ma60_price": 22.1, "ma120_price": 20.0, "ma120_bias": 0.18, "ma120_trend": "上升",
            "hh20_prev_price": 26.0, "hh20_price": 26.5, "hh60_price": 28.0,
            "ll20_price": 21.0, "ll60_price": 19.0, "sig_date": "2026-12-16",
            "sig_close": 23.5, "sig_ma25_bias": 0.005, "sig_ma120_bias": 0.17,
            "sig_ret_since": 0.098, "sig_valid": True, "sig_age": 2,
            "hit_strategies": ["放量突破·贴MA120·3日"]}
    one = ai_pick._one_user_prompt(fact, None, date(2026, 12, 18), "")
    for token in ("## 核心财务亮点", "## 估值与市场情绪", "## 机构观点与风险", "## 潜在看点与风险",
                  "## 交易计划", "【方案A 回踩确认】", "【方案B 放量突破】", "【失效条件分层】",
                  "不得编造", "数据不足"):
        assert token in one, token
    for removed in ("## 技术形态", "## 命中策略信号验证", "贴MA120/贴MA120", "前20日高(不含当日)作突破基准"):
        assert removed not in one, removed


async def test_rank_uses_unified_opportunity_not_model_claim(monkeypatch):
    """交易机会必须由统一规则算, 不采信模型自报字段; 理由一并落入 pick。"""
    facts = [{"symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "float_cap_yi": 50.0,
              "ma25_bias": 0.01, "ret20": 0.02, "dy_age": 0}]
    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        # 模型自报"成熟", 但规则应覆盖为"暂不成熟"(缺失位置/突破数据)
        return ('{"market":"", "picks":[{"symbol":"000001.SZ","score":80,"verdict":"重点关注",'
                '"opportunity":"成熟","thesis":"t","top_risk":"r"}]}')
    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank(facts, date(2026, 12, 18), "测试")
    pick = out["picks"][0]
    expected = ai_pick.compute_opportunity(facts[0])["level"]
    assert pick["opportunity"] == expected
    assert pick["opportunity"] != "成熟"  # 没有被模型自报带偏
    assert pick["opportunity_reason"]


def test_compute_opportunity_four_levels():
    """统一机会规则四档判定: 成熟/待确认/暂不成熟/不适合, 且给出理由。"""
    base = {"symbol": "000001.SZ", "name": "甲"}

    # 成熟: 站上MA60 + 未追高 + 收盘真突破前20日高 + 量能≥1.3 + MA120非下行 + 信号有效
    mature = {**base, "raw_close": 15.0, "ma25_price": 14.0, "ma25_bias": 0.07,
              "above_ma60": True, "ma120_trend": "上升", "hh20_prev_price": 14.5,
              "amount_yi": 2.6, "amount20_yi": 2.0, "sig_valid": True,
              "breakout_status": "突破确认", "breakout_volume_ok": True}
    assert ai_pick.compute_opportunity(mature)["level"] == "成熟"

    # 不适合: 跌破MA60 且 MA120 下行
    bad = {**base, "raw_close": 10.0, "above_ma60": False, "ma120_trend": "下降"}
    assert ai_pick.compute_opportunity(bad)["level"] == "不适合"

    # 暂不成熟: 严重追高(距MA25 > 10%)
    chasing = {**base, "raw_close": 16.0, "ma25_bias": 0.12, "above_ma60": True}
    assert ai_pick.compute_opportunity(chasing)["level"] == "暂不成熟"

    # 待确认: 位置OK但未突破、量能不足(缺关键确认)
    pending = {**base, "raw_close": 14.0, "ma25_price": 14.0, "ma25_bias": 0.0,
               "above_ma60": True, "ma120_trend": "走平", "hh20_prev_price": 15.0,
               "amount_yi": 1.0, "amount20_yi": 2.0, "sig_valid": True}
    assert ai_pick.compute_opportunity(pending)["level"] == "待确认"

    for fact in (mature, bad, chasing, pending):
        assert ai_pick.compute_opportunity(fact)["reason"]


def test_v7_opportunity_requires_risk_reward_and_exposes_trend_liquidity():
    """成熟档必须盈亏比≥1:1; 三周期趋势与流动性由系统确定性给出。"""
    base = {
        "symbol": "000001.SZ", "name": "甲", "raw_close": 15.0, "ma25_price": 14.0,
        "ma25_bias": 0.07, "above_ma60": True, "ma120_trend": "上升",
        "hh20_prev_price": 14.5, "amount_yi": 2.6, "amount20_yi": 2.0, "sig_valid": True,
        "breakout_status": "突破确认", "breakout_volume_ok": True,
    }
    # 上方仅 2% 空间、下方 MA60 支撑 33% 远 -> 盈亏比远小于 1, 不能判成熟
    poor = {**base, "hh60_price": 15.3, "ma60_price": 10.0}
    got = ai_pick.compute_opportunity(poor)
    assert got["level"] == "待确认"
    assert got["checks"]["rr"] < 1.5
    assert "盈亏比不足1.5:1" in got["reason"]
    # 支撑贴近(0.67%)、压力 2% -> 盈亏比>1, 判成熟
    good = {**base, "hh60_price": 15.3, "ma60_price": 14.9}
    got2 = ai_pick.compute_opportunity(good)
    assert got2["level"] == "成熟"
    assert got2["checks"]["rr"] >= 1.5

    # 三周期趋势: 价格站上MA25/MA60, 但MA25仍低于MA60 -> 中期标注"尚未完全转强"
    fact = {**base, "raw_close": 15.0, "ma5_price": 15.1, "ma25_price": 14.0,
            "ma60_price": 14.5, "ma120_price": 13.0, "ma25_trend": "走平",
            "ma60_trend": "上升", "ma120_trend": "下降",
            "amount20_yi": 0.7, "amount5_yi": 0.61, "amount_yi": 0.8,
            "turnover5": 1.0, "float_cap_yi": 75.0}
    tr = ai_pick.classify_trend(fact)
    assert "短期" not in tr["short"] and "偏强" in tr["short"]
    assert "尚未完全转强" in tr["mid"]
    assert "MA120下降" in tr["long"]
    liq = ai_pick.classify_liquidity(fact)
    assert liq["level"] == "一般"
    assert "20日均额0.70亿" in liq["note"]
    # 低换手不单独判低流动性: 20日均额充足时仍判充足
    big = {**fact, "amount20_yi": 3.0, "amount5_yi": 2.8}
    assert ai_pick.classify_liquidity(big)["level"] == "充足"
    # 20日均额过小才判偏低
    tiny = {**fact, "amount20_yi": 0.3, "amount5_yi": 0.2, "float_cap_yi": 20.0}
    assert ai_pick.classify_liquidity(tiny)["level"] == "偏低"


def test_v7_prompts_have_score_notes_trend3_liquidity_and_thesis3():
    rank_prompt = ai_pick._rank_user_prompt(
        [{"symbol": "000001.SZ", "name": "甲", "hit_strategies": []}],
        date(2026, 12, 18), "测试策略",
    )
    for token in ("notes", "MA120趋势", "5日均额", "不得作为加分依据",
                  "硬性门槛五条", "优势:", "技术:", "短板:"):
        assert token in rank_prompt, token
    fact = {"symbol": "000001.SZ", "name": "甲", "raw_close": 15.0,
            "ma5_price": 15.1, "ma25_price": 14.0, "ma60_price": 14.5,
            "ma120_price": 13.0, "ma25_trend": "走平", "ma60_trend": "上升",
            "ma120_trend": "下降", "amount20_yi": 0.7, "amount5_yi": 0.61,
            "turnover5": 1.0, "float_cap_yi": 75.0,
            "hit_strategies": ["放量突破·贴MA120·3日"]}
    one = ai_pick._one_user_prompt(fact, None, date(2026, 12, 18), "")
    for token in ("【系统趋势三周期判定", "- 短期趋势:", "- 中期趋势:", "- 长期趋势:",
                  "【系统流动性判定】", "不得作为加分依据", "不得只因5日换手率低",
                  "量化检查:", "盈亏比≥1.5:1"):
        assert token in one, token


async def test_v7_rank_parses_score_notes_and_attaches_system_judgements(monkeypatch):
    facts = [{
        "symbol": "000001.SZ", "name": "甲", "raw_close": 15.0, "close": 15.0,
        "ma5_price": 15.1, "ma25_price": 14.0, "ma60_price": 14.5, "ma120_price": 13.0,
        "ma25_bias": 0.07, "above_ma60": True, "ma120_trend": "下降",
        "ma25_trend": "走平", "ma60_trend": "上升", "hh20_prev_price": 14.5,
        "amount_yi": 1.8, "amount20_yi": 1.5, "amount5_yi": 1.3, "sig_valid": True,
        "turnover5": 1.0, "float_cap_yi": 75.0,
    }]
    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        return ('{"market":"震荡","picks":[{"symbol":"000001.SZ","score":72,'
                '"scores":{"trend_structure":20,"entry_position":15,"volume_price":11,'
                '"rr_space":12,"fundamental_risk":9},'
                '"notes":{"trend_structure":"MA120下行","entry_position":"位置略偏离",'
                '"volume_price":"量能不足","rr_space":"空间一般","fundamental_risk":"口径待确认"},'
                '"verdict":"可跟踪","thesis":"优势:利润增；技术:破前高；短板:MA120下行","top_risk":"r"}]}')
    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank(facts, date(2026, 12, 18), "测试")
    pick = out["picks"][0]
    assert "MA120下行" in pick["score_notes"]["trend_structure"]
    assert any(
        it["item"] == "MA120下行" for it in pick["score_breakdown"]["trend_structure"]["items"]
    )
    assert pick["score_notes_model"]["fundamental_risk"] == "口径待确认"
    assert pick["liquidity"] == "一般"
    assert "MA120下降" in pick["trend_long"]
    assert pick["opportunity_checks"]["risk_reward"] is True


async def test_v8_score_total_is_sum_of_components(monkeypatch):
    """评分透明化: 模型自报总分与四项分项一律不采用, 以程序四维分之和为准。"""
    facts = [{
        "symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "float_cap_yi": 50.0,
        "ma25_bias": 0.01, "ret20": 0.02, "dy_age": 0,
    }]

    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        # 自报 82, 但四项之和是 20+15+21+16=72
        return ('{"market":"", "picks":[{"symbol":"000001.SZ","score":82,'
                '"scores":{"trend":20,"volume_price":15,"fundamental":21,"risk":16},'
                '"notes":{"trend":"a","volume_price":"b","fundamental":"c","risk":"d"},'
                '"verdict":"重点关注","thesis":"t","top_risk":"r"}]}')

    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank(facts, date(2026, 12, 18), "测试")
    pick = out["picks"][0]
    bd = ai_pick.compute_score_breakdown(facts[0])
    assert pick["score"] == float(bd["total"]) == float(sum(pick["scores"].values()))
    assert pick["score_breakdown"]["source"] == "system_rules"
    assert pick["scores"] != {"trend": 20, "volume_price": 15, "fundamental": 21, "risk": 16}
    assert pick["data_completeness"]["technical"]["total"] == len(ai_pick._TECH_FIELDS)


def test_v8_breakout_status_initial_confirmed_failed(tmp_path):
    """突破三态: 初步突破 -> 次日站稳确认 / 次日跌回失败。"""
    def make(closes, volumes=None):
        n = len(closes)
        rows = []
        start = date(2026, 6, 1)
        vols = volumes or [1_000_000.0] * n
        for i, c in enumerate(closes):
            rows.append({
                "symbol": "000001.SZ", "date": start + timedelta(days=i),
                "open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                "raw_close": c, "volume": vols[i], "amount": c * vols[i],
                "turnover_rate": 2.0, "consecutive_limit_ups": 0,
                "consecutive_limit_downs": 0,
            })
        return pl.DataFrame(rows)

    flat = [10.0] * 30
    # 最新一根放量突破前20日高(10.0) => 初步突破
    initial = make(flat + [11.0], [1_000_000.0] * 30 + [2_000_000.0])
    st = ai_pick._breakout_snapshot(initial, "000001.SZ", initial["date"][-1])
    assert st["breakout_status"] == "初步突破"
    assert st["breakout_level"] == pytest.approx(10.0)
    assert st["breakout_volume_ok"] is True

    # 突破后次日收盘仍站在突破位上方 => 突破确认
    confirmed = make(flat + [11.0, 11.2], [1_000_000.0] * 30 + [2_000_000.0, 1_000_000.0])
    st2 = ai_pick._breakout_snapshot(confirmed, "000001.SZ", confirmed["date"][-1])
    assert st2["breakout_status"] == "突破确认"

    # 突破后次日收盘跌回突破位下方 => 突破失败
    failed = make(flat + [11.0, 9.9], [1_000_000.0] * 30 + [2_000_000.0, 1_000_000.0])
    st3 = ai_pick._breakout_snapshot(failed, "000001.SZ", failed["date"][-1])
    assert st3["breakout_status"] == "突破失败"


def test_v8_compute_trade_levels_fixed_formula_and_rr_gate():
    fact = {
        "raw_close": 10.0, "ma5_price": 9.9, "ma25_price": 9.5, "ma60_price": 9.0,
        "ll20_price": 8.8, "hh20_prev_price": 10.5, "hh60_price": 11.0,
    }
    lv = ai_pick.compute_trade_levels(fact)
    # 第一防守位用MA25, 不用更近的MA5; 第二防守位用MA60
    assert lv["support1"] == pytest.approx(9.5)
    assert lv["support2"] == pytest.approx(9.0)
    assert lv["target1"] == pytest.approx(10.5)
    assert lv["target2"] == pytest.approx(11.0)
    assert lv["rr"] == pytest.approx(1.0)
    assert lv["status"] == "可计算"

    # 标的压力更远 -> 盈亏比 1.6 >= 1.5; 当前收盘站上观察突破位且量能达标、突破已确认 -> 成熟
    good = {
        **fact, "ma25_bias": 0.05, "above_ma60": True, "ma120_trend": "上升",
        "hh20_prev_price": 9.9, "hh60_price": 10.8, "amount_yi": 2.0, "amount20_yi": 1.5,
        "sig_valid": True, "breakout_status": "突破确认", "breakout_volume_ok": True,
    }
    got = ai_pick.compute_opportunity(good)
    assert got["checks"]["rr"] == pytest.approx(1.6)
    assert got["level"] == "成熟"

    # 盈亏比不足 1.5 不能判成熟
    poor = {**good, "hh60_price": 10.5}
    got2 = ai_pick.compute_opportunity(poor)
    assert got2["level"] == "待确认"
    assert "盈亏比不足1.5:1" in got2["reason"]

    # 初步突破(仅首日)也不能判成熟
    initial = {**good, "breakout_status": "初步突破"}
    got3 = ai_pick.compute_opportunity(initial)
    assert got3["level"] == "待确认"
    assert "突破仅首日" in got3["reason"]


def test_v8_prompt_mentions_unified_rr_and_breakout_states():
    one = ai_pick._one_user_prompt(
        {"symbol": "000001.SZ", "name": "甲", "raw_close": 10.0,
         "hh20_prev_price": 9.9, "ma25_price": 9.5, "ma60_price": 9.0},
        None, date(2026, 12, 18), "",
    )
    for token in ("突破状态", "初步突破", "突破确认", "突破失败",
                  "【统一盈亏比口径", "第一防守位", "第一目标位",
                  "盈亏比≥1.5:1", "不使用MA5", "数据完整度",
                  "【核心财务与估值", "【资金流与市场情绪", "【机构评级与风险事项"):
        assert token in one, token


def test_enrich_detail_facts_valuation_flow_ratings_and_risks(tmp_path):
    """单股补齐: 估值(PE/PB) + 主力资金 + 机构评级 + 风险公告/解禁, 并进入提示词。"""
    sym = "000001.SZ"
    (tmp_path / "instruments").mkdir(parents=True)
    pl.DataFrame({
        "symbol": [sym], "name": ["甲"], "total_shares": [1e9], "float_shares": [1e9],
    }).write_parquet(tmp_path / "instruments" / "instruments.parquet")

    fin_dir = tmp_path / "financials"
    (fin_dir / "income").mkdir(parents=True)
    pl.DataFrame({
        "symbol": [sym, sym, sym],
        "period_end": ["2025-09-30", "2025-12-31", "2026-09-30"],
        "announce_date": ["2025-10-30", "2026-04-18", "2026-10-30"],
        "revenue": [8e9, 11e9, 9e9],
        "net_income_attributable": [1.0e9, 1.4e9, 1.2e9],
    }).write_parquet(fin_dir / "income" / "part.parquet")
    (fin_dir / "balance_sheet").mkdir(parents=True)
    pl.DataFrame({
        "symbol": [sym], "period_end": ["2026-09-30"], "announce_date": ["2026-10-30"],
        "equity_attributable": [8e9], "total_equity": [8.2e9],
    }).write_parquet(fin_dir / "balance_sheet" / "part.parquet")

    for day, v in (("2026-12-17", 1e7), ("2026-12-18", 2e7)):
        d = tmp_path / "capital_flow" / f"date={day}"
        d.mkdir(parents=True)
        pl.DataFrame({
            "symbol": [sym], "date": [day], "main_net_inflow": [v],
        }).write_parquet(d / "part.parquet")

    rdir = tmp_path / "ratings" / "date=2026-12-10"
    rdir.mkdir(parents=True)
    pl.DataFrame({
        "symbol": [sym], "publish_date": ["2026-12-10"], "rating_name": ["买入"],
        "rating_value": ["3"], "org_sname": ["测试证券"], "target_price": [12.0],
    }).write_parquet(rdir / "part.parquet")

    (tmp_path / "events" / "f10_risk").mkdir(parents=True)
    pl.DataFrame({
        "symbol": [sym], "announce_date": [date(2026, 12, 1)],
        "plan_start": [date(2026, 12, 1)], "plan_end": [date(2027, 1, 30)],
        "risk_type": ["诉讼"], "title": ["测试诉讼公告"],
    }).write_parquet(tmp_path / "events" / "f10_risk" / "part.parquet")
    (tmp_path / "events" / "share_unlock").mkdir(parents=True)
    pl.DataFrame({
        "symbol": [sym], "free_date": [date(2027, 1, 15)],
        "free_ratio_pct": [0.05], "free_shares": [1.0],
    }).write_parquet(tmp_path / "events" / "share_unlock" / "part.parquet")

    fact = {"symbol": sym, "name": "甲", "raw_close": 10.0, "amount_yi": 10.0}
    out = ai_pick.enrich_detail_facts(tmp_path, fact, date(2026, 12, 18))
    assert out["total_cap_yi"] == pytest.approx(100.0)
    assert out["ttm_net_income_yi"] == pytest.approx(16.0)   # 1.2 + 1.4 - 1.0
    assert out["ttm_revenue_yi"] == pytest.approx(120.0)    # 9 + 11 - 8
    assert out["pe_ttm"] == pytest.approx(6.2, abs=0.05)
    assert out["pb"] == pytest.approx(1.25)
    assert out["valuation_period"] == "2026-09-30"
    assert out["main_net_inflow_yi"] == pytest.approx(0.2)
    assert out["main_flow_5d_yi"] == pytest.approx(0.3)
    assert out["main_flow_streak"] == 2
    assert out["main_flow_ratio_pct"] == pytest.approx(2.0)
    assert out["rating_count"] == 1
    assert out["rating_latest_org"] == "测试证券"
    assert out["rating_target_upside"] == pytest.approx(0.2)
    assert out["unlock_count_90d"] == 1
    assert out["unlock_ratio_90d_pct"] == pytest.approx(5.0)
    assert out["f10_risks"][0]["type"] == "诉讼"

    prompt = ai_pick._one_user_prompt(out, None, date(2026, 12, 18), "")
    for token in ("PE(TTM) 6.2倍", "PB 1.25倍", "TTM归母净利 16.00亿",
                  "当日 0.20", "连续2日净流入", "测试证券 买入", "测试诉讼公告",
                  "2027-01-15 解禁比例 5.00%", "## 核心财务亮点", "## 估值与市场情绪",
                  "## 机构观点与风险", "## 潜在看点与风险"):
        assert token in prompt, token


def test_valuation_negative_earnings_marks_pe_unavailable(tmp_path):
    sym = "000002.SZ"
    (tmp_path / "instruments").mkdir(parents=True)
    pl.DataFrame({"symbol": [sym], "total_shares": [1e9]}).write_parquet(
        tmp_path / "instruments" / "instruments.parquet"
    )
    (tmp_path / "financials" / "income").mkdir(parents=True)
    pl.DataFrame({
        "symbol": [sym, sym, sym],
        "period_end": ["2025-09-30", "2025-12-31", "2026-09-30"],
        "announce_date": ["2025-10-30", "2026-04-18", "2026-10-30"],
        "revenue": [1e9, 1.4e9, 1e9],
        "net_income_attributable": [-1e8, -2e8, -2e8],
    }).write_parquet(tmp_path / "financials" / "income" / "part.parquet")
    out = ai_pick._valuation_facts(tmp_path, sym, date(2026, 12, 18), 10.0)
    assert out["pe_ttm"] is None
    assert "净利润为负" in out["valuation_note"]


def test_v10_completeness_split_core_and_extended(tmp_path):
    """数据完整度拆分: 核心评分字段齐全不等于扩展信息齐全。"""
    fact = {
        "raw_close": 14.49, "ma5_price": 14.2, "ma25_price": 14.0, "ma60_price": 14.05,
        "ma120_price": 14.19, "ma120_trend": "下降", "hh20_prev_price": 14.33,
        "amount_yi": 1.09, "amount20_yi": 0.72,
        "revenue_yoy": 2.6, "deducted_yoy": 22.8, "roe": 8.5, "gross_margin": 44.7,
        "debt_ratio": 34.3, "ocf_to_rev": 44.05,
        "sig_date": "2026-12-17", "sig_close": 14.2, "sig_valid": True, "sig_ret_since": 0.02,
    }
    comp = ai_pick.data_completeness(fact)
    assert comp["core_pct"] == 100.0
    assert comp["extended_pct"] is None  # 未补齐扩展信息时不给百分比
    assert comp["extended"]["checked"] is False

    # 补齐后: 估值/资金齐全, 但无机构评级 -> 扩展信息度 < 100%
    enriched = {
        **fact, "detail_enriched": True, "events_checked": True,
        "total_cap_yi": 60.0, "pe_ttm": 8.2, "pb": 1.4,
        "main_net_inflow_yi": 0.1, "main_flow_5d_yi": 0.2, "main_flow_10d_yi": 0.3,
        "rating_count": 0,
    }
    comp2 = ai_pick.data_completeness(enriched)
    assert comp2["core_pct"] == 100.0
    assert comp2["extended_pct"] is not None and comp2["extended_pct"] < 100.0
    assert comp2["extended"]["groups"]["ratings"]["available"] == 0
    assert "机构评级" in comp2["extended"]["missing"]


def test_v10_breakout_critical_zone_rule(tmp_path):
    """突破确认统一规则: >=确认线确认; 突破位~确认线之间为临界观察; <突破位失败。"""
    def make(closes):
        n = len(closes)
        start = date(2026, 6, 1)
        return pl.DataFrame([{
            "symbol": "000001.SZ", "date": start + timedelta(days=i),
            "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "raw_close": c,
            "volume": 1_000_000.0, "amount": c * 1_000_000.0, "turnover_rate": 2.0,
            "consecutive_limit_ups": 0, "consecutive_limit_downs": 0,
        } for i, c in enumerate(closes)])

    flat = [10.0] * 30
    initial = make(flat + [11.0])
    st = ai_pick._breakout_snapshot(initial, "000001.SZ", initial["date"][-1])
    assert st["breakout_status"] == "初步突破"
    assert st["breakout_level"] == pytest.approx(10.0)
    assert st["breakout_buffer_price"] == pytest.approx(10.05)  # 10 * 1.005

    # 次日收 10.02: 在 10.00~10.05 之间 -> 临界观察
    mid = make(flat + [11.0, 10.02])
    st2 = ai_pick._breakout_snapshot(mid, "000001.SZ", mid["date"][-1])
    assert st2["breakout_status"] == "临界观察"

    # 次日收 10.05(等于确认线) -> 突破确认
    ok = make(flat + [11.0, 10.05])
    st3 = ai_pick._breakout_snapshot(ok, "000001.SZ", ok["date"][-1])
    assert st3["breakout_status"] == "突破确认"

    # 次日收 9.99(低于突破位 10.00) -> 突破失败
    bad = make(flat + [11.0, 9.99])
    st4 = ai_pick._breakout_snapshot(bad, "000001.SZ", bad["date"][-1])
    assert st4["breakout_status"] == "突破失败"

    # 临界观察不得判成熟
    fact = {
        "raw_close": 10.02, "ma25_price": 9.5, "ma25_bias": 0.05, "above_ma60": True,
        "ma120_trend": "上升", "amount_yi": 2.0, "amount20_yi": 1.5, "sig_valid": True,
        "breakout_status": "临界观察", "breakout_volume_ok": True,
        "hh20_prev_price": 10.5, "ma60_price": 9.6, "hh60_price": 10.8,
        "breakout_buffer_price": 10.05,
    }
    got = ai_pick.compute_opportunity(fact)
    assert got["level"] != "成熟"
    assert "临界观察" in got["reason"] or "临界" in got["reason"]


def test_v10_mid_long_trend_is_not_structural_deterioration():
    """MA120下降只表示长期尚未转强, 不得表述为结构恶化; 条件独立为'中长期趋势改善已确认'。"""
    base = {
        "raw_close": 15.0, "ma5_price": 14.8, "ma25_price": 14.0, "ma25_bias": 0.07,
        "ma60_price": 14.05, "ma60_trend": "上升", "above_ma60": True,
        "ma120_price": 14.2, "ma120_trend": "下降", "hh20_prev_price": 14.5, "amount_yi": 2.6,
        "amount20_yi": 2.0, "sig_valid": True,
        "breakout_status": "突破确认", "breakout_volume_ok": True,
    }
    got = ai_pick.compute_opportunity(base)
    assert got["checks"]["mid_long_trend"] is False
    assert "结构恶化" not in got["reason"]
    assert "中长期趋势改善未确认" in got["reason"]
    assert got["level"] != "成熟"

    # MA120上升 -> 中长期趋势改善已确认
    up = {**base, "ma120_trend": "上升"}
    got2 = ai_pick.compute_opportunity(up)
    assert got2["checks"]["mid_long_trend"] is True
    assert got2["level"] == "成熟"

    # 三周期趋势文案: 长期只描述"MA120下降", 同时短期/中期保持各自状态
    tr = ai_pick.classify_trend(base)
    assert "偏强" in tr["short"]
    assert "MA120下降" in tr["long"]


def test_v10_score_breakdown_program_deductions():
    """五维分数由程序逐项扣分算出, 分数与扣分项一致可追溯。"""
    fact = {
        "raw_close": 14.49, "ma5_price": 14.2, "ma25_price": 14.0, "ma60_price": 14.05,
        "ma120_price": 14.19, "ma25_bias": 0.035, "above_ma60": True,
        "ma25_trend": "走平", "ma60_trend": "走平", "ma120_trend": "下降",
        "ret1": 0.02, "ret20": 0.03, "amount_yi": 1.09, "amount20_yi": 0.72,
        "amount5_yi": 0.7, "turnover5": 2.0, "vola20": 0.0172,
        "revenue_yoy": 2.6, "net_income_yoy": 17.4, "deducted_yoy": 22.8,
        "roe": 8.5, "gross_margin": 44.7, "net_margin": 25.1, "ocf_to_rev": 44.05,
        "debt_ratio": 34.3, "float_cap_yi": 75.0, "limit_up20": 0, "n_active": 0,
        "liquidity": "一般", "breakout_status": "初步突破", "breakout_volume_ok": True,
    }
    bd = ai_pick.compute_score_breakdown(fact)
    assert bd["total"] == sum(bd[k]["score"] for k in ai_pick.SCORE_MAX)
    # 趋势结构: MA60(14.05)<MA120(14.19) -2, MA120下行 -3, 初步突破未确认 -2 => 18/25
    tr = bd["trend_structure"]
    assert tr["score"] == 18
    assert {it["item"]: it["delta"] for it in tr["items"]} == {
        "MA60低于MA120": -2, "MA120下行": -3, "突破尚未确认": -2,
    }
    # 买入位置: 距MA25 +3.5% 追高风险增加 -7 => 18/25
    pos = bd["entry_position"]
    assert pos["score"] == 18
    assert {it["item"]: it["delta"] for it in pos["items"]} == {"偏离MA25偏大": -7}
    # 量价: 当日额/20日均额 1.51倍达标, 连续性正常 -> 满分 15/15
    assert bd["volume_price"]["score"] == 15
    # 盈亏比与空间: 盈亏比达标 -> 满分 20/20
    assert bd["rr_space"]["score"] == 20
    # 基本面与风险: 营收增速 2.6% < 5% -> 成长能力 -1 => 14/15
    fr = bd["fundamental_risk"]
    subs = {s["key"]: s for s in fr["subs"]}
    assert subs["growth"]["score"] == 2
    assert fr["score"] == 14 and sum(s["score"] for s in fr["subs"]) == fr["score"]


async def test_v10_rank_uses_program_scores_and_breakdown(monkeypatch):
    fact = {
        "symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "ma25_price": 9.5,
        "ma25_bias": 0.05, "above_ma60": True, "ma60_trend": "上升", "ma120_trend": "上升",
        "amount_yi": 2.0, "amount20_yi": 1.5, "sig_valid": True,
        "breakout_status": "突破确认", "breakout_volume_ok": True,
        "hh20_prev_price": 9.8, "ma60_price": 9.0, "hh60_price": 10.5,
    }
    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        return ('{"market":"ok","picks":[{"symbol":"000001.SZ","score":99,'
                '"scores":{"trend_structure":25,"entry_position":25,"volume_price":15,'
                '"rr_space":20,"fundamental_risk":15},'
                '"notes":{"trend_structure":"t","entry_position":"p","volume_price":"v",'
                '"rr_space":"r","fundamental_risk":"f"},'
                '"verdict":"重点关注","thesis":"t","top_risk":"r"}]}')
    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank([fact], date(2026, 12, 18), "测试")
    pick = out["picks"][0]
    bd = ai_pick.compute_score_breakdown(fact)
    assert pick["score"] == float(bd["total"]) and pick["score"] != 99.0
    assert pick["scores"] == {k: bd[k]["score"] for k in ai_pick.SCORE_MAX}
    assert pick["score_breakdown"]["source"] == "system_rules"
    assert pick["score_notes_model"]["trend_structure"] == "t"


def test_v11_signal_dates_are_separate_and_prompt_labels_both():
    """策略信号与突破信号是独立信号: 各自字段、各自 ID, 提示词禁止合并日期。"""
    fact = {
        "symbol": "603596.SH", "name": "伯特利", "raw_close": 19.66,
        "signal_trigger_date": "2026-12-16", "sig_date": "2026-12-16",
        "breakout_trigger_date": "2026-12-14", "breakout_date": "2026-12-14",
        "breakout_status": "突破确认", "breakout_level": 18.95,
        "breakout_buffer_price": 19.04, "breakout_days": 4,
        "breakout_price_confirmed": True, "breakout_volume_ok": True,
        "sig_valid": True, "sig_ret_since": -0.002,
        "amount_yi": 4.01, "amount20_yi": 3.87,
        "signals": [
            {"id": "strategy:2026-12-16", "type": "strategy", "label": "策略信号",
             "trigger_date": "2026-12-16"},
            {"id": "breakout:2026-12-14:18.95", "type": "breakout", "label": "突破信号",
             "trigger_date": "2026-12-14"},
        ],
    }
    extras = ai_pick._pick_extras(fact)
    assert extras["signal_trigger_date"] == "2026-12-16"
    assert extras["breakout_trigger_date"] == "2026-12-14"
    assert {s["type"] for s in extras["signals"]} == {"strategy", "breakout"}
    ids = [s["id"] for s in extras["signals"]]
    assert "strategy:2026-12-16" in ids and "breakout:2026-12-14:18.95" in ids

    prompt = ai_pick._one_user_prompt(fact, None, date(2026, 12, 18), "")
    assert "signal_trigger_date = 2026-12-16" in prompt
    assert "breakout_trigger_date = 2026-12-14" in prompt
    assert "两套独立信号" in prompt
    assert "禁止把两个日期都称为同一个“系统突破信号”" in prompt
    assert "strategy:2026-12-16" in prompt and "breakout:2026-12-14:18.95" in prompt


def _write_metrics(tmp_path, rows):
    fin_dir = tmp_path / "financials" / "metrics"
    fin_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(fin_dir / "part.parquet")


def _fin_row(sym, period_end, announce_date, *, revenue, ocf, ratio, ni, ded,
             rev_yoy=12.0, ni_yoy=10.0, ded_yoy=11.0, roe=10.0, gm=22.0, nm=9.0,
             debt=45.0):
    return {
        "symbol": sym, "period_end": period_end, "announce_date": announce_date,
        "revenue": revenue, "net_income_attributable": ni, "deducted_net_income": ded,
        "net_operating_cash_flow": ocf, "operating_cash_to_revenue": ratio,
        "revenue_yoy": rev_yoy, "net_income_yoy": ni_yoy,
        "deducted_net_income_yoy": ded_yoy, "roe": roe, "gross_margin": gm,
        "net_margin": nm, "debt_to_asset_ratio": debt, "deducted_net_margin": nm,
    }


def test_v11_financial_period_ttm_and_ratio_verification(tmp_path):
    """同报告期累计与 TTM 分开计算; 比例必须用同报告期分子分母并通过核验。"""
    sym = "603596.SH"
    _write_metrics(tmp_path, [
        _fin_row(sym, "2025-09-30", "2025-10-30", revenue=8.0e9, ocf=0.59e9,
                 ratio=0.59 / 8.0, ni=0.9e9, ded=0.85e9),
        _fin_row(sym, "2025-12-31", "2026-03-28", revenue=11.0e9, ocf=0.87e9,
                 ratio=0.87 / 11.0, ni=1.3e9, ded=1.2e9),
        _fin_row(sym, "2026-09-30", "2026-10-30", revenue=10.5e9, ocf=0.764e9,
                 ratio=0.0728, ni=1.03e9, ded=0.95e9,
                 rev_yoy=26.2, ni_yoy=15.5, ded_yoy=10.9, roe=12.7, gm=19.8,
                 nm=9.8, debt=55.7),
    ])
    panel = _panel(sym, [10.0 + i * 0.05 for i in range(80)])
    facts = ai_pick.build_facts(panel, [sym], date(2026, 12, 18), tmp_path)
    f = facts[0]
    # 同报告期: 0.764/10.5 = 7.28%, 与源值一致 -> 已核验
    assert f["ocf_to_rev"] == pytest.approx(7.28, abs=0.02)
    assert f["ocf_to_rev_status"].startswith("已核验")
    assert f["revenue_period_yi"] == pytest.approx(105.0, abs=0.1)
    assert f["ocf_yi"] == pytest.approx(7.64, abs=0.02)
    # TTM: 营收=105+110-80=135亿; 现金流=7.64+8.7-5.9=10.44亿; 比值 7.73%
    assert f["ttm_revenue_yi"] == pytest.approx(135.0, abs=0.1)
    assert f["ttm_ocf_yi"] == pytest.approx(10.44, abs=0.02)
    assert f["ttm_ocf_to_rev_pct"] == pytest.approx(10.44 / 135.0 * 100, abs=0.05)
    # 扣非/归母比例用于盈利质量
    assert f["deducted_ratio"] == pytest.approx(0.95 / 1.03 * 100, abs=0.1)

    # 源比率与同报告期分子分母明显矛盾 -> 口径待确认, 不参与评分
    _write_metrics(tmp_path, [
        _fin_row(sym, "2026-09-30", "2026-10-30", revenue=10.5e9, ocf=0.764e9,
                 ratio=0.20, ni=1.03e9, ded=0.95e9, debt=40.0),
    ])
    facts_bad = ai_pick.build_facts(panel, [sym], date(2026, 12, 18), tmp_path)
    fb = facts_bad[0]
    assert fb["ocf_to_rev"] is None
    assert fb["ocf_to_rev_status"].startswith("口径待确认")
    bd = fb["score_breakdown"]
    q_items = [it for sub in bd["fundamental_risk"]["subs"] if sub["key"] == "quality"
               for it in sub["items"]]
    assert any(it["item"] == "现金流/营收口径待确认" and it["delta"] == 0 for it in q_items)
    assert not any("经营现金流为负" in it["item"] or "现金流覆盖偏弱" in it["item"]
                   for it in q_items)


def test_v11_fundamental_four_subdimensions_and_bautley_case():
    """基本面与风险15拆成成长3/盈利2/质量2/安全2/风险事件6; 伯特利式数据不应拿满分。"""
    fact = {
        "raw_close": 19.66, "ma25_price": 18.69, "ma60_price": 18.93,
        "ma25_bias": 0.052, "above_ma60": True, "ma25_trend": "上升",
        "ma60_trend": "上升", "ma120_trend": "下降",
        "amt": 4.01, "amount_yi": 4.01, "amount20_yi": 3.87, "amount5_yi": 3.9,
        "turnover5": 2.0, "vola20": 0.026, "float_cap_yi": 120.0,
        "revenue_yoy": 26.2, "net_income_yoy": 15.5, "deducted_yoy": 10.9,
        "roe": 12.68, "gross_margin": 19.8, "net_margin": 9.85,
        "ocf_to_rev": 7.28, "ocf_to_rev_status": "已核验(同报告期)",
        "deducted_ratio": 92.63, "debt_ratio": 55.71,
        "liquidity": "一般", "breakout_status": "突破确认",
        "breakout_volume_ok": True, "n_active": 0, "limit_up20": 0,
    }
    bd = ai_pick.compute_score_breakdown(fact)
    fdim = bd["fundamental_risk"]
    subs = {s["key"]: s for s in fdim["subs"]}
    assert set(subs) == {"growth", "profitability", "quality", "safety", "risk_events"}
    assert (subs["growth"]["max"], subs["profitability"]["max"], subs["quality"]["max"],
            subs["safety"]["max"], subs["risk_events"]["max"]) == (3, 2, 2, 2, 6)
    assert sum(s["score"] for s in fdim["subs"]) == fdim["score"]
    # 成长: 扣非增速落后营收 15.3pct -> -1; 盈利: ROE/毛利率/净利率均达标 -> 满分;
    # 质量: 现金流已核验且扣非占比 92.6% -> 满分; 安全: 负债率 55.7>50 -> -1
    assert subs["growth"]["score"] == 2
    assert subs["profitability"]["score"] == 2
    assert subs["quality"]["score"] == 2
    assert subs["safety"]["score"] == 1
    assert fdim["score"] == 13 and fdim["score"] < 15
    items = {it["item"]: it["delta"] for it in fdim["items"]}
    assert items.get("扣非增速明显落后营收") == -1
    assert items.get("负债率偏高") == -1
    # 负债率只在财务安全性扣分, 波动与事件风险不重复扣
    risk_items = {it["item"]: it["delta"] for it in subs["risk_events"]["items"]}
    assert "负债率偏高" not in risk_items
    assert bd["total"] == sum(bd[k]["score"] for k in ai_pick.SCORE_MAX)


def test_v11_score_audit_deterministic_and_versioned(tmp_path):
    """相同数据+相同规则必得相同分数; 指纹随数据变化; 规则版本写入结果与明细。"""
    sym = "000001.SZ"
    _write_metrics(tmp_path, [
        _fin_row(sym, "2026-09-30", "2026-10-30", revenue=2.6e9, ocf=1.15e9,
                 ratio=0.4405, ni=0.4e9, ded=0.38e9, rev_yoy=2.6, ni_yoy=17.4,
                 ded_yoy=22.8, roe=8.5, gm=44.7, nm=25.1, debt=34.3),
    ])
    panel = _panel(sym, [10.0 + i * 0.1 for i in range(80)])
    f1 = ai_pick.build_facts(panel, [sym], date(2026, 12, 18), tmp_path)[0]
    f2 = ai_pick.build_facts(panel, [sym], date(2026, 12, 18), tmp_path)[0]
    assert f1["score_breakdown"]["total"] == f2["score_breakdown"]["total"]
    assert f1["score_input_digest"] == f2["score_input_digest"]
    assert f1["score_rule_version"] == ai_pick.SCORE_RULE_VERSION
    assert f1["score_breakdown"]["rule_version"] == ai_pick.SCORE_RULE_VERSION
    assert f1["score_breakdown"]["input_digest"] == f1["score_input_digest"]
    assert f1["data_as_of"] == "2026-12-18" and f1["score_breakdown"]["data_as_of"] == "2026-12-18"

    # 数据变化 -> 指纹变化
    changed = {**f1, "revenue_yoy": 30.0}
    assert ai_pick.score_input_digest(changed) != f1["score_input_digest"]
    # 时间戳不参与指纹
    assert ai_pick.score_input_digest({**f1, "scored_at": "2099-01-01T00:00:00"}) == f1["score_input_digest"]

    assert ai_pick.payload_is_current({
        "prompt_version": ai_pick.PROMPT_VERSION,
        "score_rule_version": ai_pick.SCORE_RULE_VERSION,
    }) is True
    assert ai_pick.payload_is_current({
        "prompt_version": ai_pick.PROMPT_VERSION,
        "score_rule_version": "score-old",
    }) is False


def test_v11_breakout_layers_price_vs_volume_vs_mature():
    """价格突破确认 ≠ 量价突破确认 ≠ 交易机会成熟(伯特利式: 价格确认但量能不足)。"""
    base = {
        "raw_close": 19.66, "ma25_price": 18.69, "ma25_bias": 0.05, "above_ma60": True,
        "ma120_trend": "上升", "sig_valid": True,
        "breakout_status": "突破确认", "breakout_volume_ok": True,
        "hh20_prev_price": 19.0, "ma60_price": 18.93, "hh60_price": 21.5,
        "amount_yi": 4.01, "amount20_yi": 3.87,  # 当前量能约 1.04 倍, 未达 1.3
    }
    got = ai_pick.compute_opportunity(base)
    assert got["checks"]["price_breakout_confirmed"] is True
    assert got["checks"]["volume_price_breakout_confirmed"] is False
    assert got["level"] == "待确认"
    assert got["breakout_layers"] == {
        "historical_price_confirmed": True,
        "historical_volume_ok": True,
        "historical_breakout_confirmed": True,
        "current_price_breakout_ready": True,
        "current_volume_price_breakout_ready": False,
        "current_breakout_entry_ready": False,
        "pullback_entry_ready": False,
        "price_confirmed": True,
        "volume_price_confirmed": False,
        "trade_mature": False,
        "status": "突破确认",
    }
    # 当日量能达 1.3 倍以上 + 当前收盘站上观察突破位 + 盈亏比满足 -> 分层全部成立
    good = {**base, "amount_yi": 6.0, "amount20_yi": 3.87}
    got2 = ai_pick.compute_opportunity(good)
    assert got2["level"] == "成熟"
    assert got2["breakout_layers"] == {
        "historical_price_confirmed": True,
        "historical_volume_ok": True,
        "historical_breakout_confirmed": True,
        "current_price_breakout_ready": True,
        "current_volume_price_breakout_ready": True,
        "current_breakout_entry_ready": True,
        "pullback_entry_ready": False,
        "price_confirmed": True,
        "volume_price_confirmed": True,
        "trade_mature": True,
        "status": "突破确认",
    }
    extras = ai_pick._pick_extras({**good, "breakout_price_confirmed": True})
    assert extras["breakout_layers"]["trade_mature"] is True


def test_v11_prompts_have_layers_dates_and_period_rules():
    rank_prompt = ai_pick._rank_user_prompt(
        [{"symbol": "000001.SZ", "name": "甲", "hit_strategies": []}],
        date(2026, 12, 18), "测试策略",
    )
    for token in ("成长能力3", "盈利能力2", "现金流与盈利质量2", "财务安全性2",
                  "波动与事件风险6", "现金流核验", "signal_trigger_date",
                  "breakout_trigger_date", "相同数据+相同规则版本必得相同分数"):
        assert token in rank_prompt, token
    one = ai_pick._one_user_prompt(
        {"symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "ma25_price": 9.5,
         "ma60_price": 9.0, "hh20_prev_price": 9.9, "amount_yi": 1.0, "amount20_yi": 1.0,
         "breakout_status": "突破确认", "breakout_volume_ok": True,
         "breakout_date": "2026-12-14", "sig_date": "2026-12-16"},
        None, date(2026, 12, 18), "",
    )
    for token in ("历史突破信号 vs 当前入场", "历史价格突破信号", "当前观察突破位",
                  "当前突破入场条件", "当前量价突破条件", "历史突破信号：已确认",
                  "同报告期累计营收", "TTM经营现金流", "TTM现金流营收比",
                  "不得交叉相除", "策略信号 signal_trigger_date",
                  "突破信号 breakout_trigger_date"):
        assert token in one, token


def _write_metrics(tmp_path, rows):
    fin_dir = tmp_path / "financials" / "metrics"
    fin_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(fin_dir / "part.parquet")


def _fin_row(sym, period_end, announce_date, *, revenue, ocf, ratio, ni, ded,
             rev_yoy=12.0, ni_yoy=10.0, ded_yoy=11.0, roe=10.0, gm=22.0, nm=9.0,
             debt=45.0):
    return {
        "symbol": sym, "period_end": period_end, "announce_date": announce_date,
        "revenue": revenue, "net_income_attributable": ni, "deducted_net_income": ded,
        "net_operating_cash_flow": ocf, "operating_cash_to_revenue": ratio,
        "revenue_yoy": rev_yoy, "net_income_yoy": ni_yoy,
        "deducted_net_income_yoy": ded_yoy, "roe": roe, "gross_margin": gm,
        "net_margin": nm, "debt_to_asset_ratio": debt, "deducted_net_margin": nm,
    }


def test_v12_rule_hash_deterministic_and_checked(tmp_path):
    """评分规则哈希随结果落盘; 相同规则版本+哈希+数据指纹必得相同分数; 哈希不符视为旧结果。"""
    sym = "000001.SZ"
    _write_metrics(tmp_path, [
        _fin_row(sym, "2026-09-30", "2026-10-30", revenue=2.6e9, ocf=1.15e9,
                 ratio=0.4405, ni=0.4e9, ded=0.38e9, rev_yoy=2.6, ni_yoy=17.4,
                 ded_yoy=22.8, roe=8.5, gm=44.7, nm=25.1, debt=34.3),
    ])
    panel = _panel(sym, [10.0 + i * 0.1 for i in range(80)])
    f1 = ai_pick.build_facts(panel, [sym], date(2026, 12, 18), tmp_path)[0]
    f2 = ai_pick.build_facts(panel, [sym], date(2026, 12, 18), tmp_path)[0]
    assert ai_pick.SCORE_RULE_HASH and len(ai_pick.SCORE_RULE_HASH) == 16
    assert f1["score_rule_hash"] == ai_pick.SCORE_RULE_HASH
    assert f1["score_breakdown"]["rule_hash"] == ai_pick.SCORE_RULE_HASH
    assert f1["score_input_digest"] == f2["score_input_digest"]
    assert f1["score_breakdown"] == f2["score_breakdown"]
    extras = ai_pick._pick_extras(f1)
    assert extras["score_rule_hash"] == ai_pick.SCORE_RULE_HASH
    assert extras["score_breakdown"]["rule_version"] == ai_pick.SCORE_RULE_VERSION

    assert ai_pick.payload_is_current({
        "prompt_version": ai_pick.PROMPT_VERSION,
        "score_rule_version": ai_pick.SCORE_RULE_VERSION,
        "score_rule_hash": ai_pick.SCORE_RULE_HASH,
    }) is True
    # 规则代码改过但漏升版本 -> 哈希不符, 旧缓存必须失效
    assert ai_pick.payload_is_current({
        "prompt_version": ai_pick.PROMPT_VERSION,
        "score_rule_version": ai_pick.SCORE_RULE_VERSION,
        "score_rule_hash": "deadbeefdeadbeef",
    }) is False
    assert ai_pick.detail_is_current({
        "prompt_version": ai_pick.PROMPT_VERSION,
        "score_rule_version": ai_pick.SCORE_RULE_VERSION,
        "score_rule_hash": "deadbeefdeadbeef",
    }) is False


def test_v12_short_trend_checks_price_against_ma5():
    """收盘在MA5下方不能写“站上MA5”: 伯特利式(19.66 < MA5 19.76 > MA25 18.69)。"""
    fact = {"raw_close": 19.66, "ma5_price": 19.76, "ma25_price": 18.69}
    tr = ai_pick.classify_trend(fact)
    assert tr["short"] == "震荡偏强(站上MA25, 暂未站上MA5)"
    assert "站上MA5与MA25" not in tr["short"]
    # 收盘同时站上 MA5 与 MA25 才叫偏强
    up = ai_pick.classify_trend({**fact, "raw_close": 19.80})
    assert up["short"] == "偏强(站上MA5与MA25)"
    # 收盘在MA25下方 -> 偏弱
    weak = ai_pick.classify_trend({**fact, "raw_close": 18.50})
    assert weak["short"] == "偏弱(未站上MA25)"
    # MA5 数据缺失时不得声称站上MA5
    miss = ai_pick.classify_trend({"raw_close": 19.66, "ma25_price": 18.69})
    assert "暂未站上MA5" not in miss["short"] and "MA5数据不足" in miss["short"]


def _write_event_meta(tmp_path, *, reduce=("2023-01-01", "2026-12-31"),
                      unlock=("2023-01-01", "2028-06-20"),
                      risk=("2025-12-01", "2026-12-20")):
    import json
    d = tmp_path / "events"
    for name, meta in (
        ("reduce_plan", {"coverage_start": reduce[0], "coverage_end": reduce[1]}),
        ("share_unlock", {"coverage_start": unlock[0], "coverage_end": unlock[1]}),
        ("f10_risk", {"coverage_start": risk[0], "end": risk[1], "risk_window_days": 60}),
    ):
        p = d / name
        p.mkdir(parents=True, exist_ok=True)
        (p / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_v12_risk_coverage_three_states_none_found_unknown(tmp_path):
    """风险数据三态: 已覆盖0项 / 已覆盖发现风险 / 未覆盖未知(不得当0), 未知按未知扣分。"""
    sym = "603596.SH"
    panel = _panel(sym, [10.0 + i * 0.05 for i in range(80)])
    as_of = date(2026, 12, 18)

    # ① 已覆盖且无记录 -> none, 不扣未覆盖分, 文案为“已覆盖，0项”
    _write_event_meta(tmp_path)
    f_ok = ai_pick.build_facts(panel, [sym], as_of, tmp_path)[0]
    cov = f_ok["risk_coverage"]
    assert {cov[k]["status"] for k in ("reduce_plan", "share_unlock", "f10_risk")} == {"none"}
    risk_items = [it["item"] for it in f_ok["score_breakdown"]["fundamental_risk"]["items"]]
    assert not any("未覆盖" in x for x in risk_items)
    assert "执行中减持: 已覆盖，0项" in f_ok["score_breakdown"]["fundamental_risk"]["basis"]
    p_ok = ai_pick._one_user_prompt(f_ok, None, as_of, "")
    assert "执行中减持: 已覆盖，0项" in p_ok
    assert "未覆盖(数据未知" not in p_ok

    # ② 覆盖过期 -> unknown, 提示词写未覆盖, 风险维度按未知扣分, 指纹变化
    tmp_bad = tmp_path / "bad"
    tmp_bad.mkdir()
    _write_event_meta(tmp_bad, reduce=("2023-01-01", "2026-11-01"),
                      unlock=("2023-01-01", "2026-12-31"),
                      risk=("2025-12-01", "2026-12-01"))
    f_bad = ai_pick.build_facts(panel, [sym], as_of, tmp_bad)[0]
    cov_bad = f_bad["risk_coverage"]
    assert cov_bad["reduce_plan"]["status"] == "unknown"
    assert cov_bad["share_unlock"]["status"] == "unknown"
    assert cov_bad["f10_risk"]["status"] == "unknown"
    bad_items = {it["item"]: it["delta"] for it in f_bad["score_breakdown"]["fundamental_risk"]["items"]}
    assert bad_items["减持数据未覆盖"] == -1
    assert bad_items["解禁数据未覆盖"] == -1
    assert bad_items["风险公告数据未覆盖"] == -1
    assert f_bad["score_breakdown"]["fundamental_risk"]["score"] < f_ok["score_breakdown"]["fundamental_risk"]["score"]
    assert f_bad["score_input_digest"] != f_ok["score_input_digest"]
    assert f_bad["score_breakdown"]["total"] < f_ok["score_breakdown"]["total"]
    p_bad = ai_pick._one_user_prompt(f_bad, None, as_of, "")
    assert "执行中减持: 未覆盖(数据未知，不得当作0)" in p_bad
    assert "不得写成0项或“无风险”" in p_bad

    # ③ 已覆盖且命中 -> found, 保留明细与扣分
    tmp_hit = tmp_path / "hit"
    tmp_hit.mkdir()
    _write_event_meta(tmp_hit)
    risk_dir = tmp_hit / "events" / "f10_risk"
    pl.DataFrame([{
        "symbol": sym, "announce_date": date(2026, 12, 10), "plan_start": date(2026, 12, 10),
        "plan_end": date(2027, 1, 20), "risk_type": "诉讼", "window_source": "f10_risk",
        "title": "关于诉讼事项的公告",
    }]).write_parquet(risk_dir / "part.parquet")
    f_hit = ai_pick.build_facts(panel, [sym], as_of, tmp_hit)[0]
    assert f_hit["risk_coverage"]["f10_risk"]["status"] == "found"
    assert f_hit["risk_coverage"]["f10_risk"]["count"] == 1
    assert any(it["item"] == "近60日风险公告" and it["delta"] == -2
               for it in f_hit["score_breakdown"]["fundamental_risk"]["items"])


def test_v12_volume_naming_and_entry_path_split():
    """量能两指标分开命名; 突破路径与回踩路径分别判定, 不合并为一个布尔值。"""
    base = {
        "symbol": "603596.SH", "name": "伯特利",
        "raw_close": 19.66, "close": 19.66, "ma25_price": 18.69, "ma60_price": 18.93,
        "ma120_price": 16.0, "ma25_bias": 0.052, "above_ma60": True, "ma120_trend": "上升",
        "sig_valid": True, "breakout_status": "突破确认", "breakout_volume_ok": True,
        "hh20_prev_price": 19.0, "hh20_price": 20.25, "hh60_price": 20.53,
        "ll20_price": 18.2, "ll60_price": 17.0,
        "amount_yi": 4.01, "amount20_yi": 3.87,
        "amount_ratio_20d": 1.036, "volume_ratio": 0.99, "volume_confirmed": False,
    }
    got = ai_pick.compute_opportunity(base)
    chk = got["checks"]
    # 1.036倍额比 vs 0.99量比是两套指标, 不能混用; 量能确认只看额/20日均额
    assert chk["amount_ratio_20d"] == pytest.approx(1.036)
    assert chk["volume_ratio"] == pytest.approx(0.99)
    assert chk["volume_confirmed"] is False and chk["volume"] is False
    assert chk["price_breakout_confirmed"] is True
    assert chk["volume_price_breakout_confirmed"] is False
    # v13: 历史突破信号成立(价格+触发日量能), 但当前量能未达标 -> 当前突破入场条件不成立
    assert chk["historical_breakout_confirmed"] is True
    assert chk["current_price_breakout_ready"] is True  # 19.66 > 19.00 观察突破位
    assert chk["current_breakout_entry_ready"] is False
    assert chk["breakout_path_confirmed"] is False
    assert chk["pullback_confirmed"] is False
    assert chk["entry_path"] == "none"
    assert chk["risk_reward"] is False
    assert got["level"] == "待确认"
    assert got["levels"]["rr"] == pytest.approx(0.80, abs=0.02)

    # 回踩路径: 贴近MA25且站上MA60, 未突破 -> pullback 确认, 不与突破混为一项
    pull = {**base, "raw_close": 18.70, "close": 18.70, "ma25_bias": 0.0005,
            "ma60_price": 18.5, "above_ma60": True, "breakout_status": "未突破",
            "breakout_volume_ok": None, "amount_yi": 6.0, "amount20_yi": 3.87,
            "amount_ratio_20d": 1.55, "volume_confirmed": True}
    got2 = ai_pick.compute_opportunity(pull)
    assert got2["checks"]["pullback_confirmed"] is True
    assert got2["checks"]["breakout_path_confirmed"] is False
    assert got2["checks"]["entry_path"] == "pullback"
    assert got2["level"] == "成熟"

    # 提示词明确区分两指标并逐项列出历史信号/当前入场路径
    one = ai_pick._one_user_prompt(base, None, date(2026, 12, 18), "")
    for token in ("amount_ratio_20d", "volume_ratio", "不得拿量比0.99", "回踩入场条件",
                  "入场路径=当前无有效入场路径", "当前量价突破条件", "current_breakout_level",
                  "不得把突破确认与回踩到位合成一项", "当前不属于有效突破入场状态"):
        assert token in one, token


def _write_event_meta(tmp_path, *, reduce=("2023-01-01", "2026-12-31"),
                      unlock=("2023-01-01", "2028-06-20"),
                      risk=("2025-12-01", "2026-12-20")):
    import json
    d = tmp_path / "events"
    for name, meta in (
        ("reduce_plan", {"coverage_start": reduce[0], "coverage_end": reduce[1]}),
        ("share_unlock", {"coverage_start": unlock[0], "coverage_end": unlock[1]}),
        ("f10_risk", {"coverage_start": risk[0], "end": risk[1], "risk_window_days": 60}),
    ):
        p = d / name
        p.mkdir(parents=True, exist_ok=True)
        (p / "meta.json").write_text(json.dumps(meta), encoding="utf-8")




def test_v13_historical_signal_vs_current_entry_bautley_case():
    """历史突破信号已确认 ≠ 当前突破入场成立: 19.04历史确认线只判历史, 当前看收盘vs20.25与量能1.3倍。"""
    base = {
        "symbol": "603596.SH", "name": "伯特利",
        "raw_close": 19.66, "close": 19.66,
        "ma25_price": 18.69, "ma25_bias": 0.052, "ma60_price": 18.93, "above_ma60": True,
        "ma120_price": 16.0, "ma120_trend": "下降",
        "sig_valid": True,
        "breakout_status": "突破确认", "breakout_level": 18.95,
        "breakout_buffer_price": 19.04, "breakout_trigger_date": "2026-12-14",
        "breakout_volume_ok": True,
        "hh20_prev_price": 20.25, "hh20_price": 20.25, "hh60_price": 20.53,
        "ll20_price": 18.2, "ll60_price": 17.0,
        "amount_yi": 4.01, "amount20_yi": 3.87, "amount_ratio_20d": 1.036,
        "volume_ratio": 0.99, "volume_confirmed": False,
    }
    got = ai_pick.compute_opportunity(base)
    chk = got["checks"]
    assert chk["historical_price_breakout_confirmed"] is True
    assert chk["historical_breakout_volume_ok"] is True
    assert chk["historical_breakout_confirmed"] is True
    # 19.04 只用于判断历史信号; 当前观察突破位是前20日高 20.25
    assert chk["current_breakout_level"] == pytest.approx(20.25)
    assert chk["current_price_breakout_ready"] is False
    assert chk["current_volume_price_breakout_ready"] is False
    assert chk["current_breakout_entry_ready"] is False
    assert chk["entry_path"] == "none"
    assert got["level"] == "待确认"
    assert "历史突破信号已确认" in got["reason"]
    assert "19.04" in got["reason"] and "20.25" in got["reason"]
    assert "当前突破入场条件未成立" in got["reason"]
    # 交易计划模式: 不得写成“偏向方案B突破路径观察”
    plan = got["plan_mode"]
    assert plan["mode"] == "pullback_watch" and plan["prefer"] == "A"
    assert "当前不属于有效突破入场状态" in plan["text"]
    assert "优先观察方案A回踩确认" in plan["text"]
    assert "20.25" in plan["text"] and "1.3倍" in plan["text"]
    assert "偏向方案B突破路径观察" not in plan["text"]

    # 当前收盘突破 20.25 但量能不足 -> 仍不是有效突破入场
    up_weak = {**base, "raw_close": 20.40, "close": 20.40}
    got2 = ai_pick.compute_opportunity(up_weak)
    assert got2["checks"]["current_price_breakout_ready"] is True
    assert got2["checks"]["current_volume_price_breakout_ready"] is False
    assert got2["checks"]["current_breakout_entry_ready"] is False
    assert "暂不属于有效突破入场状态" in got2["plan_mode"]["text"]

    # 当前收盘突破 20.25 + 量能≥1.3 + 突破已确认 -> 当前突破入场成立
    up_ok = {**base, "raw_close": 20.40, "close": 20.40,
             "amount_yi": 6.0, "amount20_yi": 3.87, "amount_ratio_20d": 1.55}
    got3 = ai_pick.compute_opportunity(up_ok)
    assert got3["checks"]["current_breakout_entry_ready"] is True
    assert got3["checks"]["entry_path"] == "breakout"
    assert got3["plan_mode"]["mode"] == "breakout" and got3["plan_mode"]["prefer"] == "B"

    # 单股提示词要求明确分层并沿用系统模式
    one = ai_pick._one_user_prompt(base, None, date(2026, 12, 18), "")
    assert "历史突破信号：已确认" in one and "当前入场：未成立" in one
    assert "系统交易计划模式判定(必须沿用" in one
    assert "当前不属于有效突破入场状态" in one


def test_v13_risk_score_fixed_five_subitems():
    """基本面与风险15固定拆为成长3/盈利2/现金流与盈利质量2/财务安全2/波动与事件风险6, 每项可追溯。"""
    fact = {
        "symbol": "603596.SH", "name": "伯特利",
        "raw_close": 19.66, "ma25_price": 18.69, "ma25_bias": 0.052, "ma60_price": 18.93,
        "ma120_price": 16.0, "ma120_trend": "下降", "above_ma60": True, "ret20": 0.05,
        "vola20": 0.026, "liquidity": "充足", "limit_up20": 0, "n_active": 0,
        "float_cap_yi": 120.0, "unlock_ratio_90d_pct": 0.0, "f10_risk_count": 0,
        "risk_coverage": {
            "reduce_plan": {"status": "none"}, "share_unlock": {"status": "none"},
            "f10_risk": {"status": "none"},
        },
        "breakout_status": "突破确认",
    }
    bd = ai_pick.compute_score_breakdown(fact)
    fr = bd["fundamental_risk"]
    subs = {s["key"]: s for s in fr["subs"]}
    labels = [(subs[k]["label"], subs[k]["max"])
              for k in ("growth", "profitability", "quality", "safety", "risk_events")]
    assert labels == [("成长能力", 3), ("盈利能力", 2), ("现金流与盈利质量", 2),
                      ("财务安全性", 2), ("波动与事件风险", 6)]
    # 财务字段缺失逐项小幅扣分; 20日波动2.6%、流动性充足、无减持/解禁/公告 -> 风险事件子项满分
    assert (subs["growth"]["score"], subs["profitability"]["score"],
            subs["quality"]["score"], subs["safety"]["score"],
            subs["risk_events"]["score"]) == (1, 0, 1, 1, 6)
    assert sum(s["score"] for s in fr["subs"]) == fr["score"] == 9
    assert any(it["item"] == "营收同比数据缺失" and it["delta"] == -1 for it in subs["growth"]["items"])
    assert any(it["item"] == "ROE数据缺失" and it["delta"] == -1 for it in subs["profitability"]["items"])
    assert subs["risk_events"]["items"] == []
    # 单股提示词的评分明细必须列出五个子项
    one = ai_pick._one_user_prompt(
        fact, {"score": 60, "verdict": "观望", "scores": {}, "score_breakdown": bd},
        date(2026, 12, 18), "",
    )
    for token in ("成长能力", "盈利能力", "现金流与盈利质量", "财务安全性", "波动与事件风险"):
        assert token in one, token


def test_v13_quality_and_opportunity_independent_with_position_gap():
    """质量高≠交易机会成熟: 当前突破入场成立但距MA25 8.99%超过8%上限, 机会仍为待确认并写明原因。"""
    fact = {
        "symbol": "002315.SZ", "name": "科远智慧",
        "raw_close": 20.0, "ma25_price": 18.35, "ma25_bias": 0.0899, "ma60_price": 19.0,
        "above_ma60": True, "ma120_trend": "下降", "ma120_price": 21.0,
        "sig_valid": True, "breakout_status": "突破确认", "breakout_level": 19.5,
        "breakout_buffer_price": 19.6, "breakout_trigger_date": "2026-12-16",
        "breakout_volume_ok": True, "hh20_prev_price": 19.8, "hh60_price": 22.0,
        "amount_yi": 3.0, "amount20_yi": 2.0, "amount_ratio_20d": 1.5,
    }
    got = ai_pick.compute_opportunity(fact)
    assert got["checks"]["current_breakout_entry_ready"] is True
    assert got["checks"]["entry_path"] == "breakout"
    assert got["checks"]["position"] is False
    assert got["level"] == "待确认"
    assert "位置条件未满足" in got["reason"]
    assert "8.99%" in got["reason"]

# ================================================================
# v14 / 波段交易机会评分 v6: 五维评分 + 五条硬性门槛 + 双排行榜
# ================================================================

def _swing_fact(**over):
    """一只"平台放量突破 + 位置/量价/盈亏比/基本面都合格"的基准样例(85分, 可买入候选)。"""
    fact = {
        "symbol": "002315.SZ", "name": "科远智慧",
        "raw_close": 21.20, "close": 21.20,
        "ma5_price": 20.80, "ma25_price": 20.00, "ma25_bias": 0.06,
        "ma60_price": 19.00, "ma120_price": 18.50, "above_ma60": True,
        "ma25_trend": "上升", "ma60_trend": "上升", "ma120_trend": "上升",
        "sig_valid": True, "ret20": 0.10, "ret1": 0.02,
        "breakout_status": "突破确认", "breakout_level": 19.8,
        "breakout_buffer_price": 19.9, "breakout_volume_ok": True,
        "hh20_prev_price": 19.8, "hh20_price": 20.5, "hh60_price": 23.0,
        "ll20_price": 19.2, "ll60_price": 17.5,
        "amount_yi": 6.0, "amount20_yi": 3.87, "amount5_yi": 4.1,
        "amount_ratio_20d": 1.55, "volume_ratio": 1.8, "turnover5": 3.0, "vola20": 0.03,
        "float_cap_yi": 120.0, "liquidity": "充足", "n_active": 0, "limit_up20": 0,
        "revenue_yoy": 20.0, "net_income_yoy": 22.0, "deducted_yoy": 21.0,
        "roe": 12.0, "gross_margin": 30.0, "net_margin": 10.0,
        "ocf_to_rev": 12.0, "ocf_to_rev_status": "已核验(同报告期)",
        "deducted_ratio": 95.0, "debt_ratio": 35.0,
    }
    fact.update(over)
    return fact


def test_v14_swing_score_and_buy_decision_bautley_case():
    """波段 v6: 评"现在值不值得买"; 伯特利式(位置偏高+盈亏比0.8+未站上观察突破位)只能观察, 不能买。"""
    fact = _swing_fact(
        symbol="603596.SH", name="伯特利",
        raw_close=19.66, close=19.66, ma5_price=19.76, ma25_price=18.69, ma25_bias=0.0519,
        ma60_price=18.93, ma120_price=16.0, ma120_trend="下降", above_ma60=True,
        ret20=0.05, breakout_status="突破确认", breakout_level=18.95,
        breakout_buffer_price=19.04, breakout_trigger_date="2026-12-14",
        hh20_prev_price=20.25, hh20_price=20.25, hh60_price=20.53,
        ll20_price=18.2, ll60_price=17.0, amount_yi=4.01, amount20_yi=3.87, amount5_yi=3.9,
        amount_ratio_20d=1.036, volume_ratio=0.99, turnover5=2.0, vola20=0.026,
        float_cap_yi=120.0, liquidity="一般",
        revenue_yoy=26.2, net_income_yoy=15.5, deducted_yoy=10.9,
        roe=12.68, gross_margin=19.8, net_margin=9.85,
        ocf_to_rev=7.28, deducted_ratio=92.63, debt_ratio=55.71,
    )
    bd = ai_pick.compute_score_breakdown(fact)
    assert {k: bd[k]["score"] for k in ai_pick.SCORE_MAX} == {
        "trend_structure": 19, "entry_position": 10, "volume_price": 14,
        "rr_space": 5, "fundamental_risk": 13,
    }
    assert bd["total"] == 61
    # 位置: 距MA25 +5.2% 进入"原则上不追"区 -15; 盈亏比 0.81:1 不足 -9
    assert bd["entry_position"]["items"][0]["delta"] == -15
    assert any(it["item"] == "盈亏比不足" and it["delta"] == -9 for it in bd["rr_space"]["items"])
    dec = ai_pick.compute_buy_decision(fact, bd)
    assert dec["grade"] == dec["grade_raw"] == "观察"
    assert dec["status"] == "暂不适合参与" and dec["buyable"] is False
    assert dec["hard_gates_ok"] is False
    assert set(dec["failed_gates"]) == {"entry_path", "risk_reward", "position"}
    assert dec["gates"]["support"]["ok"] is True and dec["gates"]["major_risk"]["ok"] is True
    assert "未站上观察突破位20.25元" in dec["gates"]["entry_path"]["detail"]
    assert dec["wait_for"].startswith("暂不适合参与")
    # 历史确认线 19.04 只判历史信号, 当前入场未成立
    chk = ai_pick.compute_opportunity(fact)["checks"]
    assert chk["historical_breakout_confirmed"] is True
    assert chk["current_breakout_entry_ready"] is False
    assert chk["entry_path"] == "none"


def test_v14_hard_gates_override_total_score():
    """硬性门槛优先于总分: 86 分仍不是当前可买入候选(存在执行中减持 -> 等待机会/暂不适合参与)。"""
    fact = _swing_fact(symbol="002315.SZ", name="科远智慧", hh60_price=24.0, n_active=1)
    bd = ai_pick.compute_score_breakdown(fact)
    assert bd["total"] == 86
    assert ai_pick._buy_grade_for(bd["total"]) == "可买入候选"
    dec = ai_pick.compute_buy_decision(fact, bd)
    assert dec["grade_raw"] == "可买入候选"
    assert dec["grade"] == "等待机会"
    assert dec["buyable"] is False and dec["hard_gates_ok"] is False
    assert dec["failed_gates"] == ["major_risk"]
    assert "执行中减持1项" in dec["gates"]["major_risk"]["detail"]
    assert dec["status"] == "暂不适合参与"
    # 档位阈值: 85/75/65/50
    assert [ai_pick._buy_grade_for(s) for s in (85, 84, 75, 74, 65, 64, 50, 49)] == [
        "可买入候选", "较好机会", "较好机会", "等待机会", "等待机会", "观察", "观察", "排除",
    ]


def test_v14_breakout_position_independent_judgement():
    """平台放量突破独立判断: +5%~+8% 且当前突破入场成立时位置扣分 -15→-12、位置门槛通过。"""
    ok = _swing_fact(symbol="002315.SZ", name="科远智慧")
    bd = ai_pick.compute_score_breakdown(ok)
    pos = bd["entry_position"]
    assert bd["total"] == 85 and pos["score"] == 13
    assert pos["items"][0]["delta"] == -12 and "独立判断" in pos["items"][0]["detail"]
    dec = ai_pick.compute_buy_decision(ok, bd)
    assert dec["buyable"] is True and dec["status"] == "当前可买入候选"
    assert dec["entry_method"] == "平台突破"
    assert all(g["ok"] for g in dec["gates"].values())
    assert "有效放量突破按突破入场独立判断" in dec["gates"]["position"]["detail"]
    assert dec["wait_for"].startswith("当前入场条件已满足(平台放量突破)")

    # 量能不足(额/20日均额 1.08 倍) -> 当前突破入场不成立, 位置不再放宽且门槛不通过
    weak = _swing_fact(amount_yi=4.18, amount20_yi=3.87, amount_ratio_20d=1.08)
    bd2 = ai_pick.compute_score_breakdown(weak)
    assert bd2["entry_position"]["score"] == 10
    assert bd2["entry_position"]["items"][0]["delta"] == -15
    dec2 = ai_pick.compute_buy_decision(weak, bd2)
    assert dec2["buyable"] is False
    assert "entry_path" in dec2["failed_gates"] and "position" in dec2["failed_gates"]
    assert "当日额/20日均额未达1.3倍" in dec2["gates"]["entry_path"]["detail"]

    # 超过+8%: 即使有效突破也不放宽位置扣分(位置分≤4, 到不了可买档)
    far = _swing_fact(ma25_price=19.60, ma25_bias=0.0816, hh60_price=25.0)
    bd3 = ai_pick.compute_score_breakdown(far)
    assert bd3["entry_position"]["score"] <= 4
    assert bd3["entry_position"]["items"][0]["item"] == "偏离MA25超过8%"
    assert ai_pick.compute_buy_decision(far, bd3)["buyable"] is False


def test_v14_weekly_trend_fields_in_facts_and_support_gate(tmp_path):
    """周线趋势(周MA20方向)进入事实包/行情表, 并作为趋势结构扣分与关键支撑门槛依据。"""
    sym = "000001.SZ"
    rising = _panel(sym, [10 + i * 0.05 for i in range(150)])
    f = ai_pick.build_facts(rising, [sym], rising["date"][-1], tmp_path)[0]
    for key in ("weekly_close", "weekly_ma5", "weekly_ma10", "weekly_ma20", "weekly_trend"):
        assert key in f, key
    assert f["weekly_trend"] == "上升"
    tech, _ = ai_pick.facts_tables([f])
    assert "周线趋势" in tech.splitlines()[0]
    # 周线趋势下降: 趋势结构扣 4 + 周收盘低于周MA20 扣 2, 关键支撑门槛不通过
    down = _swing_fact(weekly_trend="下降", weekly_close=18.0, weekly_ma20=20.0)
    bd = ai_pick.compute_score_breakdown(down)
    tr_items = {it["item"]: it["delta"] for it in bd["trend_structure"]["items"]}
    assert tr_items.get("周线趋势下降") == -4
    assert tr_items.get("周线收盘低于周MA20") == -2
    dec = ai_pick.compute_buy_decision(down, bd)
    assert dec["gates"]["support"]["ok"] is False
    assert "周线趋势明显下降" in dec["gates"]["support"]["detail"]
    assert dec["buyable"] is False and "support" in dec["failed_gates"]
    # 周线数据缺失: 不臆测、不扣分、不阻塞
    miss = _swing_fact()
    assert ai_pick.compute_score_breakdown(miss)["trend_structure"]["items"] == []
    assert ai_pick.compute_buy_decision(miss)["gates"]["support"]["ok"] is True


async def test_v14_rank_orders_buyable_first_and_counts_buyable(monkeypatch):
    """排序: 当前可买入候选优先于更高分但门槛未过的票, 并返回 buyable_count。"""
    buyable = _swing_fact(symbol="002315.SZ", name="科远智慧")
    higher = _swing_fact(symbol="000001.SZ", name="甲", hh60_price=24.0, n_active=1)
    notes = ('"notes":{"trend_structure":"a","entry_position":"b","volume_price":"c",'
             '"rr_space":"d","fundamental_risk":"e"}')

    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        return ('{"market":"ok","picks":['
                '{"symbol":"000001.SZ","verdict":"重点关注","thesis":"t","top_risk":"r",' + notes + '},'
                '{"symbol":"002315.SZ","verdict":"重点关注","thesis":"t","top_risk":"r",' + notes + '}]}')

    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank([higher, buyable], date(2026, 12, 18), "测试")
    assert out["buyable_count"] == 1
    assert [p["symbol"] for p in out["picks"]] == ["002315.SZ", "000001.SZ"]
    first, second = out["picks"]
    assert first["buyable"] is True and first["buy_status"] == "当前可买入候选"
    assert first["score"] == 85.0 and first["entry_method"] == "平台突破"
    assert second["buyable"] is False and second["score"] == 86.0
    # 高分但门槛未过: 档位降为等待机会, 保留原始档位可追溯
    assert second["buy_grade"] == "等待机会"
    assert second["buy_decision"]["grade_raw"] == "可买入候选"
    assert second["buy_status"] == "暂不适合参与"
    assert second["failed_gates"] == ["major_risk"]
    # 提示词明确五条硬性门槛与"高分不代表可以买"
    prompt = ai_pick._rank_user_prompt([higher, buyable], date(2026, 12, 18), "测试")
    assert "硬性门槛五条" in prompt and "高分不代表一定可以买" in prompt
    assert "任一硬性门槛不满足时最高只能归为等待机会" in prompt
