"""AI 精选 — 推荐结果跟踪与前瞻收益验证。

每次 AI 排序落盘后记录一份快照(当时价格/波段评分/分项/买入状态/硬性门槛/信号/关键价位),
之后可按交易日回放, 计算推荐后 1/3/5/10/20 日的前瞻收益、最大有利与不利波动,
并按可买入状态/评分档位/入场路径统计胜率, 用来验证"当前可买入候选是否真的优于等待/不适合"。

设计要点:
- 快照与结果文件解耦: 排序结果会被刷新/换提示词覆盖, 而跟踪快照一旦记录就不再改动,
  保证历史推荐在其"当时"的口径下被评估;
- 只用本地复权日线(enriched)算收益, 不依赖外部行情;
- scope 与策略一起构成快照键, 选股筛选后的推荐与全量候选分开跟踪, 互不混淆。
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from app.services.ai_pick import BREAKOUT_BUFFER, SCORE_RULE_HASH, SCORE_RULE_VERSION

logger = logging.getLogger(__name__)

# 前瞻评估的交易日窗口。
HORIZONS = (1, 3, 5, 10, 20)


def tracking_dir(data_dir: Path) -> Path:
    d = data_dir / "user_data" / "ai_pick" / "tracking"
    d.mkdir(parents=True, exist_ok=True)
    return d


def snapshot_path(data_dir: Path, strategy_id: str, as_of: date, scope: str = "") -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", strategy_id)
    suffix = f"__{scope}" if scope else ""
    return tracking_dir(data_dir) / f"{safe}_{as_of}{suffix}.json"


def _summarize_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """每批推荐的分布摘要: 可买入候选/等待状态/质量标签/机会等级各档数量。"""
    verdicts = {v: 0 for v in ("重点关注", "可跟踪", "观望", "回避")}
    opps = {o: 0 for o in ("成熟", "待确认", "暂不成熟", "不适合")}
    grades = {g: 0 for g in ("可买入候选", "较好机会", "等待机会", "观察", "排除")}
    statuses = {x: 0 for x in ("当前可买入候选", "较好机会(待确认)", "等待回踩", "等待突破", "暂不适合参与")}
    buyable_count = 0
    for e in entries:
        v = str(e.get("verdict") or "")
        if v in verdicts:
            verdicts[v] += 1
        o = str(e.get("opportunity") or "")
        if o in opps:
            opps[o] += 1
        g = str(e.get("buy_grade") or "")
        if g in grades:
            grades[g] += 1
        st = str(e.get("buy_status") or "")
        if st in statuses:
            statuses[st] += 1
        if e.get("buyable") is True:
            buyable_count += 1
    return {
        "total": len(entries),
        "verdicts": verdicts,
        "opportunities": opps,
        "grades": grades,
        "statuses": statuses,
        "focus_count": verdicts.get("重点关注", 0),
        "mature_count": opps.get("成熟", 0),
        "pending_count": opps.get("待确认", 0),
        "not_mature_count": opps.get("暂不成熟", 0),
        "unsuitable_count": opps.get("不适合", 0),
        "buyable_count": buyable_count,
        "actually_qualified": buyable_count,
    }


def record_snapshot(
    data_dir: Path,
    strategy_id: str,
    strategy_name: str,
    as_of: date,
    payload: dict[str, Any],
    scope: str = "",
) -> dict[str, Any]:
    """从一次 AI 排序结果落一份跟踪快照。

    已存在同键快照时直接返回(首次记录优先, 不被 refresh 覆盖), 保证评估口径稳定。
    """
    path = snapshot_path(data_dir, strategy_id, as_of, scope)
    incoming_prompt = payload.get("prompt_version")
    incoming_rule = payload.get("score_rule_version") or SCORE_RULE_VERSION
    incoming_hash = payload.get("score_rule_hash") or SCORE_RULE_HASH
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if existing is not None:
            same_version = (
                existing.get("prompt_version") == incoming_prompt
                and (existing.get("score_rule_version") or incoming_rule) == incoming_rule
                and (existing.get("score_rule_hash") or incoming_hash) == incoming_hash
            )
            # 同一版本(如 refresh/重复点击)不覆盖, 保持评估口径稳定;
            # 提示词或评分规则换版时归档旧快照并写入新版本, 便于按规则版本追溯。
            if same_version:
                return existing
            archive_dir = tracking_dir(data_dir) / "history"
            archive_dir.mkdir(parents=True, exist_ok=True)
            old_ver = str(existing.get("prompt_version") or "legacy")
            old_rule = str(existing.get("score_rule_version") or "no-rule")
            safe_ver = f"{old_ver}__{old_rule}".replace("/", "_")
            (archive_dir / f"{path.stem}__{safe_ver}.json").write_text(
                json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8",
            )

    facts = {str(f.get("symbol")): f for f in (payload.get("facts") or []) if isinstance(f, dict)}
    entries: list[dict[str, Any]] = []
    for p in (payload.get("picks") or []):
        if not isinstance(p, dict):
            continue
        sym = str(p.get("symbol") or "")
        if not sym:
            continue
        fact = facts.get(sym, {})
        entries.append({
            "symbol": sym,
            "name": p.get("name") or fact.get("name") or "",
            "quality_score": p.get("score"),
            "buy_score": p.get("score"),
            "scores": p.get("scores") or {},
            # 波段买入决策: 可买入候选/等待状态、硬性门槛与等待条件(与分数分开落盘便于验证)。
            "buy_grade": p.get("buy_grade"),
            "buy_status": p.get("buy_status"),
            "buyable": p.get("buyable"),
            "hard_gates_ok": p.get("hard_gates_ok"),
            "hard_gates": p.get("hard_gates") or {},
            "failed_gates": p.get("failed_gates") or [],
            "wait_for": p.get("wait_for"),
            "entry_method": p.get("entry_method"),
            "buy_decision": p.get("buy_decision") or {},
            "score_notes": p.get("score_notes") or {},
            "verdict": p.get("verdict"),
            "opportunity": p.get("opportunity"),
            "opportunity_reason": p.get("opportunity_reason"),
            # 当时价格: raw_close 展示用, entry_close(复权) 用于收益基准。
            "raw_close": p.get("raw_close") if p.get("raw_close") is not None else fact.get("raw_close"),
            "entry_close": fact.get("close") if fact.get("close") is not None else p.get("raw_close"),
            "ma25_bias": p.get("ma25_bias") if p.get("ma25_bias") is not None else fact.get("ma25_bias"),
            "ret20": p.get("ret20") if p.get("ret20") is not None else fact.get("ret20"),
            "sig_age": p.get("sig_age") if p.get("sig_age") is not None else fact.get("sig_age"),
            "hit_strategies": p.get("hit_strategies") or fact.get("hit_strategies") or [],
            # 关键价位快照, 便于日后复盘"当时的支撑/压力"是否成立。
            "ma25_price": fact.get("ma25_price"),
            "ma60_price": fact.get("ma60_price"),
            "hh20_prev_price": fact.get("hh20_prev_price"),
            # 突破状态与统一盈亏比口径快照: 用于验证"突破确认"和"高盈亏比"是否更优。
            "breakout_status": p.get("breakout_status") or fact.get("breakout_status"),
            "breakout_level": p.get("breakout_level") if p.get("breakout_level") is not None
            else fact.get("breakout_level"),
            "breakout_buffer_price": p.get("breakout_buffer_price")
            if p.get("breakout_buffer_price") is not None
            else fact.get("breakout_buffer_price"),
            # 信号日期分开记录: 策略信号 signal_trigger_date 与突破信号 breakout_trigger_date
            "signal_trigger_date": p.get("signal_trigger_date") or fact.get("signal_trigger_date")
            or fact.get("sig_date"),
            "breakout_trigger_date": p.get("breakout_trigger_date")
            or fact.get("breakout_trigger_date") or fact.get("breakout_date"),
            "signals": p.get("signals") or fact.get("signals") or [],
            "breakout_layers": p.get("breakout_layers") or {},
            "opportunity_checks": p.get("opportunity_checks") or {},
            # 入场路径(突破/回踩)分开记录, 用于分别统计两种交易路径的后续表现。
            "entry_path": p.get("entry_path")
            or (p.get("opportunity_checks") or {}).get("entry_path"),
            "price_breakout_confirmed": (p.get("opportunity_checks") or {}).get("price_breakout_confirmed"),
            "volume_price_breakout_confirmed": (p.get("opportunity_checks") or {}).get("volume_price_breakout_confirmed"),
            "pullback_confirmed": (p.get("opportunity_checks") or {}).get("pullback_confirmed"),
            # 历史突破信号 vs 当前入场条件分开记录, 避免把历史信号当当前入场统计。
            "historical_breakout_confirmed": p.get("historical_breakout_confirmed")
            if p.get("historical_breakout_confirmed") is not None
            else (p.get("breakout_layers") or {}).get("historical_breakout_confirmed"),
            "historical_confirm_line": p.get("historical_confirm_line")
            if p.get("historical_confirm_line") is not None
            else p.get("breakout_buffer_price"),
            "current_breakout_level": p.get("current_breakout_level"),
            "current_price_breakout_ready": p.get("current_price_breakout_ready")
            if p.get("current_price_breakout_ready") is not None
            else (p.get("breakout_layers") or {}).get("current_price_breakout_ready"),
            "current_volume_price_breakout_ready": p.get("current_volume_price_breakout_ready")
            if p.get("current_volume_price_breakout_ready") is not None
            else (p.get("breakout_layers") or {}).get("current_volume_price_breakout_ready"),
            "current_breakout_entry_ready": p.get("current_breakout_entry_ready")
            if p.get("current_breakout_entry_ready") is not None
            else (p.get("breakout_layers") or {}).get("current_breakout_entry_ready"),
            "pullback_entry_ready": p.get("pullback_entry_ready")
            if p.get("pullback_entry_ready") is not None
            else (p.get("breakout_layers") or {}).get("pullback_entry_ready"),
            "plan_mode": p.get("plan_mode"),
            "amount_ratio_20d": p.get("amount_ratio_20d"),
            "volume_ratio": p.get("volume_ratio"),
            "trade_levels": p.get("trade_levels") or {},
            "pl_ratio": (p.get("trade_levels") or {}).get("rr"),
            "data_completeness": p.get("data_completeness"),
            # 评分审计: 规则版本 + 规则代码哈希 + 数据快照日 + 输入指纹
            "score_rule_version": p.get("score_rule_version") or payload.get("score_rule_version"),
            "score_rule_hash": p.get("score_rule_hash") or incoming_hash,
            "score_input_digest": p.get("score_input_digest"),
            "data_as_of": p.get("data_as_of") or payload.get("data_as_of"),
        })

    summary = _summarize_entries(entries)
    snapshot = {
        "as_of": str(as_of),
        "strategy_id": strategy_id,
        "strategy_name": strategy_name,
        "scope": scope,
        "prompt_version": payload.get("prompt_version"),
        "score_rule_version": payload.get("score_rule_version") or SCORE_RULE_VERSION,
        "score_rule_hash": incoming_hash,
        "data_as_of": payload.get("data_as_of") or str(as_of),
        "scored_at": payload.get("scored_at") or payload.get("generated_at"),
        "recorded_at": payload.get("generated_at"),
        "total": len(entries),
        "summary": summary,
        "entries": entries,
    }
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return snapshot


def list_snapshots(
    data_dir: Path, strategy_id: str | None = None, scope: str | None = None,
) -> list[dict[str, Any]]:
    """列出跟踪快照(只含头部字段, 不含 entries 正文), 按日期倒序。"""
    root = tracking_dir(data_dir)
    items: list[dict[str, Any]] = []
    for path in root.glob("*.json"):
        stem = path.stem
        # 文件名形如 {strategy}_{as_of}__{scope}; as_of 是 10 位日期。
        m = re.search(r"_(\d{4}-\d{2}-\d{2})(?:__s[0-9a-f]+)?$", stem)
        if not m:
            continue
        try:
            head = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if strategy_id is not None and head.get("strategy_id") != strategy_id:
            continue
        if scope is not None and (head.get("scope") or "") != scope:
            continue
        items.append({
            "as_of": head.get("as_of") or m.group(1),
            "strategy_id": head.get("strategy_id"),
            "strategy_name": head.get("strategy_name"),
            "scope": head.get("scope") or "",
            "total": head.get("total") or len(head.get("entries") or []),
            "prompt_version": head.get("prompt_version"),
            "score_rule_version": head.get("score_rule_version"),
            "score_rule_hash": head.get("score_rule_hash"),
        })
    items.sort(key=lambda x: (x.get("as_of") or ""), reverse=True)
    return items


def _read_forward_prices(data_dir: Path, symbols: list[str]) -> dict[str, list[tuple[date, float, float, float]]]:
    """读取这些标的的全量复权日线, 返回 symbol -> [(date, close, high, low)] 按日升序。

    只扫描已有 enriched 分区, 缺失文件时跳过; 读不到任何数据返回空字典。
    """
    root = data_dir / "kline_daily_enriched"
    files = sorted(root.glob("date=*/part.parquet"))
    if not files or not symbols:
        return {}
    try:
        df = pl.scan_parquet([str(f) for f in files], glob=False)
        df = df.filter(pl.col("symbol").is_in(symbols)).select(
            "symbol", "date", "close", "high", "low"
        ).collect()
    except (OSError, pl.exceptions.PolarsError) as exc:  # noqa: BLE001
        logger.warning("读取跟踪用复权日线失败: %s", exc)
        return {}
    out: dict[str, list[tuple[date, float, float, float]]] = {}
    for row in df.iter_rows(named=True):
        d = row.get("date")
        c = row.get("close")
        if d is None or c is None or c != c:
            continue
        sym = str(row["symbol"])
        h = row.get("high") if row.get("high") is not None and row["high"] == row["high"] else c
        lo = row.get("low") if row.get("low") is not None and row["low"] == row["low"] else c
        out.setdefault(sym, []).append((d, float(c), float(h), float(lo)))
    for sym in out:
        out[sym].sort(key=lambda t: t[0])
    return out


def _group_stats(rows: list[dict[str, Any]], horizon: int) -> dict[str, Any]:
    """对一组样本统计某窗口的收益/波动/胜率/盈亏比/失效触发率。"""
    vals = [r["returns"].get(horizon) for r in rows if r["returns"].get(horizon) is not None]
    mfes = [r["mfe"].get(horizon) for r in rows if r["mfe"].get(horizon) is not None]
    maes = [r["mae"].get(horizon) for r in rows if r["mae"].get(horizon) is not None]
    invs = [r["invalid"].get(horizon) for r in rows if r.get("invalid", {}).get(horizon) is not None]
    confirms = [r.get("breakout_confirm_t1") for r in rows
                if r.get("breakout_confirm_t1") is not None]
    confirm_rate = round(sum(1 for x in confirms if x) / len(confirms), 4) if confirms else None
    stops = [r.get("stop_hit", {}).get(horizon) for r in rows
             if r.get("stop_hit", {}).get(horizon) is not None]
    takes = [r.get("take_hit", {}).get(horizon) for r in rows
             if r.get("take_hit", {}).get(horizon) is not None]
    stop_rate = round(sum(1 for x in stops if x) / len(stops), 4) if stops else None
    take_rate = round(sum(1 for x in takes if x) / len(takes), 4) if takes else None
    if not vals:
        return {"count": 0, "avg_return": None, "win_rate": None,
                "avg_mfe": None, "avg_mae": None, "avg_win": None, "avg_loss": None,
                "pl_ratio": None, "invalid_rate": None, "breakout_confirm_t1_rate": confirm_rate,
                "stop_hit_rate": stop_rate, "take_hit_rate": take_rate}
    wins = [v for v in vals if v > 0]
    losses = [v for v in vals if v < 0]
    avg_win = (sum(wins) / len(wins)) if wins else None
    avg_loss = (sum(losses) / len(losses)) if losses else None
    pl_ratio = (avg_win / abs(avg_loss)) if (avg_win is not None and avg_loss not in (None, 0)) else None
    return {
        "count": len(vals),
        "avg_return": round(sum(vals) / len(vals), 4),
        "win_rate": round(len(wins) / len(vals), 4),
        "avg_mfe": round(sum(mfes) / len(mfes), 4) if mfes else None,
        "avg_mae": round(sum(maes) / len(maes), 4) if maes else None,
        "avg_win": round(avg_win, 4) if avg_win is not None else None,
        "avg_loss": round(avg_loss, 4) if avg_loss is not None else None,
        # 盈亏比 = 盈利样本平均收益 / 亏损样本平均亏损的绝对值; 无亏损样本时无法计算
        "pl_ratio": round(pl_ratio, 2) if pl_ratio is not None else None,
        # 失效触发率 = 窗口内任一交易日收盘跌破快照MA60价 的样本占比
        "invalid_rate": round(sum(1 for x in invs if x) / len(invs), 4) if invs else None,
        # 初始突破样本中, 次日收盘站上确认线的比例(T+1 突破确认率)
        "breakout_confirm_t1_rate": confirm_rate,
        # 窗口内触发第一防守位(止损) / 第一目标位(止盈)的样本占比
        "stop_hit_rate": stop_rate,
        "take_hit_rate": take_rate,
    }


def _quality_bucket(score: Any) -> str:
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "未评分"
    if s >= 90:
        return "90分以上"
    if s >= 80:
        return "80-89分"
    if s >= 70:
        return "70-79分"
    if s >= 60:
        return "60-69分"
    return "60分以下"


def _breakout_layer_bucket(e: dict[str, Any]) -> str:
    """按突破分层口径分组: 交易成熟 / 当前突破入场成立 / 历史确认但当前未成立 / 历史价格确认等。"""
    layers = e.get("breakout_layers") or {}
    if layers.get("trade_mature") is True:
        return "突破交易成熟"
    if layers.get("current_breakout_entry_ready") is True:
        return "当前突破入场成立"
    if layers.get("historical_breakout_confirmed") is True:
        return "历史突破确认(当前未成立)"
    if layers.get("historical_price_confirmed") is True:
        return "历史价格确认(触发日量能不足)"
    if layers.get("current_volume_price_breakout_ready") is True:
        return "当前量价突破(待次日确认)"
    if layers.get("volume_price_confirmed") is True:
        return "量价突破确认"
    if layers.get("price_confirmed") is True:
        return "价格突破确认(量价未确认)"
    status = str(e.get("breakout_status") or "")
    if status in ("初步突破", "临界观察", "突破失败", "未突破"):
        return status
    return "未标注"


def _pl_bucket(rr: Any) -> str:
    try:
        v = float(rr)
    except (TypeError, ValueError):
        return "不可计算"
    if v >= 1.5:
        return "盈亏比≥1.5"
    if v >= 1.0:
        return "盈亏比1.0-1.5"
    return "盈亏比<1.0"


def _entry_path_bucket(path: Any) -> str:
    """入场路径分档: 突破路径 / 回踩路径 / 双路径 / 无入场路径 / 未标注。"""
    return {
        "breakout": "突破路径",
        "pullback": "回踩路径",
        "both": "双路径",
        "none": "无入场路径",
    }.get(str(path or ""), "未标注")


def build_report(
    data_dir: Path, strategy_id: str | None = None, scope: str | None = None,
) -> dict[str, Any]:
    """汇总所有(或指定范围)跟踪快照, 计算前瞻收益与分档胜率。"""
    heads = list_snapshots(data_dir, strategy_id, scope)
    snapshots: list[dict[str, Any]] = []
    root = tracking_dir(data_dir)
    for head in heads:
        # 用头部字段重建文件路径, 再读 entries。
        scope_val = head.get("scope") or ""
        snap_id = head.get("strategy_id") or "__all__"
        try:
            day = date.fromisoformat(head["as_of"])
        except (ValueError, KeyError):
            continue
        path = snapshot_path(data_dir, snap_id, day, scope_val)
        if not path.is_file():
            continue
        try:
            snapshots.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue

    all_symbols = sorted({
        str(e.get("symbol")) for s in snapshots for e in (s.get("entries") or [])
        if e.get("symbol")
    })
    prices = _read_forward_prices(data_dir, all_symbols)

    # 把每条推荐还原成带前瞻收益的样本。
    samples: list[dict[str, Any]] = []
    # 机会升级统计用: (strategy_id, scope, symbol) -> [(日期, 机会等级)]。
    opp_history: dict[tuple[str, str, str], list[tuple[date, str]]] = {}
    for snap in snapshots:
        try:
            as_of = date.fromisoformat(snap["as_of"])
        except (ValueError, KeyError):
            continue
        for e in (snap.get("entries") or []):
            sym = str(e.get("symbol") or "")
            if not sym:
                continue
            key = (str(snap.get("strategy_id") or ""), str(snap.get("scope") or ""), sym)
            opp_history.setdefault(key, []).append((as_of, str(e.get("opportunity") or "")))
        for e in (snap.get("entries") or []):
            sym = str(e.get("symbol") or "")
            entry = e.get("entry_close")
            series = prices.get(sym, [])
            # 定位推荐日(或之后最近一个交易日)作为基准。
            idx = next((i for i, t in enumerate(series) if t[0] >= as_of), None)
            if idx is None or entry is None or not entry:
                continue
            sample: dict[str, Any] = {
                "symbol": sym, "name": e.get("name"), "as_of": snap["as_of"],
                "strategy_name": snap.get("strategy_name") or "未标注",
                "hit_strategies": e.get("hit_strategies") or [],
                "verdict": e.get("verdict") or "未标注",
                "quality_score": e.get("quality_score"), "opportunity": e.get("opportunity") or "未标注",
                "buy_status": e.get("buy_status") or "未标注",
                "buy_grade": e.get("buy_grade") or "未标注",
                "buyable": e.get("buyable") is True,
                "hard_gates_ok": e.get("hard_gates_ok") is True,
                "entry_method": e.get("entry_method") or "未标注",
                "quality_bucket": _quality_bucket(e.get("quality_score")),
                "breakout_status": e.get("breakout_status") or "未标注",
                "breakout_layers": e.get("breakout_layers") or {},
                "layer_bucket": _breakout_layer_bucket(e),
                "entry_path": e.get("entry_path") or "未标注",
                "entry_path_bucket": _entry_path_bucket(e.get("entry_path")),
                "score_rule_version": e.get("score_rule_version"),
                "score_rule_hash": e.get("score_rule_hash"),
                "breakout_confirm_t1": None,
                "stop_hit": {}, "take_hit": {},
                "pl_ratio": (e.get("trade_levels") or {}).get("rr")
                if isinstance(e.get("trade_levels"), dict) else e.get("pl_ratio"),
                "returns": {}, "mfe": {}, "mae": {}, "invalid": {},
            }
            ma60 = e.get("ma60_price")
            levels = e.get("trade_levels") or {}
            try:
                stop_price = float(levels.get("support1")) if levels.get("support1") is not None else None
            except (TypeError, ValueError):
                stop_price = None
            try:
                take_price = float(levels.get("target1")) if levels.get("target1") is not None else None
            except (TypeError, ValueError):
                take_price = None
            # T+1 是否突破确认: 仅对快照当时为"初步突破"的样本, 看次日收盘是否站上确认线。
            if e.get("breakout_status") == "初步突破" and idx + 1 < len(series):
                buf = e.get("breakout_buffer_price")
                if buf is None and e.get("breakout_level") is not None:
                    buf = float(e.get("breakout_level")) * (1 + BREAKOUT_BUFFER)
                if buf is not None:
                    sample["breakout_confirm_t1"] = series[idx + 1][1] >= float(buf) - 1e-9
            for h in HORIZONS:
                j = idx + h
                if j < len(series):
                    base = float(entry)
                    close_h = series[j][1]
                    sample["returns"][h] = round(close_h / base - 1, 4)
                    window = series[idx + 1: j + 1]
                    sample["mfe"][h] = round(max(t[2] for t in window) / base - 1, 4) if window else None
                    sample["mae"][h] = round(min(t[3] for t in window) / base - 1, 4) if window else None
                    # 失效判定: 窗口内任一交易日复权收盘跌破快照 MA60 支撑价
                    if ma60 is not None and window:
                        try:
                            ma60_val = float(ma60)
                            sample["invalid"][h] = any(t[1] < ma60_val for t in window)
                        except (TypeError, ValueError):
                            sample["invalid"][h] = None
                    # 止损/止盈触发: 窗口内最低价触及第一防守位 / 最高价触及第一目标位
                    if window and stop_price is not None:
                        sample["stop_hit"][h] = any(t[3] <= stop_price for t in window)
                    if window and take_price is not None:
                        sample["take_hit"][h] = any(t[2] >= take_price for t in window)
            samples.append(sample)

    by_horizon = {str(h): _group_stats(samples, h) for h in HORIZONS}
    by_opportunity: dict[str, Any] = {}
    for level in (*[o for o in ("成熟", "待确认", "暂不成熟", "不适合")], "未标注"):
        subset = [s for s in samples if s["opportunity"] == level]
        if subset:
            by_opportunity[level] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    # 按波段买入状态/档位分组: 验证"当前可买入候选"是否真的比等待/不适合更优。
    by_buy_status: dict[str, Any] = {}
    for status in ("当前可买入候选", "较好机会(待确认)", "等待回踩", "等待突破", "暂不适合参与", "未标注"):
        subset = [s for s in samples if s.get("buy_status") == status]
        if subset:
            by_buy_status[status] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    by_buy_grade: dict[str, Any] = {}
    for grade in ("可买入候选", "较好机会", "等待机会", "观察", "排除", "未标注"):
        subset = [s for s in samples if s.get("buy_grade") == grade]
        if subset:
            by_buy_grade[grade] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    by_quality: dict[str, Any] = {}
    for bucket in ("90分以上", "80-89分", "70-79分", "60-69分", "60分以下", "未评分"):
        subset = [s for s in samples if s["quality_bucket"] == bucket]
        if subset:
            by_quality[bucket] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    by_breakout: dict[str, Any] = {}
    for b in ("突破确认", "临界观察", "初步突破", "突破失败", "未突破", "数据不足", "未标注"):
        subset = [s for s in samples if s.get("breakout_status") == b]
        if subset:
            by_breakout[b] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    by_breakout_layer: dict[str, Any] = {}
    for layer in ("突破交易成熟", "当前突破入场成立", "历史突破确认(当前未成立)",
                  "历史价格确认(触发日量能不足)", "当前量价突破(待次日确认)",
                  "量价突破确认", "价格突破确认(量价未确认)",
                  "临界观察", "初步突破", "突破失败", "未突破", "未标注"):
        subset = [s for s in samples if s.get("layer_bucket") == layer]
        if subset:
            by_breakout_layer[layer] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    by_pl_ratio: dict[str, Any] = {}
    for bucket in ("盈亏比≥1.5", "盈亏比1.0-1.5", "盈亏比<1.0", "不可计算"):
        subset = [s for s in samples if _pl_bucket(s.get("pl_ratio")) == bucket]
        if subset:
            by_pl_ratio[bucket] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    # 突破路径与回踩路径分别统计后续表现(验证两种交易策略哪个更有效)。
    by_entry_path: dict[str, Any] = {}
    for bucket in ("突破路径", "回踩路径", "双路径", "无入场路径", "未标注"):
        subset = [s for s in samples if s.get("entry_path_bucket") == bucket]
        if subset:
            by_entry_path[bucket] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    # 待确认机会后续(14 个自然日内)升级为"成熟"的比例。
    pending_total = 0
    upgraded = 0
    for snap in snapshots:
        try:
            as_of = date.fromisoformat(snap["as_of"])
        except (ValueError, KeyError):
            continue
        for e in (snap.get("entries") or []):
            if e.get("opportunity") != "待确认" or not e.get("symbol"):
                continue
            pending_total += 1
            key = (str(snap.get("strategy_id") or ""), str(snap.get("scope") or ""),
                   str(e.get("symbol")))
            later = [op for d, op in opp_history.get(key, [])
                     if as_of < d <= as_of + timedelta(days=14)]
            if "成熟" in later:
                upgraded += 1
    opportunity_upgrades = {
        "pending_total": pending_total,
        "upgraded_to_mature": upgraded,
        "rate": round(upgraded / pending_total, 4) if pending_total else None,
        "window_days": 14,
    }
    by_verdict: dict[str, Any] = {}
    for v in ("重点关注", "可跟踪", "观望", "回避", "未标注"):
        subset = [s for s in samples if s["verdict"] == v]
        if subset:
            by_verdict[v] = {
                "count": len(subset),
                **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
            }
    # 按命中策略统计: 一只票可能同时命中多条策略, 会分别计入各策略(不互斥)。
    strategy_buckets: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        names = s.get("hit_strategies") or [s.get("strategy_name") or "未标注"]
        for name in names:
            strategy_buckets.setdefault(str(name), []).append(s)
    by_strategy: dict[str, Any] = {}
    for name in sorted(strategy_buckets):
        subset = strategy_buckets[name]
        by_strategy[name] = {
            "count": len(subset),
            **{f"d{h}": _group_stats(subset, h) for h in HORIZONS},
        }

    # 每批候选的分布概览: 重点关注 / 成熟 / 待确认 / 暂不成熟 / 不适合 / 实际满足全部条件。
    by_batch: list[dict[str, Any]] = []
    batch_outcome = {
        "batch_count": len(snapshots), "total_candidates": 0,
        "focus_count": 0, "mature_count": 0, "pending_count": 0,
        "not_mature_count": 0, "unsuitable_count": 0, "actually_qualified": 0,
        "buyable_count": 0, "mature_share": None,
    }
    for snap in sorted(snapshots, key=lambda x: str(x.get("as_of") or ""), reverse=True):
        entries = snap.get("entries") or []
        sm = snap.get("summary") or _summarize_entries(entries)
        by_batch.append({
            "as_of": snap.get("as_of"),
            "strategy_id": snap.get("strategy_id"),
            "strategy_name": snap.get("strategy_name"),
            "scope": snap.get("scope") or "",
            "total": sm.get("total", len(entries)),
            "focus_count": sm.get("focus_count", 0),
            "mature_count": sm.get("mature_count", 0),
            "pending_count": sm.get("pending_count", 0),
            "not_mature_count": sm.get("not_mature_count", 0),
            "unsuitable_count": sm.get("unsuitable_count", 0),
            "actually_qualified": sm.get("actually_qualified", 0),
            "buyable_count": sm.get("buyable_count", 0),
            "statuses": sm.get("statuses") or {},
        })
        batch_outcome["total_candidates"] += sm.get("total", len(entries))
        for key in ("focus_count", "mature_count", "pending_count",
                    "not_mature_count", "unsuitable_count", "actually_qualified", "buyable_count"):
            batch_outcome[key] += int(sm.get(key) or 0)
    if batch_outcome["total_candidates"]:
        batch_outcome["mature_share"] = round(
            batch_outcome["mature_count"] / batch_outcome["total_candidates"], 4
        )
    confirms = [s.get("breakout_confirm_t1") for s in samples
                if s.get("breakout_confirm_t1") is not None]
    breakout_t1 = {
        "sample_count": len(confirms),
        "confirmed": sum(1 for x in confirms if x),
        "rate": round(sum(1 for x in confirms if x) / len(confirms), 4) if confirms else None,
    }

    return {
        "generated_at": date.today().isoformat(),
        "snapshot_count": len(snapshots),
        "recommendation_count": sum(len(s.get("entries") or []) for s in snapshots),
        "evaluated_count": len(samples),
        "by_horizon": by_horizon,
        "by_opportunity": by_opportunity,
        "by_buy_status": by_buy_status,
        "by_buy_grade": by_buy_grade,
        "by_quality": by_quality,
        "by_verdict": by_verdict,
        "by_strategy": by_strategy,
        "by_breakout": by_breakout,
        "by_breakout_layer": by_breakout_layer,
        "by_pl_ratio": by_pl_ratio,
        "by_entry_path": by_entry_path,
        "opportunity_upgrades": opportunity_upgrades,
        "by_batch": by_batch,
        "batch_outcome": batch_outcome,
        "breakout_t1": breakout_t1,
        "score_rule_versions": sorted({
            str(s.get("score_rule_version")) for s in snapshots if s.get("score_rule_version")
        }),
        "score_rule_hashes": sorted({
            str(s.get("score_rule_hash")) for s in snapshots if s.get("score_rule_hash")
        }),
        "snapshots": heads,
    }
