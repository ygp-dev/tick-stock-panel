"""AI 精选 — 对策略候选做横截面排序, 并按需逐只深挖。

设计取舍:
- 事实包只从本地 行情/财务/减持 三张表导出, 提示词明确禁止模型引用外部消息,
  避免"AI 编新闻"污染判断;
- 排序必须横截面比较才有意义, 所以一次调用看完全部候选 (候选通常 10~40 只);
- 逐只深度分析按需流式生成, 结果缓存回同一份结果文件, 二次查看不再耗 token;
- 排名结果落 user_data/ai_pick/{strategy_id}_{as_of}.json, 便于复盘对账。
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, AsyncIterator

import polars as pl

from app.services import ai_provider

logger = logging.getLogger(__name__)

# MA120 需要至少 120 根 K 线 + 信号回溯余量; 仓库预计算近 300 日历日(约 210 交易日), 扩到 150 安全。
PANEL_BARS = 150
# 全部策略候选汇总去重后可能达到几十只, 上限放宽到 120 (单策略实际数量远小于此)。
MAX_CANDIDATES = 120

VERDICTS = ("重点关注", "可跟踪", "观望", "回避")
# 交易机会是与质量分独立的第二维度: 质量分高≠现在适合买。
# 四档由代码按统一规则计算(见 compute_opportunity), 批量与单股共用, 避免两套 AI 各自判断导致矛盾。
OPPORTUNITIES = ("成熟", "待确认", "暂不成熟", "不适合")

# 提示词版本: 换提示词后旧缓存不再复用, 由 API 层强制重算并写回版本号。
PROMPT_VERSION = "v14-swing-entry-v6-breakout"
# 评分规则版本: 程序扣分规则/权重变化时必须递增, 与评分结果、数据指纹一起落盘,
# 保证任何一次分数变化都能区分是「数据变化」「规则变化」还是「模型自评」。
SCORE_RULE_VERSION = "score-v6-swing-entry-2026-12-20"
# 突破缓冲: 收盘需高出前20日高(不含当日)该比例才算突破; 初始参数, 后续由历史统计验证。
BREAKOUT_BUFFER = 0.005
# 成熟机会的盈亏比下限: 初始参数, 后续用跟踪统计验证是否应调整。
RR_MIN = 1.5
# 量能确认阈值: 只看「当日成交额 / 20日均额」, 不看行情量比(volume_ratio)。
VOLUME_CONFIRM_RATIO = 1.3
# 波段交易(10~30 个交易日中短波段)参数: 盈亏比优先档 2:1; 位置偏离硬门槛 5%/8%/12%。
RR_PREFERRED = 2.0
MA25_CHASE_MAX = 0.05
MA25_POSITION_MAX = 0.08
MA25_HARD_MAX = 0.12
SWING_HOLD_DAYS = "10~30"
BUY_GRADES = ("可买入候选", "较好机会", "等待机会", "观察", "排除")
BUY_STATUSES = ("当前可买入候选", "较好机会(待确认)", "等待回踩", "等待突破", "暂不适合参与")
# 五维波段评分满分, 与 _rank_user_prompt 的 JSON 模板及 _parse_scores 保持一致。
SCORE_MAX = {"trend_structure": 25, "entry_position": 25, "volume_price": 15, "rr_space": 20, "fundamental_risk": 15}


def _rule_is_current(obj: dict[str, Any]) -> bool:
    """评分规则版本与规则代码哈希都必须匹配当前规则; 缺字段按当前值兼容旧测试。"""
    return (
        obj.get("score_rule_version", SCORE_RULE_VERSION) == SCORE_RULE_VERSION
        and obj.get("score_rule_hash", SCORE_RULE_HASH) == SCORE_RULE_HASH
    )


def payload_is_current(payload: dict[str, Any] | None) -> bool:
    """结果是否由当前提示词与当前评分规则(版本+规则哈希)生成; 缺字段的历史结果视为旧版。"""
    if not payload or payload.get("prompt_version") != PROMPT_VERSION:
        return False
    return _rule_is_current(payload)


def detail_is_current(detail: dict[str, Any] | None) -> bool:
    """单股详情是否由当前提示词与当前评分规则生成。"""
    if not detail or detail.get("prompt_version") != PROMPT_VERSION:
        return False
    return _rule_is_current(detail)


def scope_for_symbols(symbols: list[str] | None) -> str:
    """按标的集合生成稳定缓存后缀。

    选股页筛选后的 AI 排序不能覆盖同日「全部策略」的结果, 也不能被后者覆盖;
    空集合表示全量候选, 继续使用原有文件名以兼容历史结果。
    """
    if not symbols:
        return ""
    unique = sorted({str(s).strip() for s in symbols if str(s).strip()})
    if not unique:
        return ""
    digest = hashlib.sha256(",".join(unique).encode("utf-8")).hexdigest()[:12]
    return f"s{digest}"


# ================================================================
# 事实包
# ================================================================

def _f(value: Any, nd: int = 2) -> str:
    """数值格式化; 缺失统一写成 '-' 而不是 0, 让模型知道是数据不足。"""
    if value is None:
        return "-"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "-"
    if x != x:  # NaN
        return "-"
    return f"{x:.{nd}f}"


def _pct(value: Any, nd: int = 2) -> str:
    if value is None:
        return "-"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "-"
    if x != x:
        return "-"
    return f"{x * 100:.{nd}f}"


def _seq(values: Any, nd: int = 2) -> str:
    if not values:
        return "-"
    return "/".join(_f(v, nd) for v in values)


def _panel_metrics(panel: pl.DataFrame, as_of: date) -> pl.DataFrame:
    """从日线面板算出行情/技术面事实, 每只标的一行。"""
    p = panel.filter(pl.col("date") <= as_of).select(
        "symbol", "date", "open", "high", "low", "close", "raw_close",
        "volume", "amount", "turnover_rate",
        "consecutive_limit_ups", "consecutive_limit_downs",
    ).sort(["symbol", "date"])

    p = p.with_columns([
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("ret1"),
        pl.col("close").rolling_mean(5, min_periods=5).over("symbol").alias("ma5"),
        pl.col("close").rolling_mean(10, min_periods=10).over("symbol").alias("ma10"),
        pl.col("close").rolling_mean(20, min_periods=20).over("symbol").alias("ma20"),
        pl.col("close").rolling_mean(25, min_periods=25).over("symbol").alias("ma25"),
        pl.col("close").rolling_mean(60, min_periods=40).over("symbol").alias("ma60"),
        pl.col("close").rolling_mean(120, min_periods=100).over("symbol").alias("ma120"),
        # 5 日前的均线值, 用于判断各周期均线方向(上升/走平/下降)。
        pl.col("close").rolling_mean(25, min_periods=25).shift(5).over("symbol").alias("ma25_prev5"),
        pl.col("close").rolling_mean(60, min_periods=40).shift(5).over("symbol").alias("ma60_prev5"),
        pl.col("close").rolling_mean(120, min_periods=100).shift(5).over("symbol").alias("ma120_prev5"),
        pl.col("volume").rolling_mean(20, min_periods=10).shift(1).over("symbol").alias("vma20"),
        pl.col("turnover_rate").rolling_mean(5, min_periods=3).over("symbol").alias("to5"),
        pl.col("turnover_rate").rolling_mean(20, min_periods=10).over("symbol").alias("to20"),
        pl.col("amount").rolling_mean(20, min_periods=10).over("symbol").alias("amt20"),
        pl.col("close").rolling_max(20, min_periods=10).over("symbol").alias("hh20"),
        # 不含当日的前 20 日高: 判断"今日是否真突破前高"必须用它, 不能用含当日的 hh20。
        pl.col("close").rolling_max(20, min_periods=10).shift(1).over("symbol").alias("hh20_prev"),
        pl.col("close").rolling_min(20, min_periods=10).over("symbol").alias("ll20"),
        pl.col("close").rolling_max(60, min_periods=20).over("symbol").alias("hh60"),
        pl.col("close").rolling_min(60, min_periods=20).over("symbol").alias("ll60"),
        pl.col("consecutive_limit_ups").rolling_max(20, min_periods=1).over("symbol").alias("limup20"),
    ])
    p = p.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1).alias("ret5"),
        (pl.col("close") / pl.col("close").shift(10).over("symbol") - 1).alias("ret10"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1).alias("ret20"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1).alias("ret60"),
        pl.col("ret1").rolling_std(20, min_periods=10).over("symbol").alias("vola20"),
        pl.col("amount").rolling_mean(5, min_periods=3).over("symbol").alias("amt5"),
    ])
    agg = [pl.all().sort_by("date").last()]
    metrics = p.group_by("symbol", maintain_order=True).agg(agg).drop("date")
    # 周线趋势(波段用): 日线按周聚合取周收盘, 算周MA5/10/20 与周线方向(与4周前比)。
    try:
        wk = (
            p.with_columns(pl.col("date").dt.truncate("1w").alias("_week"))
            .group_by(["symbol", "_week"])
            .agg(pl.col("close").last().alias("_wclose"))
            .sort(["symbol", "_week"])
            .with_columns([
                pl.col("_wclose").rolling_mean(5, min_periods=5).over("symbol").alias("_wma5"),
                pl.col("_wclose").rolling_mean(10, min_periods=8).over("symbol").alias("_wma10"),
                pl.col("_wclose").rolling_mean(20, min_periods=12).over("symbol").alias("_wma20"),
            ])
            .with_columns(
                pl.col("_wma20").shift(4).over("symbol").alias("_wma20_prev4"),
            )
            .with_columns(
                pl.when(pl.col("_wma20").is_null() | pl.col("_wma20_prev4").is_null())
                .then(None)
                .when(pl.col("_wma20") > pl.col("_wma20_prev4") * 1.003).then(pl.lit("上升"))
                .when(pl.col("_wma20") < pl.col("_wma20_prev4") * 0.997).then(pl.lit("下降"))
                .otherwise(pl.lit("走平"))
                .alias("weekly_trend")
            )
        )
        wlast = wk.sort("_week").group_by("symbol", maintain_order=True).agg([
            pl.col("_wclose").last().alias("weekly_close"),
            pl.col("_wma5").last().alias("weekly_ma5"),
            pl.col("_wma10").last().alias("weekly_ma10"),
            pl.col("_wma20").last().alias("weekly_ma20"),
            pl.col("weekly_trend").last().alias("weekly_trend"),
        ])
        metrics = metrics.join(wlast, on="symbol", how="left")
    except Exception as exc:  # noqa: BLE001 — 周线缺失不阻塞主流程, 评分按数据不足处理
        logger.warning("周线趋势计算失败, 跳过: %s", exc)
    return metrics


def _signal_snapshot(
    panel: pl.DataFrame, symbol: str, as_of: date,
    sig_age: Any, active_flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """回溯信号触发日的价格与位置, 判断信号当前是否仍有效。

    sig_age 来自策略行(距评估日的交易日数, 0=当日)。用复权 close 回溯, 与 ma25_bias
    同口径; 信号日 MA25 需 25 根历史, PANEL_BARS=90 足够。缺失一律返回空字典。
    """
    empty: dict[str, Any] = {}
    if sig_age is None:
        return empty
    try:
        age = int(sig_age)
    except (TypeError, ValueError):
        return empty
    if age < 0 or age > 60:
        return empty
    hist = (
        panel.filter((pl.col("symbol") == symbol) & (pl.col("date") <= as_of))
        .sort("date")
    )
    n = hist.height
    idx = n - 1 - age
    if n == 0 or idx < 0:
        return empty
    closes = hist["close"].to_list()
    dates = hist["date"].to_list()
    sig_close = closes[idx]
    if sig_close is None or sig_close != sig_close:
        return empty
    win = closes[max(0, idx - 24): idx + 1]
    win = [c for c in win if c is not None and c == c]
    sig_ma25 = (sum(win) / len(win)) if len(win) >= 5 else None
    win120 = closes[max(0, idx - 119): idx + 1]
    win120 = [c for c in win120 if c is not None and c == c]
    sig_ma120 = (sum(win120) / len(win120)) if len(win120) >= 100 else None
    cur_close = closes[-1]
    # 有效性: 优先用策略行里 *_3d/*_5d 等窗口标志, 缺失时按 3 个交易日保守估计。
    flags = active_flags or {}
    active = None
    for key, val in flags.items():
        if val and re.fullmatch(r"_[a-z]+_\d+d", str(key)):
            active = True
            break
    if active is None:
        active = age <= 3
    return {
        "sig_date": str(dates[idx])[:10],
        "sig_close": sig_close,
        "sig_ma25_bias": (sig_close / sig_ma25 - 1) if sig_ma25 else None,
        "sig_ma120_bias": (sig_close / sig_ma120 - 1) if sig_ma120 else None,
        "sig_ret_since": (cur_close / sig_close - 1) if cur_close else None,
        "sig_valid": bool(active),
    }


def _breakout_snapshot(
    panel: pl.DataFrame, symbol: str, as_of: date,
) -> dict[str, Any]:
    """系统确定性突破状态: 未突破 / 初步突破 / 临界观察 / 突破确认 / 突破失败。

    规则(初始参数, 可回测调整):
    - 突破基准 = 当日之前 20 个交易日收盘最高价(不含当日);
    - 触发线 = 基准 * (1 + BREAKOUT_BUFFER), 触发日收盘需站上触发线才算突破;
    - 确认线 = 基准 * (1 + BREAKOUT_BUFFER)(与触发线同一缓冲): 触发日次日及之后
      收盘都站上确认线 -> 突破确认; 收盘在 [突破位, 确认线) 之间 -> 临界观察;
    - 触发后任一后续交易日收盘跌破突破位(< 突破位) -> 突破失败;
    - 触发日成交额 / 20日均额 >= 1.3 记 breakout_volume_ok=True, 否则 False/None。
    - 突破确认仅是价格条件, 成熟机会还需量能/盈亏比/趋势等同时满足。

    返回字段直接并入 fact, 供机会规则与单股提示词共用。
    """
    empty: dict[str, Any] = {
        "breakout_status": "数据不足", "breakout_level": None,
        "breakout_buffer_price": None, "breakout_date": None,
        "breakout_days": None, "breakout_pct": None, "breakout_volume_ok": None,
        "breakout_price_confirmed": None,
    }
    hist = (
        panel.filter((pl.col("symbol") == symbol) & (pl.col("date") <= as_of))
        .sort("date")
    )
    n = hist.height
    if n < 25:
        return empty
    closes = [float(c) if c is not None and c == c else None for c in hist["close"].to_list()]
    dates = hist["date"].to_list()
    amounts = []
    if "amount" in hist.columns:
        amounts = [float(a) if a is not None and a == a else None for a in hist["amount"].to_list()]
    # 只在最近 20 个交易日内识别"当前这轮"突破: 首次触发 -> 持续站稳则保持同一轮,
    # 若触发后收盘跌回突破位则本轮失败, 之后再突破算新一轮(避免旧失败掩盖新突破)。
    start = max(20, n - 20)
    trigger_idx = None
    level = None
    last_failed: tuple[int, float] | None = None
    for i in range(start, n):
        if closes[i] is None:
            continue
        if trigger_idx is not None:
            # 收盘跌破突破位(不含等于)才算失败; 等于突破位落在临界区域。
            if closes[i] < level:
                last_failed = (trigger_idx, level)
                trigger_idx = None
                level = None
            else:
                continue
        prior = [c for c in closes[i - 20:i] if c is not None]
        if len(prior) < 10:
            continue
        base = max(prior)
        if base > 0 and closes[i] > base * (1 + BREAKOUT_BUFFER):
            trigger_idx = i
            level = base
    cur = closes[-1]
    if trigger_idx is None or level is None:
        if last_failed is None:
            return {**empty, "breakout_status": "未突破", "breakout_price_confirmed": False}
        # 有过突破但已跌回突破位下方: 保留最近一次失败的突破快照。
        trigger_idx, level = last_failed
        status = "突破失败"
    elif trigger_idx == n - 1:
        status = "初步突破"
    else:
        # 统一确认线 = 突破位 * (1 + 缓冲): 次日及之后收盘都站上确认线才算突破确认;
        # 收盘在 [突破位, 确认线) 之间为临界观察(需继续观察, 不得判成熟)。
        buffer_price = level * (1 + BREAKOUT_BUFFER)
        after = [c for c in closes[trigger_idx + 1:] if c is not None]
        if after and all(c >= buffer_price - 1e-9 for c in after):
            status = "突破确认"
        elif after and all(c >= level - 1e-9 for c in after):
            status = "临界观察"
        else:
            status = "突破失败"
    vol_ok = None
    if amounts and amounts[trigger_idx] is not None:
        prior_amts = [a for a in amounts[max(0, trigger_idx - 19): trigger_idx + 1]
                      if a is not None]
        if prior_amts and sum(prior_amts) > 0:
            avg = sum(prior_amts) / len(prior_amts)
            if avg > 0:
                vol_ok = bool(amounts[trigger_idx] / avg >= 1.3)
    return {
        "breakout_status": status,
        "breakout_level": level,
        "breakout_buffer_price": level * (1 + BREAKOUT_BUFFER) if level else None,
        "breakout_date": str(dates[trigger_idx])[:10],
        "breakout_days": (n - 1) - trigger_idx,
        "breakout_pct": (cur / level - 1) if (cur is not None and level) else None,
        "breakout_volume_ok": vol_ok,
        # 第一层: 价格是否已满足突破确认规则(不看量能/盈亏比/趋势)。
        "breakout_price_confirmed": status == "突破确认",
    }


# 数据完整度统计的关键字段分组。
_TECH_FIELDS = (
    "raw_close", "ma5_price", "ma25_price", "ma60_price", "ma120_price",
    "ma120_trend", "hh20_prev_price", "amount_yi", "amount20_yi",
)
_FIN_FIELDS = (
    "revenue_yoy", "deducted_yoy", "roe", "gross_margin", "debt_ratio", "ocf_to_rev",
)
_SIGNAL_FIELDS = ("sig_date", "sig_close", "sig_valid", "sig_ret_since")


def data_completeness(fact: dict[str, Any]) -> dict[str, Any]:
    """数据完整度: 拆成「核心评分数据」「扩展信息」两个独立指标。

    核心评分数据 = 核心评分实际用到的技术/财务/信号字段; 扩展信息 = 估值(PE/PB)、
    主力资金、机构评级、事件(解禁/风险公告)等单股分析时补齐的数据。两者分开统计,
    避免只有核心字段齐全就显示 100%、让用户误以为估值/机构/事件数据也齐全。
    扩展信息仅在 enrich_detail_facts 补齐后才有完整口径; 批量事实包未补齐时 pct=None,
    前端显示"单股分析时补齐", 不按 0% 或 100% 误导。
    """
    groups: dict[str, Any] = {}
    total_avail = 0
    total_all = 0
    for name, keys in (("technical", _TECH_FIELDS), ("financial", _FIN_FIELDS),
                       ("signal", _SIGNAL_FIELDS)):
        missing = []
        avail = 0
        for k in keys:
            v = fact.get(k)
            if v is None or (isinstance(v, float) and v != v) or v == "":
                missing.append(k)
            else:
                avail += 1
        groups[name] = {"available": avail, "total": len(keys), "missing": missing}
        total_avail += avail
        total_all += len(keys)
    core_pct = round(total_avail / total_all * 100, 1) if total_all else 0.0
    groups["core_pct"] = core_pct
    # 兼容旧字段: overall_pct 从此只表示核心评分数据完整度, 不再包含扩展信息。
    groups["overall_pct"] = core_pct

    # ── 扩展信息完整性(估值/资金/评级/事件) ─────────────────────────
    ext_groups: dict[str, Any] = {}
    ext_avail = 0
    ext_total = 0
    ext_missing: list[str] = []
    for name, keys, labels in (
        ("valuation", ("total_cap_yi", "pe_ttm", "pb"),
         {"total_cap_yi": "总市值", "pe_ttm": "PE(TTM)", "pb": "PB"}),
        ("capital_flow", ("main_net_inflow_yi", "main_flow_5d_yi", "main_flow_10d_yi"),
         {"main_net_inflow_yi": "当日主力净流入", "main_flow_5d_yi": "5日主力净流入",
          "main_flow_10d_yi": "10日主力净流入"}),
    ):
        miss: list[str] = []
        avail = 0
        for k in keys:
            v = fact.get(k)
            if v is None or (isinstance(v, float) and v != v) or v == "":
                miss.append(labels.get(k, k))
            else:
                avail += 1
        ext_groups[name] = {"available": avail, "total": len(keys), "missing": miss}
        ext_avail += avail
        ext_total += len(keys)
        ext_missing.extend(miss)
    rating_ok = int(fact.get("rating_count") or 0) > 0
    ext_groups["ratings"] = {
        "available": 1 if rating_ok else 0, "total": 1,
        "missing": [] if rating_ok else ["近180日无机构评级记录"],
    }
    ext_avail += 1 if rating_ok else 0
    ext_total += 1
    if not rating_ok:
        ext_missing.append("机构评级")
    events_ok = bool(fact.get("events_checked"))
    ext_groups["events"] = {
        "available": 1 if events_ok else 0, "total": 1,
        "missing": [] if events_ok else ["解禁/风险公告未查询"],
    }
    ext_avail += 1 if events_ok else 0
    ext_total += 1
    if not events_ok:
        ext_missing.append("解禁/风险公告")
    checked = bool(fact.get("detail_enriched"))
    groups["extended_pct"] = round(ext_avail / ext_total * 100, 1) if (checked and ext_total) else None
    groups["extended"] = {
        "checked": checked,
        "status": "已补齐" if checked else "未补齐(单股分析时计算)",
        "available": ext_avail,
        "total": ext_total,
        "pct": groups["extended_pct"],
        "missing": ext_missing if checked else [],
        "groups": ext_groups,
    }
    return groups

def compute_trade_levels(fact: dict[str, Any]) -> dict[str, Any]:
    """统一盈亏比口径 — 第一/第二防守位、第一/第二目标位与盈亏比。

    固定公式(不按结果挑支撑位):
    - 参考价 = 当前收盘(优先 raw_close);
    - 第一防守位 = 现价下方最近的有效支撑(MA25 / MA60 / 20日低 中取最高者);
    - 第二防守位 = 第一防守位下方剩余候选中的最高者;
    - 第一目标位 = 现价上方最近压力(前20日高 / 20日高 / 60日高 中取最低者);
    - 第二目标位 = 第一目标位上方剩余候选中的最低者;
    - 盈亏比 = (第一目标位 - 现价) / (现价 - 第一防守位), 只用第一防守位与第一目标位。
    MA5 不参与防守位选择, 避免为改善盈亏比临时切换到过近的均线。
    返回 status: 可计算 / 上方无压力位 / 数据不足。
    """
    close = _num(fact.get("raw_close")) or _num(fact.get("close"))
    ma25 = _num(fact.get("ma25_price"))
    ma60 = _num(fact.get("ma60_price"))
    ll20 = _num(fact.get("ll20_price"))
    ll60 = _num(fact.get("ll60_price"))
    hh20_prev = _num(fact.get("hh20_prev_price"))
    hh20 = _num(fact.get("hh20_price"))
    hh60 = _num(fact.get("hh60_price"))
    out: dict[str, Any] = {
        "observe_price": close, "support1": None, "support2": None,
        "target1": None, "target2": None, "rr": None,
        "risk_pct": None, "reward_pct": None, "status": "数据不足",
    }
    if close is None or close <= 0:
        return out
    # 防守位候选按固定优先级: MA25 / MA60 / 20日低 / 60日低; 只取现价下方。
    supports = sorted(
        {round(v, 6) for v in (ma25, ma60, ll20, ll60)
         if v is not None and v < close * 0.999},
        reverse=True,
    )
    # 压力位候选: 前20日高(不含当日) / 20日高 / 60日高; 只取现价上方。
    targets = sorted(
        {round(v, 6) for v in (hh20_prev, hh20, hh60)
         if v is not None and v > close * 1.001},
    )
    if supports:
        out["support1"] = supports[0]
        out["support2"] = supports[1] if len(supports) > 1 else None
    if targets:
        out["target1"] = targets[0]
        out["target2"] = targets[1] if len(targets) > 1 else None
    if out["support1"] is not None and out["target1"] is not None:
        risk = close - out["support1"]
        reward = out["target1"] - close
        out["rr"] = round(reward / risk, 3) if risk > 0 else None
        out["risk_pct"] = round(risk / close, 4)
        out["reward_pct"] = round(reward / close, 4)
        out["status"] = "可计算" if out["rr"] is not None else "数据不足"
    elif not targets and out["support1"] is not None:
        out["status"] = "上方无压力位"
    else:
        out["status"] = "数据不足"
    return out


def _fin_facts(data_dir: Path, as_of: date) -> pl.DataFrame:
    path = data_dir / "financials" / "metrics" / "part.parquet"
    if not path.is_file():
        return pl.DataFrame()
    fin = pl.read_parquet(path)
    fin = fin.with_columns(
        pl.col("announce_date").cast(pl.Utf8).str.slice(0, 10).str.to_date()
    ).filter(pl.col("announce_date") < as_of)

    last = fin.group_by("symbol", maintain_order=True).agg([pl.all().sort_by("period_end").last()])
    last = last.select([
        "symbol", "period_end", "revenue_yoy", "net_income_yoy", "deducted_net_income_yoy",
        "roe", "gross_margin", "net_margin", "debt_to_asset_ratio",
        "operating_cash_to_revenue", "deducted_net_income", "net_operating_cash_flow",
        "revenue", "net_income_attributable", "deducted_net_margin",
    ])
    # 补充同口径 TTM 所需的上年年报与上年同期累计值(用于经营现金流 TTM 与比例核验)。
    extras: list[dict[str, Any]] = []
    for r in last.select(["symbol", "period_end"]).iter_rows(named=True):
        sym = str(r["symbol"])
        rows = fin.filter(pl.col("symbol") == sym).select(
            ["period_end", "revenue", "net_operating_cash_flow"]
        ).to_dicts()
        by_period = {str(x.get("period_end"))[:10]: x for x in rows}
        p = str(r.get("period_end"))[:10]
        annual = prev_same = None
        if p.endswith("-12-31"):
            annual = by_period.get(p)
        else:
            y = int(p[:4])
            annual = by_period.get(f"{y - 1}-12-31")
            prev_same = by_period.get(f"{y - 1}-{p[5:]}")
        extras.append({
            "symbol": sym,
            "rev_annual": _num((annual or {}).get("revenue")),
            "ocf_annual": _num((annual or {}).get("net_operating_cash_flow")),
            "rev_prev_same": _num((prev_same or {}).get("revenue")),
            "ocf_prev_same": _num((prev_same or {}).get("net_operating_cash_flow")),
        })
    if extras:
        last = last.join(pl.DataFrame(extras), on="symbol", how="left")
    trend = fin.group_by("symbol", maintain_order=True).agg([
        pl.col("revenue").sort_by("period_end").tail(4).alias("rev_seq"),
        pl.col("net_income_attributable").sort_by("period_end").tail(4).alias("ni_seq"),
        pl.col("period_end").sort_by("period_end").tail(4).alias("pe_seq"),
    ])
    return last.join(trend, on="symbol", how="left")


def _reduce_facts(data_dir: Path, as_of: date) -> pl.DataFrame:
    path = data_dir / "events" / "reduce_plan" / "part.parquet"
    if not path.is_file():
        return pl.DataFrame()
    rp = pl.read_parquet(path)
    active = rp.filter(
        (pl.col("plan_start") <= as_of) & (pl.col("plan_end") >= as_of)
    ).group_by("symbol", maintain_order=True).agg([
        pl.len().alias("n_active"),
        pl.col("plan_end").max().alias("active_end"),
        pl.col("plan_ratio_pct").max().alias("active_ratio"),
        pl.col("holder_name").first().alias("active_holder"),
    ])
    return active


def _ttm_component(cur: Any, annual: Any, prev_same: Any) -> float | None:
    """滚动12个月 = 本期累计 + 上一年年报 - 上年同期累计。"""
    c, a, p = _num(cur), _num(annual), _num(prev_same)
    if c is None or a is None or p is None:
        return None
    return c + a - p


def _period_ratio_check(
    ocf: Any, revenue: Any, reported_ratio: Any,
) -> tuple[float | None, str, float | None]:
    """比例指标期间核验: 现金流/营收的分子分母必须来自同一报告期。

    reported_ratio 是数据源比率(小数, 0.0728=7.28%)。用同报告期经营现金流与营收
    重算后与源值比对: 一致才采用, 否则标记「口径待确认」且不参与财务评分。
    返回 (采用值%, 核验状态, 重算值%)。
    """
    o, r = _num(ocf), _num(revenue)
    rep = _num(reported_ratio)
    rep_pct = rep * 100 if rep is not None else None
    if o is None or r is None or r <= 0:
        return None, "数据缺失", None
    calc = o / r * 100
    if rep_pct is not None:
        tol = max(0.25, abs(calc) * 0.05)
        if abs(calc - rep_pct) > tol:
            return None, f"口径待确认(重算{calc:.2f}%与源值{rep_pct:.2f}%不一致)", round(calc, 2)
        return round(rep_pct, 2), "已核验(同报告期)", round(calc, 2)
    return round(calc, 2), "已核验(按同报告期分子分母重算)", round(calc, 2)


def _valuation_facts(
    data_dir: Path, symbol: str, as_of: date, raw_close: float | None,
) -> dict[str, Any]:
    """单股估值: 总市值/PE(TTM)/PB, 全部由本地财报与总股本按公告日口径算出。"""
    out: dict[str, Any] = {
        "total_cap_yi": None, "pe_ttm": None, "pb": None,
        "ttm_net_income_yi": None, "ttm_revenue_yi": None,
        "ttm_ocf_yi": None, "ttm_ocf_to_rev_pct": None,
        "equity_yi": None, "valuation_period": None, "valuation_note": "数据不足",
    }
    if raw_close is None or raw_close <= 0:
        return out
    inst_path = data_dir / "instruments" / "instruments.parquet"
    total_shares = None
    if inst_path.is_file():
        try:
            inst = pl.read_parquet(inst_path, columns=["symbol", "total_shares"]).filter(
                pl.col("symbol") == symbol
            )
            if inst.height:
                total_shares = _num(inst["total_shares"][0])
        except Exception as exc:  # noqa: BLE001 — 标的表异常按数据不足处理
            logger.warning("读取总股本失败 %s: %s", symbol, exc)
    if total_shares is None or total_shares <= 0:
        return out
    cap_yi = raw_close * total_shares / 1e8
    out["total_cap_yi"] = round(cap_yi, 2)

    ttm_ni = ttm_rev = None
    period = None
    inc_path = data_dir / "financials" / "income" / "part.parquet"
    if inc_path.is_file():
        try:
            inc = pl.read_parquet(
                inc_path,
                columns=["symbol", "period_end", "announce_date", "revenue", "net_income_attributable"],
            )
            inc = inc.filter(
                (pl.col("symbol") == symbol)
                & (pl.col("announce_date").cast(pl.Utf8).str.slice(0, 10) < as_of.isoformat())
            ).sort("period_end").unique(subset=["period_end"], keep="last")
            rows = {
                str(r["period_end"])[:10]: (r["revenue"], r["net_income_attributable"])
                for r in inc.iter_rows(named=True)
            }
            if rows:
                period = max(rows)
                if period.endswith("-12-31"):
                    ttm_rev, ttm_ni = _num(rows[period][0]), _num(rows[period][1])
                else:
                    yr = int(period[:4]) - 1
                    annual_key, prev_same_key = f"{yr}-12-31", f"{yr}-{period[5:]}"
                    if annual_key in rows and prev_same_key in rows:
                        ttm_rev = _ttm_component(rows[period][0], rows[annual_key][0], rows[prev_same_key][0])
                        ttm_ni = _ttm_component(rows[period][1], rows[annual_key][1], rows[prev_same_key][1])
        except Exception as exc:  # noqa: BLE001
            logger.warning("计算 TTM 失败 %s: %s", symbol, exc)
    out["valuation_period"] = period
    # TTM 经营现金流: 与 TTM 营收同一期间口径(本期累计 + 上年年报 - 上年同期累计),
    # 不能用「同报告期累计经营现金流 ÷ TTM 营收」这种跨期分子分母混算。
    ttm_ocf = None
    met_path = data_dir / "financials" / "metrics" / "part.parquet"
    if met_path.is_file():
        try:
            met = pl.read_parquet(
                met_path, columns=["symbol", "period_end", "announce_date", "net_operating_cash_flow"],
            )
            met = met.filter(
                (pl.col("symbol") == symbol)
                & (pl.col("announce_date").cast(pl.Utf8).str.slice(0, 10) < as_of.isoformat())
            ).sort("period_end").unique(subset=["period_end"], keep="last")
            cash = {str(r["period_end"])[:10]: r["net_operating_cash_flow"]
                    for r in met.iter_rows(named=True)}
            if cash and period:
                if period.endswith("-12-31"):
                    ttm_ocf = _num(cash.get(period))
                else:
                    yr = int(period[:4]) - 1
                    annual_key, prev_same_key = f"{yr}-12-31", f"{yr}-{period[5:]}"
                    if annual_key in cash and prev_same_key in cash:
                        ttm_ocf = _ttm_component(cash.get(period), cash.get(annual_key),
                                                 cash.get(prev_same_key))
        except Exception as exc:  # noqa: BLE001
            logger.warning("计算 TTM 经营现金流失败 %s: %s", symbol, exc)
    if ttm_ocf is not None:
        out["ttm_ocf_yi"] = round(ttm_ocf / 1e8, 2)
        if ttm_rev is not None and ttm_rev > 0:
            out["ttm_ocf_to_rev_pct"] = round(ttm_ocf / ttm_rev * 100, 2)
    if ttm_rev is not None:
        out["ttm_revenue_yi"] = round(ttm_rev / 1e8, 2)
    if ttm_ni is not None:
        out["ttm_net_income_yi"] = round(ttm_ni / 1e8, 2)

    equity = None
    bs_path = data_dir / "financials" / "balance_sheet" / "part.parquet"
    if bs_path.is_file():
        try:
            bs = pl.read_parquet(
                bs_path, columns=["symbol", "period_end", "announce_date", "equity_attributable", "total_equity"],
            )
            bs = bs.filter(
                (pl.col("symbol") == symbol)
                & (pl.col("announce_date").cast(pl.Utf8).str.slice(0, 10) < as_of.isoformat())
            ).sort("period_end").unique(subset=["period_end"], keep="last")
            if bs.height:
                last = bs.row(-1, named=True)
                equity = _num(last.get("equity_attributable"))
                if equity is None:
                    equity = _num(last.get("total_equity"))
                if not out["valuation_period"]:
                    out["valuation_period"] = str(last.get("period_end"))[:10]
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取净资产失败 %s: %s", symbol, exc)
    if equity is not None and equity > 0:
        out["equity_yi"] = round(equity / 1e8, 2)
        out["pb"] = round(cap_yi / (equity / 1e8), 2)

    if ttm_ni is not None and ttm_ni > 0:
        out["pe_ttm"] = round(cap_yi / (ttm_ni / 1e8), 1)
    notes = []
    if ttm_ni is None:
        notes.append("TTM归母净利数据不足")
    elif ttm_ni <= 0:
        notes.append("TTM净利润为负, PE不适用")
    if out["pb"] is None:
        notes.append("PB数据不足")
    out["valuation_note"] = "; ".join(notes) if notes else "可计算(按最新已披露财报滚动TTM, 非实时一致预期)"
    return out


def _capital_flow_facts(
    data_dir: Path, symbol: str, as_of: date, amount_yi: float | None,
) -> dict[str, Any]:
    """近10个交易日主力资金净流入: 当日/5日/10日合计与连续方向。"""
    out: dict[str, Any] = {
        "flow_latest_date": None, "main_net_inflow_yi": None, "main_flow_5d_yi": None,
        "main_flow_10d_yi": None, "main_flow_ratio_pct": None,
        "main_flow_streak": None, "main_flow_days": 0,
    }
    base = data_dir / "capital_flow"
    if not base.is_dir():
        return out
    days: list[tuple[date, Path]] = []
    for p in base.iterdir():
        if not p.is_dir():
            continue
        try:
            d = date.fromisoformat(p.name.removeprefix("date="))
        except ValueError:
            continue
        part = p / "part.parquet"
        if d <= as_of and part.is_file():
            days.append((d, part))
    days.sort()
    days = days[-10:]
    if not days:
        return out
    vals: list[tuple[date, float]] = []
    for d, part in days:
        try:
            df = pl.read_parquet(part, columns=["symbol", "main_net_inflow"]).filter(
                pl.col("symbol") == symbol
            )
        except Exception:  # noqa: BLE001 — 单日损坏跳过
            continue
        if df.height:
            v = _num(df["main_net_inflow"][0])
            if v is not None:
                vals.append((d, v))
    if not vals:
        return out
    latest_d, latest_v = vals[-1]
    out["flow_latest_date"] = str(latest_d)
    out["main_flow_days"] = len(vals)
    out["main_net_inflow_yi"] = round(latest_v / 1e8, 2)
    out["main_flow_5d_yi"] = round(sum(v for _, v in vals[-5:]) / 1e8, 2)
    out["main_flow_10d_yi"] = round(sum(v for _, v in vals) / 1e8, 2)
    if amount_yi and amount_yi > 0 and latest_d == as_of:
        out["main_flow_ratio_pct"] = round((latest_v / 1e8) / amount_yi * 100, 2)
    streak = 0
    if latest_v > 0:
        for _, v in reversed(vals):
            if v > 0:
                streak += 1
            else:
                break
    elif latest_v < 0:
        for _, v in reversed(vals):
            if v < 0:
                streak -= 1
            else:
                break
    out["main_flow_streak"] = streak
    return out


def _rating_facts(
    data_dir: Path, symbol: str, as_of: date, raw_close: float | None,
) -> dict[str, Any]:
    """近180日机构评级统计(东财研报评级表, 按发布日<评估日过滤)。"""
    out: dict[str, Any] = {
        "rating_count": 0, "rating_org_count": 0, "rating_buy_count": 0,
        "rating_add_count": 0, "rating_latest_date": None, "rating_latest_name": None,
        "rating_latest_org": None, "rating_target_avg": None,
        "rating_target_upside": None, "rating_recent": [],
    }
    base = data_dir / "ratings"
    if not base.is_dir():
        return out
    paths = sorted(base.glob("date=*/part.parquet"))
    if not paths:
        return out
    try:
        df = pl.read_parquet([str(p) for p in paths])
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取机构评级失败: %s", exc)
        return out
    if "publish_date" not in df.columns or df.height == 0:
        return out
    start = as_of - timedelta(days=180)
    df = df.with_columns(pl.col("publish_date").cast(pl.Utf8).str.slice(0, 10).alias("_pd"))
    df = df.filter(
        (pl.col("symbol") == symbol)
        & (pl.col("_pd") <= as_of.isoformat())
        & (pl.col("_pd") >= start.isoformat())
    ).sort("_pd", descending=True)
    if df.height == 0:
        return out
    out["rating_count"] = df.height
    out["rating_org_count"] = df["org_sname"].drop_nulls().n_unique()
    names = df["rating_name"].drop_nulls().to_list()
    out["rating_buy_count"] = sum(1 for n in names if "买入" in str(n))
    out["rating_add_count"] = sum(1 for n in names if "增持" in str(n))
    first = df.row(0, named=True)
    out["rating_latest_date"] = first.get("_pd")
    out["rating_latest_name"] = first.get("rating_name")
    out["rating_latest_org"] = first.get("org_sname")
    targets = [t for t in df["target_price"].to_list() if t is not None and t == t and t > 0]
    if targets:
        avg = sum(targets) / len(targets)
        out["rating_target_avg"] = round(avg, 2)
        if raw_close:
            out["rating_target_upside"] = round(avg / raw_close - 1, 4)
    recent: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    for r in df.iter_rows(named=True):
        key = (r.get("_pd"), r.get("org_sname"), r.get("rating_name"))
        if key in seen:
            continue
        seen.add(key)
        recent.append({
            "date": r.get("_pd"), "org": r.get("org_sname"),
            "rating": r.get("rating_name"), "target_price": _num(r.get("target_price")),
        })
        if len(recent) >= 5:
            break
    out["rating_recent"] = recent
    return out


def _event_risk_facts(data_dir: Path, symbol: str, as_of: date) -> dict[str, Any]:
    """近60日风险公告窗口 + 未来90日限售解禁。"""
    out: dict[str, Any] = {
        "f10_risks": [], "unlock_next": [], "unlock_count_90d": 0,
        "unlock_ratio_90d_pct": None,
    }
    risk_path = data_dir / "events" / "f10_risk" / "part.parquet"
    if risk_path.is_file():
        try:
            df = pl.read_parquet(risk_path).filter(
                (pl.col("symbol") == symbol)
                & (pl.col("announce_date") <= as_of)
                & (pl.col("plan_end") >= as_of)
            ).sort("announce_date", descending=True).head(8)
            out["f10_risks"] = [
                {"date": str(r["announce_date"])[:10], "type": r["risk_type"], "title": r["title"]}
                for r in df.iter_rows(named=True)
            ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取风险公告失败 %s: %s", symbol, exc)
    unlock_path = data_dir / "events" / "share_unlock" / "part.parquet"
    if unlock_path.is_file():
        try:
            horizon = as_of + timedelta(days=90)
            u = pl.read_parquet(unlock_path).filter(
                (pl.col("symbol") == symbol)
                & (pl.col("free_date") >= as_of)
                & (pl.col("free_date") <= horizon)
            ).sort("free_date")
            if u.height:
                out["unlock_count_90d"] = u.height
                events, ratios = [], []
                for r in u.iter_rows(named=True):
                    # free_ratio_pct 为数据源给出的解禁比例(小数, 0.19=19%); 股数字段单位不统一, 不展示
                    ratio = _num(r.get("free_ratio_pct"))
                    events.append({
                        "free_date": str(r["free_date"])[:10],
                        "ratio_pct": round(ratio * 100, 2) if ratio is not None else None,
                    })
                    if ratio is not None:
                        ratios.append(ratio)
                out["unlock_next"] = events[:5]
                out["unlock_ratio_90d_pct"] = round(sum(ratios) * 100, 2) if ratios else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取解禁事件失败 %s: %s", symbol, exc)
    return out


def enrich_detail_facts(data_dir: Path, fact: dict[str, Any], as_of: date) -> dict[str, Any]:
    """单股深度分析前补齐估值/资金流/机构评级/风险事项。

    只在 /analyze 生成单股分析时调用, 不进入批量排序, 避免拖慢横截面评分;
    全部字段基于本地表, 缺失保持 None, 提示词要求写"数据不足"。
    """
    out = dict(fact)
    sym = str(fact.get("symbol") or "")
    if not sym:
        return out
    raw_close = _num(fact.get("raw_close")) or _num(fact.get("close"))
    amount_yi = _num(fact.get("amount_yi"))
    try:
        out.update(_valuation_facts(data_dir, sym, as_of, raw_close))
    except Exception as exc:  # noqa: BLE001 — 补齐失败不阻塞单股分析
        logger.warning("补齐估值字段失败 %s: %s", sym, exc)
    try:
        out.update(_capital_flow_facts(data_dir, sym, as_of, amount_yi))
    except Exception as exc:  # noqa: BLE001
        logger.warning("补齐资金流字段失败 %s: %s", sym, exc)
    try:
        out.update(_rating_facts(data_dir, sym, as_of, raw_close))
    except Exception as exc:  # noqa: BLE001
        logger.warning("补齐机构评级字段失败 %s: %s", sym, exc)
    try:
        out.update(_event_risk_facts(data_dir, sym, as_of))
        out["f10_risk_count"] = len(out.get("f10_risks") or [])
        # 事件覆盖三态与命中数量: 单股与批量同一口径(未覆盖=未知, 不是0)。
        out["risk_coverage"] = build_risk_coverage(
            _events_coverage(data_dir, as_of),
            reduce_n=int(out.get("n_active") or 0),
            unlock_n=int(out.get("unlock_count_90d") or 0),
            unlock_ratio=out.get("unlock_ratio_90d_pct"),
            f10_n=len(out.get("f10_risks") or []),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("补齐风险事件字段失败 %s: %s", sym, exc)
    # 标记已补齐扩展信息并重算完整度(核心评分 vs 扩展信息分开统计)。
    out["events_checked"] = True
    out["detail_enriched"] = True
    out["data_completeness"] = data_completeness(out)
    return out


def _trend_dir(cur: Any, prev: Any) -> str | None:
    c, p = _num(cur), _num(prev)
    if c is None or p is None or p == 0:
        return None
    if c > p * 1.001:
        return "上升"
    if c < p * 0.999:
        return "下降"
    return "走平"


def classify_trend(fact: dict[str, Any]) -> dict[str, str]:
    """系统确定性短/中/长三周期趋势判定, 单股分析须固定按这三行输出。

    避免模型只写"站上三条均线"这类笼统结论: 短周期看价格与MA5/MA25,
    中周期看MA25与MA60相对位置及MA60方向, 长周期看MA120方向与价格位置。
    """
    close = _num(fact.get("raw_close")) or _num(fact.get("close"))
    ma5 = _num(fact.get("ma5_price"))
    ma25 = _num(fact.get("ma25_price"))
    ma60 = _num(fact.get("ma60_price"))
    ma120 = _num(fact.get("ma120_price"))
    ma25_dir = fact.get("ma25_trend")
    ma60_dir = fact.get("ma60_trend")
    ma120_dir = fact.get("ma120_trend")

    if close is None or ma25 is None:
        short = "数据不足"
    elif close <= ma25:
        short = "偏弱(未站上MA25)"
    elif ma5 is None:
        short = "震荡偏强(站上MA25, MA5数据不足)"
    elif close > ma5:
        # 必须同时站上 MA5 与 MA25 才能称偏强: 收盘在 MA5 下方不能写"站上MA5"。
        short = "偏强(站上MA5与MA25)"
    else:
        short = "震荡偏强(站上MA25, 暂未站上MA5)"

    if ma25 is None or ma60 is None or close is None:
        mid = "数据不足"
    elif ma25 > ma60 and ma60_dir == "上升":
        mid = "多头(MA25在MA60上方且MA60向上)"
    elif close > ma60 and ma25 <= ma60:
        mid = "震荡偏强(站上MA60但MA25仍低于MA60, 尚未完全转强)"
    elif close > ma60:
        mid = "偏强(站上MA60, MA25已在MA60上方)"
    else:
        mid = "偏弱(未站上MA60)"

    if ma120 is None or ma120_dir is None or close is None:
        long = "数据不足"
    else:
        pos = "股价在MA120上方" if close > ma120 else "股价在MA120下方"
        # 长期趋势: MA120下行只表示长期尚未转强, 不等同结构恶化。
        long = (f"长期尚未转强(MA120下降, {pos})" if ma120_dir == "下降"
                else f"MA120{ma120_dir}, {pos}")

    return {"short": short, "mid": mid, "long": long}


def classify_liquidity(fact: dict[str, Any]) -> dict[str, str]:
    """系统流动性判定: 以20日均额为主, 结合5日均额连续性与流通市值。

    只看5日换手率低就判流动性差会误伤大盘低换手股, 因此统一由本函数给出
    档位与依据, 供批量评分提示与单股分析引用。
    """
    amt20 = _num(fact.get("amount20_yi"))
    amt5 = _num(fact.get("amount5_yi"))
    amt = _num(fact.get("amount_yi"))
    turn5 = _num(fact.get("turnover5"))
    cap = _num(fact.get("float_cap_yi"))
    if amt20 is None:
        return {"level": "数据不足", "note": "20日均额缺失, 无法判定流动性"}
    cont = (amt5 / amt20) if (amt5 is not None and amt20 > 0) else None
    if amt20 < 0.5 or (cap is not None and cap < 30 and amt20 < 0.3):
        level = "偏低"
    elif amt20 >= 2.0 or (cont is not None and cont >= 0.9 and amt20 >= 1.0):
        level = "充足"
    else:
        level = "一般"
    bits = [f"20日均额{amt20:.2f}亿"]
    if amt is not None:
        bits.append(f"当日{amt:.2f}亿")
    if cont is not None:
        bits.append(f"5日均额/20日均额{cont:.2f}")
    if turn5 is not None:
        bits.append(f"5日换手{turn5:.2f}%")
    if cap is not None:
        bits.append(f"流通市值{cap:.0f}亿")
    return {"level": level, "note": ", ".join(bits)}


def _mid_long_trend_improved(fact: dict[str, Any]) -> bool:
    """中长期趋势改善是否已确认 — 由系统规则确定性判定。

    与"结构是否恶化"区分: MA120 下行只表示长期趋势尚未转强, 不等于当前结构正在恶化;
    但"中长期改善已确认"必须是可验证的: MA120 上升, 或 MA120 走平且 MA60 未下行、
    MA25 已站上 MA60。数据不足按未确认处理(不得判成熟)。
    """
    d120 = fact.get("ma120_trend")
    if d120 == "上升":
        return True
    if d120 != "走平":
        return False
    d60 = fact.get("ma60_trend")
    if d60 == "下降":
        return False
    ma25 = _num(fact.get("ma25_price"))
    ma60 = _num(fact.get("ma60_price"))
    if ma25 is None or ma60 is None:
        return False
    if ma25 < ma60 * 0.995:
        return False
    return d60 in ("上升", "走平", None)


def _event_risk_batch(
    data_dir: Path, symbols: list[str], as_of: date,
) -> dict[str, dict[str, Any]]:
    """批量读取候选标的的未来90日解禁比例与近60日风险公告条数(供风险评分用)。"""
    out: dict[str, dict[str, Any]] = {}
    sym_set = set(symbols)
    if not sym_set:
        return out
    unlock_path = data_dir / "events" / "share_unlock" / "part.parquet"
    if unlock_path.is_file():
        try:
            horizon = as_of + timedelta(days=90)
            u = pl.read_parquet(unlock_path).filter(
                (pl.col("symbol").is_in(list(sym_set)))
                & (pl.col("free_date") >= as_of)
                & (pl.col("free_date") <= horizon)
            )
            for r in u.iter_rows(named=True):
                sym = str(r.get("symbol"))
                slot = out.setdefault(sym, {})
                slot["unlock_count_90d"] = int(slot.get("unlock_count_90d") or 0) + 1
                ratio = _num(r.get("free_ratio_pct"))
                if ratio is not None:
                    slot["unlock_ratio_90d_pct"] = round(
                        float(slot.get("unlock_ratio_90d_pct") or 0.0) + ratio * 100, 2
                    )
        except Exception as exc:  # noqa: BLE001 — 事件表异常不阻塞评分
            logger.warning("批量读取解禁事件失败: %s", exc)
    risk_path = data_dir / "events" / "f10_risk" / "part.parquet"
    if risk_path.is_file():
        try:
            df = pl.read_parquet(risk_path).filter(
                (pl.col("symbol").is_in(list(sym_set)))
                & (pl.col("announce_date") <= as_of)
                & (pl.col("plan_end") >= as_of)
            )
            counts = df.group_by("symbol").len()
            for r in counts.iter_rows(named=True):
                out.setdefault(str(r["symbol"]), {})["f10_risk_count"] = int(r["len"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("批量读取风险公告失败: %s", exc)
    return out


# 风险数据覆盖三态: 已覆盖无风险 / 已覆盖发现风险 / 未覆盖(未知, 不等于0)。
RISK_NONE = "none"
RISK_FOUND = "found"
RISK_UNKNOWN = "unknown"


def _meta_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _date_or_none(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _events_coverage(data_dir: Path, as_of: date) -> dict[str, Any]:
    """三类事件数据源在评估日是否已覆盖(有覆盖元信息且评估窗口落在覆盖范围内)。

    未覆盖 ≠ 无风险: 未覆盖时状态为 unknown, 评分按未知扣分, 提示词必须写"未覆盖",
    不得把未覆盖当成 0 项处理。
    """
    events = data_dir / "events"

    def _span(meta: dict[str, Any]) -> tuple[date | None, date | None]:
        start = _date_or_none(meta.get("coverage_start") or meta.get("start"))
        end = None
        for key in ("coverage_end", "end"):
            end = _date_or_none(meta.get(key))
            if end is not None:
                break
        return start, end

    out: dict[str, Any] = {}
    start, end = _span(_meta_json(events / "reduce_plan" / "meta.json"))
    out["reduce_plan"] = {
        "covered": bool(start and end and start <= as_of <= end),
        "coverage_start": str(start) if start else None,
        "coverage_end": str(end) if end else None,
    }
    start, end = _span(_meta_json(events / "share_unlock" / "meta.json"))
    horizon = as_of + timedelta(days=90)
    out["share_unlock"] = {
        "covered": bool(start and end and start <= as_of and horizon <= end),
        "coverage_start": str(start) if start else None,
        "coverage_end": str(end) if end else None,
        "horizon": str(horizon),
    }
    risk_meta = _meta_json(events / "f10_risk" / "meta.json")
    start, end = _span(risk_meta)
    win = int(risk_meta.get("risk_window_days") or 60)
    lookback = as_of - timedelta(days=win)
    out["f10_risk"] = {
        "covered": bool(start and end and start <= lookback and as_of <= end),
        "coverage_start": str(start) if start else None,
        "coverage_end": str(end) if end else None,
        "window_days": win,
    }
    return out


def build_risk_coverage(
    coverage: dict[str, Any], *,
    reduce_n: int = 0, unlock_n: int = 0, unlock_ratio: float | None = None,
    f10_n: int = 0,
) -> dict[str, Any]:
    """覆盖状态 + 命中数量 → 三态: none(已覆盖无风险)/found(发现)/unknown(未覆盖未知)。"""

    def _entry(key: str, count: int, **extra: Any) -> dict[str, Any]:
        meta = coverage.get(key) or {}
        covered = bool(meta.get("covered"))
        if count > 0:
            status = RISK_FOUND
        elif covered:
            status = RISK_NONE
        else:
            status = RISK_UNKNOWN
        return {
            "status": status,
            "covered": covered,
            "count": int(count),
            "coverage_start": meta.get("coverage_start"),
            "coverage_end": meta.get("coverage_end"),
            **extra,
        }

    return {
        "reduce_plan": _entry("reduce_plan", reduce_n),
        "share_unlock": _entry("share_unlock", unlock_n, ratio_pct=unlock_ratio),
        "f10_risk": _entry("f10_risk", f10_n),
    }


def risk_status_text(fact: dict[str, Any]) -> dict[str, str]:
    """三类风险数据的中文状态文案(批量/单股共用, 未覆盖不得写成0项)。"""
    cov = fact.get("risk_coverage") or {}
    labels = (("reduce_plan", "执行中减持"), ("share_unlock", "未来90日解禁"),
              ("f10_risk", "近60日风险公告"))
    out: dict[str, str] = {}
    for key, label in labels:
        info = cov.get(key) or {}
        st = info.get("status")
        cnt = int(info.get("count") or 0)
        if st == RISK_FOUND:
            if key == "share_unlock":
                ratio = info.get("ratio_pct")
                extra = f"（合计解禁比例{ratio:.1f}%）" if isinstance(ratio, (int, float)) else ""
                out[key] = f"{label}: 已覆盖，发现{cnt}笔{extra}"
            else:
                out[key] = f"{label}: 已覆盖，发现{cnt}项"
        elif st == RISK_NONE:
            out[key] = f"{label}: 已覆盖，0项"
        else:
            out[key] = f"{label}: 未覆盖(数据未知，不得当作0)"
    return out


def compute_score_breakdown(fact: dict[str, Any]) -> dict[str, Any]:
    """波段交易机会评分 v6 — 确定性逐项扣分, 对应当前入场机会而非长期质量。

    满分 100, 五维(面向 10~30 个交易日中短波段, 平台放量突破优先、两种路径都支持):
    - trend_structure 25: MA25/MA60/MA120 方向与排列、周线趋势、突破确认、信号有效;
    - entry_position 25: 距MA25偏离分档(-1%~+3% 优先, +5%以上原则上不追, +8%以上位置分≤4),
      跌破MA60/MA25下行/短期涨幅过大/有效突破独立判断;
    - volume_price 15: 当日额/20日均额、5日/20日均额连续性、量价配合、换手、突破日量能;
    - rr_space 20: 盈亏比(≥1.5:1 硬门槛, 优先2:1)、止损距离、第一目标空间、60日波段空间;
    - fundamental_risk 15: 成长3/盈利2/现金流质量2/财务安全2 + 波动与事件风险6(三态覆盖)。

    每个分数从满分出发按具体扣分项相加, 输出 score/max/basis/items/subs,
    总分 = 五维分项之和; 规则阈值是初始参数, 后续用历史跟踪数据验证校准。
    硬性买入门槛与档位由 compute_buy_decision 单独判定, 不满足门槛时高分也不能列为可买入候选。
    """
    dims = dict(SCORE_MAX)
    close = _num(fact.get("raw_close")) or _num(fact.get("close"))
    ma5 = _num(fact.get("ma5_price"))
    ma25 = _num(fact.get("ma25_price"))
    ma60 = _num(fact.get("ma60_price"))
    ma120 = _num(fact.get("ma120_price"))
    ma25_bias = _num(fact.get("ma25_bias"))
    if ma25_bias is None and close is not None and ma25:
        ma25_bias = close / ma25 - 1
    above60 = fact.get("above_ma60")
    d25 = fact.get("ma25_trend")
    d60 = fact.get("ma60_trend")
    d120 = fact.get("ma120_trend")
    ret20 = _num(fact.get("ret20"))
    w_trend = fact.get("weekly_trend")
    w_close = _num(fact.get("weekly_close"))
    w_ma20 = _num(fact.get("weekly_ma20"))

    # ── 趋势结构 25 ──────────────────────────────────────────────
    t_items: list[dict[str, Any]] = []
    if close is None:
        t_items.append({"item": "收盘价数据缺失", "delta": -5, "detail": "无法判断趋势结构"})
    if ma25 is None:
        t_items.append({"item": "MA25数据缺失", "delta": -3, "detail": "缺少短期均线"})
    if ma60 is None:
        t_items.append({"item": "MA60数据缺失", "delta": -3, "detail": "缺少中期均线"})
    if ma120 is None or d120 is None:
        t_items.append({"item": "MA120数据缺失", "delta": -2, "detail": "无法判断长期趋势"})
    if close is not None and ma25 is not None and close < ma25:
        t_items.append({"item": "收盘跌破MA25", "delta": -5,
                        "detail": f"收盘{close:.2f}低于MA25 {ma25:.2f}"})
    if above60 is False:
        t_items.append({"item": "收盘跌破MA60", "delta": -6,
                        "detail": "中期支撑失守, 波段前提被破坏"})
    if ma25 is not None and ma60 is not None and ma25 < ma60 * 0.995:
        t_items.append({"item": "MA25低于MA60", "delta": -3,
                        "detail": "中期均线尚未多头排列"})
    if ma60 is not None and ma120 is not None and ma60 < ma120 * 0.995:
        t_items.append({"item": "MA60低于MA120", "delta": -2,
                        "detail": "中期均线尚未站上长期均线"})
    if d25 == "下降":
        t_items.append({"item": "MA25下行", "delta": -3, "detail": "短期均线走弱"})
    if d60 == "下降":
        t_items.append({"item": "MA60下行", "delta": -3, "detail": "中期均线走弱"})
    if d120 == "下降":
        t_items.append({"item": "MA120下行", "delta": -3,
                        "detail": "长期趋势尚未转强(不等同结构恶化)"})
    elif d120 == "走平":
        t_items.append({"item": "MA120走平", "delta": -1, "detail": "长期趋势尚未确认向上"})
    # 周线趋势: 波段前提是不明显处于下降趋势; 数据不足时不臆测也不扣分。
    if w_trend == "下降":
        t_items.append({"item": "周线趋势下降", "delta": -4,
                        "detail": "周MA20仍向下, 不符合波段交易前提"})
    elif w_trend == "走平":
        t_items.append({"item": "周线趋势走平", "delta": -1, "detail": "周线尚未确认向上"})
    if w_close is not None and w_ma20 is not None and w_close < w_ma20:
        t_items.append({"item": "周线收盘低于周MA20", "delta": -2,
                        "detail": f"周收盘{w_close:.2f}低于周MA20 {w_ma20:.2f}"})
    if ret20 is not None and ret20 > 0.30:
        t_items.append({"item": "20日涨幅过大", "delta": -3,
                        "detail": f"近20日涨幅{ret20 * 100:.1f}%"})
    if fact.get("sig_valid") is False:
        t_items.append({"item": "策略信号已失效", "delta": -3, "detail": "原始信号失效"})
    # 突破确认状态: 当前突破入场成立是加分背景(不扣), 未确认的突破按程度扣分。
    try:
        opp_chk = compute_opportunity(fact).get("checks") or {}
    except Exception:  # noqa: BLE001 — 仅用于读取当前突破状态, 失败不阻塞评分
        opp_chk = {}
    if opp_chk.get("current_breakout_entry_ready") is not True:
        if fact.get("breakout_status") == "突破失败":
            t_items.append({"item": "突破失败", "delta": -4, "detail": "突破后收盘跌回突破位下方"})
        elif fact.get("breakout_status") in ("初步突破", "临界观察"):
            t_items.append({"item": "突破尚未确认", "delta": -2,
                            "detail": f"当前状态为{fact.get('breakout_status')}, 需继续确认"})
        elif opp_chk.get("current_volume_price_breakout_ready") is True:
            t_items.append({"item": "突破尚未次日确认", "delta": -1,
                            "detail": "当前量价突破已现但未完成次日确认"})
    trend_basis = (
        f"收盘{_f(close)} / MA5 {_f(ma5)} / MA25 {_f(ma25)} / MA60 {_f(ma60)} / MA120 {_f(ma120)}; "
        f"MA25/MA60/MA120趋势 {d25 or '-'}/{d60 or '-'}/{d120 or '-'}; "
        f"周线趋势 {w_trend or '数据不足'}; 突破状态 {fact.get('breakout_status') or '-'}; "
        f"信号{'有效' if fact.get('sig_valid') is True else ('已失效' if fact.get('sig_valid') is False else '未知')}"
    )

    # ── 买入位置 25 ──────────────────────────────────────────────
    p_items: list[dict[str, Any]] = []
    band_delta: int | None = None
    if close is None or ma25 is None or ma25_bias is None:
        p_items.append({"item": "位置数据缺失", "delta": -8, "detail": "缺少收盘价或MA25, 无法判断买入位置"})
    else:
        if ma25_bias > 0.12:
            band_delta = -23
            p_items.append({"item": "偏离MA25超过12%", "delta": band_delta,
                            "detail": f"距MA25 {ma25_bias * 100:.2f}%, 远离合理入场区"})
        elif ma25_bias > 0.08:
            band_delta = -21
            p_items.append({"item": "偏离MA25超过8%", "delta": band_delta,
                            "detail": f"距MA25 {ma25_bias * 100:.2f}%, 禁止作为当前买入候选"})
        elif ma25_bias > 0.05:
            band_delta = -15
            p_items.append({"item": "偏离MA25超过5%", "delta": band_delta,
                            "detail": f"距MA25 {ma25_bias * 100:.2f}%, 原则上不追"})
        elif ma25_bias > 0.03:
            band_delta = -7
            p_items.append({"item": "偏离MA25偏大", "delta": band_delta,
                            "detail": f"距MA25 {ma25_bias * 100:.2f}%, 追高风险增加"})
        elif ma25_bias >= -0.01:
            band_delta = -1
            p_items.append({"item": "位置略偏离理想区", "delta": band_delta,
                            "detail": f"距MA25 {ma25_bias * 100:.2f}%(-1%~+3%为优先区)"})
        elif ma25_bias >= -0.03:
            band_delta = -6
            p_items.append({"item": "略低于MA25", "delta": band_delta,
                            "detail": f"距MA25 {ma25_bias * 100:.2f}%, 需确认支撑有效"})
        elif ma25_bias >= -0.06:
            band_delta = -12
            p_items.append({"item": "跌破MA25待确认", "delta": band_delta,
                            "detail": f"距MA25 {ma25_bias * 100:.2f}%, 需确认企稳"})
        else:
            band_delta = -18
            p_items.append({"item": "明显低于MA25", "delta": band_delta,
                            "detail": f"距MA25 {ma25_bias * 100:.2f}%, 趋势转弱"})
        # 平台放量突破独立判断: 有效突破且站稳时, +5%~+8% 不机械按追高否决(>8%仍受低分约束)。
        if (opp_chk.get("current_breakout_entry_ready") is True
                and band_delta is not None and band_delta <= -15
                and 0.05 < ma25_bias <= 0.08):
            p_items[-1]["delta"] = -12
            p_items[-1]["detail"] += "; 有效放量突破可按突破入场独立判断, 不机械否决"
    if above60 is False:
        p_items.append({"item": "收盘跌破MA60", "delta": -5,
                        "detail": "关键支撑失守, 距MA25再近也不代表位置安全"})
    if ma25_bias is not None and ma25_bias < 0 and d25 == "下降":
        p_items.append({"item": "MA25下行且股价在其下方", "delta": -2,
                        "detail": "均线支撑无效, 位置分不得因接近MA25而提高"})
    if ret20 is not None:
        if ret20 > 0.30:
            p_items.append({"item": "20日涨幅过大追高风险", "delta": -3,
                            "detail": f"20日涨幅 {ret20 * 100:.1f}%"})
        elif ret20 > 0.20:
            p_items.append({"item": "20日涨幅偏大", "delta": -1,
                            "detail": f"20日涨幅 {ret20 * 100:.1f}%"})
    pos_basis = (
        f"收盘{_f(close)} / MA25 {_f(ma25)} / MA60 {_f(ma60)}; 距MA25 {_pct(ma25_bias)}%; "
        f"20日涨幅 {_pct(ret20)}%; 有效突破入场={'成立' if opp_chk.get('current_breakout_entry_ready') is True else '未成立'}; "
        f"优先区 -1%~+3%, 超过+5%原则上不追, 超过+8%位置分≤4"
    )

    # ── 量价配合 15 ──────────────────────────────────────────────
    v_items: list[dict[str, Any]] = []
    amt = _num(fact.get("amount_yi"))
    amt20 = _num(fact.get("amount20_yi"))
    amt5 = _num(fact.get("amount5_yi"))
    ret1 = _num(fact.get("ret1"))
    turnover5 = _num(fact.get("turnover5"))
    amt_ratio = _num(fact.get("amount_ratio_20d"))
    if amt_ratio is None:
        amt_ratio = (amt / amt20) if (amt is not None and amt20 and amt20 > 0) else None
    cont = (amt5 / amt20) if (amt5 is not None and amt20 and amt20 > 0) else None
    if amt_ratio is None:
        v_items.append({"item": "成交额数据缺失", "delta": -2,
                        "detail": "当日成交额或20日均额缺失"})
    else:
        if amt_ratio < 0.8:
            v_items.append({"item": "明显缩量", "delta": -4,
                            "detail": f"当日额/20日均额 {amt_ratio:.2f}倍"})
        elif amt_ratio < 1.0:
            v_items.append({"item": "缩量", "delta": -2,
                            "detail": f"当日额/20日均额 {amt_ratio:.2f}倍"})
        elif amt_ratio < VOLUME_CONFIRM_RATIO:
            v_items.append({"item": "量能一般", "delta": -1,
                            "detail": f"当日额/20日均额 {amt_ratio:.2f}倍, 未达1.3倍"})
    if cont is not None:
        if cont < 0.7:
            v_items.append({"item": "活跃度明显下降", "delta": -2,
                            "detail": f"5日均额/20日均额 {cont:.2f}"})
        elif cont < 0.9:
            v_items.append({"item": "活跃度下降", "delta": -1,
                            "detail": f"5日均额/20日均额 {cont:.2f}"})
    if ret1 is not None and amt_ratio is not None:
        if ret1 > 0 and amt_ratio < 1.0:
            v_items.append({"item": "缩量上涨", "delta": -2,
                            "detail": "股价上涨但成交额低于20日均额(量价背离)"})
        elif ret1 < 0 and amt_ratio >= 1.5:
            v_items.append({"item": "放量下跌", "delta": -2,
                            "detail": f"下跌且当日额/20日均额 {amt_ratio:.2f}倍"})
    if turnover5 is not None:
        if turnover5 > 15:
            v_items.append({"item": "换手过热", "delta": -1,
                            "detail": f"5日换手 {turnover5:.2f}%"})
        elif turnover5 < 0.8:
            v_items.append({"item": "换手过低", "delta": -1,
                            "detail": f"5日换手 {turnover5:.2f}%"})
    else:
        v_items.append({"item": "换手率数据缺失", "delta": -1, "detail": "5日换手缺失"})
    if fact.get("breakout_volume_ok") is False and fact.get("breakout_status") in (
        "初步突破", "临界观察", "突破确认"
    ):
        v_items.append({"item": "突破日量能不足", "delta": -2,
                        "detail": "触发日成交额未达20日均额1.3倍"})
    vp_basis = (
        f"当日额/20日均额 {f'{amt_ratio:.2f}' if amt_ratio is not None else '-'}倍; "
        f"5日/20日均额 {f'{cont:.2f}' if cont is not None else '-'}; "
        f"当日涨跌 {_pct(ret1)}%; 5日换手 {_f(turnover5)}%"
    )

    # ── 盈亏比与空间 20: 盈亏比与止损12 + 波段空间8 ──────────────
    levels = compute_trade_levels(fact)
    rr = _num(levels.get("rr"))
    rr_status = str(levels.get("status") or "")
    support1 = _num(levels.get("support1"))
    target1 = _num(levels.get("target1"))
    rr_sub: dict[str, Any] = {"label": "盈亏比与止损距离", "max": 12, "items": []}
    sp_sub: dict[str, Any] = {"label": "波段空间", "max": 8, "items": []}

    def _rritem(item: str, delta: int, detail: str) -> None:
        rr_sub["items"].append({"item": item, "delta": delta, "detail": detail})

    def _spitem(item: str, delta: int, detail: str) -> None:
        sp_sub["items"].append({"item": item, "delta": delta, "detail": detail})

    if rr is None:
        if rr_status == "上方无压力位":
            pass  # 突破后创新高: 上方无压力位, 不阻塞
        else:
            _rritem("盈亏比数据不足", -5, "缺少第一防守位或第一目标位, 无法量化盈亏比")
    else:
        if rr < 0.5:
            _rritem("盈亏比严重不足", -11, f"盈亏比 {rr:.2f}:1")
        elif rr < 1.0:
            _rritem("盈亏比不足", -9, f"盈亏比 {rr:.2f}:1, 低于{RR_MIN:g}:1门槛")
        elif rr < RR_MIN:
            _rritem("盈亏比不足", -6, f"盈亏比 {rr:.2f}:1, 低于{RR_MIN:g}:1门槛")
        elif rr < RR_PREFERRED:
            _rritem("盈亏比达标但未达优先档", -2,
                    f"盈亏比 {rr:.2f}:1, 达标但低于优先{RR_PREFERRED:g}:1")
    if close is not None and support1 is not None and close > 0:
        stop_dist = (close - support1) / close
        if stop_dist > 0.10:
            _rritem("止损距离过远", -2, f"距第一防守位 {stop_dist * 100:.1f}% (>10%)")
        elif stop_dist > 0.06:
            _rritem("止损距离偏大", -1, f"距第一防守位 {stop_dist * 100:.1f}%")
    else:
        _rritem("第一防守位缺失", -1, "无法评估止损距离")
    if close is not None and target1 is not None and close > 0:
        upside = target1 / close - 1
        if upside < 0.03:
            _spitem("第一目标空间不足", -5, f"距第一目标位仅 {upside * 100:.1f}%")
        elif upside < 0.05:
            _spitem("第一目标空间偏小", -3, f"距第一目标位 {upside * 100:.1f}%")
        elif upside < 0.08:
            _spitem("第一目标空间一般", -1, f"距第一目标位 {upside * 100:.1f}%")
    elif rr_status == "上方无压力位":
        pass
    else:
        _spitem("第一目标位缺失", -2, "无法评估上方波段空间")
    hh60 = _num(fact.get("hh60_price"))
    if close is not None and hh60 is not None and close > 0:
        swing_60 = hh60 / close - 1
        if swing_60 >= 0:
            if swing_60 < 0.05:
                _spitem("距60日高空间不足", -3, f"距60日高仅 {swing_60 * 100:.1f}%")
            elif swing_60 < 0.10:
                _spitem("距60日高空间一般", -1, f"距60日高 {swing_60 * 100:.1f}%")
    rr_basis = (
        f"盈亏比 {f'{rr:.2f}' if rr is not None else '-'}:1(≥{RR_MIN:g}:1门槛, 优先{RR_PREFERRED:g}:1) / "
        f"第一防守位 {_f(support1)} / 第一目标位 {_f(target1)} / 距60日高 {_pct((hh60 / close - 1) if (hh60 and close) else None)}% / "
        f"计算状态 {rr_status or '-'}"
    )

    # ── 基本面与风险 15: 成长3/盈利2/质量2/安全2 + 波动与事件风险6 ──
    fr_subs: dict[str, dict[str, Any]] = {
        "growth": {"label": "成长能力", "max": 3, "items": []},
        "profitability": {"label": "盈利能力", "max": 2, "items": []},
        "quality": {"label": "现金流与盈利质量", "max": 2, "items": []},
        "safety": {"label": "财务安全性", "max": 2, "items": []},
        "risk_events": {"label": "波动与事件风险", "max": 6, "items": []},
    }

    def _fritem(sub: str, item: str, delta: int, detail: str) -> None:
        fr_subs[sub]["items"].append({"item": item, "delta": delta, "detail": detail})

    rev_yoy = _num(fact.get("revenue_yoy"))
    ni_yoy = _num(fact.get("net_income_yoy"))
    ded_yoy = _num(fact.get("deducted_yoy"))
    roe = _num(fact.get("roe"))
    gm = _num(fact.get("gross_margin"))
    nm = _num(fact.get("net_margin"))
    ocf_rev = _num(fact.get("ocf_to_rev"))
    ocf_status = str(fact.get("ocf_to_rev_status") or ("已核验" if ocf_rev is not None else "数据缺失"))
    deducted_ratio = _num(fact.get("deducted_ratio"))
    debt = _num(fact.get("debt_ratio"))
    if rev_yoy is None:
        _fritem("growth", "营收同比数据缺失", -1, "缺少营收增速")
    elif rev_yoy < 0:
        _fritem("growth", "营收同比下滑", -1, f"营收同比 {rev_yoy:.1f}%")
    elif rev_yoy < 5:
        _fritem("growth", "营收增速偏低", -1, f"营收同比 {rev_yoy:.1f}%")
    if ded_yoy is None:
        _fritem("growth", "扣非同比数据缺失", -1, "缺少扣非增速")
    elif ded_yoy < 0:
        _fritem("growth", "扣非净利下滑", -2, f"扣非同比 {ded_yoy:.1f}%")
    elif ded_yoy < 10:
        _fritem("growth", "扣非增速偏低", -1, f"扣非同比 {ded_yoy:.1f}%")
    if rev_yoy is not None and rev_yoy > 0 and ni_yoy is not None and ni_yoy < 0:
        _fritem("growth", "增收不增利", -1, f"营收+{rev_yoy:.1f}%但归母净利{ni_yoy:.1f}%")
    if (rev_yoy is not None and ded_yoy is not None and rev_yoy > 0 and ded_yoy > 0
            and rev_yoy - ded_yoy >= 10):
        _fritem("growth", "扣非增速明显落后营收", -1,
                f"营收同比+{rev_yoy:.1f}%但扣非仅+{ded_yoy:.1f}%")
    if roe is None:
        _fritem("profitability", "ROE数据缺失", -1, "缺少ROE")
    elif roe < 5:
        _fritem("profitability", "ROE偏低", -2, f"ROE {roe:.1f}%")
    elif roe < 8:
        _fritem("profitability", "ROE一般", -1, f"ROE {roe:.1f}%")
    if gm is None:
        _fritem("profitability", "毛利率数据缺失", -1, "缺少毛利率")
    elif gm < 15:
        _fritem("profitability", "毛利率偏低", -1, f"毛利率 {gm:.1f}%")
    if nm is not None and nm < 0:
        _fritem("profitability", "净利率为负", -2, f"净利率 {nm:.1f}%")
    elif nm is not None and nm < 5:
        _fritem("profitability", "净利率偏低", -1, f"净利率 {nm:.1f}%")
    if ocf_status.startswith("口径待确认"):
        _fritem("quality", "现金流/营收口径待确认", 0, f"{ocf_status}; 该字段不参与评分")
    elif ocf_rev is None:
        _fritem("quality", "现金流占比数据缺失", -1, "现金流/营收缺失")
    elif ocf_rev < 0:
        _fritem("quality", "经营现金流为负", -2, f"现金流/营收 {ocf_rev:.1f}%")
    elif ocf_rev < 5:
        _fritem("quality", "现金流覆盖偏弱", -1, f"现金流/营收 {ocf_rev:.1f}%")
    if deducted_ratio is not None and deducted_ratio < 80:
        _fritem("quality", "扣非占归母净利偏低", -1, f"扣非/归母 {deducted_ratio:.1f}%")
    if debt is None:
        _fritem("safety", "负债率数据缺失", -1, "无法评估财务安全性")
    elif debt > 70:
        _fritem("safety", "负债率偏高", -2, f"负债率 {debt:.1f}%")
    elif debt > 60:
        _fritem("safety", "负债率偏高", -2, f"负债率 {debt:.1f}%")
    elif debt > 50:
        _fritem("safety", "负债率偏高", -1, f"负债率 {debt:.1f}%")
    # 波动与事件风险 6: 公告/减持/解禁按三态覆盖处理, 未覆盖按未知扣分(不当作0风险)。
    vola = _num(fact.get("vola20"))
    if vola is None:
        _fritem("risk_events", "波动率数据缺失", -1, "无法评估波动风险")
    elif vola > 0.045:
        _fritem("risk_events", "波动率偏高", -2, f"20日波动 {vola * 100:.2f}%")
    elif vola > 0.03:
        _fritem("risk_events", "波动率偏高", -1, f"20日波动 {vola * 100:.2f}%")
    liq_level = fact.get("liquidity")
    if not liq_level:
        liq_level = classify_liquidity(fact)["level"]
    if liq_level == "偏低":
        _fritem("risk_events", "流动性偏低", -1, "20日均额偏低")
    n_active = int(fact.get("n_active") or 0)
    unlock_ratio = _num(fact.get("unlock_ratio_90d_pct"))
    risk_count = len(fact.get("f10_risks") or []) or int(fact.get("f10_risk_count") or 0)
    if n_active > 0:
        _fritem("risk_events", "在执行减持计划", -2, f"执行中减持 {n_active} 项")
    if unlock_ratio is not None:
        if unlock_ratio >= 10:
            _fritem("risk_events", "限售解禁压力", -2, f"未来90日解禁比例 {unlock_ratio:.1f}%")
        elif unlock_ratio >= 5:
            _fritem("risk_events", "限售解禁压力", -1, f"未来90日解禁比例 {unlock_ratio:.1f}%")
    if risk_count > 0:
        _fritem("risk_events", "近60日风险公告", -2, f"风险公告 {risk_count} 条")
    risk_cov = fact.get("risk_coverage")
    if isinstance(risk_cov, dict):
        for cov_key, cov_label, penalty in (
            ("reduce_plan", "减持数据未覆盖", -1),
            ("share_unlock", "解禁数据未覆盖", -1),
            ("f10_risk", "风险公告数据未覆盖", -1),
        ):
            if (risk_cov.get(cov_key) or {}).get("status") == RISK_UNKNOWN:
                _fritem("risk_events", cov_label, penalty,
                        "数据源未覆盖评估窗口, 按未知处理(不视为0风险)")
    fr_basis = (
        f"营收同比 {_f(rev_yoy, 1)}% / 归母同比 {_f(ni_yoy, 1)}% / 扣非同比 {_f(ded_yoy, 1)}%; "
        f"ROE {_f(roe, 1)}% / 毛利率 {_f(gm, 1)}% / 净利率 {_f(nm, 1)}%; "
        f"现金流/营收 {_f(ocf_rev, 1)}%({ocf_status}); 扣非/归母 {_f(deducted_ratio, 1)}%; "
        f"负债率 {_f(debt, 1)}%; 20日波动 {_pct(vola)}%; 流动性 {liq_level or '-'}; "
        f"减持 {n_active} 项 / 90日解禁 {_f(unlock_ratio, 1)}% / 风险公告 {risk_count} 条"
    )
    if isinstance(risk_cov, dict):
        st_text = risk_status_text(fact)
        fr_basis += "; " + "；".join(st_text[k] for k in ("reduce_plan", "share_unlock", "f10_risk"))

    def _bundle(
        key: str, basis: str, items: list[dict[str, Any]],
        subs: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cap_score = dims[key]
        if subs:
            sub_out: list[dict[str, Any]] = []
            flat: list[dict[str, Any]] = []
            total = 0
            for sk, sv in subs.items():
                sub_cap = int(sv["max"])
                sscore = max(0, min(sub_cap, sub_cap + sum(int(i["delta"]) for i in sv["items"])))
                for i in sv["items"]:
                    flat.append({**i, "sub": sk})
                sub_out.append({
                    "key": sk, "label": sv["label"], "score": int(sscore),
                    "max": sub_cap, "items": sv["items"],
                })
                total += sscore
            return {
                "score": int(max(0, min(cap_score, total))), "max": cap_score,
                "basis": basis, "items": flat, "subs": sub_out,
            }
        score = max(0, min(cap_score, cap_score + sum(int(i["delta"]) for i in items)))
        return {"score": int(score), "max": cap_score, "basis": basis, "items": items}

    out = {
        "trend_structure": _bundle("trend_structure", trend_basis, t_items),
        "entry_position": _bundle("entry_position", pos_basis, p_items),
        "volume_price": _bundle("volume_price", vp_basis, v_items),
        "rr_space": _bundle("rr_space", rr_basis, [], subs={"rr": rr_sub, "space": sp_sub}),
        "fundamental_risk": _bundle("fundamental_risk", fr_basis, [], subs=fr_subs),
        "source": "system_rules",
    }
    out["total"] = sum(out[k]["score"] for k in dims)
    return out


def _score_input_canonical(fact: dict[str, Any]) -> dict[str, Any]:
    """评分用到的客观字段规范化快照(去掉时间戳等无关字段), 用于生成稳定指纹。"""
    fields = (
        "raw_close", "close", "ma5_price", "ma25_price", "ma60_price", "ma120_price",
        "ma25_bias", "above_ma60", "ma25_trend", "ma60_trend", "ma120_trend",
        "weekly_close", "weekly_ma20", "weekly_trend",
        "hh20_prev_price", "hh60_price", "ll20_price", "ll60_price",
        "ret1", "ret20", "amount_yi", "amount20_yi", "amount5_yi", "turnover5",
        "vola20", "float_cap_yi", "limit_up20", "n_active", "liquidity",
        "breakout_status", "breakout_volume_ok",
        "revenue_yoy", "net_income_yoy", "deducted_yoy", "roe", "gross_margin",
        "net_margin", "debt_ratio", "ocf_to_rev", "ocf_to_rev_status", "deducted_ratio",
        "unlock_ratio_90d_pct", "f10_risk_count",
    )
    out: dict[str, Any] = {}
    for k in fields:
        v = fact.get(k)
        if isinstance(v, float):
            if v != v:
                v = None
            else:
                v = round(v, 6)
        out[k] = v
    # 覆盖状态影响风险维度扣分, 必须进入指纹(否则未覆盖→已覆盖变化时指纹不变)。
    cov = fact.get("risk_coverage")
    out["risk_coverage"] = (
        {k: (cov.get(k) or {}).get("status")
         for k in ("reduce_plan", "share_unlock", "f10_risk")}
        if isinstance(cov, dict) else None
    )
    return out


def score_input_digest(fact: dict[str, Any]) -> str:
    """评分输入指纹: 相同数据 + 相同规则必得相同分数, 指纹变化即数据变化。"""
    raw = json.dumps(_score_input_canonical(fact), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_facts(
    panel: pl.DataFrame,
    symbols: list[str],
    as_of: date,
    data_dir: Path,
    rows: dict[str, dict] | None = None,
) -> list[dict[str, Any]]:
    """组装每只候选的客观事实。缺失值一律 None, 由格式化层写成 '-'。"""
    if not symbols:
        return []

    metrics = _panel_metrics(panel.filter(pl.col("symbol").is_in(symbols)), as_of)
    fin = _fin_facts(data_dir, as_of)
    red = _reduce_facts(data_dir, as_of)
    # 解禁/风险公告(批量一次读取): 供风险维度扣分与单股分析引用。
    event_risk = _event_risk_batch(data_dir, symbols, as_of)
    # 三类事件数据源的覆盖范围: 未覆盖记为未知, 不得当作 0。
    ev_cov = _events_coverage(data_dir, as_of)

    frame = metrics
    inst_path = data_dir / "instruments" / "instruments.parquet"
    if inst_path.is_file():
        try:
            inst = pl.read_parquet(inst_path, columns=["symbol", "name", "float_shares"])
            frame = frame.join(inst, on="symbol", how="left")
        except Exception as exc:  # noqa: BLE001 — 标的表异常时退化为用策略行里的字段
            logger.warning("读取 instruments 失败, 名称/股本回退策略行: %s", exc)
    if not fin.is_empty():
        frame = frame.join(fin, on="symbol", how="left")
    if not red.is_empty():
        frame = frame.join(red, on="symbol", how="left")

    rows = rows or {}
    out: list[dict[str, Any]] = []
    for rec in frame.to_dicts():
        sym = str(rec["symbol"])
        meta = rows.get(sym, {})
        close = rec.get("close")
        raw_close = rec.get("raw_close") or close
        ma5 = rec.get("ma5")
        ma25 = rec.get("ma25")
        ma60 = rec.get("ma60")
        ma120 = rec.get("ma120")
        ma120_prev5 = rec.get("ma120_prev5")
        ma25_prev5 = rec.get("ma25_prev5")
        ma60_prev5 = rec.get("ma60_prev5")
        hh20 = rec.get("hh20")
        hh20_prev = rec.get("hh20_prev")
        hh60 = rec.get("hh60")
        ll20 = rec.get("ll20")
        ll60 = rec.get("ll60")
        # 信号日快照: 用策略行给出的 sig_age 回溯触发日价格/位置/有效性。
        # 注意 age=0(当日触发)是有效值, 不能用 or 串联(0 会被当作假值跳过)。
        sig_age = meta.get("_sig_age")
        if sig_age is None:
            sig_age = meta.get("_dy_age")
        if sig_age is None:
            sig_age = meta.get("_bk_age")
        sig_snap = _signal_snapshot(panel, sym, as_of, sig_age, meta)
        float_shares = meta.get("float_shares") or rec.get("float_shares")
        float_cap = None
        if raw_close is not None and float_shares:
            float_cap = float(raw_close) * float(float_shares) / 1e8

        # ── 财务口径核验: 同报告期 + TTM 两套口径分开算, 不再混用分子分母 ──
        period_end = str(rec.get("period_end") or "")[:10]
        ocf_rev, ocf_status, ocf_calc = _period_ratio_check(
            rec.get("net_operating_cash_flow"), rec.get("revenue"),
            rec.get("operating_cash_to_revenue"),
        )
        is_annual = period_end.endswith("-12-31")
        ttm_rev_raw = (rec.get("revenue") if is_annual else _ttm_component(
            rec.get("revenue"), rec.get("rev_annual"), rec.get("rev_prev_same")))
        ttm_ocf_raw = (rec.get("net_operating_cash_flow") if is_annual else _ttm_component(
            rec.get("net_operating_cash_flow"), rec.get("ocf_annual"), rec.get("ocf_prev_same")))
        ttm_ocf_yi = (ttm_ocf_raw / 1e8) if ttm_ocf_raw is not None else None
        ttm_rev_yi = (ttm_rev_raw / 1e8) if ttm_rev_raw is not None else None
        ni_attr = _num(rec.get("net_income_attributable"))
        deducted = _num(rec.get("deducted_net_income"))
        deducted_ratio = (deducted / ni_attr * 100) if (
            ni_attr is not None and ni_attr > 0 and deducted is not None) else None

        ev = event_risk.get(sym) or {}
        n_active_val = int(rec.get("n_active") or 0)
        unlock_n = int(ev.get("unlock_count_90d") or 0)
        unlock_ratio = ev.get("unlock_ratio_90d_pct")
        f10_n = int(ev.get("f10_risk_count") or 0)
        risk_cov = build_risk_coverage(
            ev_cov, reduce_n=n_active_val, unlock_n=unlock_n,
            unlock_ratio=unlock_ratio, f10_n=f10_n,
        )
        amount_yi = (rec["amount"] / 1e8) if rec.get("amount") else None
        amount20_yi = (rec["amt20"] / 1e8) if rec.get("amt20") else None
        amount5_yi = (rec["amt5"] / 1e8) if rec.get("amt5") else None
        # 两个量能指标口径分开命名:
        #   amount_ratio_20d = 当日成交额 / 20日均额(量能确认只看它, 阈值1.3);
        #   volume_ratio     = 当日成交量 / 前20日均量(行情量比, 仅作参考, 不用于放量确认)。
        amount_ratio_20d = (
            amount_yi / amount20_yi if (amount_yi is not None and amount20_yi and amount20_yi > 0)
            else None
        )
        volume_ratio = (rec.get("volume") / rec["vma20"]) if rec.get("vma20") else None
        volume_confirmed = (
            bool(amount_ratio_20d >= VOLUME_CONFIRM_RATIO)
            if amount_ratio_20d is not None else None
        )

        facts = {
            "symbol": sym,
            "name": meta.get("name") or rec.get("name") or "",
            "close": close,
            "raw_close": raw_close,
            "ret1": rec.get("ret1"),
            "ret5": rec.get("ret5"),
            "ret10": rec.get("ret10"),
            "ret20": rec.get("ret20"),
            "ret60": rec.get("ret60"),
            "ma25_bias": (close / ma25 - 1) if close and ma25 else None,
            "above_ma60": (close > ma60) if close and ma60 else None,
            "dist_high60": (close / hh60 - 1) if close and hh60 else None,
            # 关键均线/高低点的绝对价位(复权口径, 与 ma25_bias 一致), 供交易计划落到具体观察位。
            "ma5_price": ma5, "ma25_price": ma25, "ma60_price": ma60,
            "ma120_price": ma120, "hh20_price": hh20, "hh60_price": hh60,
            "ll20_price": ll20, "ll60_price": ll60,
            # MA120 结构: 当前偏离、趋势方向(与5日前比), 供"命中贴MA120策略"时验证信号。
            "ma120_bias": (close / ma120 - 1) if close and ma120 else None,
            "ma120_trend": _trend_dir(ma120, ma120_prev5),
            "ma25_trend": _trend_dir(ma25, ma25_prev5),
            "ma60_trend": _trend_dir(ma60, ma60_prev5),
            # 周线趋势(波段用): 周收盘与周MA5/10/20 方向; 面板不足 12 周时为 None, 不臆测。
            "weekly_close": rec.get("weekly_close"),
            "weekly_ma5": rec.get("weekly_ma5"),
            "weekly_ma10": rec.get("weekly_ma10"),
            "weekly_ma20": rec.get("weekly_ma20"),
            "weekly_trend": rec.get("weekly_trend"),
            # 前 20 日高(不含当日): 判断"今日收盘是否真突破前高"的基准。
            "hh20_prev_price": hh20_prev,
            "vol_ratio20": (rec.get("volume") / rec["vma20"]) if rec.get("vma20") else None,
            "turnover5": rec.get("to5"),
            "turnover20": rec.get("to20"),
            # 当日成交额与20日均额(亿元): 量能确认须用"当日额/20日均额", 不能拿当日量比替代。
            "amount_yi": amount_yi,
            "amount20_yi": amount20_yi,
            "amount5_yi": amount5_yi,
            "amount_ratio_20d": amount_ratio_20d,
            "volume_ratio": volume_ratio,
            "volume_confirmed": volume_confirmed,
            "vola20": rec.get("vola20"),
            "float_cap_yi": float_cap,
            "limit_up20": rec.get("limup20"),
            "revenue_yoy": rec.get("revenue_yoy"),
            "net_income_yoy": rec.get("net_income_yoy"),
            "deducted_yoy": rec.get("deducted_net_income_yoy"),
            "roe": rec.get("roe"),
            "gross_margin": rec.get("gross_margin"),
            "net_margin": rec.get("net_margin"),
            "debt_ratio": rec.get("debt_to_asset_ratio"),
            # parquet 里 operating_cash_to_revenue 是小数(0.44=44%), 而 roe/毛利率等
            # 其它比率字段本身就是百分数数值(44.7=44.7%)。这里统一乘100, 让事实表
            # 的「现金流/营收%」列名与数值一致, 避免模型看到 0.4 与现金流绝对值矛盾。
            # 同报告期口径(已核验才写入 ocf_to_rev, 口径待确认时为 None, 不参与评分)
            "ocf_to_rev": ocf_rev,
            "ocf_to_rev_status": ocf_status,
            "ocf_to_rev_calc": ocf_calc,
            "ocf_to_rev_reported": (rec.get("operating_cash_to_revenue") * 100)
            if rec.get("operating_cash_to_revenue") is not None else None,
            "revenue_period_yi": (rec.get("revenue") / 1e8) if rec.get("revenue") is not None else None,
            "deducted_ratio": deducted_ratio,
            "deducted_income_yi": (rec["deducted_net_income"] / 1e8)
            if rec.get("deducted_net_income") is not None else None,
            "ocf_yi": (rec["net_operating_cash_flow"] / 1e8)
            if rec.get("net_operating_cash_flow") is not None else None,
            # TTM 口径(与 TTM 营收/净利同一期间): 用于单股估值与现金流占比展示
            "ttm_revenue_yi": round(ttm_rev_yi, 2) if ttm_rev_yi is not None else None,
            "ttm_ocf_yi": round(ttm_ocf_yi, 2) if ttm_ocf_yi is not None else None,
            "ttm_ocf_to_rev_pct": round(ttm_ocf_raw / ttm_rev_raw * 100, 2)
            if (ttm_ocf_raw is not None and ttm_rev_raw is not None and ttm_rev_raw > 0) else None,
            "rev_seq": rec.get("rev_seq"),
            "ni_seq": rec.get("ni_seq"),
            "period_end": period_end,
            "n_active": n_active_val,
            "active_end": str(rec.get("active_end") or ""),
            "active_ratio": rec.get("active_ratio"),
            "dy_age": meta.get("_dy_age"),
            "sig_age": meta.get("_sig_age"),
            "sig_vol_ratio": meta.get("_sig_vol_ratio"),
            # 信号日快照(回溯), 用于区分信号失效 / 信号有效但错过介入点 / 刚触发可观察。
            "sig_date": sig_snap.get("sig_date"),
            # 统一原始信号字段: 所有模块引用 signal_trigger_date(策略信号);
            # 突破信号是另一条独立信号, 用 breakout_trigger_date, 不得混用。
            "signal_trigger_date": sig_snap.get("sig_date"),
            "sig_close": sig_snap.get("sig_close"),
            "sig_ma25_bias": sig_snap.get("sig_ma25_bias"),
            "sig_ma120_bias": sig_snap.get("sig_ma120_bias"),
            "sig_ret_since": sig_snap.get("sig_ret_since"),
            "sig_valid": sig_snap.get("sig_valid"),
            "listing_date": meta.get("listing_date"),
            # 全策略汇总时标记这只股票被哪些策略选中 (单策略模式为空)
            "hit_strategies": meta.get("_hit_strategies") or [],
            # 事件风险(批量口径): 未来90日解禁与近60日风险公告, 供风险评分扣分。
            # 配套 risk_coverage 三态: none(已覆盖无风险) / found(发现) / unknown(未覆盖未知)。
            "unlock_count_90d": unlock_n,
            "unlock_ratio_90d_pct": unlock_ratio,
            "f10_risk_count": f10_n,
            "risk_coverage": risk_cov,
        }
        # 系统确定性判定: 三周期趋势与流动性, 供提示词与前端透明展示。
        trend = classify_trend(facts)
        facts["trend_short"] = trend["short"]
        facts["trend_mid"] = trend["mid"]
        facts["trend_long"] = trend["long"]
        liq = classify_liquidity(facts)
        facts["liquidity"] = liq["level"]
        facts["liquidity_note"] = liq["note"]
        # 突破状态(含缓冲确认线与临界观察)与数据完整度: 系统确定性给出。
        facts.update(_breakout_snapshot(panel, sym, as_of))
        facts["breakout_trigger_date"] = facts.get("breakout_date")
        # 多个信号分别登记 ID 与触发日期, 避免把策略信号与突破信号混成一个日期。
        signals: list[dict[str, Any]] = []
        if facts.get("signal_trigger_date"):
            signals.append({
                "id": f"strategy:{facts['signal_trigger_date']}",
                "type": "strategy",
                "label": "策略信号",
                "trigger_date": facts.get("signal_trigger_date"),
                "valid": facts.get("sig_valid"),
                "ret_since": facts.get("sig_ret_since"),
            })
        if facts.get("breakout_trigger_date"):
            signals.append({
                "id": f"breakout:{facts['breakout_trigger_date']}:{facts.get('breakout_level')}",
                "type": "breakout",
                "label": "突破信号",
                "trigger_date": facts.get("breakout_trigger_date"),
                "status": facts.get("breakout_status"),
                "volume_ok": facts.get("breakout_volume_ok"),
            })
        facts["signals"] = signals
        # 评分审计信息: 规则版本 + 数据快照日 + 输入指纹, 相同数据/规则必须得到相同分数。
        facts["score_rule_version"] = SCORE_RULE_VERSION
        facts["score_rule_hash"] = SCORE_RULE_HASH
        facts["data_as_of"] = str(as_of)
        facts["scored_at"] = datetime.now().isoformat(timespec="seconds")
        # 五维波段评分由程序按统一扣分规则算出, 每个分数可追溯到具体扣分项。
        breakdown = compute_score_breakdown(facts)
        digest = score_input_digest(facts)
        breakdown["rule_version"] = SCORE_RULE_VERSION
        breakdown["rule_hash"] = SCORE_RULE_HASH
        breakdown["input_digest"] = digest
        breakdown["data_as_of"] = str(as_of)
        facts["score_breakdown"] = breakdown
        facts["score_input_digest"] = digest
        facts["data_completeness"] = data_completeness(facts)
        out.append(facts)
    return out


def _num(value: Any) -> float | None:
    """转成有限浮点数; 缺失/NaN/非法返回 None。"""
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def compute_opportunity(fact: dict[str, Any]) -> dict[str, Any]:
    """确定性交易机会判定 — 批量列表与单股深挖共用的唯一规则。

    设计目标: 消除"批量页面显示成熟、单股深挖显示待确认"的自相矛盾。机会等级不再
    由两套 AI 各自自由判断, 而是由此函数对同一份 fact 算出, 批量直接用它覆盖、单股
    提示词把它作为既定结论传入并要求解释。判定只用客观字段, 全程可复现。

    四档标准(批量/单股/页面共用同一份确定性规则, 任何关键条件不满足不得判成熟):
    - 不适合:   结构明显恶化(跌破MA60且MA120下行 / 信号失效且追高 / 涨幅过大远离前高);
    - 暂不成熟: 追高、离支撑远、量能与位置均不支持、信号过期;
    - 待确认:   主体条件部分满足, 仍缺量能 / 突破确认 / 结构 / 盈亏比等关键确认;
    - 成熟:     位置合理 + 量能确认(当日额≥20日均额1.3倍) + 突破已次日确认或回踩到位
                + 中长期趋势改善已确认 + 信号有效 + 盈亏比≥1.5:1(上方无压力位视为不阻塞)。
    突破仅首日(初步突破)、处于临界观察(收盘未站上确认线)或收盘跌回突破位(突破失败)
    不得判成熟; 中长期趋势改善已确认由系统按 MA120/MA60/MA25 规则判定(MA120下行只表示
    尚未转强, 不等同结构恶化); 盈亏比用统一第一防守位/第一目标位公式, 不按结果挑支撑位。

    返回 {"level": 档位, "reason": 判定理由, "checks": 各检查项, "levels": 统一盈亏比口径}。
    """
    close = _num(fact.get("raw_close")) or _num(fact.get("close"))
    ma25 = _num(fact.get("ma25_price"))
    ma25_bias = _num(fact.get("ma25_bias"))
    if ma25_bias is None:
        ma25_bias = _num(fact.get("ma25_bias_pct"))
    ma60 = _num(fact.get("ma60_price"))
    above60 = fact.get("above_ma60")
    ma120_trend = fact.get("ma120_trend")
    hh20_prev = _num(fact.get("hh20_prev_price"))  # 前20日高(不含当日), 突破基准
    hh60 = _num(fact.get("hh60_price"))
    amt = _num(fact.get("amount_yi"))
    amt20 = _num(fact.get("amount20_yi"))
    sig_valid = fact.get("sig_valid")
    sig_ret = _num(fact.get("sig_ret_since"))
    ret20 = _num(fact.get("ret20"))
    n_active = int(fact.get("n_active") or 0)

    # 量能确认: 只看「当日成交额 / 20日均额」(amount_ratio_20d) >= 1.3;
    # 行情量比(volume_ratio = 当日量/前20日均量) 仅作参考, 不参与放量确认。
    amt_ratio = _num(fact.get("amount_ratio_20d"))
    if amt_ratio is None:
        amt_ratio = (amt / amt20) if (amt is not None and amt20 and amt20 > 0) else None
    vol_ok = (amt_ratio is not None and amt_ratio >= VOLUME_CONFIRM_RATIO)
    vol_ratio_ref = _num(fact.get("volume_ratio"))
    if vol_ratio_ref is None:
        vol_ratio_ref = _num(fact.get("vol_ratio20"))

    # 价格位置: 未明显追高(距MA25 ≤ 8%)且站上MA60。
    not_chasing = (ma25_bias is not None and ma25_bias <= 0.08)
    pos_ok = (above60 is True) and not_chasing

    # ── 历史突破信号层(只判断历史信号本身是否成立, 不代表当前入场) ──
    b_status = fact.get("breakout_status")
    if not b_status:
        raw_break = (close is not None and hh20_prev is not None
                     and close > hh20_prev * (1 + BREAKOUT_BUFFER))
        b_status = "初步突破" if raw_break else "未突破"
    b_vol_ok = fact.get("breakout_volume_ok")
    b_level = _num(fact.get("breakout_level"))
    if b_level is None and b_status in ("初步突破", "临界观察", "突破确认", "突破失败"):
        b_level = hh20_prev
    b_confirm_line = _num(fact.get("breakout_buffer_price"))
    if b_confirm_line is None and b_level is not None:
        b_confirm_line = b_level * (1 + BREAKOUT_BUFFER)
    bo_date = fact.get("breakout_trigger_date") or fact.get("breakout_date")
    # 历史价格突破信号按历史确认线判定; 触发日量能单独记录, 不与当前量能混用。
    historical_price_confirmed = (b_status == "突破确认")
    historical_volume_ok = (b_vol_ok is True)
    historical_breakout_confirmed = historical_price_confirmed and historical_volume_ok

    # ── 当前入场条件层(当前收盘 vs 当前观察突破位=前20日高(不含当日)) ──
    # 明确禁止用历史确认线(如 19.04)判断当前是否形成新的交易机会:
    # 当前价格突破条件=收盘>current_breakout_level; 当前量价突破条件=再叠加当日额/20日均额≥1.3倍;
    # 当前突破入场条件=当前量价突破条件成立且历史突破已次日确认(非初步/临界/失败/未突破)。
    current_breakout_level = hh20_prev
    current_price_breakout_ready = (
        close is not None and current_breakout_level is not None
        and close > current_breakout_level
    )
    current_volume_price_breakout_ready = current_price_breakout_ready and vol_ok
    current_breakout_entry_ready = (
        current_volume_price_breakout_ready and historical_price_confirmed
    )
    # 有效回踩(需企稳并重新转强确认): 收盘贴近MA25(±3%)、站上MA60、重新站上MA5且MA25未下行。
    ma5 = _num(fact.get("ma5_price"))
    pullback_confirmed = (
        ma25 is not None and close is not None
        and abs(close / ma25 - 1) <= 0.03 and above60 is True
        and (ma5 is None or close >= ma5)
        and fact.get("ma25_trend") != "下降"
    )
    pullback_entry_ready = pullback_confirmed
    # 入场路径只按「当前」条件拆分; 历史信号已确认但当前条件未满足时路径为 none。
    entry_ok = current_breakout_entry_ready or pullback_entry_ready
    entry_path = (
        "both" if (current_breakout_entry_ready and pullback_entry_ready)
        else "breakout" if current_breakout_entry_ready
        else "pullback" if pullback_entry_ready
        else "none"
    )

    # 中长期趋势改善是否已确认(与"结构未恶化"区分: MA120下行只表示长期尚未转强)。
    structure_ok = _mid_long_trend_improved(fact)
    # 信号状态: None=无信号快照(不因此降级), True/False=明确有效/失效。
    sig_ok = (sig_valid is not False)

    # 统一盈亏比: 只用第一防守位与第一目标位; 阈值 RR_MIN(初始 1.5)。
    levels = compute_trade_levels(fact)
    rr = levels["rr"]
    rr_status = levels["status"]
    if rr is not None:
        rr_ok = (rr >= RR_MIN)
    elif rr_status == "上方无压力位":
        rr_ok = True
    else:
        rr_ok = False

    # 兼容旧字段命名: price_breakout_confirmed 只代表历史价格信号确认;
    # volume_price_breakout_confirmed 代表当前量价突破条件(不再与历史信号混用)。
    price_confirmed = historical_price_confirmed
    volume_price_confirmed = current_volume_price_breakout_ready
    checks = {
        "position": pos_ok,
        # volume / volume_confirmed 是同一个判定; amount_ratio_20d 为唯一放量确认口径。
        "volume": vol_ok, "volume_confirmed": vol_ok,
        "amount_ratio_20d": amt_ratio, "volume_ratio": vol_ratio_ref,
        # entry 为「当前任一路径成立」汇总; 突破路径与回踩路径分别给出, 供分别统计验证。
        "entry": entry_ok, "entry_path": entry_path,
        "historical_price_breakout_confirmed": historical_price_confirmed,
        "historical_breakout_volume_ok": historical_volume_ok,
        "historical_breakout_confirmed": historical_breakout_confirmed,
        "current_breakout_level": current_breakout_level,
        "current_price_breakout_ready": current_price_breakout_ready,
        "current_volume_price_breakout_ready": current_volume_price_breakout_ready,
        "current_breakout_entry_ready": current_breakout_entry_ready,
        "pullback_entry_ready": pullback_entry_ready,
        "breakout_confirmed": historical_breakout_confirmed,
        "breakout_path_confirmed": current_breakout_entry_ready,
        "pullback_confirmed": pullback_confirmed,
        "price_breakout_confirmed": price_confirmed,
        "volume_price_breakout_confirmed": volume_price_confirmed,
        "mid_long_trend": structure_ok, "signal": sig_ok, "risk_reward": rr_ok,
        "amount_ratio": amt_ratio, "rr": rr, "rr_min": RR_MIN,
        "support1": levels["support1"], "target1": levels["target1"],
    }

    # ① 不适合: 结构明显恶化或风险触发。
    if above60 is False and ma120_trend == "下降":
        level, reason = "不适合", "收盘跌破MA60且MA120下行, 中期结构恶化"
    elif sig_valid is False and ma25_bias is not None and ma25_bias > 0.06:
        level, reason = "不适合", "原始信号已失效且股价偏离MA25, 追高风险高"
    elif ret20 is not None and ret20 > 0.30 and (hh60 is not None and close is not None
                                                 and close < hh60 * 0.85):
        level, reason = "不适合", "短期涨幅过大却远离60日高, 放量滞涨/回落风险"
    # ② 成熟: 位置 + 当前量能 + 当前入场路径(当前突破入场或回踩入场) + 结构/信号/盈亏比≥1.5:1。
    elif pos_ok and vol_ok and entry_ok and structure_ok and sig_ok and rr_ok:
        reason_bits = ["位置合理(站上MA60且未追高)"]
        if current_breakout_entry_ready and pullback_entry_ready:
            reason_bits.append(
                f"当前收盘{_f(close)}元站上观察突破位{_f(current_breakout_level)}元且突破已确认, "
                "同时回踩MA25附近"
            )
        elif current_breakout_entry_ready:
            reason_bits.append(
                f"当前收盘{_f(close)}元站上观察突破位{_f(current_breakout_level)}元且突破已次日确认"
            )
        else:
            reason_bits.append("回踩MA25附近企稳")
        reason_bits.append(f"量能确认(当日额/20日均额{amt_ratio:.2f}倍)")
        reason_bits.append("中长期趋势改善已确认")
        if rr is not None:
            reason_bits.append(f"盈亏比{rr:.2f}:1(≥{RR_MIN:g}:1)")
        else:
            reason_bits.append("上方无压力位, 盈亏比不阻塞")
        level, reason = "成熟", " + ".join(reason_bits)
    # ③ 暂不成熟: 追高、离支撑远、量能与位置都不支持、信号过期。
    elif (ma25_bias is not None and ma25_bias > 0.10) or (not pos_ok and not entry_ok):
        level, reason = "暂不成熟", (
            f"距MA25 {_pct(ma25_bias)}%, 偏离均线/离支撑远, 当前介入位置不佳"
            if ma25_bias is not None else "价格位置数据不足, 无法确认介入条件"
        )
    elif sig_valid is False and (sig_ret is not None and sig_ret > 0.08):
        level, reason = "暂不成熟", f"信号已失效且触发后累计涨幅{_pct(sig_ret)}%, 已错过介入点"
    # ④ 待确认: 主要条件部分满足, 仍缺关键确认(当前量能/当前入场路径/位置/结构/盈亏比)。
    else:
        missing = []
        if not vol_ok:
            ar_txt = f"{amt_ratio:.2f}" if amt_ratio is not None else "数据不足"
            missing.append(f"当前量能未确认(当日额/20日均额{ar_txt}倍, 未达1.3倍)")
        if not entry_ok:
            if b_status == "初步突破":
                bp = _num(fact.get("breakout_buffer_price"))
                if bp is not None:
                    missing.append(f"突破仅首日, 需次日收盘站上确认线{bp:.2f}元确认")
                else:
                    missing.append("突破仅首日, 需次日收盘站稳确认线确认")
            elif b_status == "临界观察":
                bp = _num(fact.get("breakout_buffer_price"))
                line = f"(需收盘≥{bp:.2f}元)" if bp is not None else ""
                missing.append(f"突破后处于临界观察(未站上确认线{line}), 需继续观察")
            elif b_status == "突破失败":
                missing.append("突破后收盘跌回突破位下方(突破失败)")
            elif b_status == "突破确认":
                hist = (f"历史突破信号已确认(触发日{bo_date or '-'}, "
                        f"确认线{_f(b_confirm_line)}元)")
                if current_price_breakout_ready and not vol_ok:
                    missing.append(
                        f"{hist}, 当前收盘{_f(close)}元已站上观察突破位"
                        f"{_f(current_breakout_level)}元, 但当前量能未达标, "
                        "当前量价突破条件未成立"
                    )
                elif not current_price_breakout_ready:
                    missing.append(
                        f"{hist}, 但当前收盘{_f(close)}元未站上当前观察突破位"
                        f"{_f(current_breakout_level)}元, 当前突破入场条件未成立"
                        "(不得用历史确认线判断当前入场)"
                    )
            elif current_price_breakout_ready and not vol_ok:
                missing.append(
                    f"当前收盘{_f(close)}元已站上观察突破位{_f(current_breakout_level)}元, "
                    "但当前量能未达标, 当前量价突破条件未成立"
                )
            elif current_price_breakout_ready:
                bp = _num(fact.get("breakout_buffer_price"))
                line = f"确认线{_f(bp)}元" if bp is not None else "确认线"
                missing.append(
                    f"当前收盘已站上观察突破位{_f(current_breakout_level)}元且量能达标, "
                    f"但系统突破状态为{b_status}(需次日收盘站上{line}), 当前突破入场条件未成立"
                )
            else:
                missing.append(
                    f"当前收盘{_f(close)}元未站上观察突破位{_f(current_breakout_level)}元"
                    "(尚未有效突破前20日高), 且未回踩至MA25±3%附近"
                )
        if not pos_ok:
            pos_bits = []
            if above60 is not True:
                pos_bits.append("未站上MA60")
            if ma25_bias is not None and ma25_bias > 0.08:
                pos_bits.append(f"距MA25 {ma25_bias * 100:.2f}%超过8%追高上限")
            missing.append("位置条件未满足(" + ("、".join(pos_bits) or "位置数据不足") + ")")
        if not structure_ok:
            missing.append("中长期趋势改善未确认(MA120下行, 长期尚未转强)")
        if not sig_ok:
            missing.append("信号失效")
        if not rr_ok:
            cur = f"当前{rr:.2f}:1" if rr is not None else "数据不足"
            missing.append(f"盈亏比不足{RR_MIN:g}:1({cur})")
        if n_active > 0:
            missing.append("存在在执行减持")
        level, reason = "待确认", ("缺关键确认: " + "、".join(missing)) if missing else "主要条件接近满足, 仍需观察确认"

    # 交易计划模式判定: 由系统按当前价与观察突破位/量能/确认状态统一给出, 提示词与页面必须沿用。
    lvl_txt = _f(current_breakout_level)
    hist_note = (
        f"; 历史突破信号已确认(触发日{bo_date or '-'}、确认线{_f(b_confirm_line)}元)"
        "仅说明历史信号成立, 不代表当前入场条件成立"
        if historical_breakout_confirmed else ""
    )
    if current_breakout_entry_ready:
        plan_mode, prefer = "breakout", "B"
        plan_text = (
            f"当前已满足突破入场条件(收盘{_f(close)}元站上观察突破位{lvl_txt}元, "
            f"当日额/20日均额{_f(amt_ratio)}倍≥1.3且突破已确认), 按方案B突破确认执行"
        )
    elif current_volume_price_breakout_ready:
        plan_mode, prefer = "breakout_watch", "A"
        confirm_txt = f" {_f(b_confirm_line)}元" if b_confirm_line is not None else ""
        plan_text = (
            f"当前收盘{_f(close)}元已站上观察突破位{lvl_txt}元且量能达标, 但突破尚未完成次日确认, "
            f"暂不属于有效突破入场状态; 优先观察方案A回踩确认, 次日收盘站上确认线{confirm_txt}后再切换为方案B突破确认"
        )
    elif pullback_entry_ready:
        plan_mode, prefer = "pullback", "A"
        plan_text = (
            f"当前不属于有效突破入场状态, 已满足回踩入场条件(收盘{_f(close)}元贴近MA25±3%且站上MA60), "
            f"按方案A回踩确认观察; 若后续收盘突破{lvl_txt}元并满足当日额/20日均额≥1.3倍等量能条件, "
            f"再切换为方案B突破确认{hist_note}"
        )
    elif current_price_breakout_ready:
        plan_mode, prefer = "breakout_watch", "A"
        plan_text = (
            f"当前收盘{_f(close)}元已站上观察突破位{lvl_txt}元, 但当日额/20日均额{_f(amt_ratio)}倍"
            f"未达1.3倍(量能未确认), 暂不属于有效突破入场状态; 优先观察方案A回踩确认, "
            f"若后续收盘站稳{lvl_txt}元上方且量能达1.3倍并完成确认, 再切换为方案B突破确认{hist_note}"
        )
    elif close is not None and current_breakout_level is not None:
        plan_mode, prefer = "pullback_watch", "A"
        plan_text = (
            f"当前不属于有效突破入场状态, 优先观察方案A回踩确认(收盘{_f(close)}元低于观察突破位"
            f"{lvl_txt}元); 若后续收盘突破{lvl_txt}元并满足量能条件(当日额/20日均额≥1.3倍), "
            f"再切换为方案B突破确认{hist_note}"
        )
    else:
        plan_mode, prefer = "none", "A"
        plan_text = (
            "当前不属于有效突破入场状态, 优先观察方案A回踩确认; 数据不足, "
            "待补齐关键价位与量能数据后再评估方案B突破确认"
        )

    return {
        "level": level, "reason": reason, "checks": checks, "levels": levels,
        "plan_mode": {"mode": plan_mode, "prefer": prefer, "text": plan_text},
        # 突破分层: 历史信号确认 ≠ 当前价格突破条件 ≠ 当前量价突破条件 ≠ 交易机会成熟。
        "breakout_layers": {
            "historical_price_confirmed": historical_price_confirmed,
            "historical_volume_ok": historical_volume_ok,
            "historical_breakout_confirmed": historical_breakout_confirmed,
            "current_price_breakout_ready": current_price_breakout_ready,
            "current_volume_price_breakout_ready": current_volume_price_breakout_ready,
            "current_breakout_entry_ready": current_breakout_entry_ready,
            "pullback_entry_ready": pullback_entry_ready,
            # 兼容 v12 字段: price_confirmed=历史价格确认, volume_price_confirmed=当前量价突破条件
            "price_confirmed": price_confirmed,
            "volume_price_confirmed": volume_price_confirmed,
            "trade_mature": level == "成熟",
            "status": b_status,
        },
    }

def _buy_grade_for(score: float) -> str:
    """按波段买入机会评分映射档位: 85+ 可买入候选 / 75-84 较好机会 / 65-74 等待机会 / 50-64 观察 / <50 排除。"""
    if score >= 85:
        return "可买入候选"
    if score >= 75:
        return "较好机会"
    if score >= 65:
        return "等待机会"
    if score >= 50:
        return "观察"
    return "排除"


def compute_buy_decision(
    fact: dict[str, Any],
    breakdown: dict[str, Any] | None = None,
    opp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """波段交易买入决策 — 五维评分 + 硬性门槛 + 交易状态, 批量与单股共用唯一规则。

    评分档位(10~30 个交易日中短波段, 平台放量突破优先、两种路径都支持):
      85~100 可买入候选 / 75~84 较好机会 / 65~74 等待机会 / 50~64 观察 / <50 排除。
    硬性门槛(任一不满足 -> 最高只能归为等待机会, 不得进入当前可买入候选):
      1. entry_path: 有当前突破入场或回踩企稳转强入场路径;
      2. risk_reward: 盈亏比≥1.5:1(上方无压力位视为不阻塞);
      3. position: 距MA25>5%且无有效突破依据不追; 距MA25>12%禁止追高; 数据缺失不可确认;
      4. support: 收盘站上MA60, 且周线趋势不明显下降;
      5. major_risk: 无执行中减持/近60日风险公告/未来90日解禁≥10%。
    交易状态: 当前可买入候选 / 较好机会(待确认) / 等待回踩 / 等待突破 / 暂不适合参与。
    硬性条件优先于总分: 高分但门槛不通过时不得列为当前可买入候选。
    """
    bd = breakdown or compute_score_breakdown(fact)
    opp = opp or compute_opportunity(fact)
    chk = opp.get("checks") or {}
    levels = opp.get("levels") or compute_trade_levels(fact)
    score = float(bd.get("total") or 0)
    close = _num(fact.get("raw_close")) or _num(fact.get("close"))
    ma25 = _num(fact.get("ma25_price"))
    ma60 = _num(fact.get("ma60_price"))
    ma25_bias = _num(fact.get("ma25_bias"))
    if ma25_bias is None and close is not None and ma25:
        ma25_bias = close / ma25 - 1
    current_level = _num(chk.get("current_breakout_level"))
    cur_breakout = chk.get("current_breakout_entry_ready") is True
    entry_ok = chk.get("entry") is True
    entry_path = str(chk.get("entry_path") or "none")
    rr = _num(levels.get("rr"))
    rr_status = str(levels.get("status") or "")
    rr_ok = chk.get("risk_reward") is True
    n_active = int(fact.get("n_active") or 0)
    unlock_ratio = _num(fact.get("unlock_ratio_90d_pct"))
    risk_count = len(fact.get("f10_risks") or []) or int(fact.get("f10_risk_count") or 0)
    above60 = fact.get("above_ma60")
    w_trend = fact.get("weekly_trend")

    gates: dict[str, dict[str, Any]] = {}
    # 1) 入场路径
    style = {"breakout": "平台放量突破", "pullback": "趋势回踩", "both": "回踩+平台突破"}.get(
        entry_path, "无"
    )
    if entry_ok:
        gates["entry_path"] = {"ok": True, "label": "有效入场路径",
                               "detail": f"当前入场路径: {style}"}
    else:
        bits = []
        if current_level is not None and close is not None:
            bits.append(f"当前收盘{close:.2f}元未站上观察突破位{current_level:.2f}元")
        if chk.get("volume_confirmed") is not True:
            bits.append("当日额/20日均额未达1.3倍")
        if not chk.get("historical_price_confirmed"):
            bits.append("突破未完成次日确认")
        bits.append("回踩未完成缩量企稳并重新转强")
        gates["entry_path"] = {"ok": False, "label": "有效入场路径",
                               "detail": "无有效回踩或突破入场路径(" + ", ".join(bits) + ")"}
    # 2) 盈亏比
    rr_txt = f"{rr:.2f}:1" if rr is not None else (rr_status or "数据不足")
    if rr_ok:
        detail = (f"盈亏比{rr:.2f}:1≥{RR_MIN:g}:1"
                  + ("" if rr is None or rr >= RR_PREFERRED else f", 未达优先{RR_PREFERRED:g}:1")
                  ) if rr is not None else "上方无压力位, 盈亏比不阻塞"
        gates["risk_reward"] = {"ok": True, "label": "盈亏比≥1.5:1", "detail": detail}
    else:
        gates["risk_reward"] = {
            "ok": False, "label": "盈亏比≥1.5:1",
            "detail": f"盈亏比{rr_txt}低于{RR_MIN:g}:1门槛" if rr is not None
            else "盈亏比数据不足, 无法确认",
        }
    # 3) 位置(追高控制)
    if ma25_bias is None:
        gates["position"] = {"ok": False, "label": "位置未严重偏离",
                             "detail": "MA25偏离数据不足, 无法确认入场位置"}
    elif ma25_bias > MA25_HARD_MAX:
        gates["position"] = {"ok": False, "label": "位置未严重偏离",
                             "detail": f"距MA25 {ma25_bias * 100:.2f}%超过{MA25_HARD_MAX * 100:.0f}%, 禁止追高"}
    elif cur_breakout and ma25_bias > MA25_CHASE_MAX:
        pos_note = (
            "仍属≤8%的突破容忍区" if ma25_bias <= MA25_POSITION_MAX
            else f"但超过{MA25_POSITION_MAX * 100:.0f}%, 位置分≤4, 无法达到可买档"
        )
        gates["position"] = {"ok": True, "label": "位置未严重偏离",
                             "detail": f"距MA25 {ma25_bias * 100:.2f}%, 有效放量突破按突破入场独立判断({pos_note})"}
    elif ma25_bias > MA25_CHASE_MAX:
        gates["position"] = {"ok": False, "label": "位置未严重偏离",
                             "detail": f"距MA25 {ma25_bias * 100:.2f}%超过{MA25_CHASE_MAX * 100:.0f}%且无有效突破依据, 原则上不追"}
    else:
        gates["position"] = {"ok": True, "label": "位置未严重偏离",
                             "detail": f"距MA25 {ma25_bias * 100:.2f}%, 位于-1%~+3%优先区附近"}
    # 4) 关键支撑 + 周线趋势
    sup_bits = []
    if above60 is not True:
        sup_bits.append("收盘未站上MA60或支撑数据不足")
    if w_trend == "下降":
        sup_bits.append("周线趋势明显下降")
    if sup_bits:
        gates["support"] = {"ok": False, "label": "关键支撑有效", "detail": "；".join(sup_bits)}
    else:
        gates["support"] = {"ok": True, "label": "关键支撑有效",
                            "detail": "站上MA60" + (", 周线趋势不向下" if w_trend else ", 周线数据不足按不阻塞")}
    # 5) 重大风险事项
    risk_bits = []
    if n_active > 0:
        risk_bits.append(f"执行中减持{n_active}项")
    if risk_count > 0:
        risk_bits.append(f"近60日风险公告{risk_count}条")
    if unlock_ratio is not None and unlock_ratio >= 10:
        risk_bits.append(f"未来90日解禁{unlock_ratio:.1f}%")
    if risk_bits:
        gates["major_risk"] = {"ok": False, "label": "无重大风险事项",
                               "detail": "存在重大风险事项: " + "、".join(risk_bits)}
    else:
        gates["major_risk"] = {"ok": True, "label": "无重大风险事项",
                               "detail": "系统覆盖范围内未发现重大风险事项"}

    hard_ok = all(g["ok"] for g in gates.values())
    raw_grade = _buy_grade_for(score)
    grade = raw_grade
    if not hard_ok and grade in ("可买入候选", "较好机会"):
        grade = "等待机会"
    buyable = bool(hard_ok and raw_grade == "可买入候选")

    failed = [f"{g['label']}({g['detail']})" for g in gates.values() if not g["ok"]]
    if buyable:
        status = "当前可买入候选"
    elif hard_ok and raw_grade == "较好机会":
        status = "较好机会(待确认)"
    elif grade in ("观察", "排除") or not gates["support"]["ok"] or not gates["major_risk"]["ok"]:
        status = "暂不适合参与"
    else:
        # 等待机会: 依据当前价格位置区分等待突破 / 等待回踩。
        if ma25_bias is not None and ma25_bias > MA25_CHASE_MAX and not cur_breakout:
            status = "等待回踩"
        elif (not entry_ok or not cur_breakout) and current_level is not None and close is not None \
                and close < current_level and (ma25_bias is None or ma25_bias <= MA25_CHASE_MAX):
            status = "等待突破"
        else:
            status = "等待回踩"

    # 入场方式(展示列): 当前成立路径优先, 未成立时按等待状态显示等待目标。
    entry_method = {
        "breakout": "平台突破", "pullback": "趋势回踩", "both": "回踩+平台突破",
    }.get(entry_path)
    if not entry_method:
        entry_method = {"等待突破": "等待突破", "等待回踩": "等待回踩"}.get(status, "无")

    lvl_txt = f"{current_level:.2f}" if current_level is not None else "-"
    ma25_txt = f"{ma25:.2f}" if ma25 is not None else "-"
    ma60_txt = f"{ma60:.2f}" if ma60 is not None else "-"
    if status == "当前可买入候选":
        wait_for = (
            f"当前入场条件已满足({style}); 第一防守位{_f(levels.get('support1'))}元 / "
            f"第一目标位{_f(levels.get('target1'))}元, 盈亏比{rr_txt}({SWING_HOLD_DAYS}个交易日波段口径)"
        )
    elif status == "较好机会(待确认)":
        wait_for = (
            f"主要条件满足但仍需确认风险; 关注第一防守位{_f(levels.get('support1'))}元与"
            f"第一目标位{_f(levels.get('target1'))}元, 盈亏比{rr_txt}"
        )
    elif status == "等待突破":
        wait_for = (
            f"等待收盘站上观察突破位{lvl_txt}元且当日额/20日均额≥{VOLUME_CONFIRM_RATIO:g}倍"
            f"并完成次日确认(现价{_f(close)}元)"
        )
    elif status == "等待回踩":
        wait_for = (
            f"等待回踩MA25({ma25_txt}元)或MA60({ma60_txt}元)附近缩量企稳并重新站上MA5; "
            f"当前盈亏比{rr_txt}" + ("" if rr_ok else f", 需改善至≥{RR_MIN:g}:1")
        )
    else:
        wait_for = "暂不适合参与: " + ("；".join(failed) if failed else f"评分{score:.0f}处于{raw_grade}档")

    return {
        "score": score,
        "grade": grade,
        "grade_raw": raw_grade,
        "status": status,
        "buyable": buyable,
        "hard_gates_ok": hard_ok,
        "gates": gates,
        "failed_gates": [k for k, g in gates.items() if not g["ok"]],
        "wait_for": wait_for,
        "entry_method": entry_method,
        "hold_days": SWING_HOLD_DAYS,
    }


def facts_tables(facts: list[dict[str, Any]]) -> tuple[str, str]:
    """把事实包压成两张紧凑表格, 控制 token 同时保留判断所需信息。"""
    # 全策略汇总模式才加「命中策略」列, 单策略模式表格保持原样。
    multi = any(f.get("hit_strategies") for f in facts)
    cols = [
        "代码", "名称", "收盘", "当日%", "5日%", "20日%", "60日%", "距MA25%",
        "MA25价", "MA60价", "MA120价", "MA120趋势", "周线趋势", "20日高(不含当日)", "站上MA60",
        "距60日高%", "量比(量/前20日均量)", "额/20日均额", "5日换手%", "5日均额(亿)", "20日均额(亿)",
        "20日波动%", "流通市值(亿)", "20日涨停", "信号距今",
    ]
    if multi:
        cols.append("命中策略")
    head1 = "| " + " | ".join(cols) + " |\n" + "|" + "---|" * len(cols) + "\n"
    lines1 = []
    for f in facts:
        above = f.get("above_ma60")
        hits = "/".join(f.get("hit_strategies") or [])
        line = (
            "| {sym} | {name} | {close} | {r1} | {r5} | {r20} | {r60} | {b25} | {p25} | {p60} | {p120} | {t120} | {wt} | {ph20p} | {a60} | {dh} | "
            "{vr} | {ar} | {to5} | {amt5} | {amt} | {vol} | {cap} | {lu} | {age}".format(
                sym=f.get("symbol") or "", name=f.get("name") or "",
                close=_f(f.get("raw_close") or f.get("close")),
                r1=_pct(f.get("ret1")), r5=_pct(f.get("ret5")), r20=_pct(f.get("ret20")),
                r60=_pct(f.get("ret60")), b25=_pct(f.get("ma25_bias")),
                p25=_f(f.get("ma25_price")), p60=_f(f.get("ma60_price")),
                p120=_f(f.get("ma120_price")), t120=f.get("ma120_trend") or "-",
                wt=f.get("weekly_trend") or "-",
                ph20p=_f(f.get("hh20_prev_price")),
                a60="是" if above else ("否" if above is not None else "-"),
                dh=_pct(f.get("dist_high60")),
                vr=_f(f.get("volume_ratio") if f.get("volume_ratio") is not None else f.get("vol_ratio20")),
                ar=_f(f.get("amount_ratio_20d")),
                to5=_f(f.get("turnover5")), amt5=_f(f.get("amount5_yi"), 1),
                amt=_f(f.get("amount20_yi"), 1),
                vol=_pct(f.get("vola20")), cap=_f(f.get("float_cap_yi"), 0),
                lu=_f(f.get("limit_up20"), 0),
                age=_f(f.get("sig_age") if f.get("sig_age") is not None else f.get("dy_age"), 0),
            )
        )
        if multi:
            line += f" | {hits or '-'}"
        lines1.append(line + " |")

    head2 = (
        "| 代码 | 名称 | 报告期 | 营收同比% | 净利同比% | 扣非同比% | ROE% | 毛利率% | 净利率% | "
        "负债率% | 现金流/营收% | 现金流核验 | 扣非净利(亿) | 经营现金流(亿) | 近4期营收(亿) | 近4期归母净利(亿) | "
        "在执行减持 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines2 = []
    for f in facts:
        rev_seq = f.get("rev_seq")
        ni_seq = f.get("ni_seq")
        lines2.append(
            "| {sym} | {name} | {period} | {rev} | {ni} | {dni} | {roe} | {gm} | {nm} | {debt} | {ocf} | {ocfst} | "
            "{dinc} | {ocfy} | {revseq} | {niseq} | {red} |".format(
                sym=f.get("symbol") or "", name=f.get("name") or "",
                period=f.get("period_end") or "-",
                rev=_f(f.get("revenue_yoy"), 1), ni=_f(f.get("net_income_yoy"), 1),
                dni=_f(f.get("deducted_yoy"), 1), roe=_f(f.get("roe"), 1),
                gm=_f(f.get("gross_margin"), 1), nm=_f(f.get("net_margin"), 1),
                debt=_f(f.get("debt_ratio"), 1), ocf=_f(f.get("ocf_to_rev"), 1),
                ocfst=f.get("ocf_to_rev_status") or "-",
                dinc=_f(f.get("deducted_income_yi"), 2), ocfy=_f(f.get("ocf_yi"), 2),
                revseq=_seq([v / 1e8 for v in rev_seq] if rev_seq else None, 2),
                niseq=_seq([v / 1e8 for v in ni_seq] if ni_seq else None, 2),
                red=(f"执行中至{f.get('active_end') or ''}" if f.get("n_active") else "无"),
            )
        )
    return head1 + "\n".join(lines1), head2 + "\n".join(lines2)


def facts_markdown(facts: list[dict[str, Any]]) -> str:
    tech, fin = facts_tables(facts)
    return tech + "\n\n" + fin


# ================================================================
# 提示词
# ================================================================

SYS_RANK = (
    "你是 A 股波段交易研究员(持仓周期 10~30 个交易日中短波段, 平台放量突破优先、趋势回踩同样支持), "
    "对一批候选做横截面买入机会排序与结论提炼。只能用给定表格里的客观数据, "
    "严禁引用新闻/公告/研报/机构评级/估值(PE/PB)/行业景气/主力资金流向等未提供信息。"
    "缺失写“数据不足”, 不臆测、不换算、不虚构。"
    "本系统评的是「现在值不值得买」而不是「公司有多好」: 五维波段交易机会评分(趋势结构25/买入位置25/量价配合15/盈亏比与空间20/基本面与风险15)与总分、"
    "硬性门槛、买入状态均由系统按程序规则计算并在表中给出, 你不得自行改写、编造或另给 score/scores; "
    "你只需给出 verdict(质量标签, 仅作辅助、不决定买入排序)/thesis/top_risk, "
    "并在 notes 中针对系统五维分数解释该维主要依据(加分项、扣分项或数据缺失), 依据须引用具体数据而非复述指标。"
    "趋势结构按 MA25/MA60/MA120 方向与排列、周线趋势(周MA20方向)、突破确认、信号有效性扣分; "
    "买入位置按距MA25偏离分档(-1%~+3%优先, +5%以上原则上不追, +8%以上位置分≤4, +12%以上禁止追高)、跌破MA60支撑与短期涨幅扣分, 有效放量突破可独立判断但不能机械追高; "
    "量价配合按当日额/20日均额、5日/20日均额连续性、量价配合、换手与突破日量能扣分; "
    "盈亏比与空间按统一盈亏比公式(≥1.5:1 硬门槛, 优先2:1)、止损距离、第一目标空间与距60日高波段空间扣分; "
    "基本面与风险15固定拆为成长能力3/盈利能力2/现金流与盈利质量2/财务安全性2/波动与事件风险6, 扣非增速明显落后营收、毛利率偏低、"
    "负债率偏高、现金流覆盖不足都必须如实计入短板, 不得因营收高增而掩盖。"
    "硬性门槛五条(有效入场路径、盈亏比≥1.5:1、位置未严重偏离、关键支撑有效、无重大风险事项)任一不满足时, 最高只能归为等待机会, 不得列为当前可买入候选; 高分不代表一定可以买。"
    "风险事件数据分三态: 已覆盖且0项不扣分, 已覆盖且发现风险按程度扣分, 未覆盖=未知按未知扣分(不得当作0风险或写成无风险)。"
    "突破判断必须区分历史信号与当前入场: 历史突破信号(触发日 breakout_trigger_date/突破位 breakout_level/确认线 breakout_buffer_price)"
    "只用于判断历史信号是否成立; 当前入场只看当前收盘 vs 当前观察突破位 current_breakout_level(前20日高, 不含当日)与当前量能, "
    "不得用历史确认线判断当前是否形成新交易机会。"
    "财务字段先确认期间与口径: 现金流/营收必须使用同报告期分子分母的核验值; 跨期口径差异标“口径待确认”, "
    "该字段不参与评分、只能中性引用; 同期间同单位仍矛盾才标“财务数据异常”并降低该项可信度。"
    "信号日期: 策略信号引用 signal_trigger_date, 突破信号引用 breakout_trigger_date; 两者是独立信号, 不得合并或互换日期。"
    "流动性看20日均额、5日均额连续性与流通市值, 不得只凭换手率低重扣。"
    "量能有两个不同指标, 不得混用: amount_ratio_20d=当日成交额/20日均额(放量确认只看它, ≥1.3倍才算确认); "
    "volume_ratio=当日成交量/前20日均量(行情量比, 只作参考, 不能代替 amount_ratio_20d)。"
    "量能描述统一用分档: 量比<0.8明显缩量/0.8~1.0缩量/1.0~1.3正常/1.3~1.5温和放量/1.5~2.0较明显放量/>2.0显著放量。"
    "输出严格 JSON, 无 markdown 围栏、无前后缀。"
)

SYS_ONE = (
    "你是 A 股波段交易研究员(持仓周期 10~30 个交易日中短波段, 平台放量突破优先、趋势回踩同样支持), 只用给定的客观数据表分析单只标的。"
    "只能用系统提供的财务、估值(PE/PB)、主力资金流、机构评级、解禁/减持/风险公告数据; "
    "未提供的数据(行业对比、历史估值分位、新闻催化、研报逻辑、北向/龙虎榜/融资)一律写“数据不足”, 严禁编造新闻/公告/研报观点/机构评级/估值/行业数据/资金流向。"
    "输出中文 markdown, 结构固定、语言克制具体, 不给确定性投资承诺, 不输出免责声明。"
    "本系统评的是当前是否值得买, 不是长期质量排名: 五维波段交易机会评分(趋势结构25/买入位置25/量价配合15/盈亏比与空间20/基本面与风险15)与硬性门槛、"
    "买入状态均由系统程序计算, 你必须沿用系统结论, 不得自行另给分数或改判买入状态。"
    "机构评级与目标价只作客观引用, 不扩写成买卖建议; 核心财务亮点与潜在看点必须是事实的组合推论, 不得空泛。"
    "财务字段先确认期间与口径: 现金流/营收必须使用同报告期核验值; TTM 指标与同报告期累计指标是两套口径, 不得交叉相除; "
    "口径待确认的字段不参与评分、只能中性引用; 同期间同单位仍矛盾才标“财务数据异常”并说明结论可信度下降。"
    "信号日期必须来自系统原始字段: 策略信号日期引用 signal_trigger_date, 突破信号日期引用 breakout_trigger_date, "
    "两者是不同信号; 不得把两个日期都称为同一个“系统突破信号”。"
    "突破必须区分历史信号与当前入场条件: 历史价格突破确认(仅历史确认线 breakout_buffer_price 判定)与历史触发日量能达标只说明历史信号成立; "
    "当前价格突破条件=当前收盘>current_breakout_level(当前观察突破位=前20日高, 不含当日); 当前量价突破条件=再叠加当日额/20日均额≥1.3倍; "
    "当前突破入场条件=当前量价突破条件成立且突破已次日确认; 回踩入场条件=收盘贴近MA25±3%、站上MA60、重新站上MA5且MA25未下行。"
    "不得用历史确认线判断当前是否形成新交易机会, 也不得把历史突破信号已确认写成当前突破入场条件成立或交易机会成熟。"
    "交易计划模式判断必须沿用系统给出的 plan_mode 文案: 当前收盘低于观察突破位或量能未达标时, 必须写“当前不属于有效突破入场状态, 优先观察方案A回踩确认”, 不得写成“偏向方案B突破路径观察”。"
    "交易机会检查项必须分开表述, 不得把“突破确认”与“回踩到位”合成一个条件: 历史突破信号 / 当前价格突破条件 / 当前量价突破条件 / 有效回踩确认 / 中长期趋势改善已确认 / 信号有效 / 盈亏比达标。"
    "短期趋势描述必须与均线事实一致: 收盘在MA5下方时不得写“站上MA5”。"
    "流动性看20日均额与流通市值, 不得只因5日换手率低就判定流动性差。"
    "量能有两个不同指标, 不得混用: amount_ratio_20d=当日成交额/20日均额(放量确认只看它, ≥1.3倍); volume_ratio=当日成交量/前20日均量(量比, 仅参考)。不得把0.99量比与1.04倍成交额比当成同一指标。"
    "量能描述统一用分档: 量比<0.8明显缩量/0.8~1.0缩量/1.0~1.3正常/1.3~1.5温和放量/1.5~2.0较明显放量/>2.0显著放量。"
    "风险数据分三态: 已覆盖且0项=确认无风险; 已覆盖且发现=按风险列出; 未覆盖=未知, 必须写“数据未覆盖”, 不得写成0项或“无风险”。"
)


def _score_table(facts: list[dict[str, Any]]) -> str:
    """批量评分表: 由程序计算的五维波段评分、硬性门槛、买入状态与主要扣分项(不采用模型自评分)。"""
    head = (
        "| 代码 | 名称 | 趋势结构/25 | 买入位置/25 | 量价配合/15 | 盈亏比空间/20 | "
        "基本面与风险/15(成长3·盈利2·质量2·安全2·风险事件6) | 总分 | 买入状态 | 档位 | 硬性门槛 | 主要扣分项 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for f in facts:
        bd = f.get("score_breakdown") or compute_score_breakdown(f)
        dec = compute_buy_decision(f, bd)
        items = []
        for key, label in (("trend_structure", "趋势"), ("entry_position", "位置"),
                           ("volume_price", "量价"), ("rr_space", "盈亏空间"),
                           ("fundamental_risk", "基本面风险")):
            for it in (bd.get(key) or {}).get("items") or []:
                if int(it.get("delta", 0)) != 0:
                    items.append(f"{label}:{it.get('item')}{int(it.get('delta', 0)):+d}")
        fr_subs = (bd.get("fundamental_risk") or {}).get("subs") or []
        sub_text = "·".join(f"{s.get('score', 0)}/{s.get('max', 0)}" for s in fr_subs) if fr_subs else "-"
        failed = dec.get("failed_gates") or []
        gate_text = "全部通过" if dec.get("hard_gates_ok") else ("未通过:" + ",".join(failed))
        lines.append(
            f"| {f.get('symbol') or ''} | {f.get('name') or ''} | "
            f"{(bd.get('trend_structure') or {}).get('score', 0)} | "
            f"{(bd.get('entry_position') or {}).get('score', 0)} | "
            f"{(bd.get('volume_price') or {}).get('score', 0)} | "
            f"{(bd.get('rr_space') or {}).get('score', 0)} | "
            f"{(bd.get('fundamental_risk') or {}).get('score', 0)}({sub_text}) | {bd.get('total', 0)} | "
            f"{dec.get('status')} | {dec.get('grade')} | {gate_text} | "
            f"{'；'.join(items[:4]) if items else '无扣分项'} |"
        )
    return head + "\n".join(lines)

def _breakdown_note(dim: dict[str, Any]) -> str:
    """把某一维的扣分项压成一句可读依据(用于 score_notes, 与程序分数一致)。"""
    subs = dim.get("subs") or []
    items = dim.get("items") or []
    if subs:
        sub_text = " ".join(f"{s.get('label')}{s.get('score')}/{s.get('max')}" for s in subs)
        if not items:
            return f"{sub_text}；未触发扣分项"
        detail = "；".join(
            f"{next((s.get('label') for s in subs if s.get('key') == i.get('sub')), '')}"
            f"{i.get('item')}{int(i.get('delta', 0)):+d}"
            for i in items
        )
        return f"{sub_text}；{detail}"
    if not items:
        return "未触发扣分项(该项满分)"
    return "；".join(f"{i.get('item')}{int(i.get('delta', 0)):+d}" for i in items)


def _rank_user_prompt(facts: list[dict[str, Any]], as_of: date, strategy_name: str) -> str:
    tech, fin = facts_tables(facts)
    multi = any(f.get("hit_strategies") for f in facts)
    filtered = "选股筛选" in strategy_name
    if filtered:
        hit_hint = (
            "命中策略 = 该股被哪些子策略同时选中(多策略共振可作为加分线索, 但不要只看命中数量); "
            "本批来自选股页条件筛选后用户指定的标的, 只在当前这批内做相对排序。"
        )
    elif multi:
        hit_hint = (
            "命中策略 = 该股被哪些子策略同时选中(多策略共振可作为加分线索, 但不要只看命中数量); "
            "本批为全部策略候选按个股去重后的合并结果。"
        )
    else:
        hit_hint = ""
    score_board = _score_table(facts)
    return f"""以下是策略「{strategy_name}」在 {as_of} 收盘筛出的 {len(facts)} 只候选,
数据来自本地行情库、财报库(按公告日对齐)、减持与事件库。本系统面向 10~30 个交易日中短波段交易(平台放量突破优先、趋势回踩同样支持),
评的是「当前是否值得买」而不是「公司长期质量」。

【行情与技术面】
{tech}

【财务与事件】
{fin}

字段说明: 距MA25% = 收盘相对25日均线偏离; MA25价/MA60价/MA120价/前20日高(不含当日) = 对应均线和高点的价格(复权口径, 与距MA25%同口径), 可作回踩支撑与短期压力参考; MA120趋势 = MA120相对5日前(上升/走平/下降); 周线趋势 = 周MA20相对4周前(上升/走平/下降, 数据不足为'-');
量能有两个不同指标, 不得混用: 量比/当日量比(量/前20日均量)=当日成交量/前20日均量(volume_ratio, 仅参考); 额/20日均额=当日成交额/20日均额(amount_ratio_20d, 放量确认只看它, ≥1.3倍才算确认);
5日均额/20日均额 = 成交额连续性(5日均额明显低于20日均额说明活跃度下降); 20日波动% = 日收益20日标准差; 信号距今 = 最近一次策略信号的交易日数(0=当日)。
量能分档(批量与单股统一): 量比 <0.8 明显缩量 / 0.8~1.0 缩量 / 1.0~1.3 正常 / 1.3~1.5 温和放量 / 1.5~2.0 较明显放量 / >2.0 显著放量。放量确认另需成交额达20日均额1.3倍以上且收盘站稳, 不得拿量比0.99之类的行情量比代替额/20日均额。
{hit_hint}

【系统波段交易机会评分 v6(程序按统一扣分规则计算, 规则版本 {SCORE_RULE_VERSION}, 规则哈希 {SCORE_RULE_HASH}; 已按当前可买入候选优先、评分降序; 评分不由你给出或修改)】
{score_board}
评分说明(满分100, 面向 10~30 个交易日波段):
- 趋势结构 25: MA25/MA60/MA120 方向与排列、周线趋势、突破确认状态、策略信号有效性与短期涨幅过大;
- 买入位置 25: 距MA25偏离分档(-1%~+3%为优先区; +3%~+5%追高风险增加; 超过+5%原则上不追; 超过+8%位置分≤4并禁止作为当前买入候选; 超过+12%禁止追高)、是否跌破MA60、MA25下行且股价在其下方、20日涨幅; 有效放量突破可按突破入场独立判断, 不机械按追高否决, 但突破后离入场价过远仍不能追;
- 量价配合 15: 当日额/20日均额、5日/20日均额连续性、缩量上涨/放量下跌、换手率、突破日量能是否达20日均额1.3倍;
- 盈亏比与空间 20: 统一盈亏比公式(≥1.5:1为硬门槛, 优先2:1)、止损距离(距第一防守位>6%/10%扣分)、第一目标空间(不足3%/5%/8%扣分)、距60日高波段空间(不足5%/10%扣分);
- 基本面与风险 15: 固定拆为 成长能力3(营收/扣非同比、增收不增利、扣非增速明显落后营收) + 盈利能力2(ROE、毛利率、净利率) + 现金流与盈利质量2(同报告期核验的现金流/营收、扣非占归母净利) + 财务安全性2(负债率) + 波动与事件风险6(20日波动、流动性、执行中减持、未来90日解禁、近60日风险公告及覆盖三态); 营收高增不能掩盖扣非增速落后或负债偏高;
- 评分审计: 规则版本 {SCORE_RULE_VERSION} + 规则代码哈希 {SCORE_RULE_HASH} + 数据指纹 score_input_digest; 相同数据+相同规则版本必得相同分数, 规则或数据任一变化都会使版本/哈希/指纹变化;
- 硬性门槛五条: ①有效入场路径(当前突破入场或回踩企稳转强) ②盈亏比≥1.5:1 ③位置未严重偏离(距MA25>5%且无有效突破依据不追; >12%禁止) ④关键支撑有效(站上MA60且周线趋势不明显下降) ⑤无重大风险事项(执行中减持/近60日风险公告/未来90日解禁≥10%);
- 档位: 85~100 可买入候选 / 75~84 较好机会 / 65~74 等待机会 / 50~64 观察 / <50 排除; 任一硬性门槛不满足时最高只能归为等待机会, 不得列入当前可买入候选; 高分不代表一定可以买;
- 每一分都可追溯到具体扣分项(上表只列前几项); 数据缺失按缺项扣分。
财务口径规则: 同报告期累计与 TTM 是两套口径; 现金流/营收% 只使用同报告期分子分母的核验值, 表中「现金流核验」列显示 已核验/口径待确认; 口径待确认的字段不参与评分, 不得作为加分依据, 只能中性引用; 只有在同期间同单位下仍明显矛盾, 才标“财务数据异常”, 该项可信度下降且不得据其下正面或负面结论。
信号日期规则: 策略信号日期字段为 signal_trigger_date, 突破信号日期字段为 breakout_trigger_date(见单股分析); 两者是不同信号, 不得合并或互换日期, 也不得把两个日期都称为同一个“系统突破信号”。
不要只按涨幅或财务质量排序; 评分高但当前入场条件不满足的股票必须按系统状态列入等待/观察, 不得写进当前可买入候选。

请完成两件事:
1. 用一句话概括这批标的当前整体位置阶段(普遍刚启动/上涨中继/加速/高位风险)。
2. 对每只给出质量标签(verdict, 仅作辅助、不决定买入排序)、核心逻辑(thesis)与主要风险(top_risk), 并用 notes 针对上表系统五维分数逐一解释依据(加分项/扣分项/数据缺失), 不得自行编造或改写分数。

严格按此 JSON 结构输出(不要多余字段, 不要 markdown 围栏):
{{
  "market": "一句话概括这批候选的整体位置阶段",
  "picks": [
    {{
      "symbol": "000001.SZ",
      "name": "股票名",
      "notes": {{"trend_structure": "站上MA25/MA60但MA120下行扣分", "entry_position": "距MA25 +5.2%进入追高区", "volume_price": "额1.04倍未达1.3倍", "rr_space": "盈亏比0.8:1不足1.5:1", "fundamental_risk": "现金流/营收口径待确认, 不作加分"}},
      "verdict": "重点关注",
      "thesis": "优势:扣非+22.8%且负债34.3%; 技术:站上MA60破前20日高; 短板:MA120仍下行",
      "top_risk": "不超过40字, 最需要盯的一个风险点"
    }}
  ]
}}
字段约束:
- 不要输出 score / scores 字段——五维分与总分由系统计算并已给出, 模型自报数字会被忽略;
- notes 必须包含 trend_structure/entry_position/volume_price/rr_space/fundamental_risk 五个键, 每维不超过36字, 应与系统该维扣分项一致或补充定性依据(依据须引用具体数据, 不允许空泛结论);
- thesis 不超过70字, 固定三段用「;」分隔: `优势:...; 技术:...; 短板:...`, 每段必须有具体数据;
- picks 必须覆盖全部 {len(facts)} 只;
- verdict 只能取 {"、".join(VERDICTS)} 之一; verdict 只是质量标签, 不决定买入排名, 不得据此把高分股写进可买入候选。
注意: 不要输出 opportunity(交易机会)字段——它由系统按统一规则另行确定性计算, 批量列表与单股深挖共用同一结果, 不由你判断。历史突破信号已确认(历史确认线 breakout_buffer_price)不代表当前突破入场成立: 当前入场只看当前收盘 vs 当前观察突破位 current_breakout_level(前20日高, 不含当日)与当日额/20日均额≥1.3倍; 突破首日(初步突破)、临界观察(收盘未站上确认线)不会被系统判为成熟; 盈亏比按统一第一防守位/第一目标位公式计算。score 是当前波段买入机会评分, 与质量标签是两个独立维度; 高分但硬性门槛未通过时仍不是当前可买入候选。"""

def _one_user_prompt(fact: dict[str, Any], pick: dict[str, Any] | None, as_of: date, extra: str) -> str:
    tech, fin = facts_tables([fact])
    age_val = fact.get("sig_age")
    if age_val is None:
        age_val = fact.get("dy_age")
    sig_date_val = fact.get("signal_trigger_date") or fact.get("sig_date")
    bo_date_val = fact.get("breakout_trigger_date") or fact.get("breakout_date")
    signals_text = "；".join(
        f"{s.get('id')}({s.get('label')}, 触发日 {s.get('trigger_date')})"
        for s in (fact.get("signals") or []) if isinstance(s, dict)
    ) or "-"
    head = f"""标的: {fact['symbol']} {fact['name']}, 评估日 {as_of}。

【行情与技术面】
{tech}

【财务与事件】
{fin}

【关键价位与信号快照】
价位(复权口径, 与距MA25%同口径, 均为技术观察位而非买卖承诺): MA5 {_f(fact.get('ma5_price'))} / MA25 {_f(fact.get('ma25_price'))} / MA60 {_f(fact.get('ma60_price'))} / MA120 {_f(fact.get('ma120_price'))}(趋势{fact.get('ma120_trend') or '未知'}, 当前距MA120 {_pct(fact.get('ma120_bias'))}%) / 前20日高(不含当日) {_f(fact.get('hh20_prev_price'))} / 20日高 {_f(fact.get('hh20_price'))} / 60日高 {_f(fact.get('hh60_price'))} / 20日低 {_f(fact.get('ll20_price'))} / 60日低 {_f(fact.get('ll60_price'))}。
信号日期字段(两套独立信号, 不得混用):
- 策略信号 signal_trigger_date = {sig_date_val or '-'} / 信号日收盘 {_f(fact.get('sig_close'))} / 信号日距MA25 {_pct(fact.get('sig_ma25_bias'))}% / 信号日距MA120 {_pct(fact.get('sig_ma120_bias'))}% / 信号后累计涨幅 {_pct(fact.get('sig_ret_since'))}% / 当前{'仍有效' if fact.get('sig_valid') else ('已失效' if fact.get('sig_valid') is not None else '未知')} / 距今 {_f(age_val, 0)} 个交易日。
- 突破信号 breakout_trigger_date = {bo_date_val or '-'} / 突破状态(系统按前20日高+{BREAKOUT_BUFFER*100:.1f}%缓冲统一判定): {fact.get('breakout_status') or '数据不足'} / 历史突破位 {_f(fact.get('breakout_level'))} / 历史确认线(缓冲位) {_f(fact.get('breakout_buffer_price'))} / 距今 {fact.get('breakout_days') if fact.get('breakout_days') is not None else '-'} 个交易日 / 触发日量能达标 {'是' if fact.get('breakout_volume_ok') is True else ('否' if fact.get('breakout_volume_ok') is False else '数据不足')}。
- 当前交易观察突破位 current_breakout_level(前20日高, 不含当日) = {_f(fact.get('hh20_prev_price'))} / 当前收盘 = {_f(fact.get('raw_close') or fact.get('close'))} / 当前额/20日均额 = {_f(fact.get('amount_ratio_20d'))}倍。
- 信号ID清单: {signals_text}。
规则: 策略信号与突破信号是两条独立信号; 提到策略信号日期只能引用 signal_trigger_date({sig_date_val or '-'}), 提到突破信号日期只能引用 breakout_trigger_date({bo_date_val or '-'}), 禁止把两个日期都称为同一个“系统突破信号”, 也不得用其中一个日期代替另一个。历史确认线 breakout_buffer_price({_f(fact.get('breakout_buffer_price'))}) 只用于判断历史突破信号是否成立(次日收盘≥确认线为历史价格突破确认; 收盘在历史突破位与确认线之间为临界观察; 收盘低于历史突破位为突破失败), 不得用历史确认线判断当前是否形成新的交易机会; 当前是否形成交易机会只看当前收盘 vs 当前观察突破位 current_breakout_level({_f(fact.get('hh20_prev_price'))}) 与当前量能。
"""
    pe = _num(fact.get("pe_ttm"))
    pb = _num(fact.get("pb"))
    flow_days = int(fact.get("main_flow_days") or 0)
    if flow_days:
        streak = fact.get("main_flow_streak")
        streak_val = int(streak) if isinstance(streak, (int, float)) else 0
        streak_text = (
            f"连续{abs(streak_val)}日净流入" if streak_val > 0
            else (f"连续{abs(streak_val)}日净流出" if streak_val < 0 else "当日无连续方向")
        )
        flow_ratio = _num(fact.get("main_flow_ratio_pct"))
        flow_block = (
            f"主力净流入(亿元, 数据截至 {fact.get('flow_latest_date') or '-'}): "
            f"当日 {_f(fact.get('main_net_inflow_yi'))} / 5日合计 {_f(fact.get('main_flow_5d_yi'))} / "
            f"10日合计 {_f(fact.get('main_flow_10d_yi'))}; "
            f"当日主力净流入占成交额 {(_f(flow_ratio) + '%') if flow_ratio is not None else '-'}; 方向: {streak_text}。"
        )
    else:
        flow_block = "主力资金流数据不足, 不得臆测主力进出。"
    rating_count = int(fact.get("rating_count") or 0)
    if rating_count:
        target_avg = _num(fact.get("rating_target_avg"))
        upside = _num(fact.get("rating_target_upside"))
        recent_bits = "；".join(
            f"{r.get('date')} {r.get('org') or '-'} {r.get('rating') or '-'}"
            + (f"(目标价{_f(r.get('target_price'))})" if r.get("target_price") else "")
            for r in (fact.get("rating_recent") or [])
        )
        rating_block = (
            f"近180日机构评级 {rating_count} 条 / {fact.get('rating_org_count') or 0} 家机构 / "
            f"买入{fact.get('rating_buy_count') or 0}条、增持{fact.get('rating_add_count') or 0}条; "
            f"最新: {fact.get('rating_latest_date') or '-'} {fact.get('rating_latest_org') or '-'} {fact.get('rating_latest_name') or '-'}; "
            f"目标价均值 {(_f(target_avg) + '元') if target_avg else '数据不足'}"
            f"{f'(距现价 {upside * 100:+.1f}%)' if upside is not None else ''}。"
            + (f"明细: {recent_bits}。" if recent_bits else "")
        )
    else:
        rating_block = "近180日无机构评级记录(数据不足, 不得编造机构观点或目标价)。"
    # 风险事项按三态明确输出: 已覆盖0项 / 已覆盖发现风险 / 未覆盖(未知, 不是0)。
    cov_text = risk_status_text(fact)
    risk_lines: list[str] = []
    reduce_note = cov_text.get("reduce_plan", "执行中减持: 未覆盖(数据未知，不得当作0)")
    if fact.get("n_active"):
        reduce_note += f"（最近结束日 {fact.get('active_end') or '-'}）"
    risk_lines.append(f"- {reduce_note}")
    unlock_note = cov_text.get("share_unlock", "未来90日解禁: 未覆盖(数据未知，不得当作0)")
    if fact.get("unlock_count_90d"):
        unlock_events = "；".join(
            f"{e.get('free_date')} 解禁比例 {_f(e.get('ratio_pct'))}%"
            for e in (fact.get("unlock_next") or [])
        )
        unlock_note += f"（明细: {unlock_events}）"
    risk_lines.append(f"- {unlock_note}")
    f10_note = cov_text.get("f10_risk", "近60日风险公告: 未覆盖(数据未知，不得当作0)")
    f10_list = [
        f"{r.get('date')} {r.get('type')}: {r.get('title')}"
        for r in (fact.get("f10_risks") or [])
    ]
    if f10_list:
        f10_note += "（明细: " + "；".join(f10_list) + "）"
    risk_lines.append(f"- {f10_note}")
    risk_lines.append(
        "- 三态口径: 已覆盖且0项=确认无风险; 已覆盖且发现=按风险列示; "
        "未覆盖=数据未知, 报告必须写“数据未覆盖/未知”, 不得写成0项或“无风险”。"
    )
    risk_block = "\n".join(risk_lines)
    head += f"""
【核心财务与估值(系统按最新已披露财报计算, 非实时一致预期)】
总市值 {_f(fact.get('total_cap_yi'), 1)}亿 / PE(TTM) {f"{pe:.1f}倍" if pe is not None else '不适用或数据不足'} / PB {f"{pb:.2f}倍" if pb is not None else '不适用或数据不足'} / TTM归母净利 {_f(fact.get('ttm_net_income_yi'))}亿 / TTM营收 {_f(fact.get('ttm_revenue_yi'))}亿 / 归母净资产 {_f(fact.get('equity_yi'))}亿 / 报告期 {fact.get('valuation_period') or fact.get('period_end') or '-'} / 估值状态: {fact.get('valuation_note') or '数据不足'}。
财务口径核验: 报告期 {fact.get('period_end') or fact.get('valuation_period') or '-'} / 同报告期累计营收 {_f(fact.get('revenue_period_yi'))}亿 / 同报告期经营现金流 {_f(fact.get('ocf_yi'))}亿 / 同报告期现金流营收比 {_f(fact.get('ocf_to_rev'))}% (核验状态: {fact.get('ocf_to_rev_status') or '数据缺失'}; 同报告期重算值 {_f(fact.get('ocf_to_rev_calc'))}%) / TTM经营现金流 {_f(fact.get('ttm_ocf_yi'))}亿 / TTM现金流营收比 {_f(fact.get('ttm_ocf_to_rev_pct'))}%。
口径: PE=总市值÷TTM归母净利, PB=总市值÷最新归母净资产, 均由系统按公告日<评估日的本地财报计算; 无行业横向对比与历史分位数据, 不得编造。
期间规则: 同报告期累计与TTM是两套口径, 不得交叉相除(例如不得用同报告期经营现金流÷TTM营收); 口径待确认的字段只能中性引用且不得作为加分依据。

【资金流与市场情绪(近10个交易日主力资金)】
{flow_block}

【机构评级与风险事项】
机构评级: {rating_block}
风险事项: {risk_block}
"""
    # 系统统一机会判定: 与批量列表同源, 单股深挖必须沿用, 不得自行另判一个等级。
    opp = compute_opportunity(fact)
    bd_decision = fact.get("score_breakdown") or compute_score_breakdown(fact)
    buy_dec = compute_buy_decision(fact, bd_decision, opp)
    gate_text = " / ".join(
        f"{g['label']}={'通过' if g['ok'] else '未通过(' + g['detail'] + ')'}"
        for g in buy_dec["gates"].values()
    )
    trend = classify_trend(fact)
    liq = classify_liquidity(fact)
    levels = opp.get("levels") or compute_trade_levels(fact)
    comp = fact.get("data_completeness") or data_completeness(fact)
    chk = opp.get("checks") or {}
    buyable_txt = "是" if buy_dec["buyable"] else "否"
    entry_path_text = {
        "breakout": "当前突破入场路径(当前收盘>观察突破位+当日额≥20日均额1.3倍+突破已确认)",
        "pullback": "当前回踩入场路径(收盘贴近MA25±3%且站上MA60)",
        "both": "当前突破入场路径与回踩路径同时成立",
        "none": "当前无有效入场路径(历史信号成立不代表当前入场成立)",
    }.get(str(chk.get("entry_path") or ""), "未知")
    plan_info = opp.get("plan_mode") or {}
    plan_text = str(plan_info.get("text") or "-")
    fr_dim = (bd_decision.get("fundamental_risk") or {})
    risk_sub_text = " / ".join(
        f"{s.get('label')}{s.get('score')}/{s.get('max')}" for s in (fr_dim.get("subs") or [])
    ) or "-"
    def _yn(v: Any) -> str:
        return "是" if v is True else ("否" if v is False else "-")
    rr_val = chk.get("rr")
    rr_text = f"{rr_val:.2f}:1" if isinstance(rr_val, (int, float)) else "无上方压力位/数据不足"
    def _comp_line(key: str, label: str) -> str:
        g = comp.get(key) or {}
        miss = "、".join(g.get("missing") or [])
        tail = f", 缺失: {miss}" if miss else ""
        prefix = f"{label} " if label else ""
        return f"{prefix}{g.get('available', 0)}/{g.get('total', 0)}{tail}"
    ext_obj = comp.get("extended") or {}
    if ext_obj.get("checked"):
        ext_groups = ext_obj.get("groups") or {}
        ext_bits = []
        for key, label in (("valuation", "估值"), ("capital_flow", "主力资金"),
                           ("ratings", "机构评级"), ("events", "解禁/风险公告")):
            g = ext_groups.get(key) or {}
            miss = "、".join(g.get("missing") or [])
            ext_bits.append(f"{label} {g.get('available', 0)}/{g.get('total', 0)}" + (f"(缺{miss})" if miss else ""))
        ext_text = f"扩展信息完整度 {ext_obj.get('pct')}%: " + " / ".join(ext_bits)
    else:
        ext_text = "扩展信息完整度: 未补齐(批量评分不包含估值/主力资金/机构评级/解禁事件, 单股分析时才补齐)"
    head += f"""
【系统波段买入决策(必须完全沿用, 不得自行另判)】波段评分 {buy_dec['score']:.0f}/100 · 档位 {buy_dec['grade']} · 交易状态 {buy_dec['status']} · 当前是否可买入 {buyable_txt} · 入场方式 {buy_dec['entry_method']} · 持仓周期 {buy_dec['hold_days']}个交易日。
硬性门槛五条: {gate_text}
等待条件及对应价格: {buy_dec['wait_for']}
规则: 只有五条硬性门槛(有效入场路径/盈亏比≥1.5:1/位置未严重偏离/关键支撑有效/无重大风险事项)全部通过且评分≥85 才是「当前可买入候选」; 任一门槛不通过时最高只能归为等待机会, 不得写成当前可买入候选; 评分高不代表一定可以买, 质量标签仅作辅助、不决定买入排名。
【系统统一交易机会判定(必须与批量列表一致)】等级: {opp['level']}。判定依据: {opp['reason']}。
历史突破信号 vs 当前入场(不得混淆):
- 历史价格突破信号={_yn(chk.get('historical_price_breakout_confirmed'))}(触发日 {bo_date_val or '-'} / 历史突破位 {_f(fact.get('breakout_level'))} / 历史确认线 {_f(fact.get('breakout_buffer_price'))}; 确认线只用于判断历史信号是否成立);
- 历史突破信号触发时量能={_yn(chk.get('historical_breakout_volume_ok'))} / 历史突破信号成立(价格+触发日量能)={_yn(chk.get('historical_breakout_confirmed'))};
- 当前观察突破位 current_breakout_level={_f(chk.get('current_breakout_level'))}(前20日高, 不含当日) / 当前收盘={_f(fact.get('raw_close') or fact.get('close'))} / 当前价格突破条件(收盘>观察突破位)={_yn(chk.get('current_price_breakout_ready'))} / 当前量能确认(当日额/20日均额≥1.3倍)={_yn(chk.get('volume_confirmed'))} / 当前量价突破条件={_yn(chk.get('current_volume_price_breakout_ready'))} / 当前突破入场条件(当前量价突破成立且突破已次日确认)={_yn(chk.get('current_breakout_entry_ready'))} / 回踩入场条件(收盘贴近MA25±3%且站上MA60)={_yn(chk.get('pullback_entry_ready'))}。
历史突破信号已确认但当前收盘未站上观察突破位时, 必须写成「历史突破信号：已确认(历史确认线X元)；当前突破入场条件：未成立；交易机会：待确认」这类分层表述, 不得写成当前突破入场成立或交易机会成熟, 也不得用历史确认线判断当前是否形成新交易机会。
交易机会分层: 历史突破信号确认 ≠ 当前价格突破条件 ≠ 当前量价突破条件 ≠ 当前突破入场条件 ≠ 交易机会成熟。当前收盘未站上观察突破位或当日额/20日均额未达1.3倍或盈亏比不足时, 不得把“突破确认”直接等同于“交易成熟”。
量能口径(两个指标不得混用): 额/20日均额 amount_ratio_20d = {_f(chk.get('amount_ratio_20d'))}倍(放量确认只看它, ≥1.3倍才算确认) / 量比 volume_ratio = {_f(chk.get('volume_ratio'))}(当日量/前20日均量, 仅参考, 不得代替额/20日均额)。
量化检查: 位置合理={_yn(chk.get('position'))} / 量能确认(额/20日均额≥1.3)={_yn(chk.get('volume_confirmed'))} / 当前价格突破条件={_yn(chk.get('current_price_breakout_ready'))} / 当前量价突破条件={_yn(chk.get('current_volume_price_breakout_ready'))} / 回踩入场条件={_yn(chk.get('pullback_entry_ready'))} / 当前突破入场条件={_yn(chk.get('current_breakout_entry_ready'))} / 入场路径={entry_path_text} / 系统突破状态={fact.get('breakout_status') or '数据不足'} / 中长期趋势改善已确认={_yn(chk.get('mid_long_trend'))} / 信号有效={_yn(chk.get('signal'))} / 盈亏比≥{RR_MIN:g}:1={_yn(chk.get('risk_reward'))}(参考盈亏比{rr_text})。以上各项分开判定, 不得把突破确认与回踩到位合成一项。
系统交易计划模式判定(必须沿用, 不得自行改成“偏向方案B突破路径观察”): {plan_text}
基本面与风险评分子项(固定五项, 与总分一致): {risk_sub_text}。解释基本面与风险分时必须落到对应子项(成长能力/盈利能力/现金流与盈利质量/财务安全性/波动与事件风险), 不得只说“风险可控”而不列扣分项。
当前交易机会由客观规则(当前收盘是否站上观察突破位、当日额/20日均额≥1.3、当前突破入场或回踩入场、中长期趋势改善已确认、距MA25是否追高、信号有效性、统一盈亏比公式)确定性算出; 你的任务是核对事实是否支持它、并解释理由, 不得另行改判为其他等级。若你发现事实与该系统结论矛盾, 明确指出矛盾点, 但仍按系统等级输出, 并说明分歧原因。注意: MA120下行只代表长期趋势尚未转强, 不等同结构恶化, 不应表述为"结构恶化"。

【统一盈亏比口径(系统计算, 不得自行更换防守位)】
参考观察价 {_f(levels.get('observe_price'))} / 第一防守位 {_f(levels.get('support1'))} / 第二防守位 {_f(levels.get('support2'))} / 第一目标位 {_f(levels.get('target1'))} / 第二目标位 {_f(levels.get('target2'))} / 盈亏比 {rr_text} / 计算状态 {levels.get('status') or '数据不足'}。
公式: 第一防守位=现价下方最近有效支撑(MA25/MA60/20日低中最高者, 不使用MA5); 第一目标位=现价上方最近压力(前20日高/20日高/60日高中最低者); 盈亏比=(第一目标位-现价)/(现价-第一防守位)。不得为改善盈亏比临时把防守位换到更近的MA5。

【数据完整度(两个指标分开统计)】
- 核心评分数据完整度 {comp.get('core_pct', comp.get('overall_pct', 0))}%: 技术面 {_comp_line('technical', '')} / 财务 {_comp_line('financial', '')} / 信号 {_comp_line('signal', '')}
- {ext_text}
缺失字段须在对应章节写"数据不足", 不得臆测。

【系统趋势三周期判定(仅作位置背景, 不需单独成节)】
- 短期趋势: {trend['short']}
- 中期趋势: {trend['mid']}
- 长期趋势: {trend['long']}

【系统流动性判定】{liq['level']}: {liq['note']}。低换手率不等于低流动性, 须结合20日均额、5日均额连续性与流通市值判断。
"""
    if pick:
        scores = pick.get("scores") or {}
        bd = pick.get("score_breakdown") or {}
        score_part = (
            f"(趋势结构{scores.get('trend_structure')}/25 买入位置{scores.get('entry_position')}/25 "
            f"量价配合{scores.get('volume_price')}/15 盈亏空间{scores.get('rr_space')}/20 "
            f"基本面风险{scores.get('fundamental_risk')}/15)"
            if scores else ""
        )
        detail_lines: list[str] = []
        for key, label in (("trend_structure", "趋势结构"), ("entry_position", "买入位置"),
                           ("volume_price", "量价配合"), ("rr_space", "盈亏比与空间"),
                           ("fundamental_risk", "基本面与风险")):
            dim = bd.get(key) or {}
            if not dim:
                continue
            dim_items = dim.get("items") or []
            if dim.get("subs"):
                sub_bits = []
                for s in dim.get("subs") or []:
                    s_items = s.get("items") or []
                    s_txt = "；".join(
                        f"{it.get('item')}{int(it.get('delta', 0)):+d}({it.get('detail') or ''})"
                        for it in s_items
                    ) if s_items else "未扣分"
                    sub_bits.append(f"{s.get('label')} {s.get('score')}/{s.get('max')}[{s_txt}]")
                dots = "；".join(sub_bits)
            elif dim_items:
                dots = "；".join(
                    f"{it.get('item')}{int(it.get('delta', 0)):+d}({it.get('detail') or ''})"
                    for it in dim_items
                )
            else:
                dots = "未触发扣分项"
            detail_lines.append(
                f"- {label} {dim.get('score', '-')}/{dim.get('max', '-')}: {dim.get('basis') or ''} | 扣分项: {dots}"
            )
        breakdown_text = "\n".join(detail_lines) if detail_lines else "无评分明细"
        rule_ver = pick.get("score_rule_version") or bd.get("rule_version") or SCORE_RULE_VERSION
        digest_txt = pick.get("score_input_digest") or fact.get("score_input_digest") or bd.get("input_digest") or "-"
        head += f"""
【上一轮横向排序结论(五维波段评分由程序统一扣分规则计算, 不得自行编造分数)】波段评分 {pick.get('score')}{score_part}, 质量标签「{pick.get('verdict')}」(仅辅助、不决定买入排名), 理由: {pick.get('thesis')}; 主要风险: {pick.get('top_risk')}。
评分审计: 规则版本 {rule_ver} / 规则代码哈希 {pick.get('score_rule_hash') or fact.get('score_rule_hash') or bd.get('rule_hash') or SCORE_RULE_HASH} / 数据快照日 {pick.get('data_as_of') or fact.get('data_as_of') or as_of} / 输入指纹 {digest_txt}。
评分明细(与批量完全一致):
{breakdown_text}
"""
    if extra:
        head += f"\n【用户额外关注】{extra}\n"
    head += f"""
请按以下固定结构输出中文 markdown(每节 2~4 句, 必须引用上面给出的具体数字, 没有数据就写“数据不足”):

## 一句话结论
一句话概括: 财务质量、估值与当前交易位置是否匹配, 处于什么阶段。

## 核心财务亮点
从【财务与事件】与【核心财务与估值】两块数据中提炼 2~3 个最扎实的亮点(如扣非增速高于营收增速、毛利率/ROE 水平、同报告期经营现金流对净利润的覆盖、负债率、近4期营收/归母净利趋势改善), 每条必须引用具体数字并说明它意味着什么; 同时必须点出 1~2 个短板或疑点(如营收增速偏低、扣非增速明显落后营收、毛利率一般、增收不增利、利润增而现金流恶化、负债偏高、TTM 亏损), 对应系统基本面与风险子项(成长能力/盈利能力/现金流与盈利质量/财务安全性/波动与事件风险)的扣分项, 不得因营收高增而省略。
数据口径: 同报告期累计与TTM两套口径分开引用, 不交叉相除; 现金流/营收只引用核验通过的数值; 口径待确认的字段只能中性引用, 不得作为加分依据(不得当作亮点); 标记为财务数据异常的字段不得用于正面或负面判断。没有突出亮点就直说“财务无突出亮点”, 不得硬夸。

## 估值与市场情绪
估值: 引用系统给的 PE(TTM)、PB、总市值、TTM 归母净利/营收、报告期与估值状态; 若净利润为负、PE/PB 不适用或数据不足, 如实写明。无行业横向对比与历史估值分位数据, 不得编造“低估/高估/行业平均”, 只说明当前绝对估值水平与盈利增速/盈利质量是否匹配。
市场情绪: 综合主力资金当日/5日/10日净流入与连续方向、当日成交额/量比/换手率、20日波动率、20日涨停次数、股价距MA25%与距60日高%, 判断资金参与度与情绪偏暖/偏冷; 若价格与资金背离(资金净流入但股价滞涨, 或缩量上涨)要明确指出。流动性引用系统判定, 不得只因5日换手率低就判定流动性差或情绪冷(换手率低只作活跃度偏低的观察项)。无龙虎榜/北向/融资数据, 不得编造。

## 机构观点与风险
机构观点: 只用【机构评级与风险事项】里的评级数据(评级条数/机构数/买入增持分布/最新评级/目标价均值与距现价空间); 无评级记录就写“近180日无机构评级记录”, 目标价缺失写“目标价数据不足”, 不得把评级扩写成未提供的研报逻辑或买卖建议。
风险事项: 逐条列出系统给出的执行中减持计划、未来90日解禁(日期/数据源给出的解禁比例)、近60日风险公告(诉讼/处罚/问询/业绩预亏/质押等); 没有就写“未发现系统覆盖的减持/解禁/风险公告”。这些事项不得省略或淡化。

## 潜在看点与风险
- 潜在看点(2~3条): 必须是前面事实的组合推论(例如“扣非增速高于营收增速且经营现金流覆盖净利, 盈利质量改善”“主力5日净流入且站上MA60, 结构未恶化”), 每条注明依据的具体数字; 不得写空泛概念或编造催化事件(如新产品/订单/政策)。
- 潜在风险(2~3条): 从基本面(增长/现金流/负债/估值)、资金与技术位置(追高/偏离MA25/信号失效/跌破关键位)、事件(减持/解禁/风险公告)中挑最相关的, 每条给出可跟踪的观察指标或触发条件(如“下一份季报营收增速能否回升”“收盘是否跌破MA60价22.10元”)。
- 日期引用规则(必须遵守): 提到策略信号日期只能写 signal_trigger_date({sig_date_val or '-'}); 提到突破信号日期只能写 breakout_trigger_date({bo_date_val or '-'}); 两者是不同信号, 不得把两个日期都称为同一个“系统突破信号”, 也不得混用; 若本节未涉及突破, 不要凭空写突破触发日。

## 交易计划
用【关键价位】的实际价格标注观察位(技术参考位, 非买卖承诺), 不编造精确成交价。必须先判断当前更适合哪种模式, 再把两套条件分开写——不要把"回踩企稳"与"放量突破站稳压力位"混成一句自相矛盾的条件:

【模式判断】必须直接沿用系统交易计划模式判定, 不得自行改成“偏向方案B突破路径观察”: {plan_text}。关键价位用途: 历史确认线 {_f(fact.get('breakout_buffer_price'))} 只用于判断历史信号是否成立; 当前观察突破位 current_breakout_level={_f(chk.get('current_breakout_level'))}(前20日高, 不含当日)用于判断当前价格突破条件; 当前收盘={_f(fact.get('raw_close') or fact.get('close'))}。当前收盘低于观察突破位或量能未达标时, 必须写成“当前不属于有效突破入场状态, 优先观察方案A回踩确认; 若后续收盘突破{_f(chk.get('current_breakout_level'))}元并满足量能条件, 再切换为方案B突破确认”。

【方案A 回踩确认】(适合当前偏离均线、尚未突破压力)
1. 股价回踩MA25价或MA60价附近;
2. 回踩过程中成交量逐步缩小(缩量回踩), 且不出现放量破位;
3. 随后重新站上MA5价并伴随量能恢复, 才形成介入线索;
4. 回踩阶段不要求放量——放量应出现在重新站上MA5之后的反弹确认, 顺序不可颠倒。

【方案B 放量突破】(适合已贴近或突破压力)
有效突破判定规则(避免假突破, 系统统一执行):
- 以收盘价判定, 不能仅凭盘中触及——盘中冲破但收盘回落不算突破;
- 缓冲与确认线统一: 突破基准=前20日高(不含当日), 触发/确认线=基准×(1+{BREAKOUT_BUFFER*100:.1f}%)(初始参数, 后续用跟踪统计验证, 不得自行更改); 只做定性说明时须与系统突破状态一致;
- 状态判定: 初步突破(当日收盘站上触发线) / 临界观察(后续收盘在突破位与确认线之间, 继续观察) / 价格突破确认(后续收盘≥确认线, 仅代表价格条件) / 突破失败(后续收盘低于突破位); 触发日量能达标才叫量价突破确认, 再叠加趋势/位置/盈亏比等条件才叫突破交易成熟;
- 失效降级: 初步突破与临界观察不得当作有效趋势突破, 突破失败按"待确认/暂不成熟"处理。
条件:
1. 收盘价高于"前20日高(不含当日)"——必须用不含当日的基准, 不能用含当日的20日高自证;
2. 当日成交额达20日均额1.3倍以上作为初步参考;
3. 收盘无明显冲高回落(收盘站稳, 非盘中假突破);
4. 若进一步突破60日高, 需再观察次日持续性。

【不介入条件】已明显偏离MA25(追高)、缩量滞涨、收盘跌回均价下方、信号已失效等情形。

【失效条件分层】不要把所有均线破位混为一谈:
- 收盘有效跌破MA60价: 短期支撑失守, 走势转弱(第一层);
- 进一步跌破MA25价: 下方均线支撑也失守, 结构进一步恶化(第二层);
- 信号快照显示原始信号已失效或已过期, 同样构成信号层面的失效。

【次日策略】分别给高开、平开、低开三种情形的应对逻辑(只给条件与方向, 不给具体价位)。

## 交易机会评估
本系统评的是当前是否值得买, 不是长期质量排名: 质量标签高只说明公司/趋势好, 不代表当下适合买。
波段评分、档位、交易状态与五条硬性门槛已由系统按统一规则算出(见开头【系统波段买入决策】), 本节的结论必须与之完全一致。逐项核对并解释为何成立:
- 五条硬性门槛(必须逐条写明通过/未通过及原因): {gate_text}
- 当前是否可买入: {buyable_txt}; 交易状态: {buy_dec['status']}; 等待条件及对应价格: {buy_dec['wait_for']}
- 是否追高: 距MA25%、短期涨幅是否过大。
- 是否接近支撑: 当前价距MA25价/MA60价/20日低还有多远。
- 历史突破信号(必须与当前入场分开): 历史价格突破信号={_yn(chk.get('historical_price_breakout_confirmed'))}(触发日 breakout_trigger_date={bo_date_val or '-'}, 历史确认线 {_f(fact.get('breakout_buffer_price'))}元仅用于判断历史信号), 历史触发日量能={_yn(chk.get('historical_breakout_volume_ok'))}, 历史突破信号成立={_yn(chk.get('historical_breakout_confirmed'))}。历史信号成立不代表当前入场成立。
- 当前入场条件(必须按当前收盘与观察突破位写清): 当前观察突破位={_f(chk.get('current_breakout_level'))}元(前20日高, 不含当日) / 当前收盘={_f(fact.get('raw_close') or fact.get('close'))}元 / 当前价格突破条件(收盘>观察突破位)={_yn(chk.get('current_price_breakout_ready'))} / 当前量价突破条件(再叠加当日额/20日均额≥1.3倍)={_yn(chk.get('current_volume_price_breakout_ready'))} / 当前突破入场条件(当前量价突破成立且突破已次日确认)={_yn(chk.get('current_breakout_entry_ready'))} / 回踩入场条件={_yn(chk.get('pullback_entry_ready'))}。不得用历史确认线({_f(fact.get('breakout_buffer_price'))})判断当前是否形成新的交易机会; 当前收盘低于观察突破位时, 必须写成「历史突破信号：已确认；当前入场：未成立；交易机会：{opp['level']}」这类分层表述, 不得写成当前突破入场成立或交易机会成熟。
- 入场路径拆分: 系统判定当前入场路径为「{entry_path_text}」; 当前突破入场条件={_yn(chk.get('current_breakout_entry_ready'))}, 回踩入场条件={_yn(chk.get('pullback_entry_ready'))}。回踩路径与突破路径是两种不同交易条件, 后续分开统计胜率, 不得用“突破确认或回踩到位”一句混写。
- 是否有量能确认: 量能确认={_yn(chk.get('volume_confirmed'))}。只看「额/20日均额」amount_ratio_20d={_f(chk.get('amount_ratio_20d'))}倍是否达到1.3倍以上且收盘站稳; 量比 volume_ratio={_f(chk.get('volume_ratio'))} 是当日量/前20日均量的另一个指标, 仅作参考, 不得拿量比0.99、1.4等代替额/20日均额作量能确认。
- 盈亏比: 直接引用【统一盈亏比口径】的参考价/第一防守位/第一目标位/第二目标位/盈亏比/计算状态; 系统已按固定公式核算并纳入统一机会规则(成熟档要求≥{RR_MIN:g}:1, 上方无压力位视为不阻塞; 数据不足不得判成熟), 不得自行改用MA5或其他支撑位重算; 若系统盈亏比显示数据不足, 如实说明无法量化。
- 信号有效性: 用信号快照判断属于"已失效 / 仍有效但已错过介入点 / 刚触发可观察"哪一种; 引用日期必须用对应字段: 策略信号写 signal_trigger_date({sig_date_val or '-'}), 突破信号写 breakout_trigger_date({bo_date_val or '-'}), 不得互换或合并为同一信号。
- 若事实与系统等级矛盾(如系统给"待确认"但你看到量能已达标), 明确指出并说明分歧, 但结论行仍用系统等级。

## 与批量排序结论的一致性
批量分是当前波段买入机会评分, 不代表长期质量; 当前可买入候选必须同时满足五条硬性门槛且评分≥85, 高分但门槛未通过的股票不得写成可买入候选。
若给出过上一轮排序结论: 明确说明本轮深挖是否支持它; 若评分靠前但门槛未通过, 必须解释为什么评分高却暂不可买(如位置偏离超过5%/盈亏比不足1.5:1/跌破MA60/重大风险); 发现数据或逻辑矛盾要直接指出, 不重复高分套话。

最后给四行系统结论(必须沿用系统判定, 不得改判):
`波段评分: __BUY_SCORE__/100`
`买入状态: __BUY_STATUS__`
`当前是否可买入: __BUYABLE__`
`等待条件及对应价格: __WAIT_FOR__`
并注明有效期(如“3 个交易日内有效”, 波段口径 10~30 个交易日)。不要输出免责声明。"""
    head = head.replace("__BUY_SCORE__", f"{buy_dec['score']:.0f}")
    head = head.replace("__BUY_STATUS__", str(buy_dec["status"]))
    head = head.replace("__BUYABLE__", buyable_txt)
    head = head.replace("__WAIT_FOR__", str(buy_dec["wait_for"]))
    return head


# ================================================================
# 调用与解析
# ================================================================

def _extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("AI 返回中没有 JSON 对象")
    raw = cleaned[start:end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raw2 = re.sub(r",\s*([}\]])", r"\1", raw)
        return json.loads(raw2)


def _parse_scores(raw: Any) -> dict[str, int | None]:
    """把模型返回的五维波段评分分项收敛到合法区间; 缺失/非法记 None。"""
    out: dict[str, int | None] = {}
    src = raw if isinstance(raw, dict) else {}
    for key, cap in SCORE_MAX.items():
        val = src.get(key)
        try:
            num = float(val)
        except (TypeError, ValueError):
            num = None
        if num is None or num != num:  # NaN
            out[key] = None
        else:
            out[key] = max(0, min(cap, int(round(num))))
    return out


def _parse_notes(raw: Any, limit: int = 40) -> dict[str, str]:
    """解析五维波段评分依据 notes: 仅保留已知键并截断, 缺失记空串。"""
    out = {k: "" for k in SCORE_MAX}
    src = raw if isinstance(raw, dict) else {}
    for key in SCORE_MAX:
        val = src.get(key)
        if val is None:
            continue
        text = str(val).strip()
        if text:
            out[key] = text[:limit]
    return out


def _pick_extras(fact: dict[str, Any]) -> dict[str, Any]:
    """落到 pick 上供前端展开行展示的系统判定字段(事实包未预置时现算)。"""
    trend = (
        {
            "short": fact.get("trend_short"),
            "mid": fact.get("trend_mid"),
            "long": fact.get("trend_long"),
        }
        if fact.get("trend_short")
        else classify_trend(fact)
    )
    liq = (
        {"level": fact.get("liquidity"), "note": fact.get("liquidity_note")}
        if fact.get("liquidity")
        else classify_liquidity(fact)
    )
    levels = compute_trade_levels(fact)
    comp = fact.get("data_completeness") or data_completeness(fact)
    breakdown = fact.get("score_breakdown") or compute_score_breakdown(fact)
    breakout_status = fact.get("breakout_status")
    breakout_level = fact.get("breakout_level")
    buffer_price = fact.get("breakout_buffer_price")
    if not breakout_status:
        close = _num(fact.get("raw_close")) or _num(fact.get("close"))
        hh20_prev = _num(fact.get("hh20_prev_price"))
        if close is not None and hh20_prev is not None:
            breakout_status = ("初步突破" if close > hh20_prev * (1 + BREAKOUT_BUFFER)
                               else "未突破")
            if breakout_level is None and breakout_status == "初步突破":
                breakout_level = hh20_prev
        else:
            breakout_status = "数据不足"
    if buffer_price is None and breakout_level is not None:
        buffer_price = breakout_level * (1 + BREAKOUT_BUFFER)
    opp = compute_opportunity(fact)
    layers = opp.get("breakout_layers") or fact.get("breakout_layers") or {}
    if not breakout_status:
        breakout_status = str(layers.get("status") or breakout_status)
    signal_date = fact.get("signal_trigger_date") or fact.get("sig_date")
    breakout_date = fact.get("breakout_trigger_date") or fact.get("breakout_date")
    signals = fact.get("signals")
    if not signals:
        signals = []
        if signal_date:
            signals.append({
                "id": f"strategy:{signal_date}", "type": "strategy", "label": "策略信号",
                "trigger_date": signal_date, "valid": fact.get("sig_valid"),
            })
        if breakout_date:
            signals.append({
                "id": f"breakout:{breakout_date}:{breakout_level}", "type": "breakout",
                "label": "突破信号", "trigger_date": breakout_date,
                "status": breakout_status, "volume_ok": fact.get("breakout_volume_ok"),
            })
    rule_ver = fact.get("score_rule_version") or SCORE_RULE_VERSION
    digest = fact.get("score_input_digest") or score_input_digest(fact)
    breakdown = dict(breakdown)
    breakdown.setdefault("rule_version", rule_ver)
    breakdown.setdefault("rule_hash", fact.get("score_rule_hash") or SCORE_RULE_HASH)
    breakdown.setdefault("input_digest", digest)
    decision = compute_buy_decision(fact, breakdown, opp)
    return {
        "buy_grade": decision["grade"],
        "buy_status": decision["status"],
        "buyable": decision["buyable"],
        "hard_gates_ok": decision["hard_gates_ok"],
        "hard_gates": decision["gates"],
        "failed_gates": decision["failed_gates"],
        "wait_for": decision["wait_for"],
        "entry_method": decision["entry_method"],
        "buy_decision": decision,
        "liquidity": liq["level"],
        "liquidity_note": liq["note"],
        "trend_short": trend["short"],
        "trend_mid": trend["mid"],
        "trend_long": trend["long"],
        "breakout_status": breakout_status,
        "breakout_level": breakout_level,
        "breakout_buffer_price": buffer_price,
        "breakout_date": breakout_date,
        "breakout_trigger_date": breakout_date,
        "breakout_volume_ok": fact.get("breakout_volume_ok"),
        "breakout_layers": layers,
        "signal_trigger_date": signal_date,
        "signals": signals,
        "trade_levels": levels,
        "data_completeness": comp,
        "score_breakdown": breakdown,
        "score_rule_version": rule_ver,
        "score_rule_hash": fact.get("score_rule_hash") or SCORE_RULE_HASH,
        "score_input_digest": digest,
        "entry_path": (opp.get("checks") or {}).get("entry_path"),
        "historical_breakout_confirmed": layers.get("historical_breakout_confirmed"),
        "historical_breakout_volume_ok": layers.get("historical_volume_ok"),
        "historical_price_breakout_confirmed": layers.get("historical_price_confirmed"),
        "current_breakout_level": (opp.get("checks") or {}).get("current_breakout_level"),
        "historical_confirm_line": buffer_price,
        "current_price_breakout_ready": layers.get("current_price_breakout_ready"),
        "current_volume_price_breakout_ready": layers.get("current_volume_price_breakout_ready"),
        "current_breakout_entry_ready": layers.get("current_breakout_entry_ready"),
        "pullback_entry_ready": layers.get("pullback_entry_ready"),
        "plan_mode": (opp.get("plan_mode") or {}).get("text"),
        "plan_mode_key": (opp.get("plan_mode") or {}).get("mode"),
        "plan_mode_prefer": (opp.get("plan_mode") or {}).get("prefer"),
        "amount_ratio_20d": fact.get("amount_ratio_20d"),
        "volume_ratio": fact.get("volume_ratio"),
        "data_as_of": fact.get("data_as_of"),
        "scored_at": fact.get("scored_at"),
    }


async def rank(facts: list[dict[str, Any]], as_of: date, strategy_name: str) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYS_RANK},
        {"role": "user", "content": _rank_user_prompt(facts, as_of, strategy_name)},
    ]
    text = await ai_provider.generate_ai_text(
        messages, temperature=0.2, max_tokens=None, timeout=420.0
    )
    data = _extract_json(text)

    by_sym = {f["symbol"]: f for f in facts}
    picks: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _program_scores(fact: dict[str, Any]) -> tuple[dict[str, int], float, dict[str, Any]]:
        """五维波段评分与总分一律由程序扣分规则计算, 不采信模型自报数字。"""
        bd = fact.get("score_breakdown") or compute_score_breakdown(fact)
        scores = {k: int((bd.get(k) or {}).get("score", 0)) for k in SCORE_MAX}
        return scores, float(bd.get("total", sum(scores.values()))), bd

    for item in data.get("picks") or []:
        sym = str(item.get("symbol") or "").strip()
        if sym not in by_sym or sym in seen:
            continue
        seen.add(sym)
        fact = by_sym[sym]
        verdict = str(item.get("verdict") or "").strip()
        # 交易机会由统一规则对同一份 fact 计算, 不采信模型自报的 opportunity,
        # 保证批量列表与单股深挖看到的是同一个等级与同一套判定理由。
        opp = compute_opportunity(fact)
        scores, score, breakdown = _program_scores(fact)
        model_notes = _parse_notes(item.get("notes"))
        # 分项依据以程序扣分项为准(与分数严格一致); 模型点评另存备查。
        score_notes = {k: _breakdown_note(breakdown.get(k) or {}) for k in SCORE_MAX}
        picks.append({
            "symbol": sym,
            "name": fact.get("name") or "",
            "score": score,
            "scores": scores,
            "score_breakdown": breakdown,
            "score_notes": score_notes,
            "score_notes_model": model_notes,
            "verdict": verdict if verdict in VERDICTS else "可跟踪",
            "opportunity": opp["level"],
            "opportunity_reason": opp["reason"],
            "opportunity_checks": opp["checks"],
            "thesis": str(item.get("thesis") or "").strip(),
            "top_risk": str(item.get("top_risk") or "").strip(),
            # 客观数据一并回传, 前端不重新拉
            "raw_close": fact.get("raw_close"),
            "float_cap_yi": fact.get("float_cap_yi"),
            "ma25_bias": fact.get("ma25_bias"),
            "ret20": fact.get("ret20"),
            "sig_age": fact.get("sig_age"),
            "dy_age": fact.get("dy_age"),
            "hit_strategies": fact.get("hit_strategies") or [],
            **_pick_extras(fact),
        })
    # 模型漏掉的标的补在末尾, 保证前端看到的数量与候选一致
    for f in facts:
        if f["symbol"] in seen:
            continue
        opp = compute_opportunity(f)
        scores, score, breakdown = _program_scores(f)
        picks.append({
            "symbol": f["symbol"], "name": f.get("name") or "", "score": score,
            "scores": scores,
            "score_breakdown": breakdown,
            "score_notes": {k: _breakdown_note(breakdown.get(k) or {}) for k in SCORE_MAX},
            "score_notes_model": {k: "" for k in SCORE_MAX},
            "verdict": "观望", "opportunity": opp["level"],
            "opportunity_reason": opp["reason"],
            "opportunity_checks": opp["checks"],
            "thesis": "模型未给出结论", "top_risk": "",
            "raw_close": f.get("raw_close"), "float_cap_yi": f.get("float_cap_yi"),
            "ma25_bias": f.get("ma25_bias"), "ret20": f.get("ret20"),
            "sig_age": f.get("sig_age"), "dy_age": f.get("dy_age"),
            "hit_strategies": f.get("hit_strategies") or [],
            **_pick_extras(f),
        })
    # 当前可买入候选优先, 其余按波段评分降序; 双排行榜由前端按 buyable 拆分。
    picks.sort(key=lambda x: (0 if x.get("buyable") else 1, x["score"] is None, -(x["score"] or 0)))

    return {
        "market": str(data.get("market") or "").strip(),
        "picks": picks,
        "coverage": len(seen),
        "buyable_count": sum(1 for p in picks if p.get("buyable")),
    }


async def analyze_stream(
    fact: dict[str, Any], pick: dict[str, Any] | None, as_of: date, extra: str = ""
) -> AsyncIterator[str]:
    messages = [
        {"role": "system", "content": SYS_ONE},
        {"role": "user", "content": _one_user_prompt(fact, pick, as_of, extra)},
    ]
    async for chunk in ai_provider.stream_ai_text(
        messages, temperature=0.4, max_tokens=None, timeout=300.0
    ):
        yield chunk


# ================================================================
# 结果落盘
# ================================================================

def result_dir(data_dir: Path) -> Path:
    d = data_dir / "user_data" / "ai_pick"
    d.mkdir(parents=True, exist_ok=True)
    return d


def result_path(data_dir: Path, strategy_id: str, as_of: date, scope: str = "") -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", strategy_id)
    suffix = f"__{scope}" if scope else ""
    return result_dir(data_dir) / f"{safe}_{as_of}{suffix}.json"


def save_result(
    data_dir: Path, strategy_id: str, as_of: date, payload: dict[str, Any], scope: str = "",
) -> dict[str, Any]:
    path = result_path(data_dir, strategy_id, as_of, scope)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_result(
    data_dir: Path, strategy_id: str, as_of: date, scope: str = "",
) -> dict[str, Any] | None:
    path = result_path(data_dir, strategy_id, as_of, scope)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def list_results(data_dir: Path, strategy_id: str, scope: str = "") -> list[dict[str, Any]]:
    """列出某策略所有已落盘的 AI 排序结果, 按交易日倒序。

    只读取每个结果文件的头部字段, 不把 facts / details 正文返回给列表页。
    scope 为空时只列全量结果, 不把筛选版本混进历史下拉。
    """
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", strategy_id)
    root = result_dir(data_dir)
    items: list[dict[str, Any]] = []
    for path in root.glob(f"{safe}_*.json"):
        stem = path.stem[len(safe) + 1:]
        if scope:
            if not stem.endswith(f"__{scope}"):
                continue
            stem = stem[: -len(scope) - 2]
        elif "__" in stem:
            continue
        try:
            day = date.fromisoformat(stem)
        except ValueError:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        picks = payload.get("picks") or []
        details = payload.get("details") or {}
        total = payload.get("total")
        items.append({
            "as_of": str(day),
            "generated_at": payload.get("generated_at"),
            "strategy_name": payload.get("strategy_name") or strategy_id,
            "total": total if isinstance(total, int) else len(picks),
            "picks": len(picks),
            "details": len(details),
            "top": sum(
                1 for p in picks
                if isinstance(p, dict) and p.get("verdict") == "重点关注"
            ),
            "_mtime": path.stat().st_mtime,
        })
    items.sort(key=lambda x: (x["as_of"], x["_mtime"]), reverse=True)
    for item in items:
        item.pop("_mtime", None)
    return items


def find_detail(
    data_dir: Path,
    strategy_id: str,
    symbol: str,
    exclude_as_of: date | None = None,
    scope: str = "",
) -> dict[str, Any] | None:
    """按交易日倒序找该标的最近一次已落盘的详情分析。

    用于跨日复用: 12-10 的候选里有很多在 12-08 已经深挖过, 不该因为
    换了一天就重新跑模型。返回值额外带 as_of 标明来源交易日。
    """
    skip = str(exclude_as_of) if exclude_as_of else None
    for item in list_results(data_dir, strategy_id, scope):
        # 当日已单独查过; 更不能借未来交易日的分析(回看历史时会污染结论)
        if skip and item["as_of"] >= skip:
            continue
        if not item["details"]:
            continue
        payload = load_result(data_dir, strategy_id, date.fromisoformat(item["as_of"]), scope)
        if not payload:
            continue
        detail = (payload.get("details") or {}).get(symbol)
        # 提示词换版后, 旧版详情的结构与口径已变, 不再跨日复用。
        if isinstance(detail, dict) and detail.get("content") and detail_is_current(detail):
            return {**detail, "as_of": item["as_of"]}
    return None


# ================================================================
# 评分规则代码哈希
# ================================================================

_RULE_SOURCE_FUNCS = (
    "classify_liquidity",
    "_mid_long_trend_improved",
    "_events_coverage",
    "build_risk_coverage",
    "risk_status_text",
    "compute_trade_levels",
    "compute_score_breakdown",
    "compute_opportunity",
    "compute_buy_decision",
    "_buy_grade_for",
    "_breakout_snapshot",
)


def _compute_rule_hash() -> str:
    """规则代码哈希: 评分/机会判定相关规则函数的源码 + 规则版本号。

    同一版本号下若有人改了扣分阈值/权重而漏升版本, 哈希会变化并使旧缓存失效;
    与 score_rule_version + score_input_digest 一起落盘, 任何分数变化都能区分
    「数据变化 / 规则代码变化 / 规则版本变化」。
    """
    digest = hashlib.sha256()
    digest.update(SCORE_RULE_VERSION.encode("utf-8"))
    for name in _RULE_SOURCE_FUNCS:
        fn = globals().get(name)
        if fn is None:
            continue
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            src = name
        digest.update(b"\0")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(src.encode("utf-8"))
    return digest.hexdigest()[:16]


SCORE_RULE_HASH = _compute_rule_hash()
