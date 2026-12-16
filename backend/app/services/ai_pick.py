"""AI 精选 — 对策略候选做横截面排序, 并按需逐只深挖。

设计取舍:
- 事实包只从本地 行情/财务/减持 三张表导出, 提示词明确禁止模型引用外部消息,
  避免"AI 编新闻"污染判断;
- 排序必须横截面比较才有意义, 所以一次调用看完全部候选 (候选通常 10~40 只);
- 逐只深度分析按需流式生成, 结果缓存回同一份结果文件, 二次查看不再耗 token;
- 排名结果落 user_data/ai_pick/{strategy_id}_{as_of}.json, 便于复盘对账。
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Any, AsyncIterator

import polars as pl

from app.services import ai_provider

logger = logging.getLogger(__name__)

PANEL_BARS = 90
# 全部策略候选汇总去重后可能达到几十只, 上限放宽到 120 (单策略实际数量远小于此)。
MAX_CANDIDATES = 120

VERDICTS = ("重点关注", "可跟踪", "观望", "回避")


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
        pl.col("volume").rolling_mean(20, min_periods=10).shift(1).over("symbol").alias("vma20"),
        pl.col("turnover_rate").rolling_mean(5, min_periods=3).over("symbol").alias("to5"),
        pl.col("turnover_rate").rolling_mean(20, min_periods=10).over("symbol").alias("to20"),
        pl.col("amount").rolling_mean(20, min_periods=10).over("symbol").alias("amt20"),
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
    return p.group_by("symbol", maintain_order=True).agg(agg).drop("date")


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
        ma25 = rec.get("ma25")
        ma60 = rec.get("ma60")
        hh60 = rec.get("hh60")
        float_shares = meta.get("float_shares") or rec.get("float_shares")
        float_cap = None
        if raw_close is not None and float_shares:
            float_cap = float(raw_close) * float(float_shares) / 1e8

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
            "vol_ratio20": (rec.get("volume") / rec["vma20"]) if rec.get("vma20") else None,
            "turnover5": rec.get("to5"),
            "turnover20": rec.get("to20"),
            "amount20_yi": (rec["amt20"] / 1e8) if rec.get("amt20") else None,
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
            "ocf_to_rev": rec.get("operating_cash_to_revenue"),
            "deducted_income_yi": (rec["deducted_net_income"] / 1e8)
            if rec.get("deducted_net_income") is not None else None,
            "ocf_yi": (rec["net_operating_cash_flow"] / 1e8)
            if rec.get("net_operating_cash_flow") is not None else None,
            "rev_seq": rec.get("rev_seq"),
            "ni_seq": rec.get("ni_seq"),
            "period_end": str(rec.get("period_end") or ""),
            "n_active": rec.get("n_active") or 0,
            "active_end": str(rec.get("active_end") or ""),
            "active_ratio": rec.get("active_ratio"),
            "dy_age": meta.get("_dy_age"),
            "sig_age": meta.get("_sig_age"),
            "sig_vol_ratio": meta.get("_sig_vol_ratio"),
            "listing_date": meta.get("listing_date"),
            # 全策略汇总时标记这只股票被哪些策略选中 (单策略模式为空)
            "hit_strategies": meta.get("_hit_strategies") or [],
        }
        out.append(facts)
    return out


def facts_tables(facts: list[dict[str, Any]]) -> tuple[str, str]:
    """把事实包压成两张紧凑表格, 控制 token 同时保留判断所需信息。"""
    # 全策略汇总模式才加「命中策略」列, 单策略模式表格保持原样。
    multi = any(f.get("hit_strategies") for f in facts)
    head1 = (
        "| 代码 | 名称 | 收盘 | 当日% | 5日% | 20日% | 60日% | 距MA25% | 站上MA60 | "
        "距60日高% | 20日量比 | 5日换手% | 20日均额(亿) | 20日波动% | 流通市值(亿) | 20日涨停 | 倍量阳距今"
        + (" | 命中策略" if multi else "") + " |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---"
        + ("|---" if multi else "") + "|\n"
    )
    lines1 = []
    for f in facts:
        above = f.get("above_ma60")
        hits = "/".join(f.get("hit_strategies") or [])
        line = (
            "| {sym} | {name} | {close} | {r1} | {r5} | {r20} | {r60} | {b25} | {a60} | {dh} | "
            "{vr} | {to5} | {amt} | {vol} | {cap} | {lu} | {age}".format(
                sym=f.get("symbol") or "", name=f.get("name") or "",
                close=_f(f.get("raw_close") or f.get("close")),
                r1=_pct(f.get("ret1")), r5=_pct(f.get("ret5")), r20=_pct(f.get("ret20")),
                r60=_pct(f.get("ret60")), b25=_pct(f.get("ma25_bias")),
                a60="是" if above else ("否" if above is not None else "-"),
                dh=_pct(f.get("dist_high60")), vr=_f(f.get("vol_ratio20")),
                to5=_f(f.get("turnover5")), amt=_f(f.get("amount20_yi"), 1),
                vol=_pct(f.get("vola20")), cap=_f(f.get("float_cap_yi"), 0),
                lu=_f(f.get("limit_up20"), 0), age=_f(f.get("dy_age"), 0),
            )
        )
        if multi:
            line += f" | {hits or '-'}"
        lines1.append(line + " |")

    head2 = (
        "| 代码 | 名称 | 营收同比% | 净利同比% | 扣非同比% | ROE% | 毛利率% | 净利率% | "
        "负债率% | 现金流/营收% | 扣非净利(亿) | 经营现金流(亿) | 近4期营收(亿) | 近4期归母净利(亿) | "
        "在执行减持 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines2 = []
    for f in facts:
        rev_seq = f.get("rev_seq")
        ni_seq = f.get("ni_seq")
        lines2.append(
            "| {sym} | {name} | {rev} | {ni} | {dni} | {roe} | {gm} | {nm} | {debt} | {ocf} | "
            "{dinc} | {ocfy} | {revseq} | {niseq} | {red} |".format(
                sym=f.get("symbol") or "", name=f.get("name") or "",
                rev=_f(f.get("revenue_yoy"), 1), ni=_f(f.get("net_income_yoy"), 1),
                dni=_f(f.get("deducted_yoy"), 1), roe=_f(f.get("roe"), 1),
                gm=_f(f.get("gross_margin"), 1), nm=_f(f.get("net_margin"), 1),
                debt=_f(f.get("debt_ratio"), 1), ocf=_f(f.get("ocf_to_rev"), 1),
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
    "你是一名 A 股短线交易研究员, 擅长把量价结构、资金活跃度与财务质量放在一起做横向比较。"
    "你只能使用用户提供的数据做判断, 严禁引入任何未提供的新闻、公告、研报、机构评级、行业景气度等信息;"
    "数据缺失时如实写“数据不足”, 不要推测。"
    "输出必须是严格的 JSON, 不要包含 markdown 代码块标记或任何解释性前后缀。"
)

SYS_ONE = (
    "你是一名 A 股短线交易研究员。你只能使用用户提供的客观数据做分析, "
    "严禁编造新闻、公告、研报、机构观点或行业数据; 数据不足处直接说明。"
    "输出中文 markdown, 结构固定, 语言克制具体, 不给投资建议式的确定性承诺。"
)


def _rank_user_prompt(facts: list[dict[str, Any]], as_of: date, strategy_name: str) -> str:
    tech, fin = facts_tables(facts)
    multi = any(f.get("hit_strategies") for f in facts)
    hit_hint = (
        "命中策略 = 该股被哪些子策略同时选中(多策略共振可作为加分线索, 但不要只看命中数量); "
        "本批为全部策略候选按个股去重后的合并结果。"
        if multi else ""
    )
    return f"""以下是策略「{strategy_name}」在 {as_of} 收盘筛出的 {len(facts)} 只候选,
数据来自本地行情库、财报库(按公告日对齐)与减持事件库。

【行情与技术面】
{tech}

【财务与事件】
{fin}

字段说明: 距MA25% = 收盘相对25日均线偏离; 20日量比 = 当日成交量 / 前20日均量;
20日波动% = 日收益20日标准差;
倍量阳距今 = 最近一次倍量阳线的交易日数(0=当日)。
{hit_hint}

请完成两件事:
1. 先判断这批标的当前所处的位置(是普遍刚启动、还是普遍已拉伸), 用一句话概括;
2. 对每只标的打分并排序。打分权重: 趋势与位置 30%、量价配合 25%、财务质量 25%、
   风险与流动性 20%。不要只按涨幅排序; 财务明显走弱、位置过度延伸(距MA25 大或逼近60日高)、
   换手过低导致流动性差的要给低分。

严格按此 JSON 结构输出(不要多余字段, 不要 markdown 围栏):
{{
  "market": "一句话概括这批候选的整体位置特征",
  "picks": [
    {{
      "symbol": "000001.SZ",
      "name": "股票名",
      "score": 72,
      "verdict": "重点关注",
      "thesis": "不超过60字, 说明为什么排在这个位置, 必须引用具体数据",
      "top_risk": "不超过40字, 最需要盯的一个风险点"
    }}
  ]
}}
要求: picks 必须覆盖全部 {len(facts)} 只, 按 score 从高到低排序; score 为 0~100 整数;
verdict 只能取 {"、".join(VERDICTS)} 之一。"""


def _one_user_prompt(fact: dict[str, Any], pick: dict[str, Any] | None, as_of: date, extra: str) -> str:
    tech, fin = facts_tables([fact])
    head = f"""标的: {fact['symbol']} {fact['name']}, 评估日 {as_of}。

【行情与技术面】
{tech}

【财务与事件】
{fin}
"""
    if pick:
        head += f"""
【上一轮横向排序结论】综合分 {pick.get('score')}, 定位「{pick.get('verdict')}」, 理由: {pick.get('thesis')}; 主要风险: {pick.get('top_risk')}。
"""
    if extra:
        head += f"\n【用户额外关注】{extra}\n"
    head += """
请按以下结构输出中文 markdown(每节 2~4 句, 必须引用上面给出的具体数字, 没有数据就写“数据不足”):

## 一句话结论
## 技术形态
## 量价与资金
## 基本面质量
## 位置与风险
## 交易计划
最后给一个自选结论行: `结论: 值得交易 / 可以跟踪 / 暂不参与`, 并注明有效期(如“3 个交易日内有效”)。
不要输出免责声明。"""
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
    for item in data.get("picks") or []:
        sym = str(item.get("symbol") or "").strip()
        if sym not in by_sym or sym in seen:
            continue
        seen.add(sym)
        fact = by_sym[sym]
        verdict = str(item.get("verdict") or "").strip()
        try:
            score = float(item.get("score"))
        except (TypeError, ValueError):
            score = None
        picks.append({
            "symbol": sym,
            "name": fact.get("name") or "",
            "score": score,
            "verdict": verdict if verdict in VERDICTS else "可跟踪",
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
        })
    # 模型漏掉的标的补在末尾, 保证前端看到的数量与候选一致
    for f in facts:
        if f["symbol"] in seen:
            continue
        picks.append({
            "symbol": f["symbol"], "name": f.get("name") or "", "score": None,
            "verdict": "观望", "thesis": "模型未给出结论", "top_risk": "",
            "raw_close": f.get("raw_close"), "float_cap_yi": f.get("float_cap_yi"),
            "ma25_bias": f.get("ma25_bias"), "ret20": f.get("ret20"),
            "sig_age": f.get("sig_age"), "dy_age": f.get("dy_age"),
            "hit_strategies": f.get("hit_strategies") or [],
        })
    picks.sort(key=lambda x: (x["score"] is None, -(x["score"] or 0)))

    return {
        "market": str(data.get("market") or "").strip(),
        "picks": picks,
        "coverage": len(seen),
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


def result_path(data_dir: Path, strategy_id: str, as_of: date) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", strategy_id)
    return result_dir(data_dir) / f"{safe}_{as_of}.json"


def save_result(data_dir: Path, strategy_id: str, as_of: date, payload: dict[str, Any]) -> dict[str, Any]:
    path = result_path(data_dir, strategy_id, as_of)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_result(data_dir: Path, strategy_id: str, as_of: date) -> dict[str, Any] | None:
    path = result_path(data_dir, strategy_id, as_of)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def list_results(data_dir: Path, strategy_id: str) -> list[dict[str, Any]]:
    """列出某策略所有已落盘的 AI 排序结果, 按交易日倒序。

    只读取每个结果文件的头部字段, 不把 facts / details 正文返回给列表页。
    """
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", strategy_id)
    root = result_dir(data_dir)
    items: list[dict[str, Any]] = []
    for path in root.glob(f"{safe}_*.json"):
        stem = path.stem[len(safe) + 1:]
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
) -> dict[str, Any] | None:
    """按交易日倒序找该标的最近一次已落盘的详情分析。

    用于跨日复用: 12-10 的候选里有很多在 12-08 已经深挖过, 不该因为
    换了一天就重新跑模型。返回值额外带 as_of 标明来源交易日。
    """
    skip = str(exclude_as_of) if exclude_as_of else None
    for item in list_results(data_dir, strategy_id):
        # 当日已单独查过; 更不能借未来交易日的分析(回看历史时会污染结论)
        if skip and item["as_of"] >= skip:
            continue
        if not item["details"]:
            continue
        payload = load_result(data_dir, strategy_id, date.fromisoformat(item["as_of"]))
        if not payload:
            continue
        detail = (payload.get("details") or {}).get(symbol)
        if isinstance(detail, dict) and detail.get("content"):
            return {**detail, "as_of": item["as_of"]}
    return None
