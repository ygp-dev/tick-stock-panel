"""AI 精选 API — 策略候选的 AI 横向排序与逐只深度分析。

访问控制由全局密码会话中间件负责, 与其它业务路由一致。
"""
from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.services import ai_pick, ai_pick_tracking
from app.services.ndjson_heartbeat import with_heartbeat
from app.strategy import config as strategy_config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/ai-pick", tags=["ai-pick"])

# 虚拟策略 ID: 汇总全部启用策略的当日候选, 按个股去重后交给 AI 统一横截面分析。
ALL_STRATEGIES_ID = "__all__"


class RunRequest(BaseModel):
    strategy_id: str
    as_of: date | None = None
    params: dict[str, Any] | None = None
    # 选股页筛选后的标的; 非空时只对这批标的做横截面排序
    symbols: list[str] | None = None
    limit: int = ai_pick.MAX_CANDIDATES
    refresh: bool = False


class AnalyzeRequest(BaseModel):
    strategy_id: str
    symbol: str
    as_of: date | None = None
    extra: str = ""
    symbols: list[str] | None = None


def _query_symbols(raw: str | None) -> list[str]:
    """GET 查询串里的标的代码: 逗号分隔, 去重并限长, 顺序不影响缓存键。"""
    if not raw:
        return []
    seen: list[str] = []
    for part in raw.split(","):
        sym = part.strip()
        if sym and sym not in seen:
            seen.append(sym)
        if len(seen) >= ai_pick.MAX_CANDIDATES:
            break
    return seen


def _engine(request: Request):
    engine = getattr(request.app.state, "strategy_engine", None)
    if not engine:
        raise HTTPException(status_code=503, detail="策略引擎未初始化")
    return engine


def _data_dir(request: Request):
    return request.app.state.repo.store.data_dir


def _screener(request: Request):
    from app.services.screener import ScreenerService

    return ScreenerService(request.app.state.repo, asset_type="stock")


def _enabled_strategy_ids(request: Request) -> list[str]:
    """全部公开启用的日线股票策略 ID (排除 research_only 草稿)。"""
    engine = _engine(request)
    ids: list[str] = []
    for meta in engine.list_strategies(include_research=False):
        if meta.get("research_only"):
            continue
        if "stock" not in meta.get("asset_types", ["stock"]):
            continue
        if "1d" not in meta.get("timeframes", ["1d"]):
            continue
        sid = meta.get("id")
        if sid and engine.has(sid):
            ids.append(sid)
    return ids


def _row_pref(row: dict) -> tuple:
    """候选优先级 (越小越前): 信号越新鲜越好, 同新鲜度按信号日量比降序。

    评分下线后不再有 score 可比, 用策略本身的信号强度排序;
    信号字段缺失时排到末尾, 不影响有信号的候选。
    """
    age = row.get("_sig_age")
    if not isinstance(age, (int, float)):
        alt = row.get("_dy_age")
        if not isinstance(alt, (int, float)):
            alt = row.get("_bk_age")
        age = alt
    age = float(age) if isinstance(age, (int, float)) else 1e9
    vol_ratio = row.get("_sig_vol_ratio")
    vol_ratio = float(vol_ratio) if isinstance(vol_ratio, (int, float)) else 0.0
    return (age, -vol_ratio)


def _select_symbols(rows: list[dict], symbols: list[str] | None) -> list[dict]:
    """把候选限定为选股页筛选后的标的, 保留顺序与命中来源。

    筛选结果可能来自分钟策略或自定义条件, 不一定都在日线策略候选里;
    缺失的标的仍构造最小行, 让事实包从行情面板取值, 不静默丢弃。
    """
    if not symbols:
        return rows
    by_symbol = {str(r.get("symbol") or ""): r for r in rows}
    out: list[dict] = []
    seen: set[str] = set()
    for sym in symbols:
        if not sym or sym in seen:
            continue
        seen.add(sym)
        row = by_symbol.get(sym)
        if row is None:
            row = {"symbol": sym}
        else:
            row = dict(row)
        out.append(row)
    return out


def _candidates(
    request: Request, strategy_id: str, as_of: date | None, params: dict | None,
    symbols: list[str] | None = None,
) -> tuple[date, list[dict]]:
    """跑一遍策略拿到候选行 (与 /api/strategies/run 同一条链路)。

    strategy_id == ALL_STRATEGIES_ID 时汇总全部策略: 共用一份行情上下文, 逐策略
    隔离执行 (单个策略失败不影响其它策略), 再按 symbol 去重合并命中来源。
    """
    engine = _engine(request)
    data_dir = _data_dir(request)
    svc = _screener(request)
    target = as_of or svc.latest_date()
    if not target:
        raise HTTPException(status_code=400, detail="无可用数据日期")

    if strategy_id != ALL_STRATEGIES_ID:
        try:
            engine.get(strategy_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        overrides = strategy_config.load_override(data_dir, strategy_id)
        merged = dict(overrides.get("params") or {})
        merged.update(params or {})
        try:
            context = svc.build_strategy_context(
                engine, target, [strategy_id],
                timeframe="1d",
                params_map={strategy_id: merged},
                overrides_map={strategy_id: overrides or {}},
            )
            result = engine.run(strategy_id, context, params=merged, overrides=overrides or None)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        rows = []
        for r in result.rows:
            row = dict(r)
            row["_hit_strategies"] = [_strategy_name(request, strategy_id)]
            rows.append(row)
        return target, _select_symbols(rows, symbols)

    # ── 全策略汇总 ────────────────────────────────────────────────
    ids = _enabled_strategy_ids(request)
    if not ids:
        raise HTTPException(status_code=400, detail="没有可用的日线股票策略")

    params_map: dict[str, dict] = {}
    overrides_map: dict[str, dict] = {}
    for sid in ids:
        ov = strategy_config.load_override(data_dir, sid)
        merged = dict(ov.get("params") or {})
        merged.update(params or {})
        params_map[sid] = merged
        overrides_map[sid] = ov or {}

    try:
        context = svc.build_strategy_context(
            engine, target, ids,
            timeframe="1d",
            params_map=params_map,
            overrides_map=overrides_map,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # 一次建共享矩阵 (矩阵策略不必逐个重建), 与选股页批量链路一致。
    if getattr(context, "market", None) is None:
        build_matrix = getattr(engine, "build_shared_matrix", None)
        if callable(build_matrix):
            try:
                matrix = build_matrix(
                    context,
                    [(sid, engine.get(sid)) for sid in ids],
                    params_map,
                    overrides_map,
                )
                if matrix is not None:
                    from dataclasses import replace
                    context = replace(context, market=matrix)
            except Exception as exc:  # noqa: BLE001 — 共享矩阵失败则退回逐策略自建
                logger.warning("AI 精选全策略共享矩阵构建失败, 退回逐策略: %s", exc)

    merged_rows: dict[str, dict] = {}
    for sid in ids:
        try:
            result = engine.run(
                sid, context, params=params_map[sid], overrides=overrides_map[sid] or None
            )
        except Exception as exc:  # noqa: BLE001 — 单策略崩溃只跳过该策略
            logger.warning("AI 精选全策略: 策略 %s 执行失败, 跳过: %s", sid, exc)
            continue
        name = _strategy_name(request, sid)
        for r in result.rows:
            row = dict(r)
            sym = str(row.get("symbol") or "")
            if not sym:
                continue
            prev = merged_rows.get(sym)
            if prev is None:
                row["_hit_strategies"] = [name]
                merged_rows[sym] = row
                continue
            hits = prev.setdefault("_hit_strategies", [])
            if name not in hits:
                hits.append(name)
            # 同一只票被多策略选中时, 保留「信号更新鲜、信号日量比更大」的那条行
            if _row_pref(row) < _row_pref(prev):
                row["_hit_strategies"] = hits
                merged_rows[sym] = row

    return target, _select_symbols(list(merged_rows.values()), symbols)


def _strategy_name(request: Request, strategy_id: str) -> str:
    if strategy_id == ALL_STRATEGIES_ID:
        return "全部策略"
    try:
        return str(_engine(request).get(strategy_id).meta.get("name") or strategy_id)
    except Exception:  # noqa: BLE001 — 取名字失败不影响主流程
        return strategy_id


@router.get("/history")
def history(request: Request, strategy_id: str, symbols: str | None = None):
    """该策略已落盘的所有 AI 排序结果, 按交易日倒序 (不含正文)。"""
    scope = ai_pick.scope_for_symbols(_query_symbols(symbols))
    return {
        "strategy_id": strategy_id,
        "history": ai_pick.list_results(_data_dir(request), strategy_id, scope),
    }


@router.get("/tracking")
def tracking(
    request: Request, strategy_id: str | None = None, symbols: str | None = None,
):
    """推荐结果跟踪: 前瞻收益、波动与分档胜率 (按交易日 1/3/5/10)。"""
    scope = ai_pick.scope_for_symbols(_query_symbols(symbols))
    return ai_pick_tracking.build_report(
        _data_dir(request), strategy_id, scope if scope else None,
    )


@router.get("/latest")
def latest(
    request: Request, strategy_id: str, as_of: date | None = None, symbols: str | None = None,
):
    data_dir = _data_dir(request)
    svc = _screener(request)
    latest_day = svc.latest_date()
    target = as_of or latest_day
    if not target:
        raise HTTPException(status_code=400, detail="无可用数据日期")
    scope = ai_pick.scope_for_symbols(_query_symbols(symbols))
    payload = ai_pick.load_result(data_dir, strategy_id, target, scope)
    latest_str = str(latest_day) if latest_day else None

    # 行情已推进到新交易日、但该日还没跑过 AI 排序时, 展示该策略最近一次结果,
    # 并标记 fallback, 让前端明确提示"不是今天的结果"。
    fallback = False
    if payload is None and as_of is None:
        for item in ai_pick.list_results(data_dir, strategy_id, scope):
            candidate = date.fromisoformat(item["as_of"])
            payload = ai_pick.load_result(data_dir, strategy_id, candidate, scope)
            if payload is not None:
                target = candidate
                fallback = True
                break

    if payload is None:
        return {
            "as_of": str(target), "result": None,
            "fallback": False, "latest_date": latest_str, "stale_prompt": False,
        }
    return {
        "as_of": str(target), "result": payload,
        "fallback": fallback, "latest_date": latest_str,
        "stale_prompt": not ai_pick.payload_is_current(payload),
    }


@router.post("/run")
async def run(req: RunRequest, request: Request):
    data_dir = _data_dir(request)
    scope = ai_pick.scope_for_symbols(req.symbols)

    if not req.refresh and not req.params:
        svc = _screener(request)
        target_hint = req.as_of or svc.latest_date()
        if target_hint:
            cached = ai_pick.load_result(data_dir, req.strategy_id, target_hint, scope)
            if cached and ai_pick.payload_is_current(cached):
                # 筛选标的集合变化时 scope 随之变化, 不会命中另一批标的的旧结果;
                # 提示词换版后旧结果视为失效, 强制重算。
                return {"cached": True, "result": cached}

    as_of, rows = await run_in_threadpool(
        _candidates, request, req.strategy_id, req.as_of, req.params, req.symbols
    )
    if not rows:
        return {
            "cached": False,
            "result": {
                "strategy_id": req.strategy_id,
                "strategy_name": _strategy_name(request, req.strategy_id),
                "as_of": str(as_of),
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "total": 0,
                "market": "",
                "picks": [],
                "buyable_count": 0,
                "facts": [],
                "coverage": 0,
                "note": "策略当日无候选",
                "scope": scope,
                "prompt_version": ai_pick.PROMPT_VERSION,
                "score_rule_version": ai_pick.SCORE_RULE_VERSION,
                "score_rule_hash": ai_pick.SCORE_RULE_HASH,
                "data_as_of": str(as_of),
                "scored_at": datetime.now().isoformat(timespec="seconds"),
            },
        }

    # 指定标的时保留选股页的展示顺序 (用户看到的就是这个排列); 全量候选才按信号新鲜度排。
    rows = (rows if scope else sorted(rows, key=_row_pref))[: req.limit]

    svc = _screener(request)
    panel = await run_in_threadpool(svc._load_enriched_history, as_of, ai_pick.PANEL_BARS)
    symbols = [str(r["symbol"]) for r in rows]
    meta = {str(r["symbol"]): r for r in rows}
    facts = ai_pick.build_facts(panel, symbols, as_of, data_dir, meta)
    if scope:
        # build_facts 按行情面板顺序产出; 筛选模式按用户传入顺序排列, 便于对账。
        order = {sym: i for i, sym in enumerate(symbols)}
        facts.sort(key=lambda f: order.get(str(f["symbol"]), len(order)))

    t0 = time.perf_counter()
    try:
        strategy_name = _strategy_name(request, req.strategy_id)
        if scope:
            strategy_name = f"{strategy_name} · 选股筛选 {len(req.symbols or [])} 只"
        ranked = await ai_pick.rank(facts, as_of, strategy_name)
    except Exception as exc:  # noqa: BLE001 — AI 不可用时不该让页面 500
        logger.exception("AI 排序失败")
        raise HTTPException(status_code=502, detail=f"AI 排序失败: {exc}") from exc

    # 重算时保留同一交易日的逐只分析缓存: 排序会变, 但个股深挖的结论按 symbol 仍然有效。
    # 提示词换版后旧版详情口径已变, 不再沿用。
    prev = ai_pick.load_result(data_dir, req.strategy_id, as_of, scope)
    details = {}
    if (
        prev and prev.get("as_of") == str(as_of)
        and ai_pick.payload_is_current(prev)
        and not req.refresh
    ):
        details = {
            sym: d for sym, d in (prev.get("details") or {}).items()
            if ai_pick.detail_is_current(d)
        }

    payload = {
        "strategy_id": req.strategy_id,
        "strategy_name": strategy_name,
        "scope": scope,
        "as_of": str(as_of),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "prompt_version": ai_pick.PROMPT_VERSION,
        # 评分规则版本/规则代码哈希与数据快照日: 与输入指纹一起用于追溯任意一次分数变化。
        "score_rule_version": ai_pick.SCORE_RULE_VERSION,
        "score_rule_hash": ai_pick.SCORE_RULE_HASH,
        "data_as_of": str(as_of),
        "scored_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "total": len(facts),
        "buyable_count": ranked.get("buyable_count", 0),
        "market": ranked["market"],
        "picks": ranked["picks"],
        "coverage": ranked["coverage"],
        "facts": facts,
        "details": details,
    }
    ai_pick.save_result(data_dir, req.strategy_id, as_of, payload, scope)
    # 记录一次推荐快照供后续前瞻收益跟踪(首次写入优先, 不被 refresh 覆盖)。
    try:
        ai_pick_tracking.record_snapshot(
            data_dir, req.strategy_id, strategy_name, as_of, payload, scope
        )
    except Exception as exc:  # noqa: BLE001 — 跟踪失败不影响主流程
        logger.warning("记录 AI 推荐快照失败: %s", exc)
    return {"cached": False, "result": payload}


@router.post("/analyze")
async def analyze(req: AnalyzeRequest, request: Request):
    if not req.symbol:
        raise HTTPException(status_code=400, detail="symbol 不能为空")
    data_dir = _data_dir(request)

    svc = _screener(request)
    target = req.as_of or svc.latest_date()
    if not target:
        raise HTTPException(status_code=400, detail="无可用数据日期")

    scope = ai_pick.scope_for_symbols(req.symbols)
    payload = ai_pick.load_result(data_dir, req.strategy_id, target, scope)
    if payload is None:
        raise HTTPException(status_code=404, detail="先运行一次 AI 排序")
    if req.symbol not in {str(f["symbol"]) for f in payload.get("facts") or []}:
        raise HTTPException(status_code=404, detail="该标的不在本次候选内")

    # 先查当日缓存, 再按交易日倒序回查该策略的历史分析;
    # 只有 req.extra 非空(用户明确点"重新生成")才跳过复用。
    cached = (payload.get("details") or {}).get(req.symbol) if not req.extra else None
    if cached and not ai_pick.detail_is_current(cached):
        cached = None
    stale = False
    if not cached and not req.extra:
        cached = ai_pick.find_detail(
            data_dir, req.strategy_id, req.symbol, exclude_as_of=target, scope=scope,
        )
        stale = cached is not None

    if cached:
        async def cached_gen():
            yield json.dumps({
                "type": "cached",
                "content": cached["content"],
                "generated_at": cached.get("generated_at"),
                "as_of": cached.get("as_of") or str(target),
                "stale": stale,
            }, ensure_ascii=False) + "\n"
            yield json.dumps({
                "type": "done", "cached": True, "stale": stale,
            }, ensure_ascii=False) + "\n"

        return StreamingResponse(
            with_heartbeat(cached_gen()),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    fact = next(f for f in payload["facts"] if str(f["symbol"]) == req.symbol)
    pick = next((p for p in payload.get("picks") or [] if p["symbol"] == req.symbol), None)
    # 单股深挖前补齐估值/资金流/机构评级/风险事项(批量排序事实包不含这些, 避免拖慢评分)。
    fact = ai_pick.enrich_detail_facts(data_dir, fact, target)

    async def gen():
        buf: list[str] = []
        try:
            async for chunk in ai_pick.analyze_stream(fact, pick, target, req.extra):
                buf.append(chunk)
                yield json.dumps({"type": "chunk", "text": chunk}, ensure_ascii=False) + "\n"
        except Exception as exc:  # noqa: BLE001 — 流内异常写成事件, 前端可显示
            logger.exception("AI 单股分析失败")
            yield json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False) + "\n"
            return
        content = "".join(buf)
        if content.strip():
            payload.setdefault("details", {})[req.symbol] = {
                "content": content,
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "extra": req.extra,
                "prompt_version": ai_pick.PROMPT_VERSION,
                "score_rule_version": ai_pick.SCORE_RULE_VERSION,
                "score_rule_hash": ai_pick.SCORE_RULE_HASH,
            }
            ai_pick.save_result(data_dir, req.strategy_id, target, payload, scope)
        yield json.dumps({"type": "done", "cached": False}, ensure_ascii=False) + "\n"

    return StreamingResponse(
        with_heartbeat(gen()),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
