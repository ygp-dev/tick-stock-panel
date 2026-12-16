"""财务数据 API — 独立路由, Cap.FINANCIAL 门控。"""
from __future__ import annotations

import logging

import polars as pl
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.data_providers.capability_set import Cap
from app.services import ai_reports
from app.services.financial_analyzer import analyze_financials_stream
from app.services.financial_sync import FINANCIAL_TABLES, get_financial_df
from app.services.ndjson_heartbeat import with_heartbeat

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/financials", tags=["financials"])


def _financial_allowed(capset) -> bool:
    """是否有财务数据访问权限 (TickFlow FINANCIAL 套餐 或 custom 财务源)。"""
    if capset.has(Cap.FINANCIAL):
        return True
    from app.services.financial_sync import _financial_is_custom
    return _financial_is_custom()


def _require_financial(capset) -> None:
    """_require_financial(capset) 的 custom 感知版本。"""
    if not _financial_allowed(capset):
        from app.data_providers.capability_set import CapabilityDenied
        raise CapabilityDenied(Cap.FINANCIAL)


@router.get("/status")
def financial_status(request: Request):
    """返回各财务表的同步状态。无需 FINANCIAL 权限（前端根据 available 决定是否展示）。"""
    capset = request.app.state.capabilities
    if not _financial_allowed(capset):
        return {"available": False, "tables": {}}

    data_dir = request.app.state.repo.store.data_dir
    tables = {}

    for table in FINANCIAL_TABLES:
        path = data_dir / "financials" / table / "part.parquet"
        if path.exists():
            try:
                df = pl.read_parquet(path, glob=False, columns=["symbol"])
                tables[table] = {
                    "rows": len(df),
                    "symbols": df["symbol"].n_unique() if not df.is_empty() else 0,
                }
            except Exception:
                tables[table] = {"rows": 0, "symbols": 0}
        else:
            tables[table] = {"rows": 0, "symbols": 0}

    fs = getattr(request.app.state, "financial_scheduler", None)
    last_sync = fs.last_sync if fs else {}

    return {
        "available": True,
        "tables": tables,
        "last_sync": last_sync,
        # 服务端是否正在同步(手动触发)——前端据此显示"同步中"并防重复点击,
        # 且刷新页面后仍能正确反映服务端状态。
        "syncing": bool(fs and fs.is_syncing),
        # 上次同步失败的原因(上游配额耗尽/鉴权失效等)。前端据此提示
        # "本轮没拉到数据", 避免用户把"同步完成"误读为"数据已更新"。
        "last_error": fs.last_error if fs else None,
    }


@router.get("/metrics")
def get_metrics(request: Request, symbol: str | None = None):
    """查询核心财务指标。"""
    capset = request.app.state.capabilities
    _require_financial(capset)

    df = get_financial_df(request.app.state.repo.store.data_dir, "metrics")
    if df.is_empty():
        return {"data": []}
    if symbol:
        df = df.filter(pl.col("symbol") == symbol)
    return {"data": df.to_dicts()}


@router.get("/income")
def get_income(request: Request, symbol: str | None = None):
    """查询利润表。"""
    capset = request.app.state.capabilities
    _require_financial(capset)

    df = get_financial_df(request.app.state.repo.store.data_dir, "income")
    if df.is_empty():
        return {"data": []}
    if symbol:
        df = df.filter(pl.col("symbol") == symbol)
    return {"data": df.to_dicts()}


@router.get("/balance-sheet")
def get_balance_sheet(request: Request, symbol: str | None = None):
    """查询资产负债表。"""
    capset = request.app.state.capabilities
    _require_financial(capset)

    df = get_financial_df(request.app.state.repo.store.data_dir, "balance_sheet")
    if df.is_empty():
        return {"data": []}
    if symbol:
        df = df.filter(pl.col("symbol") == symbol)
    return {"data": df.to_dicts()}


@router.get("/cash-flow")
def get_cash_flow(request: Request, symbol: str | None = None):
    """查询现金流量表。"""
    capset = request.app.state.capabilities
    _require_financial(capset)

    df = get_financial_df(request.app.state.repo.store.data_dir, "cash_flow")
    if df.is_empty():
        return {"data": []}
    if symbol:
        df = df.filter(pl.col("symbol") == symbol)
    return {"data": df.to_dicts()}


@router.get("/shares")
def get_shares(request: Request, symbol: str | None = None):
    """查询历史股本表。"""
    capset = request.app.state.capabilities
    _require_financial(capset)

    df = get_financial_df(request.app.state.repo.store.data_dir, "shares")
    if df.is_empty():
        return {"data": []}
    if symbol:
        df = df.filter(pl.col("symbol") == symbol)
    return {"data": df.to_dicts()}


@router.post("/sync/{table}")
def sync_table(request: Request, table: str):
    """手动触发同步(立即返回,后台异步执行)。

    table: metrics / income / balance_sheet / cash_flow / shares / all
    同步在后台线程执行,全量同步需数分钟。本接口立即返回 started 状态,
    前端通过轮询 GET /status 的 syncing 字段观察进度。
    """
    capset = request.app.state.capabilities
    _require_financial(capset)

    valid_tables = {*FINANCIAL_TABLES, "all"}
    if table not in valid_tables:
        raise HTTPException(400, f"invalid table: {table}, expected one of {valid_tables}")

    fs = getattr(request.app.state, "financial_scheduler", None)
    if not fs:
        return {"status": "error", "message": "FinancialScheduler not available"}

    target = None if table == "all" else table
    result = fs.trigger(target)

    return {"status": "ok", "synced": result}


@router.post("/supplement/backfill")
def supplement_backfill(
    request: Request,
    latest_only: bool = False,
    scope: str = "all",
    tables: str = "metrics",
    workers: int | None = None,
):
    """用东财 F10 补全财务表历史 (与当前选中的财务源无关)。

    tables: 逗号分隔, 可选 metrics / income / balance_sheet / cash_flow / shares,
            默认 metrics (向后兼容)。五表全量约半小时。
    latest_only=false (默认): 每标的回填最近 50 期 (≈12.5 年);
    latest_only=true: 只补最新一期, 用于日常刷新;
    scope=missing 只补本地还没有记录的标的 (多表时要求所有目标表都缺)。

    补齐的字段: 扣非净利润(绝对值/同比)、经营活动现金流净额、资产负债率,
    以及营收/净利同比等 canonical 指标; 指定 income/balance_sheet/cash_flow
    时同时回填三表科目明细。
    """
    capset = request.app.state.capabilities
    _require_financial(capset)
    if scope not in ("all", "missing"):
        raise HTTPException(400, "scope 只能是 all 或 missing")
    data_dir = request.app.state.repo.store.data_dir
    from app.services import financial_supplement

    table_list = [part.strip() for part in tables.split(",") if part.strip()]
    unknown = [t for t in table_list if t not in financial_supplement.SUPPORTED_TABLES]
    if unknown:
        raise HTTPException(
            400,
            f"不支持的表 {unknown}, 可选: {list(financial_supplement.SUPPORTED_TABLES)}",
        )
    snapshot = financial_supplement.start_backfill(
        data_dir, tables=table_list, latest_only=latest_only, scope=scope, workers=workers
    )
    return {"status": "ok", "job": snapshot}


@router.get("/supplement/status")
def supplement_status():
    """东财补全任务状态 (前端轮询)。无需 FINANCIAL 门控, 与 /status 一致。"""
    from app.services import financial_supplement

    return financial_supplement.status()


class AnalyzeRequest(BaseModel):
    """AI 财务分析请求。"""
    symbol: str
    focus: str = ""  # 可选:用户追加的分析关注点


@router.post("/analyze")
async def analyze_financials(request: Request, req: AnalyzeRequest):
    """AI 财务分析 — SSE 流式返回。

    后端读取该标的财务报表与股本表 → 注入 CFA 分析师级提示词 → 流式调用 LLM →
    逐 chunk 以 SSE 形式推给前端(JSON per line, 非 text/event-stream,
    以便前端用 ReadableStream 逐行解析,更简单可靠)。
    """
    capset = request.app.state.capabilities
    _require_financial(capset)

    if not req.symbol:
        raise HTTPException(400, "symbol 不能为空")

    data_dir = request.app.state.repo.store.data_dir

    async def stream_gen():
        async for chunk in with_heartbeat(analyze_financials_stream(data_dir, req.symbol, req.focus)):
            yield chunk + "\n"

    return StreamingResponse(
        stream_gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ================================================================
# AI 报告 CRUD(历史报告持久化)
# ================================================================

class SaveReportRequest(BaseModel):
    """保存一条 AI 财务分析报告。"""
    symbol: str
    name: str = ""
    focus: str = ""
    content: str
    periods: int | None = None
    summary: str = ""


@router.get("/reports")
def list_reports(request: Request):
    """获取全部历史报告(按时间降序,后端已裁剪到上限)。无需 FINANCIAL 能力读取列表元信息。"""
    capset = request.app.state.capabilities
    if not _financial_allowed(capset):
        return {"reports": []}
    return {"reports": ai_reports.list_reports()}


@router.post("/reports")
def save_report(request: Request, req: SaveReportRequest):
    """保存一条报告。"""
    capset = request.app.state.capabilities
    _require_financial(capset)
    report = ai_reports.save_report({
        "symbol": req.symbol,
        "name": req.name,
        "focus": req.focus,
        "content": req.content,
        "periods": req.periods,
        "summary": req.summary,
    })
    return {"ok": True, "report": report}


@router.delete("/reports/{report_id}")
def delete_report(request: Request, report_id: str):
    """删除一条报告。"""
    capset = request.app.state.capabilities
    _require_financial(capset)
    ok = ai_reports.delete_report(report_id)
    return {"ok": ok}
