"""F10 风险事件 API — 公告同步、任务状态与事件概览。

选后审「机会风险」硬淘汰的数据源 (处罚/诉讼/问询函/业绩预亏/大比例质押)。
东财公告是公开数据, 访问控制由全局密码会话中间件负责。
"""
from __future__ import annotations

import json
import logging
from datetime import date, timedelta

import polars as pl
from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/f10-risk", tags=["f10-risk"])

_DEFAULT_LOOKBACK_DAYS = 2 * 365


@router.post("/sync")
def f10_risk_sync(request: Request, start: str | None = None, end: str | None = None):
    """同步 F10 风险公告到 data/events/f10_risk。默认回看 2 年, 后台线程执行。"""
    from app.services import f10_risk_sync as service

    if service.is_running():
        return {"status": "running", "job": service.status()}
    data_dir = request.app.state.repo.store.data_dir
    try:
        end_date = date.fromisoformat(end) if end else date.today()
        start_date = (
            date.fromisoformat(start) if start
            else end_date - timedelta(days=_DEFAULT_LOOKBACK_DAYS)
        )
    except ValueError as exc:
        raise HTTPException(400, f"日期格式应为 YYYY-MM-DD: {exc}") from exc
    if start_date >= end_date:
        raise HTTPException(400, "start 必须早于 end")
    snapshot = service.start_background(data_dir, start_date, end_date)
    return {"status": "ok", "job": snapshot}


@router.get("/status")
def f10_risk_status():
    from app.services import f10_risk_sync as service
    return service.status()


@router.get("/overview")
def f10_risk_overview(request: Request, limit: int = 20):
    from app.services.f10_risk_sync import dataset_dir

    root = dataset_dir(request.app.state.repo.store.data_dir)
    path = root / "part.parquet"
    if not path.is_file():
        return {"available": False, "rows": 0, "symbols": 0, "meta": None, "recent": []}
    meta = None
    meta_path = root / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    try:
        frame = pl.read_parquet(path, glob=False)
    except Exception:  # noqa: BLE001
        return {"available": False, "rows": 0, "symbols": 0, "meta": meta, "recent": []}
    recent = (
        frame.sort("announce_date", descending=True).head(limit)
        .select(["symbol", "announce_date", "plan_end", "risk_type", "title"])
        .to_dicts()
    )
    for row in recent:
        for k in ("announce_date", "plan_end"):
            if row.get(k) is not None:
                row[k] = str(row[k])[:10]
    return {
        "available": True, "rows": frame.height,
        "symbols": frame["symbol"].n_unique(), "meta": meta, "recent": recent,
    }
