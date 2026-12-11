"""东财资金流 API — 状态查询与手动同步 (公开数据, 无 Cap 门控)。"""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/capital-flow", tags=["capital-flow"])


class SyncRequest(BaseModel):
    lmt: int = 121  # 拉取最近 N 个交易日; 首次全量 121, 每日增量 3


@router.get("/status")
def status(request: Request):
    from app.services.capital_flow_sync import capital_flow_scheduler

    return capital_flow_scheduler.status()


@router.post("/sync")
def sync_now(request: Request, req: SyncRequest | None = None):
    from app.services.capital_flow_sync import capital_flow_scheduler

    return capital_flow_scheduler.trigger(lmt=req.lmt if req else 121)
