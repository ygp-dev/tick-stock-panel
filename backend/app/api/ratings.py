"""东财研报评级 API — 状态查询与手动同步 (公开数据, 无 Cap 门控)。

`/sync` 在后台线程执行 (首次补近 N 天, 之后按 state 增量), 立即返回;
研报按日聚合查询, 单日全市场 < 50 篇, 采集极轻量。
"""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/ratings", tags=["ratings"])


class SyncRequest(BaseModel):
    days: int = Field(default=90, ge=1, le=365)


@router.get("/status")
def status(request: Request):
    from app.services.rating_sync import rating_scheduler

    return rating_scheduler.status()


@router.post("/sync")
def sync_now(request: Request, req: SyncRequest | None = None):
    """手动触发一轮评级同步 (后台线程, 立即返回)。"""
    from app.services.rating_sync import rating_scheduler

    payload = req or SyncRequest()
    data_dir = request.app.state.repo.store.data_dir if hasattr(request.app.state, "repo") else None
    if data_dir is None:
        from app.config import settings

        data_dir = settings.data_dir
    # 复用调度器的单飞入口: 已有同步在跑时直接拒绝, 不排队堆线程
    return rating_scheduler.trigger(data_dir, days=payload.days)
