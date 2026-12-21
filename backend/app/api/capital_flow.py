"""东财资金流 API — 状态/覆盖率查询、后台同步触发与停止 (公开数据, 无 Cap 门控)。

防风控说明:
- `POST /sync` 只启动后台线程并立即返回, 真正拉取按服务内保守节流执行
  (默认 ~1.8s/只 + 批次休眠, 全市场约 3.5 小时), 避免接口层被并发刷爆;
- 同一时间只允许一个同步任务; 撞东财风控后进入冷却期 (默认 30 分钟),
  冷却期内再调 `/sync` 直接返回 `reason=cooldown` 与剩余秒数, 不会继续打上游;
- 同一轮 (同一天同 lmt) 已成功标的会跳过, 中断后可断点续跑。
"""
from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/capital-flow", tags=["capital-flow"])


class SyncRequest(BaseModel):
    lmt: int = Field(default=121, ge=1, le=256)  # 拉取最近 N 个交易日; 首次全量 121, 每日增量 3
    symbol_limit: int | None = Field(default=None, ge=1)  # 本次最多处理多少只 (默认全部)


@router.get("/status")
def status(request: Request):
    from app.services.capital_flow_sync import capital_flow_scheduler

    return capital_flow_scheduler.status()


@router.post("/sync")
def sync_now(request: Request, req: SyncRequest | None = None):
    from app.services.capital_flow_sync import capital_flow_scheduler

    payload = req or SyncRequest()
    return capital_flow_scheduler.trigger(lmt=payload.lmt, symbol_limit=payload.symbol_limit)


@router.post("/cancel")
def cancel_now(request: Request):
    from app.services.capital_flow_sync import capital_flow_scheduler

    return capital_flow_scheduler.cancel()
