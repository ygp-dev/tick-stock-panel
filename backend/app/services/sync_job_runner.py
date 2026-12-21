"""手动同步端点的通用异步任务骨架。

把「在请求里同步跑完」的数据同步统一到宿主已有的任务基础设施上:
  - ``job_store.create`` 单飞 (pending ∨ running)
  - ``try_acquire_run_slot`` / ``run_with_capacity`` 与主管道、回测共享互斥执行槽
  - ``qs.paused()`` 暂停实时行情, 避免并发覆写同一批 parquet
  - ``job_store.progress`` 心跳 + 协作式取消 (``JobCancelledError``)
  - 完成后统一失效数据总览/DuckDB 视图/策略历史缓存

两条执行通道:
  - ``start_sync_job``: 同步阻塞函数 (指数/个股日K/缓存重建) → daemon 线程
  - ``start_async_sync_job``: 协程函数 (扩展数据拉取/回补) → FastAPI 事件循环上的
    ``asyncio.create_task``。这些实现内部依赖 ``run_ext_data_io`` 的
    ``asyncio.create_task(anyio.to_thread.run_sync(...))`` 与 ``_pull_client_scope``,
    必须在宿主 loop 上跑, 不能塞进线程里 ``asyncio.run``。
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import Callable
from typing import Any

from fastapi import Request

from app.services import pipeline_jobs
from app.services.pipeline_jobs import (
    JobCancelledError,
    is_cancelled,
    job_store,
    release_run_slot,
    run_with_capacity,
    try_acquire_run_slot,
)

logger = logging.getLogger(__name__)

Progress = Callable[..., None]
Operation = Callable[[Progress], Any]

_QUEUE_TIMEOUT_MESSAGE = (
    "排队等待重任务执行槽超时({wait}s): 槽位可能被长回测或未正常退出的"
    "残留任务占用, 请稍后重试; 若持续出现请重启后端"
)


def _precheck(long_running: bool = False) -> tuple[str | None, bool]:
    """回收卡死任务后创建任务; 返回 (job_id, is_new)。"""
    job_store.reap_stale()
    return job_store.create(long_running=long_running)


def _progress(job_id: str) -> Progress:
    def report(stage: str, pct: int, msg: str, stage_pct: int | None = None,
               skip_log: bool = False) -> None:
        # progress() 内部在锁外检查 cancel flag, 被取消时抛 JobCancelledError
        job_store.progress(job_id, stage, pct, msg, stage_pct=stage_pct, skip_log=skip_log)
    return report


def _finalize(request: Request, job_id: str, *, refresh_repo_cache: bool,
              refresh_views: bool) -> None:
    """释放执行槽 + 失效所有派生缓存。异常不外抛, 不能掩盖任务终态。"""
    try:
        release_run_slot(job_id)
    except Exception:  # noqa: BLE001
        logger.debug("sync job %s: release_run_slot failed", job_id, exc_info=True)
    try:
        from app.api.data import invalidate_data_cache
        invalidate_data_cache()
    except Exception:  # noqa: BLE001
        logger.debug("sync job %s: invalidate_data_cache failed", job_id, exc_info=True)
    repo = getattr(request.app.state, "repo", None)
    if refresh_repo_cache and repo is not None:
        try:
            repo.refresh_cache()
        except Exception:  # noqa: BLE001
            logger.warning("sync job %s: refresh_cache failed", job_id, exc_info=True)
    if refresh_views:
        try:
            from app.api.ext_data import _refresh_views
            _refresh_views(request)
        except Exception:  # noqa: BLE001
            logger.warning("sync job %s: refresh_views failed", job_id, exc_info=True)
    try:
        from app.services.screener import ScreenerService
        ScreenerService.clear_history_cache()
    except Exception:  # noqa: BLE001
        logger.debug("sync job %s: clear_history_cache failed", job_id, exc_info=True)


def start_sync_job(
    request: Request,
    *,
    operation: Operation,
    pause_quotes: bool = True,
    long_running: bool = False,
    refresh_repo_cache: bool = False,
    refresh_views: bool = False,
    label: str = "sync",
) -> dict:
    """把同步阻塞函数丢到 daemon 线程执行, 立即返回 ``{job_id, reused}``。"""
    job_id, is_new = _precheck(long_running=long_running)
    if not is_new:
        return {"job_id": job_id, "reused": True}
    progress = _progress(job_id)
    qs = getattr(request.app.state, "quote_service", None)

    def execute() -> None:
        try:
            if not try_acquire_run_slot(job_id):
                job_store.fail(job_id, "已有数据任务在运行(或上一次任务卡死未结束),请稍后再试")
                return

            def run() -> Any:
                ctx = qs.paused() if pause_quotes and qs is not None else contextlib.nullcontext()
                with ctx:
                    return operation(progress)

            result = run_with_capacity(job_id, run)
            job_store.succeed(job_id, result)
        except JobCancelledError:
            logger.warning("sync job %s cancelled", job_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("sync job %s failed", job_id)
            job_store.fail(job_id, str(exc))
        finally:
            _finalize(request, job_id, refresh_repo_cache=refresh_repo_cache,
                      refresh_views=refresh_views)

    try:
        threading.Thread(target=execute, daemon=True, name=f"{label}-{job_id}").start()
    except RuntimeError as exc:
        job_store.fail(job_id, f"无法启动同步任务: {exc}")
        raise
    return {"job_id": job_id, "reused": False}


async def start_async_sync_job(
    request: Request,
    *,
    operation: Operation,
    pause_quotes: bool = False,
    long_running: bool = False,
    refresh_repo_cache: bool = False,
    refresh_views: bool = False,
    label: str = "async-sync",
    heartbeat_s: float = 60.0,
) -> dict:
    """把协程函数挂到当前事件循环, 立即返回 ``{job_id, reused}``。

    heartbeat_s: 无分块回调的单次拉取(如扩展数据 collector)期间定期上报心跳,
    避免长任务被 reap_stale 的「进度停滞」判定误杀; 设 0 可关闭。

    ``operation(progress)`` 必须返回 awaitable; 执行期间占用
    ``shared_heavy_job_limiter`` 的 exclusive 槽 (与 ``run_with_capacity`` 同一把锁),
    但用 ``acquire``/``release`` 分离接口, 避免 ``slot()`` 的 thread-local 绑定。
    """
    from app.services.heavy_job_limiter import shared_heavy_job_limiter

    job_id, is_new = _precheck(long_running=long_running)
    if not is_new:
        return {"job_id": job_id, "reused": True}
    progress = _progress(job_id)
    qs = getattr(request.app.state, "quote_service", None)

    async def task() -> None:
        acquired = False
        heartbeat = None
        try:
            if not try_acquire_run_slot(job_id):
                job_store.fail(job_id, "已有数据任务在运行(或上一次任务卡死未结束),请稍后再试")
                return
            job_store.progress(job_id, "init", 0, "等待其他计算任务完成…")
            with pipeline_jobs._CANCEL_FLAGS_LOCK:
                cancel_event = pipeline_jobs._CANCEL_FLAGS.get(job_id)
            wait_s = pipeline_jobs.DEFAULT_JOB_TIMEOUT_S
            job = job_store.get(job_id)
            if isinstance(job, dict) and isinstance(job.get("timeout_s"), (int, float)):
                if job["timeout_s"] > 0:
                    wait_s = job["timeout_s"]
            # acquire 是阻塞等待(带 cancel 轮询), 放 executor 不占用事件循环
            acquired = await asyncio.to_thread(
                shared_heavy_job_limiter.acquire, "exclusive",
                timeout=wait_s, cancel_event=cancel_event,
            )
            if not acquired:
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError(job_id)
                job_store.fail(job_id, _QUEUE_TIMEOUT_MESSAGE.format(wait=int(wait_s)))
                raise JobCancelledError(job_id)
            if is_cancelled(job_id):
                raise JobCancelledError(job_id)
            job_store.start(job_id)
            if heartbeat_s > 0:
                async def _beat() -> None:
                    while True:
                        await asyncio.sleep(heartbeat_s)
                        try:
                            cur = job_store.get(job_id)
                            if not isinstance(cur, dict) or cur.get("status") != "running":
                                return
                            last = (cur.get("log") or [{}])[-1]
                            job_store.progress(job_id, cur["stage"], cur["progress"],
                                               last.get("msg") or "任务执行中…", skip_log=True)
                        except JobCancelledError:
                            return
                        except Exception:  # noqa: BLE001
                            logger.debug("sync job %s heartbeat failed", job_id, exc_info=True)

                heartbeat = asyncio.create_task(_beat())
            ctx = qs.paused() if pause_quotes and qs is not None else contextlib.nullcontext()
            with ctx:
                result = await operation(progress)
            job_store.succeed(job_id, result)
        except JobCancelledError:
            logger.warning("sync job %s cancelled", job_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("sync job %s failed", job_id)
            job_store.fail(job_id, str(exc))
        finally:
            if heartbeat is not None:
                heartbeat.cancel()
            if acquired:
                try:
                    shared_heavy_job_limiter.release("exclusive")
                except RuntimeError:
                    logger.debug("sync job %s: exclusive slot already released", job_id)
            _finalize(request, job_id, refresh_repo_cache=refresh_repo_cache,
                      refresh_views=refresh_views)

    asyncio.create_task(task(), name=f"{label}-{job_id}")
    return {"job_id": job_id, "reused": False}
