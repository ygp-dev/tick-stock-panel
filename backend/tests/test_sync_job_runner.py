"""手动同步任务骨架: 单飞 / 执行槽 / 取消 / 失败释放 / async 通道。"""
from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from app.services import heavy_job_limiter, pipeline_jobs, preferences, sync_job_runner
from app.services.heavy_job_limiter import HeavyJobLimiter
from app.services.pipeline_jobs import JobStore


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition did not become true")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(preferences, "load", lambda: {})
    monkeypatch.setattr(pipeline_jobs, "_CANCEL_FLAGS", {})
    monkeypatch.setattr(pipeline_jobs, "_run_slot_owner", None)
    store = JobStore(store_dir=tmp_path / "jobs")
    limiter = HeavyJobLimiter(capacity=2, cancel_poll_interval=0.005)
    monkeypatch.setattr(sync_job_runner, "job_store", store)
    monkeypatch.setattr(heavy_job_limiter, "shared_heavy_job_limiter", limiter)
    # 缓存失效对骨架语义无影响, 打桩避免测试触碰全局状态
    monkeypatch.setattr(sync_job_runner, "_finalize",
                        lambda request, job_id, **kw: sync_job_runner.release_run_slot(job_id))
    return SimpleNamespace(
        store=store, limiter=limiter,
        request=SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
            quote_service=None, repo=None))),
    )


def test_single_flight_reuses_active_job(env):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def operation(progress):
        calls.append(1)
        started.set()
        release.wait(2)
        return {"rows_written": 7}

    first = sync_job_runner.start_sync_job(env.request, operation=operation)
    assert first == {"job_id": env.store.active_id(), "reused": False}
    wait_for(started.is_set)
    second = sync_job_runner.start_sync_job(env.request, operation=operation)
    assert second == {"job_id": first["job_id"], "reused": True}
    release.set()
    wait_for(lambda: env.store.get(first["job_id"])["status"] == "succeeded")
    assert calls == [1]
    assert env.store.get(first["job_id"])["result"] == {"rows_written": 7}


def test_slot_occupied_fails_without_touching_other_owner(env):
    assert pipeline_jobs.try_acquire_run_slot("other-job")

    def operation(progress):
        raise AssertionError("must not run")

    out = sync_job_runner.start_sync_job(env.request, operation=operation)
    wait_for(lambda: env.store.get(out["job_id"])["status"] == "failed")
    job = env.store.get(out["job_id"])
    assert "已有数据任务在运行" in job["error"]
    # 所有权: 失败任务的 finally 不得释放 other-job 持有的槽
    assert pipeline_jobs._run_slot_owner == "other-job"
    pipeline_jobs.release_run_slot("other-job")
    assert pipeline_jobs._run_slot_owner is None


def test_failure_releases_slot_and_marks_failed(env):
    def operation(progress):
        raise RuntimeError("上游挂了")

    out = sync_job_runner.start_sync_job(env.request, operation=operation)
    wait_for(lambda: env.store.get(out["job_id"])["status"] == "failed")
    assert env.store.get(out["job_id"])["error"] == "上游挂了"
    assert pipeline_jobs._run_slot_owner is None


def test_cancel_stops_at_progress_and_releases_slot(env):
    entered = threading.Event()

    def operation(progress):
        entered.set()
        for i in range(200):
            progress("sync_daily", i, f"{i}/200")
            time.sleep(0.005)
        return {"done": True}

    out = sync_job_runner.start_sync_job(env.request, operation=operation)
    wait_for(entered.is_set)
    env.store.terminate(out["job_id"], "用户手动取消")
    wait_for(lambda: pipeline_jobs._run_slot_owner is None)
    job = env.store.get(out["job_id"])
    assert job["status"] == "failed"
    assert job["error"] == "用户手动取消"


@pytest.mark.asyncio
async def test_async_channel_single_flight_and_result(env):
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def operation(progress):
        calls.append(1)
        entered.set()
        await release.wait()
        progress("backfill", 50, "1/2")
        return {"fetched": 2}

    out = await sync_job_runner.start_async_sync_job(env.request, operation=operation)
    assert out["reused"] is False
    await asyncio.wait_for(entered.wait(), 2)
    again = await sync_job_runner.start_async_sync_job(env.request, operation=operation)
    assert again == {"job_id": out["job_id"], "reused": True}
    release.set()
    await asyncio.sleep(0.05)
    wait_for(lambda: env.store.get(out["job_id"])["status"] == "succeeded")
    assert calls == [1]
    assert env.store.get(out["job_id"])["result"] == {"fetched": 2}
    assert env.limiter.in_use == 0
    assert pipeline_jobs._run_slot_owner is None


@pytest.mark.asyncio
async def test_async_channel_heartbeat_keeps_progress_alive(env):
    async def operation(progress):
        await asyncio.sleep(0.12)
        return {"ok": True}

    out = await sync_job_runner.start_async_sync_job(
        env.request, operation=operation, heartbeat_s=0.01)
    await asyncio.sleep(0.25)
    job = env.store.get(out["job_id"])
    assert job["status"] == "succeeded"
    # 无分块回调的拉取也有 skip_log 心跳, reap_stale 不会按「进度停滞」误杀
    assert any(e.get("_skip") for e in job["log"])
    assert env.limiter.in_use == 0


@pytest.mark.asyncio
async def test_async_channel_cancel_releases_slots(env):
    entered = asyncio.Event()

    async def operation(progress):
        entered.set()
        for i in range(200):
            progress("backfill", i, f"{i}/200")
            await asyncio.sleep(0.005)
        return {}

    out = await sync_job_runner.start_async_sync_job(env.request, operation=operation)
    await asyncio.wait_for(entered.wait(), 2)
    env.store.terminate(out["job_id"], "用户手动取消")
    await asyncio.sleep(0.1)
    assert env.store.get(out["job_id"])["error"] == "用户手动取消"
    assert env.limiter.in_use == 0
    assert pipeline_jobs._run_slot_owner is None
