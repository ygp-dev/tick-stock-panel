"""财务自动同步调度器: 新鲜度门槛与「主源 + 东财补充」双通道。

背景 (2026-12-08): 调度器此前 auto_schedule=False, 财务数据只在用户手动点
「同步」时才更新; 而扣非净利润/扣非同比这些列主源 (fuyao) 根本不提供, 只能由
东财 F10 补充通道写入。结果财报季披露的新期不会落库, 选股与 AI 精选长期消费
几个月前的快照且不报错。

本测试固定两个行为:
1. 距上次同步不足 6 天时跳过, 避免每次容器重启都重跑全市场 (~5900 次请求);
2. 主源不可用时仍要跑东财补充通道 —— 它不需要 API Key。
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.services.financial_sync import FinancialScheduler


def _iso(delta: timedelta) -> str:
    return (datetime.now(timezone.utc) - delta).isoformat()


def test_synced_within_respects_window():
    sched = FinancialScheduler()

    assert sched._synced_within("metrics") is False  # 从未同步

    sched._last_sync["metrics"] = _iso(timedelta(days=1))
    assert sched._synced_within("metrics") is True

    sched._last_sync["metrics"] = _iso(timedelta(days=7))
    assert sched._synced_within("metrics") is False

    sched._last_sync["metrics"] = "not-a-timestamp"
    assert sched._synced_within("metrics") is False


def test_channel_freshness_is_independent():
    """主源刚同步过, 不应连带把东财补充也判成新鲜 —— 两者字段覆盖不同。"""
    sched = FinancialScheduler()
    sched._last_sync["metrics"] = _iso(timedelta(hours=1))

    assert sched._synced_within("metrics") is True
    assert sched._synced_within("metrics_f10") is False


@pytest.mark.asyncio
async def test_run_cycle_skips_fresh_primary_but_runs_supplement(monkeypatch):
    sched = FinancialScheduler()
    sched._data_dir = None
    sched._last_sync["metrics"] = _iso(timedelta(days=1))

    calls: list[str] = []

    def _boom(*_a, **_k):
        raise AssertionError("主源刚同步过, 不应再次拉取")

    monkeypatch.setattr("app.services.financial_sync.sync_metrics", _boom)
    monkeypatch.setattr(
        sched, "_supplement_from_eastmoney",
        lambda: _record(calls, "supplement"),
    )

    async def _record(bucket: list[str], name: str) -> None:
        bucket.append(name)

    await sched._run_cycle()
    assert calls == ["supplement"]


@pytest.mark.asyncio
async def test_supplement_skipped_when_recently_run(monkeypatch):
    sched = FinancialScheduler()
    sched._last_sync["metrics_f10"] = _iso(timedelta(days=2))

    started: list[str] = []
    monkeypatch.setattr(
        "app.services.financial_supplement.start_backfill",
        lambda *_a, **_k: started.append("start") or {"state": "running"},
    )

    await sched._supplement_from_eastmoney()
    assert started == []


@pytest.mark.asyncio
async def test_auto_schedule_starts_even_without_primary_source(monkeypatch):
    """主源不可用 (无 FINANCIAL 能力且非自定义源) 时, 自动模式仍要起循环跑东财通道。"""
    from app.data_providers.capability_set import CapabilitySet

    sched = FinancialScheduler()
    monkeypatch.setattr("app.services.financial_sync._financial_is_custom", lambda: False)

    sched.start(None, CapabilitySet(), auto_schedule=True)
    assert sched._running is True
    assert sched._task is not None
    sched.stop()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_manual_mode_does_not_start_loop(monkeypatch):
    """auto_schedule=False 保持原语义: 只初始化, 不建后台任务。"""
    from app.data_providers.capability_set import CapabilitySet

    sched = FinancialScheduler()
    monkeypatch.setattr("app.services.financial_sync._financial_is_custom", lambda: True)

    sched.start(None, CapabilitySet(), auto_schedule=False)
    assert sched._running is False
    assert sched._task is None
