"""财务自动同步调度器: 每日 (20h 幂等窗口) 全五表 + 东财补充双通道。

2026-12-16 起由「每 7 天只同步 metrics」改为「每日同步全部五张财务表
(metrics/income/balance_sheet/cash_flow/shares)」, 东财 F10 补充通道补
metrics 与 shares 的最新一期 (扶摇没有股本接口)。

本测试固定:
1. 20h 幂等窗口 (距上次成功不足 20h 跳过, 超过则重新同步);
2. 过期的表都会被主源逐表同步 (扶摇主源跳过 shares, 交给东财补充);
3. 主源不可用时仍要跑东财补充通道 —— 它不需要 API Key;
4. 同一自然日只自动跑一轮。
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.services.financial_sync import FINANCIAL_TABLES, FinancialScheduler

_CN_TZ = timezone(timedelta(hours=8))


def _iso(delta: timedelta) -> str:
    return (datetime.now(timezone.utc) - delta).isoformat()


def _noop(*_a, **_k) -> None:
    return None


def _make_sync(name: str, calls: list[str], rows: int = 10):
    def _fn(_data_dir, _capset):
        calls.append(name)
        return rows

    return _fn


def test_synced_within_respects_daily_window():
    sched = FinancialScheduler()

    assert sched._synced_within("metrics") is False  # 从未同步

    sched._last_sync["metrics"] = _iso(timedelta(hours=19))
    assert sched._synced_within("metrics") is True

    sched._last_sync["metrics"] = _iso(timedelta(hours=21))
    assert sched._synced_within("metrics") is False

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
async def test_run_cycle_skips_fresh_tables_but_runs_supplement(monkeypatch):
    sched = FinancialScheduler()
    for table in FINANCIAL_TABLES:
        sched._last_sync[table] = _iso(timedelta(hours=1))
    sched._last_sync["metrics_f10"] = _iso(timedelta(hours=21))  # 只有补充过期

    calls: list[str] = []

    def _boom(*_a, **_k):
        raise AssertionError("主源表刚同步过, 不应再次拉取")

    for name in (
        "sync_metrics", "sync_income", "sync_balance_sheet", "sync_cash_flow", "sync_shares",
    ):
        monkeypatch.setattr(f"app.services.financial_sync.{name}", _boom)

    async def _record_supplement() -> None:
        calls.append("supplement")

    monkeypatch.setattr(sched, "_supplement_from_eastmoney", _record_supplement)

    await sched._run_cycle()
    assert calls == ["supplement"]
    assert sched._is_syncing is False


@pytest.mark.asyncio
async def test_run_cycle_syncs_all_stale_tables(monkeypatch):
    """五张表都过期时 (主源支持全部表) 逐表同步, 再跑东财补充。"""
    sched = FinancialScheduler()
    sched._capset = None
    sched._running = True  # 模拟调度循环运行中
    monkeypatch.setattr("app.services.financial_sync._financial_is_custom", lambda: True)
    monkeypatch.setattr("app.services.preferences.get_financial_provider", lambda: "tickflow")
    monkeypatch.setattr("app.services.preferences.set_financial_sync_time", _noop)

    calls: list[str] = []
    for name in (
        "sync_metrics", "sync_income", "sync_balance_sheet", "sync_cash_flow", "sync_shares",
    ):
        monkeypatch.setattr(
            f"app.services.financial_sync.{name}", _make_sync(name, calls)
        )

    async def _record_supplement() -> None:
        calls.append("supplement")

    monkeypatch.setattr(sched, "_supplement_from_eastmoney", _record_supplement)

    await sched._run_cycle()
    assert calls == [
        "sync_metrics", "sync_income", "sync_balance_sheet", "sync_cash_flow",
        "sync_shares", "supplement",
    ]
    for table in FINANCIAL_TABLES:
        assert table in sched._last_sync
    assert sched._is_syncing is False


@pytest.mark.asyncio
async def test_shares_skipped_on_fuyao_primary(monkeypatch):
    """扶摇没有股本接口: 自动轮跳过 sync_shares, 由东财补充负责 shares。"""
    sched = FinancialScheduler()
    sched._capset = None
    sched._running = True  # 模拟调度循环运行中
    monkeypatch.setattr("app.services.financial_sync._financial_is_custom", lambda: True)
    monkeypatch.setattr("app.services.preferences.get_financial_provider", lambda: "fuyao")
    monkeypatch.setattr("app.services.preferences.set_financial_sync_time", _noop)

    calls: list[str] = []
    for name in ("sync_metrics", "sync_income", "sync_balance_sheet", "sync_cash_flow"):
        monkeypatch.setattr(
            f"app.services.financial_sync.{name}", _make_sync(name, calls)
        )

    def _shares_boom(*_a, **_k):
        raise AssertionError("扶摇无股本接口, 不应调用 sync_shares")

    monkeypatch.setattr("app.services.financial_sync.sync_shares", _shares_boom)

    async def _record_supplement() -> None:
        calls.append("supplement")

    monkeypatch.setattr(sched, "_supplement_from_eastmoney", _record_supplement)

    await sched._run_cycle()
    assert calls == [
        "sync_metrics", "sync_income", "sync_balance_sheet", "sync_cash_flow",
        "supplement",
    ]


@pytest.mark.asyncio
async def test_run_cycle_runs_at_most_once_per_day(monkeypatch):
    sched = FinancialScheduler()
    sched._auto_ran_date = datetime.now(_CN_TZ).date()

    async def _boom_supplement() -> None:
        raise AssertionError("同一天不应再自动跑一轮")

    monkeypatch.setattr(sched, "_supplement_from_eastmoney", _boom_supplement)

    await sched._run_cycle()  # 直接 return, 不触发任何同步


@pytest.mark.asyncio
async def test_supplement_skipped_when_recently_run(monkeypatch):
    sched = FinancialScheduler()
    sched._last_sync["metrics_f10"] = _iso(timedelta(hours=1))

    started: list[str] = []
    monkeypatch.setattr(
        "app.services.financial_supplement.start_backfill",
        lambda *_a, **_k: started.append("start") or {"state": "running"},
    )

    await sched._supplement_from_eastmoney()
    assert started == []


@pytest.mark.asyncio
async def test_supplement_requests_metrics_and_shares(monkeypatch):
    """东财补充每日覆盖 metrics (扣非等列) 与 shares (扶摇无股本接口)。"""
    sched = FinancialScheduler()
    sched._last_sync["metrics_f10"] = _iso(timedelta(hours=21))

    captured: dict = {}

    def _fake_start(data_dir, **kwargs):
        captured.update(kwargs)
        return {"state": "failed", "error": "stub"}

    monkeypatch.setattr("app.services.financial_supplement.start_backfill", _fake_start)

    await sched._supplement_from_eastmoney()
    assert captured.get("tables") == ["metrics", "shares"]
    assert captured.get("latest_only") is True
    assert captured.get("scope") == "all"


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
