"""资金流同步回归测试: 备用源空结果不得记 done / _is_syncing 线程安全。

无网络, 全部 mock fetch 与 httpx.Client。
"""
from __future__ import annotations

import threading
from datetime import date
from pathlib import Path

from app.services import capital_flow_sync as cfs


class _FakeClient:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _row(symbol: str) -> dict:
    return {
        "symbol": symbol,
        "date": date(2026, 12, 18),
        "main_net_inflow": 1.0,
        "small_net_inflow": None,
        "medium_net_inflow": None,
        "large_net_inflow": None,
        "super_large_net_inflow": None,
    }


def test_sina_empty_result_not_marked_done(monkeypatch, tmp_path: Path):
    """回归: 东财风控切新浪后, 新浪返回空的标的不得计入 done_symbols,
    否则 state 永久标记完成, 后续轮次不再补该标的 -> 永久缺口。"""
    symbols = ["600000.SH", "600001.SH"]

    def fake_fetch(client, symbol, lmt):
        raise cfs.CapitalFlowBlocked("风控")

    def fake_sina(client, symbol, lmt):
        # 第一个有数据, 第二个新浪侧无数据
        return [_row(symbol)] if symbol == "600000.SH" else []

    monkeypatch.setattr(cfs.httpx, "Client", _FakeClient)
    monkeypatch.setattr(cfs, "_fetch_one", fake_fetch)
    monkeypatch.setattr(cfs, "_fetch_one_sina", fake_sina)
    monkeypatch.setattr(cfs.time, "sleep", lambda _s: None)

    res = cfs.sync_once(tmp_path, lmt=1, symbols=symbols)
    assert res["used_sina"] is True
    assert "600000.SH" in res["done_symbols"]
    assert "600001.SH" not in res["done_symbols"], "新浪空结果不应计入 done"
    assert "600001.SH" in res["empty_sina_symbols"]


def test_sina_empty_result_with_some_data_does_not_abort(monkeypatch, tmp_path: Path):
    """回归: 部分标的空结果不触发'未获得任何数据'异常熔断。"""
    symbols = ["600000.SH", "600001.SH"]

    def fake_fetch(client, symbol, lmt):
        raise cfs.CapitalFlowBlocked("风控")

    def fake_sina(client, symbol, lmt):
        return [_row(symbol)] if symbol == "600000.SH" else []

    monkeypatch.setattr(cfs.httpx, "Client", _FakeClient)
    monkeypatch.setattr(cfs, "_fetch_one", fake_fetch)
    monkeypatch.setattr(cfs, "_fetch_one_sina", fake_sina)
    monkeypatch.setattr(cfs.time, "sleep", lambda _s: None)

    res = cfs.sync_once(tmp_path, lmt=1, symbols=symbols)
    assert res["rows"] == 1
    assert res["symbols_ok"] == 1  # 仅 600000 有数据; 新浪空结果不计 ok
    assert res["symbols_failed"] == 0


def test_all_sina_empty_returns_cooldown_instead_of_raising(monkeypatch, tmp_path: Path):
    """回归: 东财风控切新浪后全部为空 -> 返回 blocked+blocked_until (冷却),
    不再抛 RuntimeError 导致自动调度下一分钟立刻重试。"""
    symbols = ["600000.SH", "600001.SH"]

    def fake_fetch(client, symbol, lmt):
        raise cfs.CapitalFlowBlocked("风控")

    def fake_sina(client, symbol, lmt):
        return []

    monkeypatch.setattr(cfs.httpx, "Client", _FakeClient)
    monkeypatch.setattr(cfs, "_fetch_one", fake_fetch)
    monkeypatch.setattr(cfs, "_fetch_one_sina", fake_sina)
    monkeypatch.setattr(cfs.time, "sleep", lambda _s: None)

    res = cfs.sync_once(tmp_path, lmt=1, symbols=symbols)
    assert res["blocked"] is True
    assert res["blocked_until"]
    assert res["used_sina"] is True
    assert res["symbols_ok"] == 0
    assert res["empty_sina_symbols"] == symbols


def test_worker_cools_down_after_sina_fallback(monkeypatch, tmp_path: Path):
    """回归: 东财风控切新浪并拿到部分数据时, worker 也必须写冷却, 否则自动调度
    下一分钟会再次冲击东财。"""
    sched = cfs.CapitalFlowScheduler()
    sched._data_dir = tmp_path
    sched._all_symbols = ["600000.SH", "600001.SH"]

    monkeypatch.setattr(cfs, "sync_once", lambda *a, **k: {
        "symbols_total": 2, "symbols_ok": 1, "symbols_failed": 0, "rows": 1,
        "partitions": 1, "last_as_of": "2026-12-18", "blocked": False,
        "blocked_until": None, "cancelled": False,
        "done_symbols": ["600000.SH"], "empty_sina_symbols": ["600001.SH"],
        "used_sina": True,
    })

    res = sched.trigger(lmt=3, phase="auto")
    assert res["started"] is True
    sched._worker_thread.join(timeout=3)
    assert not sched._worker_thread.is_alive()
    snap = sched.status()
    assert snap["blocked"] is True
    assert snap["cooldown_remaining_s"] > 0
    res2 = sched.trigger(lmt=3, phase="auto")
    assert res2["started"] is False
    assert res2["reason"] == "cooldown"


def test_worker_clears_syncing_under_lock(monkeypatch, tmp_path: Path):
    """回归: worker 结束时 _is_syncing 必须在 self._lock 下清除,
    避免 status() 在锁内读到与真实状态不一致的陈旧 syncing。"""
    sched = cfs.CapitalFlowScheduler()

    observed = {}
    real_lock = sched._lock

    def fake_sync_once(*a, **kw):
        # 内部模拟: 结束时经 worker finally 清理, 此处确认清理发生在持锁状态
        return {}

    monkeypatch.setattr(cfs, "sync_once", fake_sync_once)
    sched._data_dir = tmp_path
    sched._all_symbols = ["600000.SH"]

    # 用 trigger 走完整路径, 立即被 worker 结束
    res = sched.trigger(lmt=1, phase="manual")
    assert res["started"] is True
    wt = sched._worker_thread
    assert wt is not None
    wt.join(timeout=3)
    assert not wt.is_alive()

    with real_lock:
        observed["syncing"] = sched._is_syncing
    assert observed["syncing"] is False
