"""财务同步: 「一条都没拉到」不能记成「刚同步过」。

回归背景: 2026-12-08 17:00 配额耗尽时手动同步, 三张表零更新, 但因为
_fetch_table 把上游异常降级成空 DataFrame、合并逻辑又把既有数据原样写回,
每张表都走到了 _record_sync → 前端显示"刚刚同步过", 用户以为数据是新的。

修复后口径:
- 拉取抛异常 → 本轮 _FETCH_ERRORS 非空 → 不更新 last_sync, 只记 last_error
- 正常返回(哪怕空帧, 例如新股未披露) → 视为成功, 更新 last_sync
"""
from __future__ import annotations

import polars as pl
import pytest

from app.services import financial_sync as fsync


def setup_function() -> None:
    fsync._reset_fetch_errors()


def test_fetch_error_recorded_and_marks_failure(monkeypatch) -> None:
    fs = fsync.FinancialScheduler()
    called: list[str] = []
    monkeypatch.setattr(fs, "_record_sync", lambda t: called.append(t))

    fsync._record_fetch_error("FuyaoError: User quota exceeded: daily_limited")
    fs._mark_table_synced("income")

    assert called == [], "拉取失败不得写入同步时间"
    assert fs.last_error and "quota" in fs.last_error.lower()


def test_success_marks_synced_and_clears_error(monkeypatch) -> None:
    fs = fsync.FinancialScheduler()
    called: list[str] = []
    monkeypatch.setattr(fs, "_record_sync", lambda t: called.append(t))

    fsync._reset_fetch_errors()
    fs._mark_table_synced("income")

    assert called == ["income"]
    assert fs.last_error is None


def test_empty_frame_without_error_is_success(monkeypatch) -> None:
    """空帧但没抛异常 = 确实没数据(如新股未披露), 应照常记录同步。"""
    fs = fsync.FinancialScheduler()
    called: list[str] = []
    monkeypatch.setattr(fs, "_record_sync", lambda t: called.append(t))

    fsync._reset_fetch_errors()
    fs._mark_table_synced("metrics")
    assert called == ["metrics"]


def test_fetch_table_captures_provider_exception(monkeypatch) -> None:
    """custom provider 抛异常时, 空帧之外还要留下错误记录。"""
    monkeypatch.setattr(fsync, "_financial_is_custom", lambda: True)

    from app.data_providers import custom as custom_sources
    from app.services import preferences

    class _Boom:
        def get_financials(self, table, symbols, latest_only=True):  # noqa: ANN001
            raise RuntimeError("User quota exceeded: daily_limited")

    monkeypatch.setattr(preferences, "get_financial_provider", lambda: "fuyao")
    monkeypatch.setattr(custom_sources, "get_provider", lambda name: _Boom())

    out = fsync._fetch_table("income", ["600000.SH"], capset=None)
    assert out.is_empty()
    assert fsync._FETCH_ERRORS, "失败必须被记录, 否则上层无法区分零更新"
    assert "quota" in fsync._FETCH_ERRORS[-1].lower()
