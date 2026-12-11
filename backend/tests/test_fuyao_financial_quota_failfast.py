"""扶摇财务同步: 上游日配额耗尽时必须立即中止, 不能逐只空转。

回归背景: 2026-12-08 16:51 用户点了「财务数据同步」, 当日配额早已用尽,
每只标的都返回 code=4001 daily_limited。旧实现把 FuyaoError 一律降级成
warning + continue, 于是一路按 _HIST_INTERVAL_S 的节流把 5896 只全打完
(income/balance/cash_flow 三张表 ≈ 十几到二十分钟), 全程零数据, 且前端
只看到"同步中→结束", 没有任何失败提示。

口径: 匹配「配额/额度」语义 → 立即抛出; 泛化的 rate limit / 网络错误仍按
单标的问题处理(跳过继续), 因为后者换一只可能就成功。
"""
from __future__ import annotations

import pytest

from tivelo_data.legacy.fuyao_history import FuyaoError

from app.plugins.fuyao.provider import (
    FuyaoProvider,
    _is_fatal_upstream_error,
    _raise_if_fatal_upstream,
)


def _quota_error() -> FuyaoError:
    return FuyaoError(
        "扶摇接口错误 code=4001: User quota exceeded: daily_limited",
        code=4001,
        api_message="User quota exceeded: daily_limited",
    )


@pytest.mark.parametrize("message", [
    "扶摇接口错误 code=4001: User quota exceeded: daily_limited",
    "FUYAO QUOTA EXCEEDED",
    "当前账号配额已用尽",
])
def test_fatal_markers_detected(message: str) -> None:
    assert _is_fatal_upstream_error(FuyaoError(message)) is True


@pytest.mark.parametrize("message", [
    "rate limit exceeded, retry later",
    "ReadTimeout: connection timed out",
    "未知财务报表类型: foo",
])
def test_non_fatal_errors_kept_per_symbol(message: str) -> None:
    assert _is_fatal_upstream_error(FuyaoError(message)) is False


def test_raise_if_fatal_only_raises_for_quota() -> None:
    _raise_if_fatal_upstream(  # 普通错误不抛
        FuyaoError("rate limit exceeded"), what="财务 income", done=1, total=10
    )
    with pytest.raises(FuyaoError):
        _raise_if_fatal_upstream(_quota_error(), what="财务 income", done=1, total=10)


class _FakeClient:
    """第 1 只就抛配额错误; 记下被请求了多少只。"""

    def __init__(self, error: Exception) -> None:
        self._error = error
        self.calls = 0

    def financial_statements(self, stmt, symbol, limit=1):  # noqa: ANN001
        self.calls += 1
        raise self._error


def test_statements_abort_on_first_quota_error(monkeypatch) -> None:
    p = FuyaoProvider()
    fake = _FakeClient(_quota_error())
    monkeypatch.setattr(p, "_get_client", lambda: fake)

    with pytest.raises(FuyaoError):
        p._financial_statements(
            "income", {}, ["600000.SH", "600001.SH", "600002.SH"], latest_only=True
        )
    assert fake.calls == 1, "配额耗尽后不应继续请求后续标的"


class _FlakyClient:
    """第 1 只普通失败(应跳过), 第 2 只给空列表(视为已披露但无数据)。"""

    def __init__(self) -> None:
        self.calls = 0

    def financial_statements(self, stmt, symbol, limit=1):  # noqa: ANN001
        self.calls += 1
        if self.calls == 1:
            raise FuyaoError("rate limit exceeded, retry later", code=429)
        return []


def test_statements_continue_on_per_symbol_error(monkeypatch) -> None:
    p = FuyaoProvider()
    fake = _FlakyClient()
    monkeypatch.setattr(p, "_get_client", lambda: fake)

    out = p._financial_statements(
        "income", {}, ["600000.SH", "600001.SH"], latest_only=True
    )
    assert fake.calls == 2, "单标的限频应跳过继续, 不能整轮中止"
    assert out.is_empty()


def test_metrics_abort_on_first_quota_error(monkeypatch) -> None:
    p = FuyaoProvider()
    fake = _FakeClient(_quota_error())
    monkeypatch.setattr(p, "_get_client", lambda: fake)

    with pytest.raises(FuyaoError):
        p._financial_metrics(["600000.SH", "600001.SH"])
    assert fake.calls == 1
