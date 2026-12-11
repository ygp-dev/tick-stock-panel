"""选股/监控上下文的点时财务与事件列装配。

背景: 回测走 FeaturePlan 会 join 财务与事件列, 选股路径此前完全没有这一步,
任何声明 revenue_yoy_latest / reduce_plan_active 的策略只有回测能跑, 选股页
直接抛 ColumnNotFoundError。这里锁住装配行为, 避免回归。
"""
from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import polars as pl
import pytest

from app.services.screener import ScreenerService


def _frame() -> pl.DataFrame:
    return pl.DataFrame({
        "symbol": ["000001.SZ", "000001.SZ", "600000.SH", "600000.SH"],
        "date": [date(2026, 1, 5), date(2026, 1, 6)] * 2,
        "close": [10.0, 10.5, 8.0, 8.2],
        "raw_close": [10.0, 10.5, 8.0, 8.2],
    })


def _service(tmp_path) -> ScreenerService:
    repo = SimpleNamespace(store=SimpleNamespace(data_dir=tmp_path))
    return ScreenerService(repo)


def test_attach_adds_missing_columns_as_null_when_no_data(tmp_path):
    svc = _service(tmp_path)
    engine = SimpleNamespace(
        point_in_time_features=lambda ids: (
            frozenset({"revenue_yoy_latest", "debt_ratio_latest"}),
            frozenset({"reduce_plan_active"}),
        )
    )

    (history,) = svc._attach_point_in_time_columns(engine, ["s1"], _frame())

    for name in ("revenue_yoy_latest", "debt_ratio_latest", "reduce_plan_active"):
        assert name in history.columns
        assert history[name].null_count() == history.height


def test_attach_is_noop_without_point_in_time_features(tmp_path):
    svc = _service(tmp_path)
    engine = SimpleNamespace(point_in_time_features=lambda ids: (frozenset(), frozenset()))
    frame = _frame()

    (out,) = svc._attach_point_in_time_columns(engine, ["s1"], frame)

    assert out is frame


def test_attach_keeps_none_frame(tmp_path):
    svc = _service(tmp_path)
    engine = SimpleNamespace(
        point_in_time_features=lambda ids: (frozenset({"revenue_yoy_latest"}), frozenset())
    )

    assert svc._attach_point_in_time_columns(engine, ["s1"], None) == [None]


def test_attach_survives_engine_without_helper(tmp_path):
    svc = _service(tmp_path)
    frame = _frame()

    (out,) = svc._attach_point_in_time_columns(SimpleNamespace(), ["s1"], frame)

    assert out is frame


def test_point_in_time_features_reads_required_features(tmp_path):
    from app.strategy.engine import StrategyDef, StrategyEngine

    engine = StrategyEngine(strategy_dirs=[])
    engine._strategies["leaf"] = StrategyDef(  # noqa: SLF001 — 只验证纯函数式取列
        meta={"id": "leaf", "params": []},
        basic_filter={},
        entry_signals=[],
        exit_signals=[],
        stop_loss=None,
        trailing_stop=None,
        trailing_take_profit_activate=None,
        trailing_take_profit_drawdown=None,
        max_hold_days=None,
        filter_fn=None,
        filter_history_fn=None,
        lookback_days=30,
        source="custom",
        required_features=frozenset({
            "close", "revenue_yoy_latest", "reduce_plan_active", "vol_ratio_5d",
        }),
    )

    fundamental, events = engine.point_in_time_features(["leaf"])

    assert fundamental == frozenset({"revenue_yoy_latest"})
    assert events == frozenset({"reduce_plan_active"})


@pytest.mark.parametrize("unknown", ["not-a-strategy"])
def test_point_in_time_features_ignores_unknown_id(unknown):
    from app.strategy.engine import StrategyEngine

    engine = StrategyEngine(strategy_dirs=[])

    assert engine.point_in_time_features([unknown]) == (frozenset(), frozenset())
