"""叠加回测的面板子策略信号编码 —— 轴对齐是正确性关键。

叠加策略的子策略可能是动态历史策略(python_history_legacy), 它们的信号只能在
polars 面板上求值, 再编码成 (时间 × 标的) 矩阵交给合并器/撮合器。轴顺序一旦
与行情矩阵不一致, (t, a) 下标就会指向别的标的 —— 属于"静默错单"级别的缺陷,
因此单独锁死编码函数的行为。
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from app.backtest.matrix import build_market_data_matrix
from app.backtest.strategy import _panel_columns_to_signal_matrix

_DAYS = (date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3))
_SYMBOLS = ("000001.SZ", "600000.SH")


def _panel() -> pl.DataFrame:
    rows = []
    for symbol, base in zip(_SYMBOLS, (10.0, 20.0), strict=True):
        for i, day in enumerate(_DAYS):
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "open": base + i,
                    "high": base + i + 0.5,
                    "low": base + i - 0.5,
                    "close": base + i + 0.2,
                    "volume": 1000.0 * (i + 1),
                }
            )
    return pl.DataFrame(rows)


def _aligned(panel: pl.DataFrame, fn, dtype=pl.Boolean) -> pl.Series:
    return pl.Series(
        [fn(row["date"], row["symbol"]) for row in panel.iter_rows(named=True)],
        dtype=dtype,
    )


def test_encodes_by_market_axis_even_when_panel_rows_are_shuffled():
    # 行序打乱: 编码必须按 (date, symbol) 对齐, 而不是依赖面板物理行序
    panel = _panel().sample(fraction=1.0, shuffle=True, seed=7)
    market_data = build_market_data_matrix(panel)
    labels = list(market_data.timestamp_labels)
    symbols = list(market_data.symbols)

    entry = _aligned(panel, lambda d, s: d == date(2026, 12, 2) and s == "000001.SZ")
    exit_ = _aligned(panel, lambda d, s: d == date(2026, 12, 3) and s == "600000.SH")
    score = _aligned(
        panel,
        lambda d, s: 7.5 if (d == date(2026, 12, 2) and s == "000001.SZ") else 0.0,
        pl.Float64,
    )

    sig = _panel_columns_to_signal_matrix(panel, market_data, entry=entry, exit=exit_, score=score)

    t2 = labels.index("2026-12-02")
    t3 = labels.index("2026-12-03")
    a_sz = symbols.index("000001.SZ")
    a_sh = symbols.index("600000.SH")

    assert sig.shape == market_data.shape
    assert int(sig.entry.sum()) == 1
    assert sig.entry[t2, a_sz] == 1
    assert sig.entry[t2, a_sh] == 0
    assert sig.exit[t3, a_sh] == 1
    assert sig.score[t2, a_sz] == pytest.approx(7.5)
    assert sig.score[t2, a_sh] == pytest.approx(0.0)


def test_null_entry_treated_as_no_hit_and_score_zero():
    panel = _panel()
    market_data = build_market_data_matrix(panel)
    entry = pl.Series([None] * len(panel), dtype=pl.Boolean)
    exit_ = pl.Series([None] * len(panel), dtype=pl.Boolean)
    score = pl.Series([None] * len(panel), dtype=pl.Float64)

    sig = _panel_columns_to_signal_matrix(panel, market_data, entry=entry, exit=exit_, score=score)

    assert int(sig.entry.sum()) == 0
    assert int(sig.exit.sum()) == 0
    assert float(sig.score.max()) == pytest.approx(0.0)


def test_rows_outside_market_axis_are_dropped():
    """面板含行情矩阵之外的标的/日期时, 只保留能对齐上的行, 不串位。"""
    panel = _panel()
    market_data = build_market_data_matrix(panel)
    labels = list(market_data.timestamp_labels)
    symbols = list(market_data.symbols)

    extra = pl.DataFrame(
        {
            "date": [date(2026, 12, 2)],
            "symbol": ["300999.SZ"],  # 不在矩阵轴内
            "open": [5.0],
            "high": [5.1],
            "low": [4.9],
            "close": [5.05],
            "volume": [100.0],
        }
    )
    mixed = pl.concat([panel, extra])
    entry = _aligned(mixed, lambda d, s: True)  # 全部命中
    exit_ = _aligned(mixed, lambda d, s: False)

    sig = _panel_columns_to_signal_matrix(mixed, market_data, entry=entry, exit=exit_)

    assert sig.shape == (len(labels), len(symbols))
    assert int(sig.entry.sum()) == len(labels) * len(symbols)
    assert int(sig.entry.sum(axis=0).max()) == len(labels)
