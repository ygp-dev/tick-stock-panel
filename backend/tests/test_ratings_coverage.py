"""数据总览的机构评级覆盖统计契约。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl

from app.api.data import _safe_aggregate_ratings


class _RepoStub:
    def __init__(self, data_dir: Path, symbols_total: int) -> None:
        self.store = SimpleNamespace(data_dir=data_dir)
        self.symbols_total = symbols_total

    def execute_one(self, sql: str):
        return (self.symbols_total,)


def _write_day(data_dir: Path, day: str, rows: list[tuple[str, str]]) -> None:
    root = data_dir / "ratings" / f"date={day}"
    root.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema=["symbol", "rating_value"],
        orient="row",
    ).write_parquet(root / "part.parquet")


def test_ratings_coverage_aggregates_partitions_and_buy_increase(tmp_path: Path) -> None:
    _write_day(tmp_path, "2026-12-16", [
        ("600519.SH", "3"),
        ("000001.SZ", "2"),
        ("600519.SH", "1"),
    ])
    _write_day(tmp_path, "2026-12-17", [
        ("600519.SH", "3"),
        ("300750.SZ", "1"),
    ])
    (tmp_path / "ratings" / "meta.json").write_text(
        json.dumps({"coverage_start": "2026-09-19", "source": "eastmoney.reportapi"}),
        encoding="utf-8",
    )

    stats = _safe_aggregate_ratings(_RepoStub(tmp_path, 5))

    assert stats is not None
    assert stats["rows"] == 5
    assert stats["symbols_covered"] == 3
    assert stats["symbols_total"] == 5
    assert stats["coverage_ratio"] == 0.6
    assert stats["earliest_date"] == "2026-12-16"
    assert stats["latest_date"] == "2026-12-17"
    assert stats["trading_days"] == 2
    assert stats["latest_rows"] == 2
    assert stats["latest_symbols"] == 2
    assert stats["buy_increase_rows"] == 3
    assert stats["buy_increase_symbols"] == 2
    assert stats["coverage_start"] == "2026-09-19"


def test_ratings_coverage_missing_dir_is_none(tmp_path: Path) -> None:
    assert _safe_aggregate_ratings(_RepoStub(tmp_path, 5)) is None


def test_ratings_coverage_blank_symbol_does_not_shift_values(tmp_path: Path) -> None:
    """回归: 空 symbol 行不得让评级值 zip 错位, 把买入误算到别的标的上。

    构造顺序: 第 1 行空 symbol + "3"(买入), 第 2 行正常 symbol + "1"(中性)。
    旧实现先过滤空 symbol 得到 [正常symbol], 却用未过滤的 ["3","1"] zip,
    会把 "3" 错配给第 2 行 → buy_increase 被错误 +1。
    """
    _write_day(tmp_path, "2026-12-18", [
        ("", "3"),
        ("000001.SZ", "1"),
    ])
    stats = _safe_aggregate_ratings(_RepoStub(tmp_path, 10))
    assert stats is not None
    assert stats["rows"] == 1
    assert stats["symbols_covered"] == 1
    assert stats["buy_increase_rows"] == 0, "空 symbol 的买入评级不可错配到有效标的"
    assert stats["buy_increase_symbols"] == 0
