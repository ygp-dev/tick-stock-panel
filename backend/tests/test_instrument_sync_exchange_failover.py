"""标的维表同步: 单个交易所拉取失败时不能整段丢。

回归背景: 2026-12-08 16:15 的同步里上交所接口异常, sync_instruments 只拿到
深市+北交所就整表覆盖写回, instruments.parquet 从上交所 2469 只变成 0 只。
因为维表是覆盖式全量写, 少了某交易所不像"缺一天行情", 而是该交易所所有标的
从标的池消失 —— basic_filter 的 boards、池内选股、板块统计全部静默少一大片。
当时策略候选从 14 只掉到 11 只, 消失的三只恰好全是沪市 (600664/603031/603600)。

修复口径: 失败的交易所沿用既有维表行 (只补不删); 成功交易所仍按本次结果全量
替换 (退市股要能真的消失); 全部交易所都失败时不动文件。
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from app.services import instrument_sync as isync


def _write_existing(data_dir: Path) -> None:
    out = data_dir / "instruments"
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "symbol": ["600000.SH", "600001.SH", "000001.SZ"],
        "name": ["浦发银行", "邯郸钢铁", "平安银行"],
        "code": ["600000", "600001", "000001"],
        "exchange": ["SH", "SH", "SZ"],
        "region": ["CN", "CN", "CN"],
        "type": ["stock", "stock", "stock"],
        "listing_date": ["1999-11-10", "1998-01-22", "1991-04-03"],
        "total_shares": [2.9e10, 1.0e10, 1.9e10],
        "float_shares": [2.9e10, 1.0e10, 1.9e10],
        "tick_size": [0.01, 0.01, 0.01],
        "limit_up": [11.0, 11.0, 12.0],
        "limit_down": [9.0, 9.0, 10.0],
    }).write_parquet(out / "instruments.parquet")


class _FakeExchanges:
    def __init__(self, table: dict[str, object]) -> None:
        self._table = table
        self.calls: list[str] = []

    def get_instruments(self, ex: str, instrument_type: str = "stock"):
        self.calls.append(ex)
        value = self._table.get(ex)
        if isinstance(value, Exception):
            raise value
        return value


class _FakeClient:
    def __init__(self, table: dict[str, object]) -> None:
        self.exchanges = _FakeExchanges(table)


def _inst(symbol: str) -> dict:
    return {
        "symbol": symbol,
        "name": symbol,
        "code": symbol.split(".")[0],
        "exchange": symbol.split(".")[1],
        "region": "CN",
        "type": "stock",
        "ext": {
            "listing_date": "2020-01-01",
            "total_shares": 1e9,
            "float_shares": 1e9,
            "tick_size": 0.01,
        },
    }


def _setup(monkeypatch, table: dict[str, object]) -> None:
    monkeypatch.setattr(isync, "_fetch_instruments_via_provider", lambda: None)
    monkeypatch.setattr(isync, "get_client", lambda: _FakeClient(table))
    monkeypatch.setattr(isync.tf_client, "current_mode", lambda: "free")


def test_failed_exchange_keeps_existing_rows(tmp_path, monkeypatch) -> None:
    """上交所抛异常 → 沿用旧行, 深市按本次结果全量替换。"""
    _write_existing(tmp_path)
    _setup(monkeypatch, {
        "SH": RuntimeError("upstream 502"),
        "SZ": [_inst("000002.SZ")],
        "BJ": [_inst("920001.BJ")],
    })

    rows = isync.sync_instruments(tmp_path)
    assert rows == 4  # 600000.SH + 600001.SH (沿用) + 000002.SZ + 920001.BJ

    df = pl.read_parquet(tmp_path / "instruments" / "instruments.parquet")
    got = set(df["symbol"].to_list())
    assert {"600000.SH", "600001.SH"} <= got          # 失败交易所的旧行补回
    assert "000002.SZ" in got                          # 成功交易所用新结果
    assert "000001.SZ" not in got                      # 成功交易所不再保留旧行 (退市可消失)
    assert df.filter(pl.col("symbol") == "600000.SH").height == 1


def test_empty_exchange_treated_as_failure(tmp_path, monkeypatch) -> None:
    """返回空列表也视为失败 —— 空返回会让整个交易所凭空消失。"""
    _write_existing(tmp_path)
    _setup(monkeypatch, {
        "SH": [],
        "SZ": [_inst("000002.SZ")],
        "BJ": [],
    })

    assert isync.sync_instruments(tmp_path) == 3  # 2 只沪市沿用 + 1 只深市

    df = pl.read_parquet(tmp_path / "instruments" / "instruments.parquet")
    got = set(df["symbol"].to_list())
    assert {"600000.SH", "600001.SH", "000002.SZ"} == got


def test_all_exchanges_failed_leaves_file_untouched(tmp_path, monkeypatch) -> None:
    """全部失败时连时间戳都不该变, 返回 0。"""
    _write_existing(tmp_path)
    path = tmp_path / "instruments" / "instruments.parquet"
    before = path.read_bytes()
    _setup(monkeypatch, {
        "SH": RuntimeError("boom"),
        "SZ": RuntimeError("boom"),
        "BJ": RuntimeError("boom"),
    })

    assert isync.sync_instruments(tmp_path) == 0
    assert path.read_bytes() == before


def test_carry_over_dedupes_same_symbol(tmp_path, monkeypatch) -> None:
    """沿用行与本次结果 symbol 重叠时以本次为准, 不重复。"""
    _write_existing(tmp_path)
    _setup(monkeypatch, {
        "SH": RuntimeError("boom"),
        "SZ": [_inst("000001.SZ")],
        "BJ": [],
    })
    # 人为让 SH 的沿用行与 SZ 新行 symbol 重叠, 验证 unique
    old = pl.read_parquet(tmp_path / "instruments" / "instruments.parquet")
    fake = old.with_columns(pl.lit("SZ").alias("exchange"))
    fake.write_parquet(tmp_path / "instruments" / "instruments.parquet")

    rows = isync.sync_instruments(tmp_path)
    df = pl.read_parquet(tmp_path / "instruments" / "instruments.parquet")
    assert df.height == rows
    assert df["symbol"].n_unique() == df.height
