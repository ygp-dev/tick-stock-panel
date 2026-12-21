"""EltdxProvider 契约与单位归一化测试。

不依赖真实网络与 eltdx 依赖: 用假 client 返回快照/五档/日K/分钟K/股本变迁对象,
验证代码映射、单位口径(volume 手、change_pct 小数、amount 元)、复权因子推导
(交易所参考价公式 half-up + 单事件比值)、软失败与设置页试拉输出。
"""

from __future__ import annotations

import sys
import types
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from app.plugins.eltdx import provider as ep
from app.plugins.eltdx.provider import EltdxProvider


class _FakeBars:
    def __init__(self, handler):
        self._handler = handler

    def get(self, codes, period="day", count=None, adjust=None, **kw):
        return self._handler(codes, period, count, adjust, **kw)


class _FakeQuotes:
    def __init__(self, snapshots=None, depth=None):
        self._snapshots = snapshots or {}
        self._depth = depth or {}
        self.snapshot_calls: list[list[str]] = []
        self.depth_calls: list[list[str]] = []

    def get_snapshots(self, codes, **kw):
        self.snapshot_calls.append(list(codes))
        if isinstance(self._snapshots, Exception):
            raise self._snapshots
        return [self._snapshots[c] for c in codes if c in self._snapshots]

    def get_depth(self, codes):
        self.depth_calls.append(list(codes))
        if isinstance(self._depth, Exception):
            raise self._depth
        return types.SimpleNamespace(records=[self._depth[c] for c in codes if c in self._depth])


class _FakeCorporate:
    def __init__(self, blocks):
        self._blocks = blocks
        self.calls: list[list[str]] = []

    def capital_changes(self, codes):
        self.calls.append(list(codes))
        return types.SimpleNamespace(blocks=[b for b in self._blocks if b.full_code in codes])


class _FakeClient:
    def __init__(self, bars_handler=None, snapshots=None, depth=None, blocks=None):
        self.quotes = _FakeQuotes(snapshots, depth)
        self.bars = _FakeBars(bars_handler or (lambda *a, **k: {}))
        self.corporate = _FakeCorporate(blocks or [])
        self.closed = False

    def close(self):
        self.closed = True


def _provider(fake_client):
    p = EltdxProvider()
    p._get_client = lambda: fake_client  # type: ignore[method-assign]
    return p


def _snap(**over):
    base = dict(
        exchange="sh", code="600519", last_price=1500.0, pre_close_price=1480.0,
        open_price=1490.0, high_price=1510.0, low_price=1470.0,
        total_hand=12345, amount=1.85e9,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def _bar(dt, o=10.0, h=10.5, low=9.8, c=10.2, lots=1000.0, amount=1_020_000.0):
    return types.SimpleNamespace(
        time=dt, open=o, high=h, low=low, close=c, volume_lots=lots, amount=amount,
    )


# ---- 代码映射 ----


def test_code_mapping_both_directions():
    assert ep._to_tdx("600519.SH") == "sh600519"
    assert ep._to_tdx("000001.SZ") == "sz000001"
    assert ep._to_tdx("430047.BJ") == "bj430047"
    assert ep._to_tdx("sh600519") == "sh600519"
    assert ep._to_tdx("600519") == "sh600519"
    assert ep._to_tdx("000001") == "sz000001"
    assert ep._from_tdx("sh600519") == "600519.SH"
    assert ep._from_tdx("sz000001") == "000001.SZ"
    assert ep._from_tdx("bj430047") == "430047.BJ"
    assert ep._sym_from_exchange_code("sh", "600519") == "600519.SH"
    assert ep._sym_from_exchange_code("sz", "000001") == "000001.SZ"
    assert ep._sym_from_exchange_code(None, None) is None


# ---- 可用性与清单 ----


def test_availability_reports_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "eltdx", types.SimpleNamespace())
    assert ep.availability() == (True, "ok")
    monkeypatch.setitem(sys.modules, "eltdx", None)
    ok, reason = ep.availability()
    assert ok is False and "eltdx" in reason


def test_provider_declares_six_datasets():
    p = EltdxProvider()
    assert p.name == "eltdx"
    assert set(p.config.datasets) == {
        "daily", "adj_factor", "realtime", "minute", "depth5", "full_minute",
    }
    assert p.builtin is True


# ---- 实时快照 ----


def test_realtime_snapshot_units_and_timestamp():
    fake = _FakeClient(bars_handler=lambda *a, **k: {}, snapshots={
        "sh600519": _snap(),
    })
    rows = _provider(fake).get_realtime_symbols(["600519.SH"])
    assert len(rows) == 1
    r = rows[0]
    assert r["symbol"] == "600519.SH"
    assert r["last_price"] == 1500.0
    # change_pct / amplitude 为小数制, 与 fuyao 口径一致
    assert r["change_pct"] == pytest.approx(20.0 / 1480.0)
    assert r["change_amount"] == pytest.approx(20.0)
    assert r["amplitude"] == pytest.approx(40.0 / 1480.0)
    # total_hand 即手, 不再除以 100
    assert r["volume"] == 12345.0
    assert r["amount"] == 1.85e9
    # time_raw 未公开解码规则 → timestamp 用拉取时刻毫秒戳
    assert isinstance(r["timestamp"], int) and r["timestamp"] > 0
    assert r["turnover_rate"] is None and r["name"] is None


def test_realtime_soft_failure_returns_none():
    fake = _FakeClient(snapshots=RuntimeError("boom"))
    assert _provider(fake).get_realtime_symbols(["600519.SH"]) is None
    assert _provider(fake).get_realtime() == []


def test_realtime_partial_chunks(monkeypatch):
    monkeypatch.setattr(ep, "_SNAPSHOT_CHUNK", 2)
    snaps = {f"sz{i:06d}": _snap(exchange="sz", code=f"{i:06d}") for i in range(1, 6)}
    fake = _FakeClient(snapshots=snaps)
    p = _provider(fake)
    p._snapshot_rows = p._snapshot_rows  # 保持原方法, 仅验证分片调用
    rows = p.get_realtime_symbols([f"{i:06d}.SZ" for i in range(1, 6)])
    assert len(rows) == 5
    assert [len(c) for c in fake.quotes.snapshot_calls] == [2, 2, 1]


# ---- 五档 ----


def test_depth_pads_to_five_levels():
    rec = types.SimpleNamespace(
        exchange="sz", code="000001", last_price=11.76,
        buy_levels=(
            types.SimpleNamespace(price=11.75, volume=999),
            types.SimpleNamespace(price=11.74, volume=4616),
        ),
        sell_levels=(types.SimpleNamespace(price=11.76, volume=2993),),
        update_time_raw=113101,
    )
    fake = _FakeClient(depth={"sz000001": rec})
    out = _provider(fake).get_depth_batch(["000001.SZ"])
    d = out["000001.SZ"]
    assert d["bid_prices"] == [11.75, 11.74, 0.0, 0.0, 0.0]
    assert d["bid_volumes"] == [999.0, 4616.0, 0.0, 0.0, 0.0]
    assert d["ask_prices"] == [11.76, 0.0, 0.0, 0.0, 0.0]
    assert d["ask_volumes"] == [2993.0, 0.0, 0.0, 0.0, 0.0]
    assert d["timestamp"] > 0


# ---- 日K ----


def test_daily_bars_filter_and_units():
    today = date(2026, 12, 17)
    bars = {
        "sh600519": types.SimpleNamespace(bars=[
            _bar(datetime(2026, 12, 15), c=10.1),
            _bar(datetime(2026, 12, 16), c=10.2),
            _bar(datetime(2026, 12, 17), c=10.3),
        ]),
    }
    fake = _FakeClient(
        bars_handler=lambda codes, period, count, adjust, **k: bars,
    )
    p = _provider(fake)
    df = p.get_daily(["600519.SH"], date(2026, 12, 16), today)
    assert df.columns == list(ep._DAILY_SCHEMA)
    assert df.height == 2
    assert df["symbol"].unique().to_list() == ["600519.SH"]
    assert df["date"].to_list() == [date(2026, 12, 16), date(2026, 12, 17)]
    # volume_lots 已为手, amount 为元
    assert df["volume"].to_list() == [1000.0, 1000.0]
    assert df["amount"].to_list() == [1_020_000.0, 1_020_000.0]


def test_daily_volume_fallback_divides_by_100():
    dt = datetime(2026, 12, 17)
    bars = {
        "sz000001": types.SimpleNamespace(bars=[
            types.SimpleNamespace(time=dt, open=1, high=2, low=1, close=2,
                                  volume_lots=None, volume_wire_value=123400, amount=10),
        ]),
    }
    fake = _FakeClient(bars_handler=lambda *a, **k: bars)
    p = _provider(fake)
    df = p.get_daily(["000001.SZ"], dt, dt)
    assert df["volume"].to_list() == [1234.0]


def test_iter_daily_streams_chunks(monkeypatch):
    monkeypatch.setattr(ep, "_BARS_CHUNK", 1)
    dt = datetime(2026, 12, 17)
    codes = {"sh600519": "600519.SH", "sz000001": "000001.SZ"}
    bars = {c: types.SimpleNamespace(bars=[_bar(dt)]) for c in codes}
    fake = _FakeClient(bars_handler=lambda cs, *a, **k: {c: bars[c] for c in cs if c in bars})
    p = _provider(fake)
    seen: list[int] = []
    frames = list(p.iter_daily(codes.values(), dt, dt, on_chunk_done=lambda d, t: seen.append(d)))
    assert sorted(f["symbol"][0] for f in frames) == sorted(codes.values())
    assert seen == [1, 2]


# ---- 分钟K ----


def test_minute_beijing_naive_and_intraday_filter():
    # 带 +08:00 时区的时间转成北京墙钟 naive; UTC 时间也转北京
    tz_bar = _bar(datetime(2026, 12, 17, 9, 31, tzinfo=timezone(timedelta(hours=8))))
    utc_bar = _bar(datetime(2026, 12, 17, 1, 32, tzinfo=UTC))
    series = types.SimpleNamespace(bars=[tz_bar, utc_bar])
    fake = _FakeClient(bars_handler=lambda *a, **k: {"sz000001": series})
    p = _provider(fake)
    df = p.get_minute(["000001.SZ"], datetime(2026, 12, 17, 9, 30), datetime(2026, 12, 17, 11, 30))
    assert df["datetime"].to_list() == [
        datetime(2026, 12, 17, 9, 31), datetime(2026, 12, 17, 9, 32),
    ]


def test_minute_fetch_paginates_under_page_size_cap(monkeypatch):
    """回归: eltdx BarApi.get 单页 count 上限 800; 多日分钟窗口须按 start 偏移分页,
    否则 5 天 1m (~1470 根) 会直接 ValueError -> 分钟同步全失败。"""
    monkeypatch.setattr(ep, "_MAX_BARS_PER_CALL", 2)
    calls = []

    def handler(codes, period, count, adjust, start=0, **k):
        calls.append((start, count))
        assert 0 < count <= 2
        dt = datetime(2026, 12, 17, 9, 30) if start == 0 else datetime(2026, 12, 16, 9, 30)
        return {"sz000001": types.SimpleNamespace(bars=[
            _bar(dt), _bar(dt + timedelta(minutes=1)),
        ])}

    fake = _FakeClient(bars_handler=handler)
    p = _provider(fake)
    assert p._minute_count(datetime(2026, 12, 11, 9, 25), datetime(2026, 12, 16, 15, 0), "1m") > 800
    df = p._fetch_minute_chunk(
        ["sz000001"], "1m", 4, None, datetime(2026, 12, 17, 15, 0),
    )
    assert calls == [(0, 2), (2, 2)]
    assert df.height == 4


def test_intraday_batch_filters_today(monkeypatch):
    from app.market_time import cn_today

    today_dt = datetime.combine(cn_today(), datetime.min.time()).replace(hour=9, minute=31)
    old_dt = today_dt - timedelta(days=1)
    series = types.SimpleNamespace(bars=[_bar(old_dt), _bar(today_dt)])
    seen_period = {}

    def handler(codes, period, count, adjust, **k):
        seen_period["period"] = period
        seen_period["count"] = count
        return {"sz000001": series}

    fake = _FakeClient(bars_handler=handler)
    p = _provider(fake)
    df = p.get_intraday_batch(["000001.SZ"])
    assert seen_period["period"] == "1m" and seen_period["count"] >= 242
    assert df.height == 1
    assert df["datetime"][0] == today_dt


# ---- 除权因子 ----


def _capital_block(code: str, events: list[tuple]):
    recs = [
        types.SimpleNamespace(
            category_raw=cat, date=d,
            c1_value=c1, c2_value=c2, c3_value=c3, c4_value=c4,
        )
        for cat, d, c1, c2, c3, c4 in events
    ]
    return types.SimpleNamespace(full_code=code, records=recs)


def test_adj_factors_formula_and_filtering():
    # 2026-06-10 除权: 10派5元(每股0.5) → ref = round((10 - 0.5), 2) = 9.5
    block = _capital_block("sh600519", [
        (1, date(2026, 6, 10), 5.0, 0.0, 0.0, 0.0),   # 除权除息
        (2, date(2026, 6, 10), 5.0, 0.0, 0.0, 0.0),   # 非除权类, 应过滤
        (1, date(2024, 6, 1), 10.0, 0.0, 0.0, 0.0),   # 窗口外, 应过滤
    ])
    dates = [date(2026, 6, 1), date(2026, 6, 9), date(2026, 6, 10), date(2026, 6, 11)]
    closes = [9.8, 10.0, 9.45, 9.6]
    bars = {
        "sh600519": types.SimpleNamespace(bars=[
            _bar(datetime.combine(d, datetime.min.time()), c=c)
            for d, c in zip(dates, closes, strict=True)
        ]),
    }
    fake = _FakeClient(
        bars_handler=lambda codes, period, count, adjust, **k: bars,
        blocks=[block],
    )
    p = _provider(fake)
    df = p.get_adj_factors(["600519.SH"], date(2026, 1, 1), date(2026, 12, 17))
    assert df.columns == list(ep._ADJ_SCHEMA)
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["symbol"] == "600519.SH"
    assert row["trade_date"] == date(2026, 6, 10)
    assert row["ex_factor"] == pytest.approx(10.0 / 9.5)
    assert row["dividend"] == pytest.approx(0.5)
    assert row["bonus"] == 0.0 and row["allot"] == 0.0
    assert row["prev_close"] == 10.0


def test_adj_factors_bonus_and_allot_formula():
    # 10送2转3 → S=0.5; 每股配股 AR=0.1 配股价 AP=8.0
    # ref = round((P - 0 + 0.1*8) / (1 + 0.5 + 0.1), 2)
    block = _capital_block("sz000001", [
        (1, date(2026, 5, 20), 0.0, 8.0, 5.0, 1.0),
    ])
    bars = {
        "sz000001": types.SimpleNamespace(bars=[
            _bar(datetime(2026, 5, 19), c=12.0),
            _bar(datetime(2026, 5, 20), c=8.0),
        ]),
    }
    fake = _FakeClient(bars_handler=lambda *a, **k: bars, blocks=[block])
    p = _provider(fake)
    df = p.get_adj_factors(["000001.SZ"], date(2026, 1, 1), date(2026, 12, 17))
    row = df.row(0, named=True)
    expected_ref = round((12.0 + 0.1 * 8.0) / 1.6, 2)
    assert row["bonus"] == pytest.approx(0.5)
    assert row["allot"] == pytest.approx(0.1)
    assert row["allot_price"] == pytest.approx(8.0)
    assert row["ex_factor"] == pytest.approx(12.0 / expected_ref)


def test_adj_factors_skips_abnormal_limit_move():
    # 除权日复权后涨跌幅超过涨跌停 + 容差 → 自检剔除
    block = _capital_block("sh600519", [(1, date(2026, 6, 10), 5.0, 0.0, 0.0, 0.0)])
    bars = {
        "sh600519": types.SimpleNamespace(bars=[
            _bar(datetime(2026, 6, 9), c=10.0),
            _bar(datetime(2026, 6, 10), c=20.0),  # +105% 异常
        ]),
    }
    fake = _FakeClient(bars_handler=lambda *a, **k: bars, blocks=[block])
    df = _provider(fake).get_adj_factors(["600519.SH"], date(2026, 1, 1), date(2026, 12, 17))
    assert df.is_empty()
    assert df.columns == list(ep._ADJ_SCHEMA)


def test_adj_factors_asset_type_guard():
    df = _provider(_FakeClient()).get_adj_factors(
        ["510300.SH"], date(2026, 1, 1), date(2026, 12, 17), asset_type="etf"
    )
    assert df.is_empty()


# ---- 试拉 ----


def test_test_dataset_reports_schema_and_preview():
    dt = datetime.now()
    bars = {"sh600519": types.SimpleNamespace(bars=[_bar(dt, c=10.2)])}
    fake = _FakeClient(bars_handler=lambda *a, **k: bars)
    out = _provider(fake).test_dataset("daily", ["600519.SH"])
    assert out["provider"] == "eltdx"
    assert out["dataset"] == "daily"
    assert out["rows"] == 1
    assert "close" in out["columns"]
    assert out["preview"][0]["date"].startswith("20")


def test_test_dataset_rejects_unsupported_dataset():
    out = _provider(_FakeClient()).test_dataset("financial", ["600519.SH"])
    assert out["rows"] == 0
    assert "未接入" in out["error"]
