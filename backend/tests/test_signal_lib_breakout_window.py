"""放量突破口径回归: 「突破」与「放量」必须在同一交易日, 且该日落在 window 内。

放量 = 量比(当日量 / 前 5 日均量) > 下限, 默认 1.0, 不要求对前一日放大任何倍数。
跨日拼凑 (今天突破、明天才放量, 或反过来) 一律不成立。
"""
import datetime as dt

import polars as pl

from app.strategy import signal_lib

MA = 120
N_FLAT = 140
VOL_FLAT = 100.0
VOL_BIG = 400.0


def _frame(closes: list[float], volumes: list[float]) -> pl.DataFrame:
    n = len(closes)
    start = dt.date(2026, 1, 1)
    return pl.DataFrame({
        "symbol": ["000001.SZ"] * n,
        "date": [start + dt.timedelta(days=i) for i in range(n)],
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": [float(v) for v in volumes],
        "consecutive_limit_ups": [0] * n,
        "consecutive_limit_downs": [0] * n,
    })


def _last(closes, volumes, window=3):
    df = _frame(closes, volumes)
    params = signal_lib.read_params({"vol_ma_ratio_min": 1.0, "bias_angle_max": None})
    hist = signal_lib.prepare_base(df.sort(["symbol", "date"]), params, MA)
    hist, _ = signal_lib.attach_signal_age(hist, "vol_breakout", window)
    return hist.tail(1).to_dicts()[0]


def _flat(n=N_FLAT, vol=VOL_FLAT):
    return [10.0] * n, [vol] * n


def test_same_day_event_is_active():
    """同日上穿 + 放量: 成立。"""
    closes, volumes = _flat()
    closes += [10.5]
    volumes += [VOL_BIG]
    row = _last(closes, volumes)
    assert row["_bk_age"] == 0
    assert row["_bk_3d"] is True


def test_breakout_then_volume_next_day_is_not_active():
    """今日突破但今日不放量, 次日才放量: 不成立 (必须同一天)。"""
    closes, volumes = _flat()
    closes += [10.5, 10.6]
    volumes += [VOL_FLAT, VOL_BIG]
    row = _last(closes, volumes)
    assert row["_bk_3d"] is False
    assert row["_is_breakout"] is not None


def test_volume_then_breakout_next_day_is_not_active():
    """今日放量但未突破, 次日才突破: 不成立 (顺序不限也不成立)。"""
    closes, volumes = _flat()
    closes += [10.0, 10.5]
    volumes += [VOL_BIG, VOL_FLAT]
    row = _last(closes, volumes)
    assert row["_bk_3d"] is False


def test_same_day_event_within_window_is_active():
    """同日信号出现在 2 个交易日前 (window=3): 仍在窗口内。"""
    closes, volumes = _flat()
    closes += [10.5, 10.6, 10.7]
    volumes += [VOL_BIG, VOL_FLAT, VOL_FLAT]
    row = _last(closes, volumes)
    assert row["_bk_age"] == 2
    assert row["_bk_3d"] is True


def test_same_day_event_outside_window_is_blocked():
    """同日信号出现在 3 个交易日前 (window=3): 超出窗口, 不成立。"""
    closes, volumes = _flat()
    closes += [10.5, 10.6, 10.7, 10.8]
    volumes += [VOL_BIG, VOL_FLAT, VOL_FLAT, VOL_FLAT]
    row = _last(closes, volumes)
    assert row["_bk_age"] == 3
    assert row["_bk_3d"] is False


def test_breakout_without_volume_is_blocked():
    """上穿成立但量能不足: 不算放量突破。"""
    closes, volumes = _flat()
    closes += [10.5]
    volumes += [VOL_FLAT]
    row = _last(closes, volumes)
    assert row["_is_breakout"] is True
    assert row["_is_vol_breakout"] is False
    assert row["_bk_3d"] is False


def test_tiny_volume_expansion_is_enough():
    """只要量比 > 1.0 就算放量, 不要求对前一日放大倍数 (不是倍量)。"""
    closes, volumes = _flat()
    closes += [10.5]
    volumes += [105.0]
    row = _last(closes, volumes)
    assert row["_is_vol_breakout"] is True
    assert row["_bk_3d"] is True
    assert abs(row["_sig_vol_ratio"] - 1.05) < 1e-6
