"""选后审过滤口径回归。

- 换手率 / 机构评级 两条闸门已下线: 旧参数不再解析, 也不再参与过滤;
- 站稳: 信号次日收阳且收盘 >= 信号日收盘价 (不再要求 >= 信号日最高价);
- 主力净流入 > 0 保留; 低位分位在信号当日为止的历史区间内滚动, 不引入未来数据。
"""
from __future__ import annotations

import datetime as dt

import polars as pl

from app.strategy import signal_lib


def test_turnover_and_rating_post_filters_removed():
    hist = pl.DataFrame({
        "close": [10.0, 10.2, 10.4],
        "open": [9.8, 10.0, 10.1],
        "turnover_rate": [0.1, 50.0, 1.0],
        "rating_is_buy_increase": [0.0, 0.0, 1.0],
    })
    p = signal_lib.read_params({
        "post_turnover_enabled": True, "post_turnover_min": 3, "post_turnover_max": 15,
        "post_inst_rating_buy": True,
    })
    for key in ("post_turnover_enabled", "post_turnover_min", "post_turnover_max",
                "post_inst_rating_buy"):
        assert key not in p, key
    out = signal_lib.apply_post_filters(hist, p)
    assert out.height == 3
    assert out["turnover_rate"].to_list() == [0.1, 50.0, 1.0]


def test_stand_firm_uses_signal_day_close_not_high():
    hist = pl.DataFrame({
        "open": [9.8, 9.8, 10.5, 9.8],
        "close": [10.2, 9.9, 10.4, 10.0],
        "_sig_close": [10.0, 10.0, 10.0, 10.0],
        # 旧列残留: 即使还在也不应被读取
        "_sig_high": [11.0, 11.0, 11.0, 11.0],
    })
    p = signal_lib.read_params({"post_stand_firm": True})
    out = signal_lib.apply_post_filters(hist, p)
    # 行0: 阳线, 收盘 10.2 >= 信号日收盘 10.0 (虽 < 信号日最高 11.0) → 通过
    # 行1: 阳线但收盘 9.9 < 10.0 → 淘汰
    # 行2: 阴线 → 淘汰
    # 行3: 阳线, 收盘 10.0 == 信号日收盘 → 通过
    assert out["close"].to_list() == [10.2, 10.0]


def test_attach_signal_age_writes_signal_day_close():
    hist = pl.DataFrame({
        "symbol": ["000001.SZ"] * 3,
        "date": [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(3)],
        "open": [9.5, 9.8, 10.0],
        "high": [11.0, 10.8, 10.9],
        "low": [9.4, 9.7, 9.9],
        "close": [10.0, 10.2, 10.5],
        "volume": [100.0, 120.0, 130.0],
        "_is_vol_breakout": [True, False, False],
        "_vol_ratio5": [1.6, 1.1, 1.0],
        "_prev_volume": [90.0, 100.0, 120.0],
    })
    out, _ = signal_lib.attach_signal_age(hist, signal_lib.SIGNAL_BK, window=3)
    assert "_sig_close" in out.columns and "_sig_high" not in out.columns
    # 信号日 (第0行) 最高 11.0 / 收盘 10.0: 前向填充的是收盘价 10.0
    assert out["_sig_close"].to_list() == [10.0, 10.0, 10.0]


def test_main_inflow_positive_still_works_and_missing_col_passes():
    hist = pl.DataFrame({
        "open": [9.8, 9.8, 9.8],
        "close": [10.2, 10.2, 10.2],
        "main_net_inflow": [100.0, -50.0, 0.0],
    })
    p = signal_lib.read_params({"post_main_inflow_positive": True})
    out = signal_lib.apply_post_filters(hist, p)
    assert out["main_net_inflow"].to_list() == [100.0]
    # 缺列跳过不误杀
    no_col = hist.drop("main_net_inflow")
    assert signal_lib.apply_post_filters(no_col, p).height == 3


def _pattern_frame(ma_period: int, last_close: float) -> pl.DataFrame:
    """构造第 1 条选后审成立的形态: t-1 突破均线阳线, t 站稳阳线, 其余子条件全部满足。"""
    n = 10
    return pl.DataFrame({
        "symbol": ["000001.SZ"] * n,
        "open": [10.05] * 7 + [9.85, 9.7, 9.85],
        "close": [10.0] * 7 + [9.75, 9.9, last_close],
        "volume": [100.0] * 7 + [80.0, 100.0, 100.0],
        "macd_dif": [-0.1] * 8 + [-0.05, 0.1],
        "macd_dea": [0.0] * n,
        "_ma25": [9.8] * n,
        "_ma120": [12.0 if ma_period == 25 else 9.8] * n,
    })


def test_near_bias_defaults_to_three_percent_above_broken_ma():
    """站稳: 收盘须在突破的均线条上方附近 3% 内 (默认 3%, 不再 5%); MA25/MA120 两种策略都适用。"""
    assert signal_lib.read_params({})["post_near_bias_max"] == 0.03
    base = {
        "post_macd_enabled": True, "post_volume_window_days": 3, "post_red_volume_ratio": 1.0,
        "post_consec_yang_min": 2, "post_consec_yang_max": 3,
        "post_ma25_far_ratio": 0.9, "post_ma25_ma120_band": 0.03, "post_macd_fresh_days": 1,
    }
    for ma_period in (25, 120):
        p = signal_lib.read_params(base)  # 不传 near -> 默认 0.03
        ok = signal_lib._prepare_pattern_columns(_pattern_frame(ma_period, 10.02), p, ma_period)
        assert ok["_post_pattern_ok"].to_list()[-1] is True  # +2.24%, 3% 内
        too_far = signal_lib._prepare_pattern_columns(_pattern_frame(ma_period, 10.2), p, ma_period)
        assert too_far["_post_pattern_ok"].to_list()[-1] is False  # +4.08%, 超过 3%
        # 显式放宽到 5% 时同一形态即可通过, 证明阈值生效
        relaxed = signal_lib.read_params({**base, "post_near_bias_max": 0.05})
        ok5 = signal_lib._prepare_pattern_columns(_pattern_frame(ma_period, 10.2), relaxed, ma_period)
        assert ok5["_post_pattern_ok"].to_list()[-1] is True


def test_low_position_quantile_uses_full_history_range():
    """低位分位: 用上市以来全部历史区间 (累计最高/最低收盘), 不再用近 60/250 日窗口; 无未来数据。"""
    # 前两天 100 (历史高点), 之后 68 天从 10 慢慢涨到 16.7
    closes = [100.0, 100.0] + [round(10.0 + i * 0.1, 2) for i in range(68)]
    n = len(closes)
    start = dt.date(2026, 1, 1)
    df = pl.DataFrame({
        "symbol": ["000001.SZ"] * n,
        "date": [start + dt.timedelta(days=i) for i in range(n)],
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": [100.0] * n,
        "consecutive_limit_ups": [0] * n,
        "consecutive_limit_downs": [0] * n,
    })
    p = signal_lib.read_params({
        "post_quarter_low_enabled": True, "post_quarter_low_max": 0.3,
        "post_daily_low_enabled": True, "post_daily_low_max": 0.3,
    })
    hist = signal_lib.prepare_post_columns(df, p, 25)
    pos = hist["_post_quarter_pos"].to_list()
    daily = hist["_post_daily_pos"].to_list()
    assert pos[0] is None  # 首日高==低, 不臆测
    # 全部历史区间 [10, 100]: 最后收盘 16.7 -> (16.7-10)/(100-10) = 0.0744
    assert abs(pos[-1] - (closes[-1] - 10.0) / 90.0) < 1e-9
    # 若仍用近 60 日窗口, 现价即窗口新高, 分位会是 1.0; 现口径远小于 1
    assert pos[-1] < 0.1
    # 季K低位 / 日K低位 同为全部历史区间口径
    assert daily == pos
    # 追加未来数据不改变此前各日分位 (无未来函数)
    future = pl.concat([df, df.tail(1).with_columns(pl.lit(999.0).alias("close"))])
    hist2 = signal_lib.prepare_post_columns(future, p, 25)
    assert hist2["_post_quarter_pos"].to_list()[:-1] == pos
