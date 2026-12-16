"""解禁窗口口径回归: 每笔解禁展开为解禁日 ±1 个自然月, 命中即被策略剔除。"""
from __future__ import annotations

import datetime as dt
import json

import polars as pl

from app.backtest.events import attach_event_factors, load_event_snapshots
from app.services.share_unlock_sync import build_table, dataset_dir
from app.strategy import signal_lib


def _record(code: str, free_date: str, ratio: float = 0.01) -> dict:
    return {
        "SECUCODE": code,
        "FREE_DATE": f"{free_date} 00:00:00",
        "FREE_SHARES": 1000.0,
        "ADD_LISTSHARES_RATIO": ratio,
        "SECURITY_NAME_ABBR": "测试股份",
    }


def test_build_table_expands_one_month_window():
    frame = build_table([_record("000001.SZ", "2026-12-15")])
    row = frame.to_dicts()[0]
    assert row["plan_start"] == dt.date(2026, 11, 15)
    assert row["plan_end"] == dt.date(2027, 1, 15)
    assert row["announce_date"] == dt.date(2026, 12, 15)
    assert row["free_date"] == dt.date(2026, 12, 15)


def test_build_table_handles_month_end():
    # 3/31 - 1 月必须退到 2/28, 不能产生非法日期
    frame = build_table([_record("600000.SH", "2026-03-31")])
    row = frame.to_dicts()[0]
    assert row["plan_start"] == dt.date(2026, 2, 28)
    assert row["plan_end"] == dt.date(2026, 4, 30)


def test_min_ratio_filters_small_unlocks():
    records = [_record("000001.SZ", "2026-12-15", 0.0005), _record("000002.SZ", "2026-12-16", 0.02)]
    assert build_table(records).height == 2
    assert build_table(records, min_ratio=0.01).height == 1


def test_event_factor_marks_past_and_future_unlocks(tmp_path):
    """解禁日在 12/15: 11/15 ~ 1/15 的任一交易日都应为 1 (含未来解禁)。"""
    root = dataset_dir(tmp_path)
    root.mkdir(parents=True)
    build_table([_record("000001.SZ", "2026-12-15")]).write_parquet(root / "part.parquet")
    (root / "meta.json").write_text(
        json.dumps({"coverage_start": "2026-11-15", "dataset": "share_unlock"}), encoding="utf-8"
    )
    snapshots = load_event_snapshots(tmp_path)
    panel = pl.DataFrame({
        "symbol": ["000001.SZ"] * 5,
        "date": [dt.date(2026, 11, 14), dt.date(2026, 11, 15), dt.date(2026, 12, 11),
                 dt.date(2027, 1, 15), dt.date(2027, 1, 16)],
    })
    out = attach_event_factors(panel, snapshots, ["share_unlock_window_active"])
    assert out["share_unlock_window_active"].to_list() == [None, 1.0, 1.0, 1.0, 0.0]


def _filter_frame(unlock_value):
    return pl.DataFrame({
        "symbol": ["000001.SZ"],
        "_ma25": [10.0],
        "_ma_target": [10.0],
        "close": [11.0],
        "_bk_3d": [True],
        "raw_close": [11.0],
        "float_shares": [1_000_000_000.0],
        "_code": ["000001"],
        "name": ["测试股份"],
        "revenue_yoy_latest": [1.0],
        "net_income_yoy_latest": [1.0],
        "deducted_net_income_yoy_latest": [1.0],
        "deducted_net_income_latest": [1.0],
        "operating_cash_flow_latest": [1.0],
        "debt_ratio_latest": [50.0],
        "reduce_plan_active": [0.0],
        "share_unlock_window_active": [unlock_value],
    }, schema_overrides={"share_unlock_window_active": pl.Float64})


def test_apply_filters_drops_unlock_window_hit():
    params = signal_lib.read_params({})
    assert signal_lib.apply_filters(_filter_frame(0.0), params, "_bk_3d").height == 1
    assert signal_lib.apply_filters(_filter_frame(1.0), params, "_bk_3d").height == 0
    # 覆盖期外 null = 尚未采集, 不能误杀
    assert signal_lib.apply_filters(_filter_frame(None), params, "_bk_3d").height == 1


def test_unlock_filter_can_be_disabled():
    params = signal_lib.read_params({"exclude_unlock_window": False})
    assert params["exclude_unlock_window"] is False
    assert signal_lib.apply_filters(_filter_frame(1.0), params, "_bk_3d").height == 1
