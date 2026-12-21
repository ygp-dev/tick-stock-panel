"""研报评级采集/因子/选后审闸门契约测试 (无网络, mock 接口)。"""
from __future__ import annotations

import json
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from app.backtest.ratings import (
    RATING_FACTOR_NAMES,
    attach_rating_factors,
    load_rating_snapshot,
)
from app.services import rating_sync
from app.strategy import signal_lib


def test_symbol_and_rating_mapping():
    assert rating_sync._to_symbol("600519") == "600519.SH"
    assert rating_sync._to_symbol("000001") == "000001.SZ"
    assert rating_sync._to_symbol("300750") == "300750.SZ"
    assert rating_sync._to_symbol("430047") == "430047.BJ"
    assert rating_sync._to_symbol("bad") is None


def test_beijing_92x_codes_not_mislabelled_sh():
    """回归: 92 开头 (北交所新代码段 920xxx) 曾被 9→SH 分支抢先判成沪市。"""
    assert rating_sync._to_symbol("920819") == "920819.BJ"
    assert rating_sync._to_symbol("920002") == "920002.BJ"
    assert rating_sync._to_symbol("920000") == "920000.BJ"
    # 其他 9 开头 (90xxxx 沪 B / 91xxxx) 仍走 SH, 不能被波及
    assert rating_sync._to_symbol("900901") == "900901.SH"
    assert rating_sync._rating_value("3") == "3"
    assert rating_sync._rating_value("") is None
    assert rating_sync._target_price("42.5") == 42.5
    assert rating_sync._target_price("") is None


def test_fetch_day_parses_ratings(monkeypatch):
    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"stockCode": "600519", "emRatingValue": "3", "emRatingName": "买入",
                 "orgSName": "中邮证券", "indvAimPriceT": "1800.00", "infoCode": "AP1"},
                {"stockCode": "000001", "emRatingValue": "2", "emRatingName": "增持",
                 "orgSName": "国信证券", "indvAimPriceT": "", "infoCode": "AP2"},
                {"stockCode": "bad", "emRatingValue": "3", "infoCode": "AP3"},
                {"stockCode": "300750", "emRatingValue": "1", "emRatingName": "中性", "infoCode": "AP4"},
            ]}

    class Client:
        def get(self, *a, **k):
            return Resp()

    rows = rating_sync.fetch_day(date(2026, 12, 15), Client())
    assert len(rows) == 3
    by_sym = {r["symbol"]: r for r in rows}
    assert by_sym["600519.SH"]["rating_value"] == "3"
    assert by_sym["600519.SH"]["target_price"] == 1800.0
    assert by_sym["300750.SZ"]["rating_value"] == "1"


def test_rating_factor_point_in_time(tmp_path: Path):
    day0 = date(2026, 12, 10)
    day1 = day0 + timedelta(days=1)
    day2 = day0 + timedelta(days=2)
    root = tmp_path / "ratings" / "date=2026-12-10"
    root.mkdir(parents=True)
    pl.DataFrame([{
        "symbol": "600519.SH", "publish_date": "2026-12-10", "rating_value": "3",
        "rating_name": "买入", "org_sname": "中邮", "target_price": 1800.0, "info_code": "AP1",
    }]).write_parquet(root / "part.parquet")
    (tmp_path / "ratings" / "meta.json").write_text(
        '{"coverage_start": "2026-12-01"}', encoding="utf-8"
    )
    snap, cov = load_rating_snapshot(tmp_path)
    assert snap is not None and cov == "2026-12-01"

    panel = pl.DataFrame({
        "symbol": ["600519.SH"] * 3,
        "date": [day0, day1, day2],
    })
    out = attach_rating_factors(panel, snap, ["rating_is_buy_increase", "rating_latest_value"], cov)
    vals = out["rating_is_buy_increase"].to_list()
    # 发布日 null, T+1 / T+2 = 1.0
    assert vals[0] is None
    assert vals[1] == 1.0 and vals[2] == 1.0
    assert out["rating_latest_value"].to_list()[1] == 3.0


def test_load_rating_snapshot_cache_invalidates(tmp_path: Path):
    part = tmp_path / "ratings" / "date=2026-12-10" / "part.parquet"
    part.parent.mkdir(parents=True)
    pl.DataFrame([{
        "symbol": "600519.SH", "publish_date": "2026-12-10", "rating_value": "3",
        "rating_name": "买入", "org_sname": "中邮", "target_price": 1800.0, "info_code": "AP1",
    }]).write_parquet(part)
    snap1, _ = load_rating_snapshot(tmp_path)
    snap2, _ = load_rating_snapshot(tmp_path)
    assert snap1 is snap2  # 指纹未变 -> 命中缓存
    assert snap1.height == 1

    part2 = tmp_path / "ratings" / "date=2026-12-11" / "part.parquet"
    part2.parent.mkdir(parents=True)
    pl.DataFrame([{
        "symbol": "000001.SZ", "publish_date": "2026-12-11", "rating_value": "2",
        "rating_name": "增持", "org_sname": "国信", "target_price": None, "info_code": "AP2",
    }]).write_parquet(part2)
    snap3, _ = load_rating_snapshot(tmp_path)
    assert snap3.height == 2
    assert set(snap3["symbol"].to_list()) == {"600519.SH", "000001.SZ"}


def test_scheduler_manual_trigger_single_flight(monkeypatch):
    sched = rating_sync.RatingScheduler()
    entered = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def fake_execute(data_dir, days):
        calls.append(days)
        entered.set()
        release.wait(timeout=3)

    monkeypatch.setattr(sched, "_execute", fake_execute)
    first = sched.trigger(Path("."), days=5)
    assert first["started"] is True
    assert entered.wait(timeout=2)
    second = sched.trigger(Path("."), days=5)
    assert second["started"] is False
    assert second["reason"] == "already_running"
    release.set()
    sched._manual_thread.join(timeout=3)
    assert sched.status()["running"] is False
    assert calls == [5]


def test_rating_factor_null_without_data(tmp_path: Path):
    panel = pl.DataFrame({"symbol": ["000001.SZ"], "date": [date(2026, 12, 15)]})
    out = attach_rating_factors(panel, None, ["rating_is_buy_increase"], None)
    assert out["rating_is_buy_increase"].to_list()[0] is None
    assert "rating_is_buy_increase" in RATING_FACTOR_NAMES


def test_removed_post_filter_inst_rating_ignored():
    """机构评级选后审已下线: 参数不再解析, 传入旧开关也不会再按评级淘汰。"""
    hist = pl.DataFrame({
        "rating_is_buy_increase": [1.0, 0.0, None, 1.0],
        "close": [10.0, 11.0, 12.0, 13.0],
        "open": [9.0, 10.0, 11.0, 12.0],
    })
    p = signal_lib.read_params({"post_inst_rating_buy": True})
    assert "post_inst_rating_buy" not in p
    assert len(signal_lib.apply_post_filters(hist, p)) == 4


def test_write_meta_coverage_start_never_shrinks(tmp_path: Path):
    """回归: 小窗口增量同步不能把 coverage_start 推后, 否则历史评级因子被抹成 null。"""
    meta = tmp_path / "ratings" / "meta.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"coverage_start": "2026-09-20"}), encoding="utf-8")

    effective = rating_sync._write_meta(tmp_path, date(2026, 12, 16))
    assert effective == date(2026, 9, 20)
    assert json.loads(meta.read_text(encoding="utf-8"))["coverage_start"] == "2026-09-20"

    # 反而更早的新起点应被采纳 (前移)
    effective2 = rating_sync._write_meta(tmp_path, date(2026, 8, 1))
    assert effective2 == date(2026, 8, 1)


def test_write_meta_tolerates_corrupt_meta(tmp_path: Path):
    meta = tmp_path / "ratings" / "meta.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text("not-json", encoding="utf-8")
    effective = rating_sync._write_meta(tmp_path, date(2026, 12, 16))
    assert effective == date(2026, 12, 16)


def test_window_end_daily_hour_gate():
    """回归: DAILY_HOUR 之前只补到昨天, 到点后才纳入当天。"""
    assert rating_sync._window_end(datetime(2026, 12, 18, 9, 0), 18) == date(2026, 12, 17)
    assert rating_sync._window_end(datetime(2026, 12, 18, 17, 59), 18) == date(2026, 12, 17)
    assert rating_sync._window_end(datetime(2026, 12, 18, 18, 0), 18) == date(2026, 12, 18)
    assert rating_sync._window_end(datetime(2026, 12, 18, 22, 0), 18) == date(2026, 12, 18)


def test_sync_ratings_serializes_concurrent_callers(monkeypatch, tmp_path: Path):
    """回归: 后台调度与手动同步并发调用时, 二者不得同时进入同步临界区。

    用 in-flight 计数器检测临界区重叠。加锁正确时 max_inflight 恒为 1;
    若 sync_ratings 不串行, 第二个线程会与第一个同时停留在 fetch 内,
    max_inflight 变成 2 从而使断言失败。
    """
    entered = threading.Event()
    release = threading.Event()
    state = {"inflight": 0, "max_inflight": 0, "calls": 0}
    state_lock = threading.Lock()

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, *a, **kw):
            raise AssertionError("不应发生真实网络请求")

    def fake_fetch(day, client):
        with state_lock:
            state["inflight"] += 1
            state["calls"] += 1
            state["max_inflight"] = max(state["max_inflight"], state["inflight"])
        try:
            # 第一个调用者阻塞, 制造并发窗口; 第二个若在锁外会同时进入
            if state["calls"] == 1:
                entered.set()
                assert release.wait(timeout=3), "首个线程未被释放"
            return []
        finally:
            with state_lock:
                state["inflight"] -= 1

    monkeypatch.setattr(rating_sync.httpx, "Client", FakeClient)
    monkeypatch.setattr(rating_sync, "fetch_day", fake_fetch)
    monkeypatch.setattr(rating_sync.time, "sleep", lambda _s: None)
    monkeypatch.setattr(rating_sync, "_THROTTLE_S", 0)

    errors: list[Exception] = []

    def run():
        try:
            rating_sync.sync_ratings(tmp_path, days=1, end_date=date(2026, 12, 18))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=run)
    t1.start()
    assert entered.wait(timeout=3), "首个线程未进入 fetch"
    t2 = threading.Thread(target=run)
    t2.start()
    # 让第二个线程有机会尝试进入; 若未加锁, 它会在 0.1s 内进入 fetch
    threading.Event().wait(0.15)
    with state_lock:
        assert state["max_inflight"] == 1, "两个调用者同时进入了同步临界区(锁失效)"
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert not t1.is_alive() and not t2.is_alive()
    assert not errors, errors
    assert state["calls"] == 2
