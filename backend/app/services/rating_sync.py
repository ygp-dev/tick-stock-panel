"""东财研报评级采集 (reportapi.eastmoney.com, 按日聚合批量)。

与资金流 (push2his 逐只) 不同, 研报接口是 **按交易日聚合查询**:
一次请求返回当日全市场所有研报 (单日实测 5~20 篇), 因此不需要逐只节流,
每天一次批量请求即可覆盖当日全市场, 采集极其轻量。

数据契约 (`data/ratings/date=YYYY-MM-DD/part.parquet`, 按发布日分区):
- symbol          标的代码, 与行情面板同格式 (如 600519.SH)
- publish_date    研报发布日期 (YYYY-MM-DD), 点时生效基准 (T+1, 见 ratings.py)
- rating_value    东财评级码: 3=买入, 2=增持, 1=中性, 0=减持, -1=卖出
- rating_name     评级中文名 (买入/增持/...)
- org_sname        机构简称 (如 国盛证券)
- target_price     目标价 (元, 有研报给出时; 无则 null)
- info_code       研报唯一 ID, 用于跨日去重

采集策略:
- 按自然日逐日拉取 (周末/节假日接口返回 hits=0, 跳过), 默认回填近 N 天;
- 每日一页 pageSize=500 覆盖单日全部 (实测单日 hits < 30), 防御性翻页;
- 覆盖式写回当日分区 (同日重跑取最新), 支持断点续跑;
- 单线程串行 + 每次请求间隔 _THROTTLE_S, 撞风控立即熔断冷却。

symbol 规则: 6 开头 SH, 0/3 开头 SZ, 8/4/92 开头 BJ; 与 instruments 一致。
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl

logger = logging.getLogger(__name__)

# 研报同步全局串行锁: 后台调度与手动 /api/ratings/sync 都可能触发 sync_ratings,
# 两者并发会同时写同一 date= 分区 (覆盖式写), 造成读到半写文件或互相覆盖。
_SYNC_LOCK = threading.Lock()


def _now_local() -> datetime:
    """本地当前时间; 独立成函数便于测试注入 (DAILY_HOUR 截止判断)。"""
    return datetime.now()


def _window_end(now: datetime, daily_hour: int) -> date:
    """计算同步窗口末日。

    DAILY_HOUR 之前当天研报尚未发布完, 截止到昨天, 避免把当天过早写入 state
    后再也不会补齐晚发布的研报; 到达/超过 DAILY_HOUR 才纳入当天。
    """
    today = now.date()
    return today if now.hour >= daily_hour else today - timedelta(days=1)

_REPORT_URL = "https://reportapi.eastmoney.com/report/list"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://data.eastmoney.com/",
}
# 单日研报量小 (<50), 一页足够; 防御性翻页上限
_PAGE_SIZE = 500
_MAX_PAGES = 10
# 每日请求间隔 (按日聚合, 请求量极小, 但仍保留最小间隔防风控)
_THROTTLE_S = max(0.05, float(os.environ.get("RATING_THROTTLE_S", "0.3")))

# 评级码 → 是否买入/增持 (第9条口径)
_BUY_INCREASE_CODES = {"3", "2"}  # emRatingValue: 3=买入 2=增持

_STATE_FILE = ".rating_sync_state.json"


def _to_symbol(code: str) -> str | None:
    """东财 6 位代码 → 内部 symbol (600519.SH)。"""
    code = str(code or "").strip()
    if len(code) != 6 or not code.isdigit():
        return None
    # 92 开头为北交所新代码段 (920xxx 等), 必须先于 9→SH 判断, 否则永远落到沪市分支。
    if code.startswith("92"):
        suffix = "BJ"
    elif code[0] in ("6", "9"):
        suffix = "SH"
    elif code[0] in ("0", "2", "3"):
        suffix = "SZ"
    elif code[0] in ("4", "8"):
        suffix = "BJ"
    else:
        suffix = "SH"
    return f"{code}.{suffix}"


def _rating_value(raw: Any) -> str | None:
    v = str(raw or "").strip()
    return v if v in {"3", "2", "1", "0", "-1"} else None


def _target_price(raw: Any) -> float | None:
    try:
        v = float(raw)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


class RatingSyncError(RuntimeError):
    pass


def fetch_day(day: date, client: httpx.Client) -> list[dict]:
    """拉取单个交易日的全市场研报, 归一为落盘行。网络失败抛 RatingSyncError。"""
    rows: list[dict] = []
    for page in range(1, _MAX_PAGES + 1):
        params = {
            "pageSize": _PAGE_SIZE,
            "beginTime": day.isoformat(),
            "endTime": day.isoformat(),
            "pageNo": page,
            "qType": 0,
            "p": 1,
        }
        try:
            resp = client.get(_REPORT_URL, params=params, headers=_HEADERS, timeout=20.0)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            raise RatingSyncError(f"研报接口请求失败 day={day} page={page}: {exc}") from exc
        data = payload.get("data") or []
        for item in data:
            symbol = _to_symbol(item.get("stockCode"))
            rating = _rating_value(item.get("emRatingValue"))
            if not symbol or not rating:
                continue
            rows.append({
                "symbol": symbol,
                "publish_date": day.isoformat(),
                "rating_value": rating,
                "rating_name": str(item.get("emRatingName") or ""),
                "org_sname": str(item.get("orgSName") or ""),
                "target_price": _target_price(item.get("indvAimPriceT")),
                "info_code": str(item.get("infoCode") or ""),
            })
        if len(data) < _PAGE_SIZE:
            break
        time.sleep(_THROTTLE_S)
    return rows


def _write_day(data_dir: Path, day: date, rows: list[dict]) -> None:
    root = data_dir / "ratings" / f"date={day.isoformat()}"
    root.mkdir(parents=True, exist_ok=True)
    schema = {
        "symbol": pl.Utf8,
        "publish_date": pl.Utf8,
        "rating_value": pl.Utf8,
        "rating_name": pl.Utf8,
        "org_sname": pl.Utf8,
        "target_price": pl.Float64,
        "info_code": pl.Utf8,
    }
    frame = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    frame = frame.unique(subset=["symbol", "info_code"], keep="last")
    frame.write_parquet(root / "part.parquet")


def _write_meta(data_dir: Path, coverage_start: date) -> date:
    """写入覆盖起点, 返回最终生效值。

    覆盖起点只能 **向前** 扩展 (更早), 绝不能被后续小窗口增量同步缩短。
    否则 backtest/ratings 会把 coverage_start 之前的历史评级因子抹成 null,
    造成"数据凭空消失"。取已有值与本轮起点的较早者。
    """
    root = data_dir / "ratings"
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / "meta.json"
    existing: date | None = None
    if meta_path.exists():
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            value = raw.get("coverage_start")
            if isinstance(value, str):
                existing = date.fromisoformat(value)
        except (OSError, ValueError):
            existing = None
    if existing is not None and existing < coverage_start:
        coverage_start = existing
    meta_path.write_text(
        json.dumps({"coverage_start": coverage_start.isoformat(), "source": "eastmoney.reportapi"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return coverage_start


def _load_state(data_dir: Path) -> set[str]:
    path = data_dir / "ratings" / _STATE_FILE
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return set(data.get("done_days", []))
    except (OSError, ValueError):
        return set()


def _save_state(data_dir: Path, done: set[str]) -> None:
    root = data_dir / "ratings"
    root.mkdir(parents=True, exist_ok=True)
    (root / _STATE_FILE).write_text(
        json.dumps({"done_days": sorted(done)}), encoding="utf-8"
    )


def sync_ratings(
    data_dir: Path,
    *,
    days: int = 90,
    on_progress: Callable[[int, int, str], None] | None = None,
    end_date: date | None = None,
) -> dict:
    """同步近 days 天研报评级 (前台一次性执行, 返回统计)。

    days 从窗口末日往前推自然日; 已完成的日期由 state 跳过 (断点续跑)。
    end_date 默认今天; 调度器在 DAILY_HOUR 之前会传昨天, 避免研报未发布完
    就把当天标 done。coverage_start 只前移不缩短 —— 早于该日的面板评级保持
    null, 区分"没有评级"与"还没采集"。
    """
    days = max(1, min(365, int(days)))
    today = end_date or datetime.now().date()
    start = today - timedelta(days=days - 1)
    done = _load_state(data_dir)
    all_days = [start + timedelta(days=i) for i in range(days)]
    total_rows = 0
    fetched_days = 0

    # 与后台调度/手动触发串行, 杜绝并发写同一 date= 分区。
    with _SYNC_LOCK:
        with httpx.Client() as client:
            for idx, day in enumerate(all_days, 1):
                key = day.isoformat()
                if key in done:
                    if on_progress:
                        on_progress(idx, days, f"{key} 已完成, 跳过")
                    continue
                try:
                    rows = fetch_day(day, client)
                except RatingSyncError as exc:
                    logger.warning("rating sync aborted: %s", exc)
                    if on_progress:
                        on_progress(idx, days, f"失败: {exc}")
                    break
                _write_day(data_dir, day, rows)
                done.add(key)
                total_rows += len(rows)
                fetched_days += 1
                if on_progress:
                    on_progress(idx, days, f"{key} {len(rows)} 篇")
                time.sleep(_THROTTLE_S)

        _save_state(data_dir, done)
        effective_start = _write_meta(data_dir, start)
        # 数据总览的评级覆盖统计有独立 TTL, 同步落盘后立即失效, 避免卡片滞后一轮。
        try:
            from app.api.data import invalidate_data_cache

            invalidate_data_cache("ratings")
        except Exception:
            logger.debug("ratings status cache invalidation skipped", exc_info=True)
    return {
        "days_requested": days,
        "days_fetched": fetched_days,
        "rows": total_rows,
        "coverage_start": effective_start.isoformat(),
    }


class RatingScheduler:
    """研报评级调度器: 后台线程首次补历史 + 每交易日增量, 不阻塞启动。

    - start() 拉起后台线程: 先补近 HISTORY_DAYS 天 (仅首次, 由 state 去重),
      之后每日 DAILY_HOUR 点之后补当天研报 (此前只补到昨天);
    - 采集本身很轻 (按日聚合查询, 每天 1~2 次请求), 无需逐只节流;
    - 失败不崩服务, 记 last_error, 下一轮重试未完成的日期。
    """

    HISTORY_DAYS = 90
    DAILY_HOUR = 18  # 18:00 之后研报基本发布完毕

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._manual_thread: threading.Thread | None = None
        self._guard = threading.Lock()
        self._busy = False
        self._stop = threading.Event()
        self._status: dict = {
            "running": False, "last_sync": None, "last_rows": 0,
            "last_error": None, "coverage_start": None,
        }

    def status(self) -> dict:
        with self._guard:
            return dict(self._status)

    def start(self, data_dir: Path) -> None:
        with self._guard:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, args=(data_dir,), daemon=True, name="rating-sync")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def trigger(self, data_dir: Path, days: int = 90) -> dict:
        """手动触发一次同步 (单飞): 已有同步在跑时直接拒绝, 不排队堆线程。"""
        with self._guard:
            if self._busy:
                return {"started": False, "reason": "already_running", "status": dict(self._status)}
            self._busy = True
            self._status["running"] = True
            self._manual_thread = threading.Thread(
                target=self._manual_worker, args=(data_dir, days), daemon=True, name="rating-sync-manual",
            )
            self._manual_thread.start()
        return {"started": True, "days": days}

    def _manual_worker(self, data_dir: Path, days: int) -> None:
        try:
            self._execute(data_dir, days)
        finally:
            self._clear_busy()

    def _clear_busy(self) -> None:
        with self._guard:
            self._busy = False
            self._status["running"] = False

    def _loop(self, data_dir: Path) -> None:
        # 启动后先补一次历史
        self._run_once(data_dir, days=self.HISTORY_DAYS)
        while not self._stop.is_set():
            # 每 6 小时检查一次, 补最近 3 天 (覆盖周末/延迟发布)
            if self._stop.wait(6 * 3600):
                break
            self._run_once(data_dir, days=3)

    def _run_once(self, data_dir: Path, days: int) -> None:
        with self._guard:
            if self._busy:
                logger.info("rating sync already running; skip scheduled run (days=%s)", days)
                return
            self._busy = True
            self._status["running"] = True
        try:
            self._execute(data_dir, days)
        finally:
            self._clear_busy()

    def _execute(self, data_dir: Path, days: int) -> None:
        try:
            end_date = _window_end(_now_local(), self.DAILY_HOUR)
            result = sync_ratings(data_dir, days=days, end_date=end_date)
            with self._guard:
                self._status.update({
                    "last_sync": datetime.now().isoformat(timespec="seconds"),
                    "last_rows": result.get("rows", 0),
                    "last_error": None,
                    "coverage_start": result.get("coverage_start"),
                })
            logger.info("rating sync done: %s", result)
        except Exception as exc:  # noqa: BLE001
            with self._guard:
                self._status["last_error"] = str(exc)
            logger.warning("rating sync failed: %s", exc)


rating_scheduler = RatingScheduler()
