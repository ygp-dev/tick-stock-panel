"""限售股解禁日历同步 — 东财数据中心 → data/events/share_unlock。

口径 (2026-12-13):
  每笔解禁记录展开成 ``[解禁日 - 1 个自然月, 解禁日 + 1 个自然月]`` 的命中区间。
  任一交易日 T 落在区间内, 等价于「T 的前一个月内有过解禁, 或后一个月内将解禁」,
  由事件因子 ``share_unlock_window_active`` 标记为 1, 策略层据此剔除该标的。

为什么做成区间事件而不是「当天的黑名单快照」:
  - 选股 / 回测 / 监控三条路径共用 ``attach_event_factors`` 的区间命中逻辑,
    自动支持历史 as_of 与未来解禁日, 不需要为每个选股日单独算名单;
  - 解禁日是发行/增发时即确定并提前公示的日程, 使用未来一个月不属于未来函数;
  - 同一标的多笔解禁窗口可重叠, 差分累计天然支持。

数据契约 (data/events/share_unlock/part.parquet):
  symbol, announce_date(=解禁日), plan_start, plan_end, free_date,
  free_shares, free_ratio_pct, security_name
  meta.json 的 coverage_start = 最早解禁日 - 1 月, 早于该日的面板为 null
  (不是「没有解禁」, 而是「尚未采集」, 策略按 0 处理即不剔除)。

默认全量收录所有解禁; 只想剔除大额解禁时用 ``min_ratio`` (占流通股本比例,
0.01 = 1%) 重新同步即可, 无需改策略代码。
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import polars as pl

logger = logging.getLogger(__name__)

_LIST_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://data.eastmoney.com/",
}
_DATASET = "share_unlock"
_PAGE_SIZE = 500
_MAX_PAGES = 60
_WINDOW_MONTHS = 1
_HISTORY_YEARS = 3
_FUTURE_MONTHS = 18
# 自动调度: 交易日 15:40 (避开资金流 15:30), 距上次成功不足 20 小时则跳过。
_AUTO_HOUR = 15
_AUTO_MINUTE = 40
_AUTO_MIN_INTERVAL = timedelta(hours=20)
_CN_TZ = timezone(timedelta(hours=8))

_TABLE_SCHEMA = {
    "symbol": pl.Utf8,
    "announce_date": pl.Date,
    "plan_start": pl.Date,
    "plan_end": pl.Date,
    "free_date": pl.Date,
    "free_shares": pl.Float64,
    "free_ratio_pct": pl.Float64,
    "security_name": pl.Utf8,
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _cn_today() -> date:
    return datetime.now(_CN_TZ).date()


def dataset_dir(data_dir: Path) -> Path:
    return data_dir / "events" / _DATASET


def _add_months(day: date, months: int) -> date:
    """自然月偏移; 目标月没有该日时退到月末 (1/31 - 1 月 → 12/31)。"""
    month_index = day.month - 1 + months
    year = day.year + month_index // 12
    month = month_index % 12 + 1
    for candidate in (31, 30, 29, 28):
        try:
            return date(year, month, min(day.day, candidate))
        except ValueError:
            continue
    return date(year, month, 1)


def _to_float(value: Any) -> float | None:
    if value is None or value == "-":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fetch_page(client: httpx.Client, start: date, end: date, page: int) -> dict:
    params = {
        "reportName": "RPT_LIFT_STOCK",
        "columns": "ALL",
        "filter": f"(FREE_DATE>='{start.isoformat()}')(FREE_DATE<='{end.isoformat()}')",
        "pageNumber": str(page),
        "pageSize": str(_PAGE_SIZE),
        "sortColumns": "FREE_DATE",
        "sortTypes": "1",
        "source": "WEB",
        "client": "WEB",
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = client.get(_LIST_URL, params=params, headers=_HEADERS, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001 — 网络抖动重试后跳过本页
            last_error = exc
            time.sleep(1.0 * (attempt + 1))
    logger.warning("解禁日历 %s~%s 第 %s 页失败: %s", start, end, page, last_error)
    return {}


def fetch_unlocks(start: date, end: date) -> list[dict]:
    """拉取 [start, end] 内全部解禁记录 (东财 RPT_LIFT_STOCK, 按解禁日升序)。"""
    records: list[dict] = []
    total_pages: int | None = None
    with httpx.Client() as client:
        for page in range(1, _MAX_PAGES + 1):
            payload = _fetch_page(client, start, end, page)
            result = payload.get("result") or {}
            items = result.get("data") or []
            if not items:
                break
            records.extend(items)
            if total_pages is None:
                count = result.get("count")
                if isinstance(count, int) and count > 0:
                    total_pages = min(_MAX_PAGES, (count + _PAGE_SIZE - 1) // _PAGE_SIZE)
            if total_pages is not None and page >= total_pages:
                break
            if len(items) < _PAGE_SIZE:
                break
            time.sleep(0.1)
    return records


def build_table(records: list[dict], *, min_ratio: float = 0.0) -> pl.DataFrame:
    """解禁记录 → 区间事件表; min_ratio 为占流通股本比例下限 (0.01 = 1%)。"""
    rows: list[dict] = []
    for item in records:
        symbol = str(item.get("SECUCODE") or "").strip()
        if len(symbol) != 9 or "." not in symbol:
            continue
        try:
            free_date = date.fromisoformat(str(item.get("FREE_DATE") or "")[:10])
        except ValueError:
            continue
        ratio = _to_float(item.get("ADD_LISTSHARES_RATIO"))
        if ratio is not None and ratio < min_ratio:
            continue
        rows.append({
            "symbol": symbol,
            "announce_date": free_date,
            "plan_start": _add_months(free_date, -_WINDOW_MONTHS),
            "plan_end": _add_months(free_date, _WINDOW_MONTHS),
            "free_date": free_date,
            "free_shares": _to_float(item.get("FREE_SHARES")),
            "free_ratio_pct": ratio,
            "security_name": str(item.get("SECURITY_NAME_ABBR") or ""),
        })
    if not rows:
        return pl.DataFrame(schema=_TABLE_SCHEMA)
    return (
        pl.DataFrame(rows, schema_overrides=_TABLE_SCHEMA)
        .unique(subset=["symbol", "free_date"], keep="first", maintain_order=True)
        .sort(["symbol", "free_date"])
    )


def _write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    frame.write_parquet(tmp)
    os.replace(tmp, path)


def default_range(today: date | None = None) -> tuple[date, date]:
    today = today or _cn_today()
    return _add_months(today, -12 * _HISTORY_YEARS), _add_months(today, _FUTURE_MONTHS)


def sync(
    data_dir: Path,
    start: date | None = None,
    end: date | None = None,
    *,
    min_ratio: float = 0.0,
) -> dict:
    """全量覆盖式同步: 抓 [start, end] → 写 part.parquet 与 meta.json。"""
    if start is None or end is None:
        start, end = default_range()
    if start >= end:
        raise ValueError("start 必须早于 end")
    records = fetch_unlocks(start, end)
    frame = build_table(records, min_ratio=min_ratio)
    root = dataset_dir(data_dir)
    _write_parquet(frame, root / "part.parquet")

    first = frame["free_date"].min() if frame.height else None
    last = frame["free_date"].max() if frame.height else None
    meta = {
        "dataset": _DATASET,
        "coverage_start": (_add_months(first, -_WINDOW_MONTHS).isoformat() if first else None),
        "coverage_end": end.isoformat(),
        "free_date_min": str(first) if first else None,
        "free_date_max": str(last) if last else None,
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "synced_at": _now(),
        "rows": frame.height,
        "symbols": int(frame["symbol"].n_unique()) if frame.height else 0,
        "min_ratio": min_ratio,
        "window_rule": {
            "start": f"解禁日 - {_WINDOW_MONTHS} 个自然月",
            "end": f"解禁日 + {_WINDOW_MONTHS} 个自然月",
            "source": "东财数据中心 RPT_LIFT_STOCK (FREE_DATE)",
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, root / "meta.json")
    return meta


class ShareUnlockScheduler:
    """每日自动同步 + 手动触发; 启动后若数据过期先跑一次 (后台线程, 不阻塞启动)。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._data_dir: Path | None = None
        self._syncing = False
        self._last_sync: str | None = None
        self._rows = 0
        self._last_error: str | None = None

    def start(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._stop.clear()
        self._adopt_existing_meta()
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._loop, name="share-unlock-sync", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _adopt_existing_meta(self) -> None:
        """重启后继承上次同步时间, 避免 /status 显示 last_sync=null 但实际数据已就绪。"""
        meta_path = dataset_dir(self._data_dir) / "meta.json"
        if not meta_path.is_file():
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with self._lock:
                self._last_sync = meta.get("synced_at") or self._last_sync
                self._rows = int(meta.get("rows") or self._rows)
        except (OSError, ValueError, TypeError):
            pass

    def status(self) -> dict:
        with self._lock:
            return {
                "syncing": self._syncing,
                "last_sync": self._last_sync,
                "rows": self._rows,
                "last_error": self._last_error,
            }

    def _needs_sync(self) -> bool:
        root = dataset_dir(self._data_dir) if self._data_dir else None
        if root is None or not (root / "part.parquet").is_file():
            return True
        meta_path = root / "meta.json"
        if not meta_path.is_file():
            return True
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            last = datetime.fromisoformat(str(meta.get("synced_at") or ""))
            if last.tzinfo is None:
                last = last.replace(tzinfo=UTC)
            return datetime.now(UTC) - last >= _AUTO_MIN_INTERVAL
        except (OSError, ValueError, TypeError):
            return True

    def trigger(self, *, start: date | None = None, end: date | None = None,
                min_ratio: float = 0.0) -> dict:
        """同步执行一次; 已在跑则跳过。"""
        if self._data_dir is None:
            raise RuntimeError("解禁同步调度器未初始化")
        with self._lock:
            if self._syncing:
                return {"skipped": "already_syncing"}
            self._syncing = True
            self._last_error = None
        try:
            meta = sync(self._data_dir, start, end, min_ratio=min_ratio)
            with self._lock:
                self._last_sync = _now()
                self._rows = int(meta.get("rows") or 0)
            return {"status": "ok", "meta": meta}
        except Exception as exc:  # noqa: BLE001
            logger.exception("解禁日历同步失败")
            with self._lock:
                self._last_error = str(exc)
            raise
        finally:
            with self._lock:
                self._syncing = False

    def trigger_async(self, **kwargs: Any) -> dict:
        if self.status()["syncing"]:
            return {"status": "running", "job": self.status()}
        threading.Thread(
            target=self._safe_trigger, kwargs=kwargs,
            name="share-unlock-sync-once", daemon=True,
        ).start()
        return {"status": "ok", "job": self.status()}

    def _safe_trigger(self, **kwargs: Any) -> None:
        try:
            self.trigger(**kwargs)
        except Exception:  # noqa: BLE001 — 状态已写入 last_error
            pass

    def _loop(self) -> None:
        if self._stop.wait(5):
            return
        try:
            if self._needs_sync():
                self.trigger()
        except Exception:  # noqa: BLE001
            pass
        while not self._stop.wait(60):
            now = datetime.now(_CN_TZ)
            if now.hour == _AUTO_HOUR and _AUTO_MINUTE <= now.minute < _AUTO_MINUTE + 10:
                try:
                    if self._needs_sync():
                        self.trigger()
                except Exception:  # noqa: BLE001
                    pass


share_unlock_scheduler = ShareUnlockScheduler()
