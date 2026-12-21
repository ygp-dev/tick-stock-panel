"""F10 风险事件同步 — 东财公告 → data/events/f10_risk。

选后审「机会风险」硬淘汰的数据源。复用 reduce_plan_sync 的东财公告接口
(np-anotice-stock), 按公告标题关键词识别负面事件, 展开为风险窗口区间:

  - 处罚:    处罚 / 行政处罚 / 立案调查 / 监管措施 / 警示函
  - 诉讼:    诉讼 / 仲裁 / 涉诉 / 被起诉
  - 问询函:  问询函 / 关注函 / 监管函 / 问询
  - 业绩预亏: 预亏 / 业绩预减 / 业绩下滑 / 由盈转亏
  - 大比例质押: 质押 (仅标题含"高比例质押/质押比例/补充质押"等风险措辞)

输出 (与 events 因子契约一致):
  - part.parquet   symbol / announce_date / plan_start / plan_end / risk_type / title
  - meta.json      coverage_start / synced_at / 统计

风险窗口: 公告日起 _RISK_WINDOW_DAYS 个自然日 (默认 60), 覆盖事件发酵期;
窗口只在公告之后, 不使用未来数据。
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import polars as pl

logger = logging.getLogger(__name__)

_LIST_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://data.eastmoney.com/",
}
_PAGE_SIZE = 100
_DATASET = "f10_risk"
_RISK_WINDOW_DAYS = 60

# 风险类型 → 标题关键词 (任一命中即归类; 排除词优先)
_RISK_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "处罚": (
        ("行政处罚", "处罚决定", "立案调查", "立案告知", "监管措施", "警示函", "纪律处分", "被罚"),
        (),
    ),
    "诉讼": (
        ("诉讼", "仲裁", "涉诉", "被起诉", "重大诉讼"),
        (),
    ),
    "问询函": (
        # 只保留监管措施性质的问询, 排除重组/再融资的「审核问询函」与例行「问询函回复」。
        ("收到问询函", "收到关注函", "收到监管函", "监管问询函", "关注函", "监管函"),
        ("审核问询", "问询函回复", "问询回复", "审核问询函", "二次问询", "反馈意见"),
    ),
    "业绩预亏": (
        ("预亏", "业绩预减", "业绩下滑", "由盈转亏", "净利亏损", "亏损"),
        ("预增", "扭亏", "减亏"),
    ),
    "大比例质押": (
        ("高比例质押", "质押比例", "补充质押", "股份质押", "股权质押"),
        # 排除词需覆盖「解除股份质押 / 股份质押解除」等插入写法, 否则会被误判为风险。
        ("质押解除", "解质押", "解除质押", "解除股份质押", "股份质押解除", "解除股权质押"),
    ),
}

_STATE_LOCK = threading.Lock()
_STATE: dict = {
    "state": "idle", "start": None, "end": None, "months_done": 0,
    "months_total": 0, "announcements_seen": 0, "events_found": 0,
    "rows": 0, "started_at": None, "finished_at": None, "message": "", "error": None,
}
_WORKER: threading.Thread | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def status() -> dict:
    with _STATE_LOCK:
        return dict(_STATE)


def is_running() -> bool:
    with _STATE_LOCK:
        return _STATE["state"] == "running"


def dataset_dir(data_dir: Path) -> Path:
    return data_dir / "events" / _DATASET


def _classify(title: str) -> str | None:
    """标题 → 风险类型; 命中排除词则该类跳过。"""
    for risk, (includes, excludes) in _RISK_RULES.items():
        if any(k in title for k in excludes):
            continue
        if any(k in title for k in includes):
            return risk
    return None


def _symbol_from_code(code: str) -> str | None:
    """东财公告 code (如 000001) → 内部 symbol (000001.SZ)。"""
    code = str(code).strip()
    if len(code) != 6 or not code.isdigit():
        return None
    if code.startswith(("60", "68", "9")):
        suffix = "SH"
    elif code.startswith(("0", "3", "2")):
        suffix = "SZ"
    elif code.startswith(("8", "4")):
        suffix = "BJ"
    else:
        return None
    return f"{code}.{suffix}"


def _month_ranges(start: date, end: date) -> list[tuple[date, date]]:
    """按自然月切分区间。"""
    out: list[tuple[date, date]] = []
    cur = start.replace(day=1)
    while cur <= end:
        m_next = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
        b = max(cur, start)
        e = min(m_next - timedelta(days=1), end)
        if b <= e:
            out.append((b, e))
        cur = m_next
    return out


def _fetch_month(client: httpx.Client, begin: date, end: date) -> list[dict]:
    """拉取全类公告 (f_node=0), 风险类混在全类里, 由 _classify 按标题筛。"""
    records: list[dict] = []
    page = 1
    total_pages: int | None = None
    while True:
        params = {
            "sr": -1, "page_size": _PAGE_SIZE, "page_index": page,
            "ann_type": "A", "client_source": "web", "f_node": 0, "s_node": 0,
            "begin_time": begin.isoformat(), "end_time": end.isoformat(),
        }
        payload = None
        for attempt in range(3):
            try:
                resp = client.get(_LIST_URL, params=params, headers=_HEADERS, timeout=25)
                resp.raise_for_status()
                payload = resp.json()
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    logger.warning("F10 公告 %s~%s 第 %s 页失败: %s", begin, end, page, exc)
                time.sleep(1.5 * (attempt + 1))
        if not payload:
            break
        data = payload.get("data") or {}
        items = data.get("list") or []
        if not items:
            break
        records.extend(items)
        if total_pages is None:
            hits = data.get("total_hits")
            if isinstance(hits, int) and hits > 0:
                total_pages = (hits + _PAGE_SIZE - 1) // _PAGE_SIZE
        if total_pages is not None and page >= total_pages:
            break
        if len(items) < _PAGE_SIZE:
            break
        page += 1
        time.sleep(0.15)
    return records


def _extract(records: list[dict]) -> list[dict]:
    """公告列表 → 风险事件行 (含窗口)。"""
    out: list[dict] = []
    for rec in records:
        title = str(rec.get("title") or "")
        risk = _classify(title)
        if not risk:
            continue
        codes = rec.get("codes") or []
        if not codes and rec.get("stock_code"):
            codes = [{"stock_code": rec["stock_code"]}]
        for item in codes:
            # 东财公告 codes[].stock_code 是 6 位代码 (兼容 code 字段)。
            code = str(item.get("stock_code") or item.get("code") or "")
            sym = _symbol_from_code(code)
            if not sym:
                continue
            ts = rec.get("notice_date") or rec.get("announce_time") or ""
            announce = str(ts)[:10]
            try:
                a_date = date.fromisoformat(announce)
            except ValueError:
                continue
            out.append({
                "symbol": sym,
                "announce_date": a_date,
                "plan_start": a_date,
                "plan_end": a_date + timedelta(days=_RISK_WINDOW_DAYS),
                "risk_type": risk,
                "window_source": "f10_risk",
                "title": title,
            })
    return out


def _write(path: Path, frame: pl.DataFrame) -> None:
    tmp = path.with_suffix(".tmp.parquet")
    frame.write_parquet(tmp)
    tmp.replace(path)


def _merge_and_write(data_dir: Path, events: list[dict], start: date, end: date) -> dict:
    root = dataset_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "part.parquet"
    meta_path = root / "meta.json"
    schema = {
        "symbol": pl.Utf8, "announce_date": pl.Date, "plan_start": pl.Date,
        "plan_end": pl.Date, "risk_type": pl.Utf8, "window_source": pl.Utf8, "title": pl.Utf8,
    }
    new = pl.DataFrame(events, schema=schema) if events else pl.DataFrame(schema=schema)
    if path.is_file():
        try:
            old = pl.read_parquet(path)
            keep = [c for c in schema if c in old.columns]
            merged = pl.concat([old.select(keep), new.select(keep)], how="vertical_relaxed")
            merged = merged.unique(subset=["symbol", "announce_date", "risk_type", "title"], keep="last")
        except Exception as exc:  # noqa: BLE001
            logger.warning("合并 F10 风险旧数据失败, 用新数据覆盖: %s", exc)
            merged = new
    else:
        merged = new
    _write(path, merged)
    cov = str(start)
    if meta_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            old_cov = old_meta.get("coverage_start")
            if old_cov and str(old_cov) < cov:
                cov = str(old_cov)
        except (OSError, ValueError):
            pass
    meta = {
        "coverage_start": cov,
        "synced_at": _now(),
        "start": str(start), "end": str(end),
        "risk_window_days": _RISK_WINDOW_DAYS,
        "rows": merged.height,
        "event_count": len(events),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _run(data_dir: Path, start: date, end: date) -> None:
    months = _month_ranges(start, end)
    all_events: list[dict] = []
    seen = 0
    with _STATE_LOCK:
        _STATE.update(state="running", start=str(start), end=str(end),
                      months_total=len(months), months_done=0,
                      announcements_seen=0, events_found=0,
                      started_at=_now(), finished_at=None, message="采集中", error=None)
    try:
        with httpx.Client(timeout=30.0) as client:
            for b, e in months:
                try:
                    recs = _fetch_month(client, b, e)
                    seen += len(recs)
                    all_events.extend(_extract(recs))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("F10 风险 %s~%s 采集失败: %s", b, e, exc)
                with _STATE_LOCK:
                    _STATE["months_done"] += 1
                    _STATE["announcements_seen"] = seen
                    _STATE["events_found"] = len(all_events)
                time.sleep(0.2)
        meta = _merge_and_write(data_dir, all_events, start, end)
        with _STATE_LOCK:
            _STATE.update(state="succeeded", rows=meta["rows"],
                          announcements_seen=seen, events_found=len(all_events),
                          finished_at=_now(), message="完成")
    except Exception as exc:  # noqa: BLE001
        logger.exception("F10 风险采集失败")
        with _STATE_LOCK:
            _STATE.update(state="failed", error=str(exc), finished_at=_now(), message="失败")


def start_background(data_dir: Path, start: date, end: date) -> dict:
    global _WORKER
    with _STATE_LOCK:
        if _STATE["state"] == "running":
            return dict(_STATE)
    _WORKER = threading.Thread(target=_run, args=(data_dir, start, end), daemon=True, name="f10-risk-sync")
    _WORKER.start()
    return status()


# 自动调度: 每个交易日 15:50 增量刷新最近 90 天公告窗口 (距上次成功不足 20h 跳过)。
_AUTO_HOUR = 15
_AUTO_MINUTE = 50
_AUTO_MIN_INTERVAL = timedelta(hours=20)
_AUTO_LOOKBACK_DAYS = 90
_CN_TZ = timezone(timedelta(hours=8))


class F10RiskScheduler:
    """每日自动同步最近窗口 + 手动触发; 启动后若数据过期先补跑一次。"""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._data_dir: Path | None = None

    def start(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._stop.clear()
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="f10-risk-auto", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _needs_sync(self) -> bool:
        if self._data_dir is None:
            return False
        root = dataset_dir(self._data_dir)
        if not (root / "part.parquet").is_file():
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

    def _trigger_incremental(self) -> None:
        if self._data_dir is None or is_running():
            return
        today = datetime.now(_CN_TZ).date()
        start_background(self._data_dir, today - timedelta(days=_AUTO_LOOKBACK_DAYS), today)

    def _loop(self) -> None:
        if self._stop.wait(8):
            return
        try:
            if self._needs_sync():
                self._trigger_incremental()
        except Exception:  # noqa: BLE001
            logger.exception("F10 风险自动补跑失败")
        while not self._stop.wait(60):
            now = datetime.now(_CN_TZ)
            if now.hour == _AUTO_HOUR and _AUTO_MINUTE <= now.minute < _AUTO_MINUTE + 10:
                try:
                    if self._needs_sync():
                        self._trigger_incremental()
                except Exception:  # noqa: BLE001
                    logger.exception("F10 风险自动同步触发失败")


f10_risk_scheduler = F10RiskScheduler()
