"""东财资金流历史采集 (push2his, 逐只日级)。

为什么不用 clist 全市场快照 (方案 A 原设计):
- push2.eastmoney.com/api/qt/clist/get 实测全市场翻页 56 次后会触发该域名临时封禁
  (连接直接断开, HTTP 000), 不适合每日稳定运行;
- 改用 push2his.eastmoney.com/api/qt/stock/fflow/kline/get 逐只拉, 该端点实测稳定
  (连续 20 只 0 失败), 且一次可取约半年 (121 条) 日级历史 —— 比当日快照更有价值,
  直接支持回测。代价是每轮需 ~5895 次请求 (与财务同步同量级), 但只需节流不封禁。

数据契约 (`data/capital_flow/date=YYYY-MM-DD/part.parquet`, 按交易日分区):
- symbol, date, main_net_inflow, super_large_net_inflow, large_net_inflow,
  medium_net_inflow, small_net_inflow (单位: 元)
- 净占比不落库: 由 backtest/capital_flow.py 挂载时用面板当日成交额(amount)归一计算,
  避免上游无成交额字段时口径失真。

字段顺序 (fields2=f51..f56): 日期, 主力净流入, 小单, 中单, 大单, 超大单。
校验: 主力净流入 == 大单 + 超大单 (2026-12-09 实测自洽)。
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import polars as pl

logger = logging.getLogger(__name__)

_KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/fflow/kline/get"
_FIELDS1 = "f1,f2,f3,f7"
_FIELDS2 = "f51,f52,f53,f54,f55,f56"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://data.eastmoney.com/",
}
# 东财风控红线 (实测 + 公开资料): 5分钟>300次 → IP封禁数小时~24h; 1分钟>200次 → 超时重置;
# 每秒>5次 → 秒封。防封五律: 单线程串行 + 1~1.5s间隔 + 随机抖动 + 每50次长休眠5~8s。
# 据此把节奏压在 5分钟<180次安全区 (每只约1.3s → 5分钟约230次仍偏高, 故配合批次休眠)。
_THROTTLE_S = 1.3
_BATCH_SIZE = 50          # 每 50 次强制长休眠
_BATCH_SLEEP_S = 6.0      # 批次休眠秒数
# 单只失败重试次数 (网络抖动), 指数退避。注意: RemoteDisconnected/403 是风控封禁,
# 不应原地重试 (越试封越久), 由 _fetch_one 识别后直接抛出进入熔断。
_MAX_RETRY = 3
# 一次拉取的历史天数 (push2his 上限约 121 条)。
_DEFAULT_LMT = 121

# 自动调度: 交易日 15:30 拉最近 2 日覆盖式更新; 距上次不足间隔则跳过。
_AUTO_SCHEDULE_HOUR = 15
_AUTO_SCHEDULE_MINUTE = 30
_AUTO_MIN_INTERVAL = timedelta(hours=20)


def _cn_now() -> datetime:
    return datetime.now(timezone(timedelta(hours=8)))


def _to_float(value: Any) -> float | None:
    if value is None or value == "-":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _partition_path(data_dir: Path, day: date) -> Path:
    return data_dir / "capital_flow" / f"date={day.isoformat()}" / "part.parquet"


def load_snapshot(data_dir: Path | None, day: date) -> pl.DataFrame | None:
    """读取某交易日的资金流快照; 不存在返回 None。"""
    if data_dir is None:
        return None
    path = _partition_path(data_dir, day)
    if not path.exists():
        return None
    try:
        return pl.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取资金流快照失败 %s: %s", path, exc)
        return None


def _secid(symbol: str) -> str:
    code, _, exchange = symbol.partition(".")
    return f"{'1' if exchange == 'SH' else '0'}.{code}"


class CapitalFlowBlocked(RuntimeError):
    """东财风控封禁 (连接重置/403), 必须熔断整轮, 不可重试。"""


def _fetch_one(client: httpx.Client, symbol: str, lmt: int) -> list[dict[str, Any]]:
    """拉取单只资金流历史。区分网络抖动(可重试)与风控封禁(立即熔断)。"""
    params = {
        "secid": _secid(symbol), "fields1": _FIELDS1, "fields2": _FIELDS2,
        "klt": "101", "lmt": str(lmt),
    }
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRY):
        try:
            resp = client.get(_KLINE_URL, params=params, headers=_HEADERS, timeout=20.0)
            if resp.status_code == 403:
                raise CapitalFlowBlocked("HTTP 403 风控拦截")
            resp.raise_for_status()
            if not resp.text.strip():
                raise CapitalFlowBlocked("空响应(连接被重置, 疑似风控)")
            payload = resp.json()
            if payload.get("rc") not in (0, None):
                raise RuntimeError(f"rc={payload.get('rc')}")
            klines = ((payload.get("data") or {}).get("klines")) or []
            out: list[dict[str, Any]] = []
            for line in klines:
                parts = str(line).split(",")
                if len(parts) < 6:
                    continue
                try:
                    day = date.fromisoformat(parts[0][:10])
                except ValueError:
                    continue
                out.append({
                    "symbol": symbol,
                    "date": day,
                    "main_net_inflow": _to_float(parts[1]),
                    "small_net_inflow": _to_float(parts[2]),
                    "medium_net_inflow": _to_float(parts[3]),
                    "large_net_inflow": _to_float(parts[4]),
                    "super_large_net_inflow": _to_float(parts[5]),
                })
            return out
        except (httpx.RemoteProtocolError, httpx.ConnectError) as exc:
            # 远端强制断开 = 风控墙, 立即熔断, 严禁重试 (越试封越久)。
            raise CapitalFlowBlocked(f"{type(exc).__name__}: 连接被重置") from exc
        except CapitalFlowBlocked:
            raise
        except Exception as exc:  # noqa: BLE001 — 普通超时/抖动可重试
            last_exc = exc
            if attempt < _MAX_RETRY - 1:
                time.sleep(0.5 * (2 ** attempt))
    raise last_exc or RuntimeError("fetch failed")


def _load_symbols(data_dir: Path) -> list[str]:
    inst = pl.read_parquet(data_dir / "instruments" / "instruments.parquet")
    symbols = inst["symbol"].to_list()
    # 仅 A 股个股: 排除 ETF/指数 (代码含非数字或市场非 SH/SZ/BJ)。
    return [s for s in symbols if isinstance(s, str) and "." in s and s.split(".")[1] in ("SH", "SZ", "BJ")]


def sync_once(data_dir: Path, *, lmt: int = _DEFAULT_LMT, symbols: list[str] | None = None) -> dict[str, Any]:
    """逐只同步资金流历史, 按日期分区覆盖写回。

    lmt: 拉取的最近 N 个交易日。首次全量用 121; 每日增量用 2~3 (覆盖最近分区)。
    """
    syms = symbols or _load_symbols(data_dir)
    all_rows: list[dict[str, Any]] = []
    ok = 0
    fail = 0
    blocked = False
    with httpx.Client() as client:
        for i, symbol in enumerate(syms):
            try:
                all_rows.extend(_fetch_one(client, symbol, lmt))
                ok += 1
            except CapitalFlowBlocked as exc:
                # 风控封禁: 熔断整轮, 保留已拉数据落库 (不丢已有的), 立即停止。
                blocked = True
                logger.error("东财资金流触发风控, 熔断同步 (已完成 %d/%d): %s", i, len(syms), exc)
                break
            except Exception as exc:  # noqa: BLE001
                fail += 1
                if fail <= 5:
                    logger.warning("资金流拉取失败 %s: %s", symbol, str(exc)[:80])
            # 单线程节流 + 每批次长休眠, 把 5 分钟请求数压在安全区。
            time.sleep(_THROTTLE_S)
            if (i + 1) % _BATCH_SIZE == 0:
                logger.info("资金流进度 %d/%d (失败 %d), 批次休眠 %.0fs", i + 1, len(syms), fail, _BATCH_SLEEP_S)
                time.sleep(_BATCH_SLEEP_S)

    if not all_rows:
        raise RuntimeError("资金流同步未获得任何数据")
    if blocked:
        # 已拉部分仍落库, 但抛错让前端看到"未完成", 不误标成功。
        logger.warning("资金流同步被风控中断, 落库 %d 行后停止", len(all_rows))
    frame = pl.DataFrame(all_rows)
    # 按交易日分区覆盖写回 (同日重跑取最新, 不叠加)。
    written = 0
    for day, group in frame.group_by("date", maintain_order=True):
        path = _partition_path(data_dir, day[0] if isinstance(day, tuple) else day)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = pl.read_parquet(path) if path.exists() else None
        if existing is not None:
            # 增量: 用本次结果覆盖相同 (symbol,date), 保留本次未覆盖的历史标的。
            merged = pl.concat([existing.filter(~pl.col("symbol").is_in(group["symbol"].to_list())), group])
        else:
            merged = group
        merged.write_parquet(path)
        written += 1
    logger.info("资金流落库: %d 个交易日分区, %d 行, 成功 %d 失败 %d", written, frame.height, ok, fail)
    return {
        "symbols_total": len(syms), "symbols_ok": ok, "symbols_failed": fail,
        "rows": frame.height, "partitions": written,
        "last_as_of": max(d for d in frame["date"].to_list()).isoformat(),
        "blocked": blocked,  # True = 撞风控熔断, 只落了部分数据
    }


class CapitalFlowScheduler:
    """资金流调度器: 交易日盘后自动增量同步 + 手动触发 + 状态查询。"""

    def __init__(self) -> None:
        self._task: asyncio.Task | None = None
        self._running = False
        self._data_dir: Path | None = None
        self._lock = threading.Lock()
        self._is_syncing = False
        self._last_sync: str | None = None
        self._last_as_of: str | None = None
        self._count = 0
        self._last_error: str | None = None
        self._blocked = False

    def start(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        try:
            parts = sorted((data_dir / "capital_flow").glob("date=*"))
            if parts:
                self._last_as_of = parts[-1].name.replace("date=", "")
                self._last_sync = datetime.fromtimestamp(
                    parts[-1].stat().st_mtime, tz=timezone.utc
                ).isoformat()
        except Exception:  # noqa: BLE001
            pass
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("CapitalFlowScheduler started")

    def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            self._task = None

    async def _run_loop(self) -> None:
        while self._running:
            try:
                now = _cn_now()
                if (
                    now.hour == _AUTO_SCHEDULE_HOUR
                    and _AUTO_SCHEDULE_MINUTE <= now.minute < _AUTO_SCHEDULE_MINUTE + 15
                ):
                    await asyncio.to_thread(self._auto_sync)
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning("资金流自动调度异常: %s", exc)
            await asyncio.sleep(60)

    def _auto_sync(self) -> None:
        today = _cn_now().date()
        if self._last_as_of == today.isoformat():
            return
        if self._last_sync:
            try:
                last = datetime.fromisoformat(self._last_sync)
                if datetime.now(timezone.utc) - last < _AUTO_MIN_INTERVAL:
                    return
            except ValueError:
                pass
        try:
            self.trigger(lmt=3)  # 增量: 覆盖最近 3 个交易日
        except Exception as exc:  # noqa: BLE001
            logger.warning("资金流自动同步失败: %s", exc)

    def trigger(self, *, lmt: int = _DEFAULT_LMT, symbols: list[str] | None = None) -> dict[str, Any]:
        """手动/自动触发同步; 并发时返回状态不重复拉。"""
        if self._data_dir is None:
            raise RuntimeError("资金流调度器未初始化")
        with self._lock:
            if self._is_syncing:
                return {"skipped": "already_syncing"}
            self._is_syncing = True
            self._last_error = None
        try:
            result = sync_once(self._data_dir, lmt=lmt, symbols=symbols)
            self._last_as_of = result["last_as_of"]
            self._count = result["rows"]
            self._blocked = bool(result.get("blocked"))
            # 被风控中断不更新 last_sync, 让前端看到"未完成"。
            if not self._blocked:
                self._last_sync = datetime.now(timezone.utc).isoformat()
            else:
                self._last_error = "东财风控熔断: 仅落库部分数据, 请稍后重试"
            return result
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            logger.exception("资金流同步失败")
            raise
        finally:
            with self._lock:
                self._is_syncing = False

    def status(self) -> dict[str, Any]:
        with self._lock:
            syncing = self._is_syncing
        return {
            "syncing": syncing, "last_sync": self._last_sync,
            "last_as_of": self._last_as_of, "count": self._count,
            "last_error": self._last_error, "blocked": self._blocked,
        }


capital_flow_scheduler = CapitalFlowScheduler()
