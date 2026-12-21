"""东财资金流历史采集 (push2his, 逐只日级)。

为什么不用 clist 全市场快照 (方案 A 原设计):
- push2.eastmoney.com/api/qt/clist/get 实测全市场翻页 56 次后会触发该域名临时封禁
  (连接直接断开, HTTP 000), 不适合每日稳定运行;
- 改用 push2his.eastmoney.com/api/qt/stock/fflow/kline/get 逐只拉, 该端点实测稳定
  (连续 20 只 0 失败), 且一次可取约半年 (121 条) 日级历史 —— 比当日快照更有价值,
  直接支持回测。代价是每轮需 ~5931 次请求 (与财务同步同量级), 但只需节流不封禁。

数据契约 (`data/capital_flow/date=YYYY-MM-DD/part.parquet`, 按交易日分区):
- symbol, date, main_net_inflow, super_large_net_inflow, large_net_inflow,
  medium_net_inflow, small_net_inflow (单位: 元)
- 净占比不落库: 由 backtest/capital_flow.py 挂载时用面板当日成交额(amount)归一计算,
  避免上游无成交额字段时口径失真。

字段顺序 (fields2=f51..f56): 日期, 主力净流入, 小单, 中单, 大单, 超大单。
校验: 主力净流入 == 大单 + 超大单 (2026-12-09 实测自洽)。

防风控控制 (2026-12-16 加强):
- 单线程串行 + 每只最少间隔 `_THROTTLE_S` (下限 0.8s) + 每 `_BATCH_SIZE` 只长休眠;
- 每 `_MAX_SYMBOLS` 只为一批落盘, 批与批之间再休眠 `_BATCH_GAP_S`;
- 撞风控 (403/连接重置/空响应) 立即熔断并写 `blocked_until` 冷却期, 冷却期内拒绝触发;
- 连续失败 `_MAX_CONSEC_FAIL` 次也主动熔断冷却, 防止异常持续打;
- 断点续跑: 进度落 `data/capital_flow/.sync_state.json`, 同一轮再次触发跳过已成功标的;
- 后台线程执行, 接口立即返回, 前端轮询 `/api/capital-flow/status` 看进度;
- 东财触发风控(连接重置/403/空响应)时当轮自动切换新浪备用源 (netamount→主力净流入,
  r0_net→超大单净流入, 大单=主力-超大; 中单/小单上游未提供留 null), 不熔断不发冷却。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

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
# 每秒>5次 → 秒封。防封五律: 单线程串行 + 保守间隔 + 随机抖动 + 每N次长休眠。
# 节奏参数全部可用环境变量覆盖, 但间隔下限锁 0.8s 防误配把 IP 打爆。
# 默认 2.5s/只 + 每 20 只 12s 休眠 → 5 分钟约 120 次, 全市场约 4.5 小时。
# 2026-12-21: 实跑发现东财 push2his 即便在 1.8s/只下仍频繁触发风控并切新浪
# (新浪中单/小单字段为 null), 进一步放慢节奏, 避免长期依赖低质量备用源。
_THROTTLE_S = max(0.8, float(os.environ.get("CAPITAL_FLOW_THROTTLE_S", "2.5")))
_BATCH_SIZE = max(1, int(os.environ.get("CAPITAL_FLOW_BATCH_SIZE", "20")))
_BATCH_SLEEP_S = max(0.0, float(os.environ.get("CAPITAL_FLOW_BATCH_SLEEP_S", "12")))
# 每 _MAX_SYMBOLS 只写一次盘+进度, 批间额外冷却
_MAX_SYMBOLS = max(1, int(os.environ.get("CAPITAL_FLOW_MAX_SYMBOLS", "300")))
_BATCH_GAP_S = max(0.0, float(os.environ.get("CAPITAL_FLOW_BATCH_GAP_S", "30")))
# 撞风控/连续失败后冷却时长 (秒), 默认 2 小时。
# 东财封禁实测可达数小时; 30 分钟太短会在冷却结束后立刻再次撞墙、反复切新浪,
# 既刷屏告警又让中单/小单长期缺失。需要更快恢复时可用环境变量单独调小。
_COOLDOWN_S = max(60, int(os.environ.get("CAPITAL_FLOW_COOLDOWN_S", "7200")))
_MAX_CONSEC_FAIL = 8
# 单只失败重试次数 (网络抖动), 指数退避。注意: RemoteDisconnected/403 是风控封禁,
# 不应原地重试 (越试封越久), 由 _fetch_one 识别后直接抛出进入熔断。
_MAX_RETRY = 3
# 一次拉取的历史天数 (push2his 上限约 121 条)。
_DEFAULT_LMT = 121

# 新浪备用源: 东财 push2his 触发风控(连接被重置)时自动切换, 同一轮后续标的直接走新浪。
# 字段口径: netamount=主力净流入, r0_net=超大单净流入, 大单=主力-超大(中单/小单上游未提供)。
_SINA_URL = (
    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    "MoneyFlow.ssl_qsfx_zjlrqs"
)
_SINA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://finance.sina.com.cn/",
}
_SINA_THROTTLE_S = max(0.15, float(os.environ.get("CAPITAL_FLOW_SINA_THROTTLE_S", "0.3")))
_SINA_BATCH_SIZE = max(1, int(os.environ.get("CAPITAL_FLOW_SINA_BATCH_SIZE", "50")))
_SINA_BATCH_SLEEP_S = max(0.0, float(os.environ.get("CAPITAL_FLOW_SINA_BATCH_SLEEP_S", "1.0")))

# 自动调度: 交易日 15:30 后开始, 23:00 前停止启动新批; 当日未完成会自动续跑。
_AUTO_START_MIN = 15 * 60 + 30
_AUTO_END_MIN = 23 * 60

_CN_TZ = timezone(timedelta(hours=8))
_STATE_FILENAME = ".sync_state.json"
# 覆盖率统计缓存 (状态轮询频繁; 写盘后主动 pop 失效)。
# 分区明细按 (size, mtime_ns) 指纹增量复用: 全量扫 1000+ 个 parquet 在 Windows
# bind mount 上要 13s, 而缓存 20s + 卡片 15s 轮询几乎等于常驻重算。
_COVERAGE_TTL_S = 300.0
_coverage_cache: dict[str, tuple[float, dict[str, Any]]] = {}
# key(data_dir) -> {分区路径: (size, mtime_ns, rows, frozenset(symbol))}
_coverage_parts: dict[str, dict[str, tuple[int, int, int, frozenset[str]]]] = {}
_coverage_lock = threading.Lock()


def _cn_now() -> datetime:
    return datetime.now(_CN_TZ)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_float(value: Any) -> float | None:
    if value is None or value == "-":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _partition_path(data_dir: Path, day: date) -> Path:
    return data_dir / "capital_flow" / f"date={day.isoformat()}" / "part.parquet"


def _state_path(data_dir: Path) -> Path:
    return data_dir / "capital_flow" / _STATE_FILENAME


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


def _sina_daima(symbol: str) -> str:
    code, _, exchange = symbol.partition(".")
    return f"{exchange.lower()}{code}"


def _fetch_one_sina(client: httpx.Client, symbol: str, lmt: int) -> list[dict[str, Any]]:
    """新浪资金流备用源: 单只最近 lmt 个交易日。空返回视为无数据。"""
    params = {
        "page": 1, "num": max(1, int(lmt)), "sort": "opendate", "asc": 0,
        "daima": _sina_daima(symbol),
    }
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = client.get(_SINA_URL, params=params, headers=_SINA_HEADERS, timeout=15.0)
            resp.raise_for_status()
            raw = resp.text.strip()
            if not raw or raw in ("null", "[]"):
                return []
            items = resp.json()
            if not isinstance(items, list):
                return []
            out: list[dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    day = date.fromisoformat(str(item.get("opendate") or "")[:10])
                except ValueError:
                    continue
                main = _to_float(item.get("netamount"))
                super_l = _to_float(item.get("r0_net"))
                large = (main - super_l) if (main is not None and super_l is not None) else None
                out.append({
                    "symbol": symbol,
                    "date": day,
                    "main_net_inflow": main,
                    "small_net_inflow": None,
                    "medium_net_inflow": None,
                    "large_net_inflow": large,
                    "super_large_net_inflow": super_l,
                })
            return out[: int(lmt)] if lmt > 0 else out
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(f"新浪资金流备用源失败: {last_exc}")


def _is_a_share(symbol: Any) -> bool:
    return isinstance(symbol, str) and "." in symbol and symbol.split(".")[1] in ("SH", "SZ", "BJ")


def _load_symbols(data_dir: Path) -> list[str]:
    inst = pl.read_parquet(data_dir / "instruments" / "instruments.parquet")
    # 仅 A 股个股: 排除 ETF/指数 (代码含非数字或市场非 SH/SZ/BJ)。
    return [s for s in inst["symbol"].to_list() if _is_a_share(s)]


def sync_once(
    data_dir: Path,
    *,
    lmt: int = _DEFAULT_LMT,
    symbols: list[str] | None = None,
    interval_s: float | None = None,
    batch_size: int | None = None,
    batch_sleep_s: float | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, str, int, int, int], None] | None = None,
) -> dict[str, Any]:
    """逐只同步资金流历史, 按日期分区覆盖写回。

    lmt: 拉取的最近 N 个交易日。首次全量用 121; 每日增量用 2~3 (覆盖最近分区)。
    interval_s/batch_size/batch_sleep_s 仅供测试调小节奏, 默认走防风控常量。
    """
    syms = symbols or _load_symbols(data_dir)
    interval = _THROTTLE_S if interval_s is None else max(0.0, float(interval_s))
    bsize = _BATCH_SIZE if batch_size is None else max(1, int(batch_size))
    bsleep = _BATCH_SLEEP_S if batch_sleep_s is None else max(0.0, float(batch_sleep_s))
    all_rows: list[dict[str, Any]] = []
    done_symbols: list[str] = []
    empty_sina_symbols: list[str] = []
    ok = 0
    fail = 0
    consec_fail = 0
    blocked = False
    blocked_until: str | None = None
    using_sina = False
    with httpx.Client() as client:
        for i, symbol in enumerate(syms):
            if cancel_event is not None and cancel_event.is_set():
                break
            if on_progress is not None:
                on_progress(i, len(syms), symbol, ok, fail, len(all_rows))
            try:
                is_sina = using_sina
                if using_sina:
                    rows = _fetch_one_sina(client, symbol, lmt)
                else:
                    try:
                        rows = _fetch_one(client, symbol, lmt)
                    except CapitalFlowBlocked as block_exc:
                        # 东财风控封禁: 不再重试/熔断整轮, 本轮切换新浪备用源继续。
                        logger.warning(
                            "东财资金流触发风控, 本轮切换新浪备用源继续 (已完成 %d/%d): %s",
                            i, len(syms), block_exc,
                        )
                        using_sina = True
                        is_sina = True
                        rows = _fetch_one_sina(client, symbol, lmt)
                all_rows.extend(rows)
                if is_sina and not rows:
                    # 新浪备用源返回空不代表"该标的无资金流": 新浪覆盖率低于东财,
                    # 不少标的在新浪根本没有数据。若记为 done, 该标的会被 state
                    # 永久标记完成而再也不补, 造成缺口。留待下一轮/东财恢复后重试。
                    empty_sina_symbols.append(symbol)
                else:
                    done_symbols.append(symbol)
                    ok += 1
                consec_fail = 0
            except Exception as exc:  # noqa: BLE001
                fail += 1
                consec_fail += 1
                if fail <= 5:
                    logger.warning("资金流拉取失败 %s: %s", symbol, str(exc)[:80])
                if consec_fail >= _MAX_CONSEC_FAIL:
                    blocked = True
                    blocked_until = (
                        datetime.now(timezone.utc) + timedelta(seconds=_COOLDOWN_S)
                    ).isoformat()
                    logger.error("资金流连续失败 %d 只, 主动熔断并冷却 %ds", consec_fail, _COOLDOWN_S)
                    break
            # 单线程节流 + 每批次长休眠, 把 5 分钟请求数压在安全区。
            if using_sina:
                if _SINA_THROTTLE_S > 0:
                    time.sleep(_SINA_THROTTLE_S)
                if (i + 1) % _SINA_BATCH_SIZE == 0 and (i + 1) < len(syms):
                    if _SINA_BATCH_SLEEP_S > 0:
                        time.sleep(_SINA_BATCH_SLEEP_S)
            else:
                if interval > 0:
                    time.sleep(interval)
                if (i + 1) % bsize == 0 and (i + 1) < len(syms):
                    logger.info("资金流进度 %d/%d (失败 %d), 批次休眠 %.0fs", i + 1, len(syms), fail, bsleep)
                    if bsleep > 0:
                        time.sleep(bsleep)

    if on_progress is not None:
        on_progress(len(syms), len(syms), "", ok, fail, len(all_rows))

    written = 0
    frame: pl.DataFrame | None = None
    if all_rows:
        frame = pl.DataFrame(all_rows)
        # 按交易日分区覆盖写回 (同日重跑取最新, 不叠加)。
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
        _coverage_cache.pop(str(data_dir), None)
        logger.info(
            "资金流落库: %d 个交易日分区, %d 行, 成功 %d 失败 %d, 数据源=%s",
            written, len(all_rows), ok, fail, "sina(备用)" if using_sina else "eastmoney",
        )
    else:
        cancelled = cancel_event is not None and cancel_event.is_set()
        if not blocked and not cancelled:
            if using_sina:
                # 东财风控切新浪后仍无任何数据: 视为本轮受限进入冷却, 避免自动调度
                # 每分钟空转重试、持续触发东财风控。
                blocked = True
                blocked_until = (
                    datetime.now(timezone.utc) + timedelta(seconds=_COOLDOWN_S)
                ).isoformat()
                logger.warning("东财风控且新浪备用源无数据, 本轮熔断并冷却 %ds", _COOLDOWN_S)
            else:
                raise RuntimeError("资金流同步未获得任何数据")

    return {
        "symbols_total": len(syms),
        "symbols_ok": ok,
        "symbols_failed": fail,
        "rows": len(all_rows),
        "partitions": written,
        "last_as_of": max(frame["date"].to_list()).isoformat() if frame is not None else None,
        "blocked": blocked,
        "blocked_until": blocked_until,
        "cancelled": bool(cancel_event is not None and cancel_event.is_set()),
        "done_symbols": done_symbols,
        "empty_sina_symbols": empty_sina_symbols,
        "used_sina": using_sina,
    }


def coverage_status(data_dir: Path | None) -> dict[str, Any]:
    """资金流数据覆盖画像: 全市场股票数 / 已覆盖股票数 / 分区 / 最新日期。"""
    empty = {
        "symbols_total": 0, "symbols_covered": 0, "latest_symbols": 0,
        "rows": 0, "partitions": 0, "date_start": None, "date_end": None,
        "coverage_ratio": 0.0,
    }
    if data_dir is None:
        return empty
    key = str(data_dir)
    now = time.time()
    cached = _coverage_cache.get(key)
    if cached and now - cached[0] < _COVERAGE_TTL_S:
        return cached[1]
    if not _coverage_lock.acquire(blocking=False):
        # 已有线程在算 (启动预热 / 另一个状态轮询): 不等锁, 直接给旧画像,
        # 避免首屏请求排在一个 13s 的全分区扫描后面。
        cached = _coverage_cache.get(key)
        return cached[1] if cached else dict(empty)
    try:
        cached = _coverage_cache.get(key)
        if cached and now - cached[0] < _COVERAGE_TTL_S:
            return cached[1]
        result = dict(empty)
        try:
            inst = data_dir / "instruments" / "instruments.parquet"
            if inst.exists():
                syms = pl.read_parquet(inst, columns=["symbol"])["symbol"].to_list()
                result["symbols_total"] = sum(1 for s in syms if _is_a_share(s))
            root = data_dir / "capital_flow"
            parts = sorted(root.glob("date=*/part.parquet")) if root.exists() else []
            if parts:
                detail = _coverage_parts.setdefault(key, {})
                current: dict[str, tuple[int, int, int, frozenset[str]]] = {}
                for p in parts:
                    try:
                        path = str(p)
                        st = p.stat()
                        fp = (st.st_size, st.st_mtime_ns)
                        old = detail.get(path)
                        if old is not None and old[:2] == fp:
                            current[path] = old
                            continue
                        frame = pl.read_parquet(p, columns=["symbol"])
                        current[path] = (*fp, frame.height, frozenset(frame["symbol"].to_list()))
                    except Exception:  # noqa: BLE001
                        continue
                detail.clear()
                detail.update(current)
                result["partitions"] = len(parts)
                result["date_start"] = parts[0].parent.name.replace("date=", "")
                result["date_end"] = parts[-1].parent.name.replace("date=", "")
                covered: set[str] = set()
                for _rows, symbols in ((v[2], v[3]) for v in current.values()):
                    covered.update(symbols)
                result["symbols_covered"] = len(covered)
                result["rows"] = sum(v[2] for v in current.values())
                latest = current.get(str(parts[-1]))
                if latest is not None:
                    result["latest_symbols"] = len(latest[3])
                if result["symbols_total"] > 0:
                    result["coverage_ratio"] = round(result["symbols_covered"] / result["symbols_total"], 4)
        except Exception as exc:  # noqa: BLE001
            logger.warning("计算资金流覆盖率失败: %s", exc)
        _coverage_cache[key] = (time.time(), result)
        return _coverage_cache[key][1]
    finally:
        _coverage_lock.release()


class CapitalFlowScheduler:
    """资金流调度器: 后台分批同步 + 风控熔断冷却 + 断点续跑 + 状态查询。

    - 后台线程 `_worker` 每次处理一批 `_MAX_SYMBOLS` 只, 批间冷却 `_BATCH_GAP_S` 秒;
    - 同一轮 (manual: 按日期+lmt / auto: 按日期) 成功标的记入 `.sync_state.json`,
      中断/取消后再次触发自动跳过已完成标的;
    - 撞风控或连续失败 → 写 `blocked_until`, 冷却期内所有触发直接拒绝。
    """

    def __init__(self) -> None:
        self._task: asyncio.Task | None = None
        self._running = False
        self._data_dir: Path | None = None
        self._lock = threading.Lock()
        self._is_syncing = False
        self._cancel_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._last_sync: str | None = None
        self._last_as_of: str | None = None
        self._count = 0
        self._last_error: str | None = None
        self._blocked = False
        self._blocked_until: str | None = None
        self._state: dict[str, Any] = {}
        self._all_symbols: list[str] | None = None
        self._progress: dict[str, Any] = {
            "phase": "idle", "slot": None, "lmt": 0, "target": 0, "batch_target": 0,
            "done": 0, "ok": 0, "fail": 0, "rows": 0, "current": None,
            "started_at": None, "updated_at": None,
        }

    # ---------- 状态文件 ----------
    def _load_state(self, data_dir: Path) -> dict[str, Any]:
        try:
            path = _state_path(data_dir)
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取资金流同步状态失败: %s", exc)
        return {}

    def _save_state(self) -> None:
        if self._data_dir is None:
            return
        try:
            path = _state_path(self._data_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._state, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("写资金流同步状态失败: %s", exc)

    # ---------- 冷却 ----------
    def _cooldown_remaining(self) -> int:
        bu = self._blocked_until
        if not bu:
            return 0
        try:
            dt = datetime.fromisoformat(bu)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            rem = int((dt - datetime.now(timezone.utc)).total_seconds())
            if rem <= 0:
                self._blocked_until = None
                self._blocked = False
                self._state["blocked_until"] = None
                return 0
            return rem
        except Exception:  # noqa: BLE001
            return 0

    def _symbols(self) -> list[str]:
        if self._data_dir is None:
            return []
        if self._all_symbols is None:
            try:
                self._all_symbols = _load_symbols(self._data_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取股票列表失败: %s", exc)
                return []
        return self._all_symbols

    # ---------- 生命周期 ----------
    def start(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._state = self._load_state(data_dir)
        if self._state.get("blocked_until"):
            self._blocked_until = self._state["blocked_until"]
            self._blocked = self._cooldown_remaining() > 0
        self._all_symbols = None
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
        self._cancel_event.set()
        if self._task:
            self._task.cancel()
            self._task = None

    async def _run_loop(self) -> None:
        while self._running:
            try:
                await asyncio.to_thread(self._auto_tick)
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning("资金流自动调度异常: %s", exc)
            await asyncio.sleep(60)

    def _auto_tick(self) -> None:
        """每日 15:30 后自动增量补齐; 未完成会持续续跑 (冷却期内跳过)。"""
        now = _cn_now()
        minutes = now.hour * 60 + now.minute
        if minutes < _AUTO_START_MIN or minutes >= _AUTO_END_MIN:
            return
        with self._lock:
            if self._cooldown_remaining() > 0:
                return
        today = now.date().isoformat()
        auto = self._state.get("auto") or {}
        if auto.get("date") == today and auto.get("complete"):
            return
        with self._lock:
            if self._is_syncing:
                return
        res = self.trigger(lmt=3, phase="auto")
        if res.get("started"):
            logger.info("资金流自动增量已启动 (batch_target=%s)", (res.get("progress") or {}).get("batch_target"))

    # ---------- 触发 ----------
    def trigger(
        self,
        *,
        lmt: int = _DEFAULT_LMT,
        phase: str = "manual",
        symbol_limit: int | None = None,
    ) -> dict[str, Any]:
        """启动后台同步任务; 立即返回, 前端轮询 status 取进度。"""
        if self._data_dir is None:
            raise RuntimeError("资金流调度器未初始化")
        lmt = max(1, min(int(lmt or _DEFAULT_LMT), 256))
        slot = "auto" if phase == "auto" else "manual"
        with self._lock:
            if self._is_syncing:
                return {"started": False, "reason": "already_syncing", **self._snapshot_locked()}
            remaining_cd = self._cooldown_remaining()
            if remaining_cd > 0:
                return {
                    "started": False, "reason": "cooldown",
                    "cooldown_remaining_s": remaining_cd,
                    **self._snapshot_locked(),
                }
            all_syms = self._symbols()
            if not all_syms:
                return {"started": False, "reason": "no_symbols", **self._snapshot_locked()}
            today = _cn_now().date().isoformat()
            prev = self._state.get(slot) or {}
            # 换日或换 lmt 视为新一轮, 重新补齐
            if prev.get("date") != today or int(prev.get("lmt") or 0) != lmt:
                prev = {"date": today, "lmt": lmt, "done": [], "complete": False}
            done = set(prev.get("done") or [])
            remaining = [s for s in all_syms if s not in done]
            if not remaining:
                prev["complete"] = True
                self._state[slot] = prev
                self._save_state()
                return {"started": False, "reason": "complete", "complete": True, **self._snapshot_locked()}
            targets = remaining
            if symbol_limit is not None and symbol_limit > 0:
                targets = remaining[: int(symbol_limit)]
            prev["complete"] = False
            self._state[slot] = prev
            self._blocked = False
            self._last_error = None
            self._is_syncing = True
            self._cancel_event.clear()
            self._progress = {
                "phase": "running", "slot": slot, "lmt": lmt,
                "target": len(remaining), "batch_target": len(targets),
                "done": 0, "ok": 0, "fail": 0, "rows": 0, "current": None,
                "started_at": _cn_now().isoformat(), "updated_at": _now_utc_iso(),
            }
            self._save_state()
            self._worker_thread = threading.Thread(
                target=self._worker, args=(slot, targets, lmt), daemon=True, name="capital-flow-sync",
            )
            self._worker_thread.start()
            return {"started": True, **self._snapshot_locked()}

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if not self._is_syncing:
                return {"cancelled": False, **self._snapshot_locked()}
            self._cancel_event.set()
            return {"cancelled": True, **self._snapshot_locked()}

    # ---------- 后台执行 ----------
    def _worker(self, slot: str, targets: list[str], lmt: int) -> None:
        data_dir = self._data_dir
        assert data_dir is not None
        total_ok = 0
        total_fail = 0
        total_rows = 0
        cancelled = False
        try:
            for off in range(0, len(targets), _MAX_SYMBOLS):
                if self._cancel_event.is_set():
                    cancelled = True
                    break
                batch = targets[off: off + _MAX_SYMBOLS]
                base_ok, base_fail, base_rows = total_ok, total_fail, total_rows

                def on_progress(
                    i: int, n: int, sym: str, ok: int, fail: int, rows: int,
                    _off: int = off, _ok: int = base_ok, _fail: int = base_fail, _rows: int = base_rows,
                ) -> None:
                    with self._lock:
                        self._progress.update({
                            "done": _off + min(i, len(targets) - _off),
                            "ok": _ok + ok,
                            "fail": _fail + fail,
                            "rows": _rows + rows,
                            "current": sym or None,
                            "updated_at": _now_utc_iso(),
                        })

                try:
                    res = sync_once(
                        data_dir, lmt=lmt, symbols=batch,
                        cancel_event=self._cancel_event, on_progress=on_progress,
                    )
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._last_error = str(exc)
                    logger.exception("资金流批次同步失败")
                    break
                total_ok += res.get("symbols_ok", 0)
                total_fail += res.get("symbols_failed", 0)
                total_rows += res.get("rows", 0)
                cancelled_now = bool(res.get("cancelled") or self._cancel_event.is_set())
                used_sina_cooldown = bool(res.get("used_sina")) and not cancelled_now
                with self._lock:
                    slot_state = self._state.setdefault(slot, {
                        "date": _cn_now().date().isoformat(), "lmt": lmt, "done": [], "complete": False,
                    })
                    done = set(slot_state.get("done") or [])
                    done.update(res.get("done_symbols") or [])
                    slot_state["done"] = sorted(done)
                    slot_state["updated_at"] = _now_utc_iso()
                    if res.get("last_as_of"):
                        self._last_as_of = res["last_as_of"]
                    self._count = total_rows
                    self._progress.update({
                        "done": off + len(batch), "ok": total_ok, "fail": total_fail,
                        "rows": total_rows, "current": None, "updated_at": _now_utc_iso(),
                    })
                    if res.get("blocked"):
                        self._blocked = True
                        if res.get("blocked_until"):
                            self._blocked_until = res["blocked_until"]
                            self._state["blocked_until"] = res["blocked_until"]
                            slot_state["blocked_until"] = res["blocked_until"]
                        self._last_error = "东财风控熔断: 已停止, 冷却后可重新触发续跑"
                    elif used_sina_cooldown:
                        # 本轮已触发东财风控并切换新浪备用源: 即使拿到部分数据也进入冷却,
                        # 否则下一分钟自动调度会立刻再次冲击东财。
                        until = (
                            datetime.now(timezone.utc) + timedelta(seconds=_COOLDOWN_S)
                        ).isoformat()
                        self._blocked = True
                        self._blocked_until = until
                        self._state["blocked_until"] = until
                        slot_state["blocked_until"] = until
                        self._last_error = "东财触发风控, 本轮已切换新浪备用源; 冷却后自动续跑"
                    self._save_state()
                if res.get("blocked") or used_sina_cooldown:
                    break
                if cancelled_now:
                    cancelled = True
                    self._save_state()
                    break
                self._save_state()
                # 批间冷却 (可中断)
                if (
                    not res.get("used_sina")
                    and off + _MAX_SYMBOLS < len(targets)
                    and _BATCH_GAP_S > 0
                ):
                    slept = 0.0
                    while slept < _BATCH_GAP_S:
                        if self._cancel_event.is_set():
                            cancelled = True
                            break
                        chunk = min(1.0, _BATCH_GAP_S - slept)
                        time.sleep(chunk)
                        slept += chunk
                    if cancelled:
                        break
            if not self._blocked and not cancelled:
                slot_state = self._state.get(slot) or {}
                all_syms = set(self._symbols())
                if all_syms and all_syms <= set(slot_state.get("done") or []):
                    slot_state["complete"] = True
                    self._state[slot] = slot_state
                    self._last_sync = _now_utc_iso()
                    self._save_state()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._last_error = str(exc)
            logger.exception("资金流后台任务异常")
        finally:
            final_phase = "blocked" if self._blocked else ("cancelled" if (cancelled or self._cancel_event.is_set()) else "idle")
            with self._lock:
                self._progress.update({
                    "phase": final_phase,
                    "current": None,
                    "updated_at": _now_utc_iso(),
                })
                # status()/trigger()/cancel() 都在 self._lock 内读写该标志,
                # worker 结束也必须在同一把锁下清除, 否则会出现读到陈旧 syncing。
                self._is_syncing = False
            self._save_state()

    # ---------- 状态 ----------
    def _snapshot_locked(self) -> dict[str, Any]:
        """不触发 coverage 计算的轻量状态 (锁内用)。"""
        return {
            "syncing": self._is_syncing,
            "last_sync": self._last_sync,
            "last_as_of": self._last_as_of,
            "count": self._count,
            "last_error": self._last_error,
            "blocked": self._blocked,
            "blocked_until": self._blocked_until,
            "cooldown_remaining_s": self._cooldown_remaining(),
            "progress": dict(self._progress),
            "throttle": {
                "interval_s": _THROTTLE_S, "batch_size": _BATCH_SIZE,
                "batch_sleep_s": _BATCH_SLEEP_S, "batch_gap_s": _BATCH_GAP_S,
                "max_symbols": _MAX_SYMBOLS, "cooldown_s": _COOLDOWN_S,
            },
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            snap = self._snapshot_locked()
            state = self._state
            manual = state.get("manual") or {}
            auto = state.get("auto") or {}
            snap["state"] = {
                "manual": {
                    "date": manual.get("date"), "lmt": manual.get("lmt"),
                    "done": len(manual.get("done") or []), "complete": bool(manual.get("complete")),
                },
                "auto": {
                    "date": auto.get("date"), "lmt": auto.get("lmt"),
                    "done": len(auto.get("done") or []), "complete": bool(auto.get("complete")),
                },
            }
        snap["coverage"] = coverage_status(self._data_dir)
        return snap


capital_flow_scheduler = CapitalFlowScheduler()
