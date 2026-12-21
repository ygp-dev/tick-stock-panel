"""eltdx(通达信在线行情协议)内置数据源插件。

能力: daily / adj_factor / realtime / minute / depth5 / full_minute
数据来源: eltdx 库(7709 行情协议 + 0x000f 股本变迁), 不包含财务与跨厂商兜底。

口径要点(均按 docs/plugin-development.md 内部契约实测核对):
- 代码: 外部 symbol 600519.SH / 000001.SZ / 430047.BJ ↔ eltdx sh600519 / sz000001 / bj430047。
- 日K: 不复权原始价, KlineSeries.bars 的 open/high/low/close(float),
  volume 取 volume_lots(手), amount(元)。
- 分钟K: bars period=1m, datetime 为北京时间墙钟(naive), volume 手, amount 元。
- 实时: quotes.get_snapshots 批量快照, total_hand 手, amount 元; change_pct 小数制。
- 五档: quotes.get_depth 的 buy_levels/sell_levels 一档→五档, 量单位手。
- 除权因子: corporate.capital_changes(category_raw==1) 的 c1 每10股派现(元)、
  c2 配股价(元/股)、c3 每10股送转(股)、c4 每10股配股(股), 用除权日前一交易日
  不复权收盘价按交易所参考价公式算 ex_factor = prev_close / ref(单事件比值非累积),
  与 fuyao 口径一致。
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import polars as pl

from app.market_time import CN_TZ, cn_now, cn_today

logger = logging.getLogger(__name__)

_DATASETS = ("daily", "adj_factor", "realtime", "minute", "depth5", "full_minute")

_DAILY_SCHEMA = {
    "symbol": pl.String, "date": pl.Date, "open": pl.Float64, "high": pl.Float64,
    "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64, "amount": pl.Float64,
}
_MINUTE_SCHEMA = {
    "symbol": pl.String, "datetime": pl.Datetime("us"), "open": pl.Float64,
    "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
    "volume": pl.Float64, "amount": pl.Float64,
}
_ADJ_SCHEMA = {
    "symbol": pl.String, "trade_date": pl.Date, "ex_factor": pl.Float64,
    "dividend": pl.Float64, "bonus": pl.Float64, "allot": pl.Float64,
    "allot_price": pl.Float64, "prev_close": pl.Float64,
}

_SNAPSHOT_CHUNK = 400
_SNAPSHOT_WORKERS = 4
_DEPTH_CHUNK = 80
_BARS_CHUNK = 50
_BARS_WORKERS = 4
_HISTORY_CHUNK = 100
_MINUTE_PER_DAY = {"1m": 240, "5m": 48, "15m": 16, "30m": 8, "60m": 4}
_MAX_BARS_PER_CALL = 800  # eltdx BarApi.get 单页上限 (MAX_KLINE_PAGE_SIZE)
_PERIOD_MAP = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "60m": "60m", "1d": "day", "day": "day"}


# ----------------------------------------------------------------------
# 可用性检测(loader 启动时调用)
# ----------------------------------------------------------------------
def availability() -> tuple[bool, str]:
    """仅检测依赖是否安装; 不主动连网。不抛异常。"""
    try:
        import eltdx  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return False, f"缺少依赖 eltdx(请执行 pip install eltdx>=3.3.8): {exc}"
    return True, "ok"


@dataclass
class _EltdxConfig:
    name: str = "eltdx"
    display_name: str = "eltdx 聚合源"
    datasets: dict = field(default_factory=lambda: dict.fromkeys(_DATASETS))
    path: None = None
    builtin: bool = True


# ----------------------------------------------------------------------
# 基础转换
# ----------------------------------------------------------------------
def _to_tdx(symbol: str) -> str:
    """600519.SH / sh600519 → sh600519。"""
    raw = str(symbol or "").strip().lower()
    if not raw:
        return ""
    if raw[:2] in ("sh", "sz", "bj") and raw[2:].isdigit():
        return raw
    if "." in raw:
        code, suffix = raw.split(".", 1)
        ex = suffix[:2]
        if ex in ("sh", "sz", "bj"):
            return f"{ex}{code}"
    code = raw
    if code.startswith(("6", "9", "5")):
        return f"sh{code}"
    if code.startswith(("4", "8")) or code.startswith("92"):
        return f"bj{code}"
    return f"sz{code}"


def _from_tdx(code: str) -> str:
    """sh600519 → 600519.SH; 已带后缀的原样归一。"""
    raw = str(code or "").strip().lower()
    if not raw:
        return ""
    if raw[:2] in ("sh", "sz", "bj") and raw[2:].isdigit():
        return f"{raw[2:]}.{raw[:2].upper()}"
    if "." in raw:
        num, ex = raw.split(".", 1)
        return f"{num}.{ex.upper()}"
    return raw.upper()


def _sym_from_exchange_code(exchange: str | None, code: str | None) -> str | None:
    if not code:
        return None
    ex = str(exchange or "").strip().lower()[:2]
    c = str(code).strip()
    if c.lower()[:2] in ("sh", "sz", "bj"):
        return _from_tdx(c)
    if ex in ("sh", "sz", "bj"):
        return f"{c}.{ex.upper()}"
    return None


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _to_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


def _beijing_naive(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(CN_TZ).replace(tzinfo=None)
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    return None


def _clock_ms(raw: Any, *, centi: bool) -> int | None:
    """通达信 time_raw(HHMMSScc / HHMMSS) → 今日北京时间毫秒戳。"""
    try:
        v = int(raw)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    try:
        if centi:
            s = f"{v:08d}"
            hh, mm, ss, cc = int(s[0:2]), int(s[2:4]), int(s[4:6]), int(s[6:8])
        else:
            s = f"{v:06d}"
            hh, mm, ss, cc = int(s[0:2]), int(s[2:4]), int(s[4:6]), 0
    except Exception:  # noqa: BLE001
        return None
    if not (0 <= hh < 24 and 0 <= mm < 60 and 0 <= ss < 60 and 0 <= cc < 100):
        return None
    dt = datetime.combine(cn_today(), datetime.min.time(), tzinfo=CN_TZ).replace(
        hour=hh, minute=mm, second=ss, microsecond=cc * 10_000
    )
    return int(dt.timestamp() * 1000)


def _map_snapshot(q: Any, fetched_ms: int | None = None) -> dict | None:
    """QuoteSnapshot → realtime 行(dict)。

    eltdx 的 time_raw 未公开解码规则(实测既有 8 位也有 9 位且部分值无法按
    HHMMSS 解析), 因此 timestamp 统一用本次拉取时刻, 与 fuyao 的 fetched_ms 口径一致。
    """
    sym = _sym_from_exchange_code(getattr(q, "exchange", None), getattr(q, "code", None))
    last = _to_float(getattr(q, "last_price", None))
    prev = _to_float(getattr(q, "pre_close_price", None))
    if not sym or last is None or last <= 0:
        return None
    o = _to_float(getattr(q, "open_price", None))
    h = _to_float(getattr(q, "high_price", None))
    low = _to_float(getattr(q, "low_price", None))
    vol = _to_float(getattr(q, "total_hand", None))
    amt = _to_float(getattr(q, "amount", None))
    change_amount = last - prev if (prev is not None and prev > 0) else None
    change_pct = change_amount / prev if (change_amount is not None and prev and prev > 0) else None
    amplitude = (
        (h - low) / prev if (prev is not None and prev > 0 and h is not None and low is not None)
        else None
    )
    return {
        "symbol": sym,
        "name": None,
        "last_price": last,
        "prev_close": prev,
        "open": o,
        "high": h,
        "low": low,
        "volume": vol,
        "amount": amt,
        "change_pct": change_pct,
        "change_amount": change_amount,
        "amplitude": amplitude,
        "turnover_rate": None,
        "timestamp": fetched_ms if fetched_ms is not None else int(time.time() * 1000),
    }


def _map_depth_record(rec: Any) -> tuple[str, dict] | None:
    sym = _sym_from_exchange_code(getattr(rec, "exchange", None), getattr(rec, "code", None))
    if not sym:
        return None
    last = _to_float(getattr(rec, "last_price", None))
    if last is None or last <= 0:
        return None
    buys = list(getattr(rec, "buy_levels", ()) or ())[:5]
    sells = list(getattr(rec, "sell_levels", ()) or ())[:5]
    if not buys and not sells:
        return None
    bid_prices = [_to_float(getattr(lv, "price", None)) or 0.0 for lv in buys]
    bid_vols = [_to_float(getattr(lv, "volume", None)) or 0.0 for lv in buys]
    ask_prices = [_to_float(getattr(lv, "price", None)) or 0.0 for lv in sells]
    ask_vols = [_to_float(getattr(lv, "volume", None)) or 0.0 for lv in sells]
    pad = 5
    bid_prices += [0.0] * (pad - len(bid_prices))
    bid_vols += [0.0] * (pad - len(bid_vols))
    ask_prices += [0.0] * (pad - len(ask_prices))
    ask_vols += [0.0] * (pad - len(ask_vols))
    ts = _clock_ms(getattr(rec, "update_time_raw", None), centi=False)
    if ts is None:
        ts = int(time.time() * 1000)
    return sym, {
        "bid_prices": bid_prices,
        "bid_volumes": bid_vols,
        "ask_prices": ask_prices,
        "ask_volumes": ask_vols,
        "timestamp": ts,
    }


def _ref_price(prev_close: float, dividend: float, bonus: float, allot: float, allot_price: float) -> float | None:
    """交易所除权参考价: (P - D + AR·AP) / (1 + S + AR), 四舍五入(half-up)保留 2 位。"""
    denom = 1.0 + bonus + allot
    if denom <= 0 or prev_close <= 0:
        return None
    x = (prev_close - dividend + allot * allot_price) / denom
    if not math.isfinite(x):
        return None
    return math.floor(x * 100 + 0.5) / 100


def _price_limit(symbol: str) -> float:
    code = symbol.split(".")[0]
    if code.startswith(("300", "301", "302", "688", "689")):
        return 0.20
    if code.startswith(("8", "4", "92")):
        return 0.30
    return 0.10


def _frame(rows: list[tuple], schema: dict, orient: str = "row") -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema, orient=orient)


class EltdxProvider:
    """eltdx 通达信协议 Provider(6 个数据集)。"""

    name = "eltdx"
    builtin = True
    minute_history_days = 5  # 1m K 线约 100 个交易日, 但契约保守声明历史分钟能力

    def __init__(self) -> None:
        self.config = _EltdxConfig()
        self._client = None
        self._client_lock = threading.Lock()
        self._codes_lock = threading.Lock()
        self._stock_codes: list[str] = []
        self._stock_codes_ts = 0.0

    # ---- 生命周期 ----
    def close(self) -> None:
        with self._client_lock:
            client, self._client = self._client, None
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.debug("eltdx client close failed", exc_info=True)

    def _get_client(self):
        with self._client_lock:
            if self._client is None:
                from eltdx import TdxClient

                self._client = TdxClient(
                    timeout=8.0,
                    server_count=2,
                    connections_per_server=2,
                    pool_size=4,
                    heartbeat_interval=30.0,
                )
            return self._client

    def _stock_code_list(self) -> list[str]:
        now = time.time()
        with self._codes_lock:
            if self._stock_codes and now - self._stock_codes_ts < 6 * 3600:
                return list(self._stock_codes)
        codes = self._get_client().codes.all_a_shares() or []
        clean = [str(c) for c in codes if c]
        with self._codes_lock:
            self._stock_codes = clean
            self._stock_codes_ts = now
        return list(clean)

    # ---- 通用并发 ----
    @staticmethod
    def _parallel(fn: Callable[[Any], Any], items: list, workers: int) -> list:
        if not items:
            return []
        if len(items) == 1 or workers <= 1:
            return [fn(it) for it in items]
        results: list[Any] = [None] * len(items)
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as ex:
            futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
            for fut in as_completed(futs):
                results[futs[fut]] = fut.result()
        return results

    # ==================================================================
    # realtime
    # ==================================================================
    def _snapshot_rows(self, tdx_codes: list[str], *, strict: bool = False) -> list[dict]:
        if not tdx_codes:
            return []
        chunks = [tdx_codes[i:i + _SNAPSHOT_CHUNK] for i in range(0, len(tdx_codes), _SNAPSHOT_CHUNK)]

        def fetch(part):
            try:
                return self._get_client().quotes.get_snapshots(part) or []
            except Exception as exc:
                logger.warning("eltdx 快照拉取失败 chunk=%d: %s", len(part), exc)
                if strict:
                    raise
                return []

        fetched_ms = int(time.time() * 1000)
        rows: list[dict] = []
        for page in self._parallel(fetch, chunks, _SNAPSHOT_WORKERS):
            for q in page:
                row = _map_snapshot(q, fetched_ms)
                if row:
                    rows.append(row)
        return rows

    def get_realtime(self) -> list[dict]:
        try:
            rows = self._snapshot_rows(self._stock_code_list())
            if not rows:
                logger.warning("eltdx 实时行情返回空")
            return rows
        except Exception as exc:  # noqa: BLE001
            logger.warning("eltdx 实时行情失败: %s", exc)
            return []

    def get_realtime_symbols(self, symbols: list[str], *, asset_type: str = "stock") -> list[dict] | None:
        codes = [c for c in (_to_tdx(s) for s in symbols or []) if c]
        if not codes:
            return []
        try:
            # 补拉接口: 任一批失败返回 None (与成功无数据 [] 区分), 保留上轮缓存
            return self._snapshot_rows(codes, strict=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("eltdx 补拉实时行情失败: %s", exc)
            return None

    def get_realtime_indices(self, symbols: list[str]) -> list[dict] | None:
        codes = [c for c in (_to_tdx(s) for s in symbols or []) if c]
        if not codes:
            return []
        try:
            rows: list[dict] = []
            chunks = [codes[i:i + _SNAPSHOT_CHUNK] for i in range(0, len(codes), _SNAPSHOT_CHUNK)]
            fetched_ms = int(time.time() * 1000)
            for part in chunks:
                for q in self._get_client().quotes.get_snapshots(part) or []:
                    row = _map_snapshot(q, fetched_ms)
                    if row:
                        rows.append(row)
            return rows
        except Exception as exc:  # noqa: BLE001
            logger.warning("eltdx 指数实时行情失败: %s", exc)
            return None

    # ==================================================================
    # depth5
    # ==================================================================
    def get_depth_batch(self, symbols: list[str]) -> dict[str, dict]:
        codes = [c for c in (_to_tdx(s) for s in symbols or []) if c]
        if not codes:
            return {}
        chunks = [codes[i:i + _DEPTH_CHUNK] for i in range(0, len(codes), _DEPTH_CHUNK)]

        def fetch(part):
            try:
                page = self._get_client().quotes.get_depth(part)
                return getattr(page, "records", ()) or ()
            except Exception as exc:  # noqa: BLE001
                logger.warning("eltdx 五档拉取失败 chunk=%d: %s", len(part), exc)
                return ()

        out: dict[str, dict] = {}
        for recs in self._parallel(fetch, chunks, _SNAPSHOT_WORKERS):
            for rec in recs:
                mapped = _map_depth_record(rec)
                if mapped:
                    out[mapped[0]] = mapped[1]
        return out

    # ==================================================================
    # daily
    # ==================================================================
    @staticmethod
    def _daily_count(start_d: date, end_d: date) -> int:
        cal_days = max(1, (end_d - start_d).days + 1)
        return max(30, min(800, int(cal_days * 0.72) + 20))

    @staticmethod
    def _series_rows(symbol: str, series: Any, start_d: date | None, end_d: date | None) -> list[tuple]:
        rows: list[tuple] = []
        for b in getattr(series, "bars", ()) or ():
            bt = getattr(b, "time", None)
            if bt is None:
                continue
            d = bt.date() if isinstance(bt, datetime) else _to_date(bt)
            if d is None:
                continue
            if start_d is not None and d < start_d:
                continue
            if end_d is not None and d > end_d:
                continue
            o = _to_float(getattr(b, "open", None))
            h = _to_float(getattr(b, "high", None))
            low = _to_float(getattr(b, "low", None))
            c = _to_float(getattr(b, "close", None))
            if None in (o, h, low, c):
                continue
            vol = _to_float(getattr(b, "volume_lots", None))
            if vol is None:
                wire = _to_float(getattr(b, "volume_wire_value", None))
                vol = wire / 100.0 if wire is not None else None
            amt = _to_float(getattr(b, "amount", None))
            rows.append((symbol, d, o, h, low, c, vol, amt))
        return rows

    def _fetch_daily_chunk(self, codes: list[str], start_d: date, end_d: date) -> pl.DataFrame:
        client = self._get_client()
        count = self._daily_count(start_d, end_d)
        res = None
        try:
            res = client.bars.get(codes, period="day", count=count, adjust=None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("eltdx 日K批量失败, 逐只重试 chunk=%d: %s", len(codes), exc)
        if isinstance(res, dict):
            mapping = res
        elif res is not None and hasattr(res, "bars"):
            mapping = {codes[0]: res}
        else:
            mapping = {}
        if not mapping:
            # 批量整体失败或个别标的(如异常代码)异常 → 逐只兜底
            mapping = {}
            for code in codes:
                try:
                    one = client.bars.get(code, period="day", count=count, adjust=None)
                    mapping[code] = one
                except Exception as exc:  # noqa: BLE001
                    logger.debug("eltdx 日K单只失败 %s: %s", code, exc)
            if not mapping:
                raise RuntimeError(f"eltdx 日K拉取失败: {len(codes)} 只全部失败")
        rows: list[tuple] = []
        for code, series in mapping.items():
            sym = _from_tdx(code if isinstance(code, str) else str(code))
            rows.extend(self._series_rows(sym, series, start_d, end_d))
        return _frame(rows, _DAILY_SCHEMA)

    def _daily_window(self, start_time, end_time) -> tuple[date, date]:
        end_d = _to_date(end_time) or cn_today()
        start_d = _to_date(start_time)
        if start_d is None:
            start_d = end_d - timedelta(days=1100)
        return start_d, end_d

    def _daily_syms(self, symbols: list[str]) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for s in symbols or []:
            sym = str(s or "").strip().upper()
            if not sym or sym in seen:
                continue
            code = _to_tdx(sym)
            if not code:
                continue
            seen.add(sym)
            out.append((sym, code))
        return out

    def _fetch_daily_all(self, symbols: list[str], start_time, end_time,
                         on_chunk_done: Callable[[int, int], None] | None = None) -> pl.DataFrame:
        syms = self._daily_syms(symbols)
        if not syms:
            return pl.DataFrame(schema=_DAILY_SCHEMA)
        start_d, end_d = self._daily_window(start_time, end_time)
        codes = [tdx for _, tdx in syms]
        chunks = [codes[i:i + _BARS_CHUNK] for i in range(0, len(codes), _BARS_CHUNK)]
        total = len(chunks)
        frames: list[pl.DataFrame] = []
        done = 0
        with ThreadPoolExecutor(max_workers=min(_BARS_WORKERS, max(1, total))) as ex:
            futs = {ex.submit(self._fetch_daily_chunk, ch, start_d, end_d): idx for idx, ch in enumerate(chunks)}
            try:
                for fut in as_completed(futs):
                    frame = fut.result()
                    if not frame.is_empty():
                        frames.append(frame)
                    done += 1
                    if on_chunk_done:
                        on_chunk_done(done, total)
            except Exception:
                for f in futs:
                    f.cancel()
                raise
        if not frames:
            return pl.DataFrame(schema=_DAILY_SCHEMA)
        out = pl.concat(frames, how="vertical")
        # 过滤异常返回中的空 symbol
        out = out.filter(pl.col("symbol").is_not_null())
        return out.unique(subset=["symbol", "date"], keep="last").sort(["symbol", "date"])

    def get_daily(self, symbols, start_time, end_time, asset_type: str = "stock",
                  on_chunk_done: Callable[[int, int], None] | None = None) -> pl.DataFrame:
        return self._fetch_daily_all(list(symbols or []), start_time, end_time, on_chunk_done)

    def iter_daily(self, symbols, start_time, end_time, asset_type: str = "stock",
                   on_chunk_done: Callable[[int, int], None] | None = None) -> Iterator[pl.DataFrame]:
        """有界分批日K(每批 ≤ _BARS_CHUNK 只), 供全市场历史同步流式消费。"""
        syms = self._daily_syms(list(symbols or []))
        if not syms:
            return
        start_d, end_d = self._daily_window(start_time, end_time)
        codes = [tdx for _, tdx in syms]
        chunks = [codes[i:i + _BARS_CHUNK] for i in range(0, len(codes), _BARS_CHUNK)]
        total = len(chunks)
        done = 0
        ex = ThreadPoolExecutor(max_workers=min(_BARS_WORKERS, max(1, total)))
        futs = {ex.submit(self._fetch_daily_chunk, ch, start_d, end_d): idx for idx, ch in enumerate(chunks)}
        try:
            for fut in as_completed(futs):
                frame = fut.result()
                done += 1
                if on_chunk_done:
                    on_chunk_done(done, total)
                if not frame.is_empty():
                    yield frame
        finally:
            for f in futs:
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)

    # ==================================================================
    # adj_factor
    # ==================================================================
    def _fetch_capital_changes(self, codes: list[str]) -> dict[str, list]:
        """返回 {标准 symbol: [CapitalChangeRecord,...]}。"""
        out: dict[str, list] = {}
        chunks = [codes[i:i + _HISTORY_CHUNK] for i in range(0, len(codes), _HISTORY_CHUNK)]

        def fetch(part):
            try:
                batch = self._get_client().corporate.capital_changes(part)
                return batch
            except Exception as exc:  # noqa: BLE001
                logger.warning("eltdx 股本变迁批量失败 chunk=%d: %s", len(part), exc)
                return None

        for batch in self._parallel(fetch, chunks, _BARS_WORKERS):
            if batch is None:
                continue
            blocks = getattr(batch, "blocks", None)
            if blocks is None:
                blocks = (batch,)
            for block in blocks:
                full = getattr(block, "full_code", None) or getattr(block, "code", None)
                if not full:
                    continue
                sym = _from_tdx(str(full))
                recs = list(getattr(block, "records", ()) or ())
                if recs:
                    out.setdefault(sym, []).extend(recs)
        return out

    def get_adj_factors(self, symbols, start_time, end_time, asset_type: str = "stock",
                        on_chunk_done: Callable[[int, int], None] | None = None) -> pl.DataFrame:
        """除权因子: symbol/trade_date/ex_factor(单事件比值非累积) + 明细列。"""
        if asset_type != "stock":
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        syms = self._daily_syms(list(symbols or []))
        if not syms:
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        start_d = _to_date(start_time)
        end_d = _to_date(end_time) or cn_today()
        codes = [tdx for _, tdx in syms]
        changes = self._fetch_capital_changes(codes)
        if on_chunk_done:
            on_chunk_done(1, 1)
        if not changes:
            return pl.DataFrame(schema=_ADJ_SCHEMA)

        events: dict[str, list[dict]] = {}
        for sym, recs in changes.items():
            evs: list[dict] = []
            for rec in recs:
                if getattr(rec, "category_raw", None) != 1:
                    continue
                exd = _to_date(getattr(rec, "date", None))
                if exd is None:
                    continue
                if start_d is not None and exd < start_d:
                    continue
                if exd > end_d:
                    continue
                dividend = (_to_float(getattr(rec, "c1_value", None)) or 0.0) / 10.0
                allot_price = _to_float(getattr(rec, "c2_value", None)) or 0.0
                bonus = (_to_float(getattr(rec, "c3_value", None)) or 0.0) / 10.0
                allot = (_to_float(getattr(rec, "c4_value", None)) or 0.0) / 10.0
                if dividend == 0.0 and bonus == 0.0 and allot == 0.0:
                    continue
                evs.append({
                    "date": exd, "dividend": dividend, "bonus": bonus,
                    "allot": allot, "allot_price": allot_price,
                })
            if evs:
                events[sym] = sorted(evs, key=lambda e: e["date"])

        if not events:
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        earliest = min(ev["date"] for evs in events.values() for ev in evs)
        # 需要除权日前一交易日的不复权收盘价: 取事件窗口前约 25 个自然日 ~ 最后事件日
        bar_start = datetime.combine(earliest - timedelta(days=25), datetime.min.time())
        bar_end = datetime.combine(max(ev["date"] for evs in events.values() for ev in evs), datetime.min.time())
        try:
            bars = self.get_daily(sorted(events.keys()), bar_start, bar_end)
        except Exception as exc:  # noqa: BLE001
            logger.warning("eltdx 除权因子取前收盘日K失败: %s", exc)
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        if bars.is_empty():
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        closes: dict[str, list[tuple[date, float]]] = {}
        for row in bars.select(["symbol", "date", "close"]).sort(["symbol", "date"]).iter_rows(named=True):
            closes.setdefault(row["symbol"], []).append((row["date"], float(row["close"])))

        out_rows: list[tuple] = []
        for sym, evs in events.items():
            series = closes.get(sym)
            if not series:
                continue
            for ev in evs:
                exd = ev["date"]
                prev = [(d, c) for d, c in series if d < exd]
                if not prev:
                    continue
                p = prev[-1][1]
                if p <= 0:
                    continue
                ref = _ref_price(p, ev["dividend"], ev["bonus"], ev["allot"], ev["allot_price"])
                if ref is None or ref <= 0:
                    logger.warning(
                        "eltdx 除权因子: %s %s 参考价异常(P=%s D=%s S=%s AR=%s AP=%s), 跳过",
                        sym, exd, p, ev["dividend"], ev["bonus"], ev["allot"], ev["allot_price"],
                    )
                    continue
                factor = p / ref
                after = [(d, c) for d, c in series if d >= exd]
                if after:
                    ret = after[0][1] / (p / factor) - 1.0
                    if abs(ret) > _price_limit(sym) + 0.02:
                        logger.warning(
                            "eltdx 除权因子自检剔除 %s %s: 复权后除权日涨跌幅 %.1f%% 超出涨跌停",
                            sym, exd, ret * 100,
                        )
                        continue
                out_rows.append((
                    sym, exd, factor, ev["dividend"], ev["bonus"], ev["allot"],
                    ev["allot_price"], p,
                ))
        if not out_rows:
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        return (
            pl.DataFrame(out_rows, schema=_ADJ_SCHEMA, orient="row")
            .unique(subset=["symbol", "trade_date"], keep="last")
            .sort(["symbol", "trade_date"])
        )

    # ==================================================================
    # minute / full_minute
    # ==================================================================
    def _minute_count(self, start_dt: datetime | None, end_dt: datetime, period: str) -> int:
        per_day = _MINUTE_PER_DAY.get(period, 240)
        days = 1 if start_dt is None else max(1, (end_dt.date() - start_dt.date()).days + 1)
        return max(30, min(24000, days * per_day + 30))

    def _minute_pages_for_codes(
        self, client: Any, codes: list[str], period: str, count: int
    ) -> dict[str, list[Any]]:
        """按 start 偏移分页拉取分钟K (单页 ≤ 800), 合并各页 bars。

        eltdx BarApi.get 在 all_pages=False 时强制 count ≤ 800; 多日分钟窗口
        (如 1m 默认 5 天 ≈ 1470 根) 必须分页, 否则每页直接 ValueError。
        """
        pages: dict[str, list[Any]] = {}
        offset = 0
        while offset < count:
            take = min(_MAX_BARS_PER_CALL, count - offset)
            res = client.bars.get(codes, period=period, start=offset, count=take, adjust=None)
            if isinstance(res, dict):
                mapping = res
            elif res is not None and hasattr(res, "bars"):
                mapping = {codes[0]: res}
            else:
                break
            if not mapping:
                break
            progressed = False
            all_short = True
            for code, series in mapping.items():
                bars = list(getattr(series, "bars", ()) or ())
                if bars:
                    progressed = True
                    pages.setdefault(code, []).extend(bars)
                if len(bars) >= take:
                    all_short = False
            if not progressed:
                break
            offset += take
            if all_short:
                # 全部标的返回不足一页 → 已到历史尽头
                break
        return pages

    def _fetch_minute_chunk(self, codes: list[str], period: str, count: int,
                            start_dt: datetime | None, end_dt: datetime) -> pl.DataFrame:
        client = self._get_client()
        pages: dict[str, list[Any]] = {}
        try:
            pages = self._minute_pages_for_codes(client, codes, period, count)
        except Exception as exc:  # noqa: BLE001
            logger.warning("eltdx 分钟K批量失败, 逐只重试 chunk=%d: %s", len(codes), exc)
        if not pages:
            for code in codes:
                try:
                    pages.update(self._minute_pages_for_codes(client, [code], period, count))
                except Exception as exc:  # noqa: BLE001
                    logger.debug("eltdx 分钟K单只失败 %s: %s", code, exc)
            if not pages:
                raise RuntimeError(f"eltdx 分钟K拉取失败: {len(codes)} 只全部失败")
        rows: list[tuple] = []
        for code, bars in pages.items():
            sym = _from_tdx(code if isinstance(code, str) else str(code))
            for b in bars:
                bt = getattr(b, "time", None)
                if bt is None:
                    continue
                dt = _beijing_naive(bt)
                if dt is None:
                    continue
                if start_dt is not None and dt < start_dt:
                    continue
                if dt > end_dt:
                    continue
                o = _to_float(getattr(b, "open", None))
                h = _to_float(getattr(b, "high", None))
                low = _to_float(getattr(b, "low", None))
                c = _to_float(getattr(b, "close", None))
                if None in (o, h, low, c):
                    continue
                vol = _to_float(getattr(b, "volume_lots", None))
                if vol is None:
                    wire = _to_float(getattr(b, "volume_wire_value", None))
                    vol = wire / 100.0 if wire is not None else None
                amt = _to_float(getattr(b, "amount", None))
                rows.append((sym, dt, o, h, low, c, vol, amt))
        return _frame(rows, _MINUTE_SCHEMA)

    def _minute_plan(self, symbols, start_time, end_time, freq: str):
        syms = self._daily_syms([str(s) for s in (symbols or [])])
        if not syms:
            return [], None, None, None
        period = _PERIOD_MAP.get(str(freq or "1m").lower(), "1m")
        end_dt = _beijing_naive(end_time) or cn_now().replace(tzinfo=None)
        start_dt = _beijing_naive(start_time)
        count = self._minute_count(start_dt, end_dt, period)
        codes = [tdx for _, tdx in syms]
        chunks = [codes[i:i + _BARS_CHUNK] for i in range(0, len(codes), _BARS_CHUNK)]
        return chunks, period, count, (start_dt, end_dt)

    def get_minute(self, symbols, start_time, end_time, asset_type: str = "stock",
                   on_chunk_done: Callable[[int, int], None] | None = None,
                   freq: str = "1m") -> pl.DataFrame:
        chunks, period, count, window = self._minute_plan(symbols, start_time, end_time, freq)
        if not chunks or window is None:
            return pl.DataFrame(schema=_MINUTE_SCHEMA)
        start_dt, end_dt = window
        frames: list[pl.DataFrame] = []
        done = 0
        with ThreadPoolExecutor(max_workers=min(_BARS_WORKERS, max(1, len(chunks)))) as ex:
            futs = {
                ex.submit(self._fetch_minute_chunk, ch, period, count, start_dt, end_dt): idx
                for idx, ch in enumerate(chunks)
            }
            try:
                for fut in as_completed(futs):
                    frame = fut.result()
                    if not frame.is_empty():
                        frames.append(frame)
                    done += 1
                    if on_chunk_done:
                        on_chunk_done(done, len(chunks))
            except Exception:
                for f in futs:
                    f.cancel()
                raise
        if not frames:
            return pl.DataFrame(schema=_MINUTE_SCHEMA)
        return pl.concat(frames, how="vertical").unique(subset=["symbol", "datetime"], keep="last").sort(["symbol", "datetime"])

    def iter_minute(self, symbols, start_time, end_time, asset_type: str = "stock",
                    freq: str = "1m", on_chunk_done: Callable[[int, int], None] | None = None) -> Iterator[pl.DataFrame]:
        chunks, period, count, window = self._minute_plan(symbols, start_time, end_time, freq)
        if not chunks or window is None:
            return
        start_dt, end_dt = window
        total = len(chunks)
        done = 0
        ex = ThreadPoolExecutor(max_workers=min(_BARS_WORKERS, max(1, total)))
        futs = {
            ex.submit(self._fetch_minute_chunk, ch, period, count, start_dt, end_dt): idx
            for idx, ch in enumerate(chunks)
        }
        try:
            for fut in as_completed(futs):
                frame = fut.result()
                done += 1
                if on_chunk_done:
                    on_chunk_done(done, total)
                if not frame.is_empty():
                    yield frame
        finally:
            for f in futs:
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)

    def get_intraday_batch(self, symbols, count: int = 300, asset_type: str = "stock") -> pl.DataFrame:
        """全量分钟修复轮: 当日 1 分钟 K (原始价, 北京墙钟 naive)。"""
        syms = self._daily_syms([str(s) for s in (symbols or [])])
        if not syms:
            return pl.DataFrame(schema=_MINUTE_SCHEMA)
        codes = [tdx for _, tdx in syms]
        today = cn_today()
        now_dt = cn_now().replace(tzinfo=None)
        day_start = datetime.combine(today, datetime.min.time())
        bar_count = max(int(count or 300), 242)
        chunks = [codes[i:i + _BARS_CHUNK] for i in range(0, len(codes), _BARS_CHUNK)]
        frames: list[pl.DataFrame] = []
        with ThreadPoolExecutor(max_workers=min(_BARS_WORKERS, max(1, len(chunks)))) as ex:
            futs = [
                ex.submit(self._fetch_minute_chunk, ch, "1m", bar_count, day_start, now_dt)
                for ch in chunks
            ]
            try:
                for fut in as_completed(futs):
                    frame = fut.result()
                    if not frame.is_empty():
                        frames.append(frame)
            except Exception:
                for f in futs:
                    f.cancel()
                raise
        if not frames:
            return pl.DataFrame(schema=_MINUTE_SCHEMA)
        return pl.concat(frames, how="vertical").filter(pl.col("datetime").dt.date() == today).unique(
            subset=["symbol", "datetime"], keep="last"
        ).sort(["symbol", "datetime"])

    # ==================================================================
    # 设置页试拉
    # ==================================================================
    @staticmethod
    def _jsonable_preview(df: pl.DataFrame, n: int = 5) -> list[dict]:
        head = df.head(n).to_dicts()
        for row in head:
            for k, v in list(row.items()):
                if isinstance(v, (date, datetime)):
                    row[k] = v.isoformat()
        return head

    def test_dataset(self, dataset: str, symbols: list[str] | None = None) -> dict:
        syms = [s for s in (symbols or [])][:3] or ["600519.SH", "000001.SZ"]
        try:
            if dataset == "daily":
                df = self.get_daily(syms, datetime.now() - timedelta(days=30), datetime.now())
            elif dataset == "adj_factor":
                df = self.get_adj_factors(syms, datetime.now() - timedelta(days=365), datetime.now())
            elif dataset == "minute":
                df = self.get_minute(syms, datetime.now() - timedelta(days=2), datetime.now())
            elif dataset == "full_minute":
                df = self.get_intraday_batch(syms)
            elif dataset == "depth5":
                rows = self.get_depth_batch(syms)
                head = [{"symbol": k, **v} for k, v in list(rows.items())[:3]]
                for row in head:
                    for k, v in list(row.items()):
                        if isinstance(v, list):
                            row[k] = [float(x) for x in v]
                return {
                    "provider": self.name, "dataset": dataset, "rows": len(head),
                    "columns": list(head[0].keys()) if head else [], "preview": head,
                }
            elif dataset == "realtime":
                rows = self.get_realtime_symbols(syms) or []
                head = rows[:5]
                if not head:
                    return {"provider": self.name, "dataset": dataset, "rows": 0,
                            "columns": [], "preview": [], "error": "未取到实时快照"}
                return {"provider": self.name, "dataset": dataset, "rows": len(rows),
                        "columns": list(head[0].keys()), "preview": head}
            else:
                return {"provider": self.name, "dataset": dataset, "rows": 0,
                        "error": f"eltdx 插件未接入 {dataset} 数据集"}
        except Exception as exc:  # noqa: BLE001
            return {"provider": self.name, "dataset": dataset, "rows": 0, "error": str(exc)}
        return {
            "provider": self.name,
            "dataset": dataset,
            "rows": df.height,
            "columns": df.columns,
            "preview": self._jsonable_preview(df),
        }
