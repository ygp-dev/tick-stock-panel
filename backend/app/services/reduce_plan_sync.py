"""减持计划事件同步 — 东财公告 → data/events/reduce_plan。

为什么走公告而不是结构化数据集:
  - 东财 `RPT_SHARE_HOLDER_INCREASE` 只有**已实施**的增减持记录, 其 NOTICE_DATE
    晚于变动区间 (减持结果公告是事后披露), 拿它做 "正在执行" 的实时信号等于用
    未来数据;
  - 减持**计划**没有权威结构化口径, 只能从「股东/实际控制人股份减持」类公告识别。

区间口径 (法规推导, 不解析公告正文):
  - 预披露后 15 个交易日内不得减持 → plan_start = 公告日之后的第 15 个交易日;
  - 减持计划执行期不得超过 3 个月   → plan_end   = plan_start + 3 个自然月。
  两者都是**制度上限**, 取上限意味着 "判定为执行中" 的区间偏保守: 真实执行期
  可能更短, 因此不会凭空造出超长的减持压力信号。标题明确终止/提前结束的,
  用终止公告日回填 plan_end。

存储:
  - `part.parquet`          计划行 (因子只读这张表)
  - `announcements.parquet` 全部已识别的相关公告 (审计与后续重算用)
  - `meta.json`             coverage_start / synced_at / 统计
"""
from __future__ import annotations

import bisect
import json
import logging
import os
import threading
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import httpx
import polars as pl

from app.repository import enriched_partition_dates

logger = logging.getLogger(__name__)

_LIST_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://data.eastmoney.com/",
}
_PAGE_SIZE = 100
_DATASET = "reduce_plan"
_ANNOUNCE_COLUMN = "股东/实际控制人股份减持"

# 终止优先判定 (标题含 "提前终止减持计划暨减持股份结果公告" 同时命中 结果 与 终止)
_TERMINATE_MARKERS = ("终止", "提前结束")
# 非"计划开始"类公告: 结果/进展/权益变动等
_PLAN_BLOCK_MARKERS = (
    "结果", "完毕", "届满", "进展", "过半", "完成", "实施情况",
    "权益变动", "违规", "整改", "致歉", "回购", "参股公司", "减持至", "提示性",
)
_PLAN_KEEP_MARKERS = ("预披露", "减持计划", "减持股份计划", "拟减持")

# 「出售已回购股份」同样属于减持计划, 必须在下面两道通用规则之前单独识别:
#   - 标题形如「以集中竞价方式出售已回购股份的预披露公告」, 既不含 "减持" 二字
#     (被第一道规则挡掉), 又含 "回购" (被 _PLAN_BLOCK_MARKERS 挡掉);
#   - 但东财元数据把这类公告归在「股东/实际控制人股份减持」分类下, 同花顺 /
#     Wind 的 "增减持计划" 也计入, 集中竞价卖出对二级市场的供给冲击与股东减持
#     相同, 漏采会让策略放过正在被抛售的标的 (002111 威海广泰 2026-09 即是)。
#
# 标题有三种写法, 不能用固定子串匹配 (实测后两种全漏):
#   「以集中竞价方式出售已回购股份的预披露公告」        002111 威海广泰
#   「关于回购股份采取集中竞价方式出售计划的公告」      002432 九安医疗 — 词序相反
#   「关于出售2023年已回购股份的提示性公告」            920639 晨光电缆 — 中间插年份
# 共同点是同时出现 "回购" 与 "出售"; 纯回购方案 (回购股份方案 / 回购报告书)
# 不含 "出售", 天然被排除, 因此不需要维护策略词表。
# 进展类 (首次出售 / 进展 / 结果 / 比例达到 1%) 不是新计划: 收进来会和真计划
# 叠加成两笔, 还把窗口往后拖长 1~2 个月。
_BUYBACK_PROGRESS_MARKERS = (
    "首次", "进展", "结果", "达到", "比例", "届满", "过半", "完毕", "完成", "实施情况", "变动",
)

_PLAN_WINDOW_TRADING_DAYS = 15
_PLAN_WINDOW_MONTHS = 3
# 出售已回购股份的执行期为 "公告后 15 个交易日 + 6 个月" (指引第 9 号),
# 比普通减持计划的 3 个月长一倍, 两类窗口不能共用。
_BUYBACK_WINDOW_MONTHS = 6
# 只用 45 个自然日内确实存在 15 个交易日时才信日历 (见 plan_window)
_PLAN_WINDOW_MAX_CALENDAR_DAYS = 45

_TABLE_SCHEMA = {
    "art_code": pl.Utf8,
    "symbol": pl.Utf8,
    "announce_date": pl.Date,
    "plan_start": pl.Date,
    "plan_end": pl.Date,
    "plan_ratio_pct": pl.Float64,
    "holder_name": pl.Utf8,
    "window_source": pl.Utf8,
    "title": pl.Utf8,
}

_STATE_LOCK = threading.Lock()
_STATE: dict = {
    "state": "idle",  # idle | running | succeeded | failed
    "start": None,
    "end": None,
    "months_total": 0,
    "months_done": 0,
    "announcements_seen": 0,
    "plans_found": 0,
    "terminations_found": 0,
    "rows": 0,
    "started_at": None,
    "finished_at": None,
    "message": "",
    "error": None,
}
_WORKER: threading.Thread | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def status() -> dict:
    with _STATE_LOCK:
        return dict(_STATE)


def _update(**kwargs) -> None:
    with _STATE_LOCK:
        _STATE.update(kwargs)


def is_running() -> bool:
    with _STATE_LOCK:
        return _STATE["state"] == "running"


def dataset_dir(data_dir: Path) -> Path:
    return data_dir / "events" / _DATASET


# --------------------------------------------------------------------------- #
# 公告识别
# --------------------------------------------------------------------------- #
def symbol_from_code(code: str) -> str | None:
    """6 位代码 → 带市场后缀的标的代码; 非股票 (可转债/基金) 返回 None。"""
    code = str(code).strip()
    if len(code) != 6 or not code.isdigit():
        return None
    if code.startswith(("60", "68", "90")):
        return f"{code}.SH"
    if code.startswith(("00", "30", "20")):
        return f"{code}.SZ"
    if code.startswith(("43", "83", "87", "88", "92")):
        return f"{code}.BJ"
    return None


def is_buyback_title(title: str) -> bool:
    """标题是否为「回购股份的出售」类公告 (计划与进展都算, 由调用方再分档)。"""
    text = str(title or "")
    return "回购" in text and "出售" in text


def classify_title(title: str) -> str | None:
    """标题分类: "terminate" | "plan" | None。"""
    text = str(title or "")
    if is_buyback_title(text):
        if any(marker in text for marker in _TERMINATE_MARKERS):
            return "terminate"
        if any(marker in text for marker in _BUYBACK_PROGRESS_MARKERS):
            return None
        return "plan"
    if "减持" not in text:
        return None
    if any(marker in text for marker in _TERMINATE_MARKERS):
        return "terminate"
    if any(marker in text for marker in _PLAN_BLOCK_MARKERS):
        return None
    if any(marker in text for marker in _PLAN_KEEP_MARKERS):
        return "plan"
    return None


def _month_ranges(start: date, end: date) -> list[tuple[date, date]]:
    ranges: list[tuple[date, date]] = []
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        nxt = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)
        ranges.append((max(cursor, start), min(nxt - timedelta(days=1), end)))
        cursor = nxt
    return ranges


# --------------------------------------------------------------------------- #
# 交易日历与区间推导
# --------------------------------------------------------------------------- #
def trading_calendar(data_dir: Path) -> list[date]:
    """已发布策略行情的交易日轴 (回测/因子用的同一份日历)。"""
    return enriched_partition_dates(data_dir, "stock")


def _add_months(day: date, months: int) -> date:
    month_index = day.month - 1 + months
    year = day.year + month_index // 12
    month = month_index % 12 + 1
    # 目标月没有该日 (如 1/31 + 1 月) 时退到月末
    for candidate in (31, 30, 29, 28):
        try:
            return date(year, month, min(day.day, candidate))
        except ValueError:
            continue
    return date(year, month, 1)


def plan_window(
    announce: date,
    calendar: list[date],
    months: int = _PLAN_WINDOW_MONTHS,
) -> tuple[date, date]:
    """公告日 → (执行期起, 执行期止); 起为公告后第 15 个交易日, 止为起 + months 个月。

    本地交易日历可能只覆盖最近一年 (分区会被裁剪), 因此只在**公告日之后 45 个
    自然日内**能找到 15 个交易日时才用真实日历, 否则退化为 21 个自然日
    (15 个交易日 ≈ 21 天, 含周末与常见假期)。否则老公告会落到日历末尾,
    推出一个完全错误的执行期。
    """
    start: date | None = None
    if calendar:
        left = bisect.bisect_right(calendar, announce)
        limit = announce + timedelta(days=_PLAN_WINDOW_MAX_CALENDAR_DAYS)
        right = bisect.bisect_right(calendar, limit)
        if right - left >= _PLAN_WINDOW_TRADING_DAYS:
            start = calendar[left + _PLAN_WINDOW_TRADING_DAYS - 1]
    if start is None:
        start = announce + timedelta(days=21)
    return start, _add_months(start, months)


# --------------------------------------------------------------------------- #
# 抓取
# --------------------------------------------------------------------------- #
def _fetch_month(client: httpx.Client, begin: date, end: date) -> list[dict]:
    records: list[dict] = []
    page = 1
    total_pages: int | None = None
    while True:
        params = {
            "sr": -1,
            "page_size": _PAGE_SIZE,
            "page_index": page,
            "ann_type": "A",
            "client_source": "web",
            "f_node": 7,
            "s_node": 0,
            "begin_time": begin.isoformat(),
            "end_time": end.isoformat(),
        }
        payload = None
        for attempt in range(3):
            try:
                response = client.get(_LIST_URL, params=params, headers=_HEADERS, timeout=25)
                response.raise_for_status()
                payload = response.json()
                break
            except Exception as exc:  # noqa: BLE001 — 网络抖动重试后跳过该页
                if attempt == 2:
                    logger.warning("公告列表 %s~%s 第 %s 页失败: %s", begin, end, page, exc)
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


def _extract(records: list[dict], known_symbols: set[str] | None) -> tuple[list[dict], list[dict]]:
    """公告记录 → (计划行, 终止行)。"""
    plans: list[dict] = []
    terminations: list[dict] = []
    for item in records:
        title = str(item.get("title") or "")
        kind = classify_title(title)
        if kind is None:
            continue
        categories = {
            str(column.get("column_name") or "")
            for column in (item.get("columns") or [])
        }
        if categories and _ANNOUNCE_COLUMN not in categories:
            # 分类不是「股东/实际控制人股份减持」的 (高管持股变动等) 跳过
            continue
        codes = item.get("codes") or []
        if not codes:
            continue
        # 一条公告可能同时挂可转债与正股 (如 ['123262', '300563'] 神宇股份),
        # 正股不一定排在首位, 因此逐个解析取第一个合法标的, 只看 codes[0] 会漏。
        symbol = None
        for code_entry in codes:
            symbol = symbol_from_code(str(code_entry.get("stock_code") or ""))
            if symbol is not None:
                break
        if symbol is None:
            continue
        if known_symbols is not None and symbol not in known_symbols:
            continue
        raw_date = str(item.get("notice_date") or "")[:10]
        try:
            announce = date.fromisoformat(raw_date)
        except ValueError:
            continue
        row = {
            "art_code": str(item.get("art_code") or ""),
            "symbol": symbol,
            "announce_date": announce,
            "title": title[:200],
            "event_type": kind,
        }
        (plans if kind == "plan" else terminations).append(row)
    return plans, terminations


def _build_table(
    plans: list[dict],
    terminations: list[dict],
    calendar: list[date],
) -> pl.DataFrame:
    """计划行 → 最终事件表 (含按终止公告回填的 plan_end)。"""
    rows = []
    for plan in plans:
        # 历史行 (_merge_and_write 的 previous_plans) 不带类型字段, 用标题判定,
        # 与 classify_title 的识别口径保持一致。
        is_buyback = is_buyback_title(plan.get("title"))
        start, end = plan_window(
            plan["announce_date"],
            calendar,
            _BUYBACK_WINDOW_MONTHS if is_buyback else _PLAN_WINDOW_MONTHS,
        )
        rows.append({
            "art_code": plan["art_code"],
            "symbol": plan["symbol"],
            "announce_date": plan["announce_date"],
            "plan_start": start,
            "plan_end": end,
            "plan_ratio_pct": None,
            "holder_name": None,
            "window_source": "buyback_rule" if is_buyback else "rule",
            "title": plan["title"],
        })
    if not rows:
        return pl.DataFrame(schema=_TABLE_SCHEMA)
    frame = pl.DataFrame(rows, schema_overrides=_TABLE_SCHEMA).sort(["symbol", "announce_date"])
    # 同一标的同一执行期起点只保留最早一条: "再次披露/补充公告" 是同一计划的重复披露,
    # 直接相加会把同一笔减持算成两笔。
    frame = frame.unique(subset=["symbol", "plan_start"], keep="first", maintain_order=True)

    if terminations:
        term = pl.DataFrame(terminations).select(["symbol", "announce_date"]).sort(
            ["symbol", "announce_date"]
        )
        # 终止公告日早于原定结束时, 把 plan_end 收敛到终止日: 逐个标的取该标的
        # 在公告日仍有执行期的最近一笔计划 (标题无法可靠给出计划编号, 用时间就近匹配)。
        ends = frame["plan_end"].to_list()
        starts = frame["plan_start"].to_list()
        symbols = frame["symbol"].to_list()
        for symbol, term_date in zip(term["symbol"].to_list(), term["announce_date"].to_list()):
            best = None
            for index, (row_symbol, start, end) in enumerate(zip(symbols, starts, ends, strict=True)):
                if row_symbol != symbol:
                    continue
                if start <= term_date < end and (best is None or start > starts[best]):
                    best = index
            if best is not None:
                ends[best] = term_date
        frame = frame.with_columns(pl.Series("plan_end", ends, dtype=pl.Date))

    return frame.filter(pl.col("plan_end") >= pl.col("plan_start")).sort(
        ["symbol", "announce_date"]
    )


def _write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    frame.write_parquet(tmp)
    os.replace(tmp, path)


def sync(
    data_dir: Path,
    start: date,
    end: date,
    *,
    known_symbols: set[str] | None = None,
) -> dict:
    """同步 [start, end] 区间的减持计划公告; 与已有表按 art_code 合并。"""
    calendar = trading_calendar(data_dir)
    months = _month_ranges(start, end)
    _update(
        months_total=len(months), months_done=0, announcements_seen=0,
        plans_found=0, terminations_found=0, start=start.isoformat(), end=end.isoformat(),
    )
    all_plans: list[dict] = []
    all_terms: list[dict] = []
    seen_announcements: list[dict] = []
    announcements_seen = 0
    with httpx.Client() as client:
        for index, (begin, month_end) in enumerate(months, start=1):
            records = _fetch_month(client, begin, month_end)
            announcements_seen += len(records)
            plans, terms = _extract(records, known_symbols)
            all_plans.extend(plans)
            all_terms.extend(terms)
            seen_announcements.extend(
                {
                    "art_code": row["art_code"],
                    "symbol": row["symbol"],
                    "announce_date": row["announce_date"],
                    "event_type": row["event_type"],
                    "title": row["title"],
                }
                for row in [*plans, *terms]
            )
            _update(
                months_done=index,
                announcements_seen=announcements_seen,
                plans_found=len(all_plans),
                terminations_found=len(all_terms),
                message=f"{begin} ~ {month_end}",
            )
    return _merge_and_write(data_dir, all_plans, all_terms, seen_announcements, start, end)


def _merge_and_write(
    data_dir: Path,
    plans: list[dict],
    terminations: list[dict],
    announcements: list[dict],
    start: date,
    end: date,
) -> dict:
    calendar = trading_calendar(data_dir)
    root = dataset_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    existing_path = root / "part.parquet"
    existing_announcements = root / "announcements.parquet"
    meta_path = root / "meta.json"

    # 增量: 新抓到的计划与既有表按 art_code 合并 (同 art_code 以本次为准),
    # 但只在本次区间内的行才会被替换 —— 区间外的历史行原样保留。
    previous_plans: list[dict] = []
    if existing_path.is_file():
        try:
            old = pl.read_parquet(existing_path)
            outside = old.filter(
                (pl.col("announce_date") < start) | (pl.col("announce_date") > end)
            )
            previous_plans = outside.select(
                ["art_code", "symbol", "announce_date", "title"]
            ).to_dicts()
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取既有减持计划表失败, 视为空表: %s", exc)

    merged_plans = [*previous_plans, *plans]
    # 终止公告: 本次区间内的 + 历史表里已有的 (历史终止只影响历史行, 由 _build_table 重算)
    merged_terms = list(terminations)
    if existing_announcements.is_file():
        try:
            old_terms = pl.read_parquet(existing_announcements).filter(
                (pl.col("event_type") == "terminate")
                & (pl.col("announce_date") >= start)
                & (pl.col("announce_date") <= end)
            )
            merged_terms.extend(old_terms.select(["symbol", "announce_date"]).to_dicts())
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取既有公告表失败: %s", exc)

    frame = _build_table(merged_plans, merged_terms, calendar)
    _write_parquet(frame, existing_path)

    if announcements:
        new_announcements = pl.DataFrame(announcements)
        if existing_announcements.is_file():
            try:
                old = pl.read_parquet(existing_announcements)
                merged = pl.concat([old, new_announcements], how="vertical_relaxed")
            except Exception:  # noqa: BLE001
                merged = new_announcements
        else:
            merged = new_announcements
        merged = merged.unique(subset=["art_code"], keep="last", maintain_order=True).sort(
            ["announce_date", "symbol"]
        )
        _write_parquet(merged, existing_announcements)

    previous_meta: dict = {}
    if meta_path.is_file():
        try:
            previous_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous_meta = {}
    coverage = previous_meta.get("coverage_start")
    if not coverage or start.isoformat() < coverage:
        coverage = start.isoformat()
    meta = {
        "dataset": _DATASET,
        "coverage_start": coverage,
        "coverage_end": end.isoformat(),
        "synced_at": _now(),
        "rows": frame.height,
        "symbols": int(frame["symbol"].n_unique()) if frame.height else 0,
        "window_rule": {
            "start": f"公告后第 {_PLAN_WINDOW_TRADING_DAYS} 个交易日",
            "end": f"执行期起 + {_PLAN_WINDOW_MONTHS} 个自然月",
            "buyback_end": f"出售已回购股份: 执行期起 + {_BUYBACK_WINDOW_MONTHS} 个自然月",
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def _run(data_dir: Path, start: date, end: date, known_symbols: set[str] | None) -> None:
    try:
        meta = sync(data_dir, start, end, known_symbols=known_symbols)
        _update(
            state="succeeded",
            finished_at=_now(),
            rows=meta.get("rows", 0),
            message=f"完成: {meta.get('rows', 0)} 笔计划, 覆盖自 {meta.get('coverage_start')}",
        )
    except Exception as exc:  # noqa: BLE001 — 后台线程必须兜住异常并落到状态里
        logger.exception("减持计划同步失败")
        _update(state="failed", finished_at=_now(), error=str(exc), message="同步失败")


def start_background(
    data_dir: Path,
    start: date,
    end: date,
    *,
    known_symbols: set[str] | None = None,
) -> dict:
    """启动后台同步; 已有任务在跑时直接返回当前状态 (单飞)。"""
    global _WORKER
    with _STATE_LOCK:
        if _STATE["state"] == "running":
            return dict(_STATE)
        _STATE.update(
            state="running", start=start.isoformat(), end=end.isoformat(),
            months_total=0, months_done=0, announcements_seen=0, plans_found=0,
            terminations_found=0, rows=0, started_at=_now(), finished_at=None,
            message="启动", error=None,
        )
    _WORKER = threading.Thread(
        target=_run, args=(data_dir, start, end, known_symbols),
        name="reduce-plan-sync", daemon=True,
    )
    _WORKER.start()
    return status()


# 自动调度: 每个交易日 15:55 增量刷新最近 90 天公告 (距上次成功不足 20h 跳过)。
_RP_AUTO_HOUR = 15
_RP_AUTO_MINUTE = 55
_RP_AUTO_MIN_INTERVAL = timedelta(hours=20)
_RP_AUTO_LOOKBACK_DAYS = 90
_RP_CN_TZ = timezone(timedelta(hours=8))


def _rp_known_symbols(data_dir: Path) -> set[str] | None:
    path = data_dir / "instruments" / "instruments.parquet"
    if not path.is_file():
        return None
    try:
        frame = pl.read_parquet(path, glob=False, columns=["symbol"])
        return {str(value) for value in frame["symbol"].drop_nulls().to_list()}
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取 instruments 失败, 减持自动同步不做标的过滤: %s", exc)
        return None


class ReducePlanScheduler:
    """每日自动同步最近窗口; 启动后若数据过期先补跑一次。"""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._data_dir: Path | None = None

    def start(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._stop.clear()
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="reduce-plan-auto", daemon=True)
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
            return datetime.now(UTC) - last >= _RP_AUTO_MIN_INTERVAL
        except (OSError, ValueError, TypeError):
            return True

    def _trigger_incremental(self) -> None:
        if self._data_dir is None or is_running():
            return
        today = datetime.now(_RP_CN_TZ).date()
        start_background(
            self._data_dir,
            today - timedelta(days=_RP_AUTO_LOOKBACK_DAYS),
            today,
            known_symbols=_rp_known_symbols(self._data_dir),
        )

    def _loop(self) -> None:
        if self._stop.wait(8):
            return
        try:
            if self._needs_sync():
                self._trigger_incremental()
        except Exception:  # noqa: BLE001
            logger.exception("减持计划自动补跑失败")
        while not self._stop.wait(60):
            now = datetime.now(_RP_CN_TZ)
            if now.hour == _RP_AUTO_HOUR and _RP_AUTO_MINUTE <= now.minute < _RP_AUTO_MINUTE + 10:
                try:
                    if self._needs_sync():
                        self._trigger_incremental()
                except Exception:  # noqa: BLE001
                    logger.exception("减持计划自动同步触发失败")


reduce_plan_scheduler = ReducePlanScheduler()
