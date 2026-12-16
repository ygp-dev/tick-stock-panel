"""财务数据补充回填 — 用东财 F10 补全五张财务表的历史期与缺失列。

与 financial_sync 的分工:
  - financial_sync 走「当前选中的财务源」(fuyao / TickFlow / 东财), 语义是该源的
    权威快照, 由用户在设置页切换;
  - 本模块是**补充通道**, 固定使用东财 F10, 与选中的源无关, 写 metrics / income /
    balance_sheet / cash_flow / shares 五张表, 通过 _merge_report_history 并集
    合并 —— 东财提供扣非净利润、扣非同比、经营现金流净额、科目级三表, 与
    fuyao/TickFlow 已有列互不覆盖。

为什么必须单独有这条通道:
  - fuyao 指标接口是"单股单期", 只能拿最新一期, 历史要靠长期累积;
  - 东财 F10 单标的单请求可拿 50 期(≈12.5 年), 全市场一轮即可把回测区间补齐,
    使财务因子在 2021 年起的任一日都点时有值 (当前 enriched 数据从 2021-09 起)。
"""
from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from app.services.financial_sync import (
    _merge_report_history,
    _write_table,
    get_financial_df,
)

logger = logging.getLogger(__name__)

# 每批标的数: 兼顾进度粒度与内存峰值 (单批 120 x 50 期 ≈ 6000 行)
_BATCH = 120

_STATE_LOCK = threading.Lock()
_STATE: dict = {
    "state": "idle",  # idle | running | succeeded | failed
    "scope": "",
    "tables": [],
    "current_table": "",
    "tables_done": 0,
    "tables_total": 0,
    "latest_only": False,
    "total": 0,
    "done": 0,
    "symbols_with_data": 0,
    "rows_fetched": 0,
    "rows_written": 0,
    "started_at": None,
    "finished_at": None,
    "message": "",
    "error": None,
}
_WORKER: threading.Thread | None = None

# 支持回填的表 (与 provider._TABLE_SPECS 一致, 未登记的表会被 provider 忽略)
SUPPORTED_TABLES: tuple[str, ...] = ("metrics", "income", "balance_sheet", "cash_flow", "shares")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def status() -> dict:
    """当前回填任务状态快照 (供 API 轮询)。"""
    with _STATE_LOCK:
        return dict(_STATE)


def _update(**kwargs) -> None:
    with _STATE_LOCK:
        _STATE.update(kwargs)


def _instruments_symbols(data_dir: Path) -> list[str]:
    path = data_dir / "instruments" / "instruments.parquet"
    if not path.exists():
        return []
    try:
        frame = pl.read_parquet(path, glob=False, columns=["symbol"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取 instruments 失败: %s", exc)
        return []
    return [str(s) for s in frame["symbol"].drop_nulls().unique().sort().to_list()]


def is_running() -> bool:
    with _STATE_LOCK:
        return _STATE["state"] == "running"


def _normalize_tables(tables: list[str] | None) -> list[str]:
    """过滤未支持的表名, 保持调用方顺序; 空则回退 metrics。"""
    if not tables:
        return ["metrics"]
    out: list[str] = []
    for name in tables:
        key = str(name or "").strip()
        if key in SUPPORTED_TABLES and key not in out:
            out.append(key)
    return out or ["metrics"]


def start_backfill(
    data_dir: Path,
    *,
    tables: list[str] | None = None,
    latest_only: bool = False,
    scope: str = "all",
    symbols: list[str] | None = None,
    workers: int | None = None,
) -> dict:
    """启动后台回填线程, 立即返回状态快照。

    tables: 要回填的表 (metrics/income/balance_sheet/cash_flow/shares), 默认 metrics。
    latest_only=True 只补最新一期 (日常刷新, 数分钟);
    False 回填最近 50 期 (首次建库, 单表全市场约 6-10 分钟, 五表约半小时)。
    scope: all=全市场 / missing=仅本地该表里没有的标的。
    """
    global _WORKER
    target_tables = _normalize_tables(tables)
    with _STATE_LOCK:
        if _STATE["state"] == "running":
            return dict(_STATE)
    targets = symbols or _instruments_symbols(data_dir)
    if not targets:
        return {"state": "failed", "error": "本地 instruments 为空, 请先同步标的列表"}
    if scope == "missing":
        # 多表时以「所有目标表都无记录」为准: 只缺其中一张表的标的仍应补
        covered: set[str] | None = None
        for table in target_tables:
            existing = get_financial_df(data_dir, table)
            if existing.is_empty() or "symbol" not in existing.columns:
                covered = None
                break
            known = set(existing["symbol"].drop_nulls().to_list())
            covered = known if covered is None else (covered & known)
        if covered is not None:
            targets = [s for s in targets if s not in covered]
        if not targets:
            return {"state": "failed", "error": "所有标的均已有记录, 无需补全"}
    _update(
        state="running",
        scope=scope,
        tables=target_tables,
        current_table=target_tables[0],
        tables_done=0,
        tables_total=len(target_tables),
        latest_only=latest_only,
        total=len(targets) * len(target_tables),
        done=0,
        symbols_with_data=0,
        rows_fetched=0,
        rows_written=0,
        started_at=_now(),
        finished_at=None,
        message="准备中",
        error=None,
    )
    _WORKER = threading.Thread(
        target=_run,
        args=(data_dir, targets, target_tables, latest_only, workers),
        name="fin-supplement",
        daemon=True,
    )
    _WORKER.start()
    return status()


def backfill_sync(
    data_dir: Path,
    *,
    tables: list[str] | None = None,
    latest_only: bool = False,
    symbols: list[str] | None = None,
    workers: int | None = None,
) -> dict:
    """同步执行回填 (CLI / 测试用, 不经过后台线程与状态机)。"""
    targets = symbols or _instruments_symbols(data_dir)
    return _backfill(
        data_dir,
        targets,
        tables=_normalize_tables(tables),
        latest_only=latest_only,
        workers=workers,
        report=None,
    )


def _run(
    data_dir: Path,
    targets: list[str],
    tables: list[str],
    latest_only: bool,
    workers: int | None,
) -> None:
    try:
        result = _backfill(
            data_dir,
            targets,
            tables=tables,
            latest_only=latest_only,
            workers=workers,
            report=_update,
        )
    except Exception as exc:  # noqa: BLE001 — 线程边界必须兜住, 否则状态永远 running
        logger.exception("财务补充回填失败")
        _update(state="failed", error=str(exc), finished_at=_now(), message="失败")
        return
    _update(
        state="succeeded",
        finished_at=_now(),
        message=f"完成: 写入 {result['rows_written']} 行",
        **{k: result[k] for k in ("done", "symbols_with_data", "rows_fetched", "rows_written")},
    )


def _backfill(
    data_dir: Path,
    targets: list[str],
    *,
    tables: list[str],
    latest_only: bool,
    workers: int | None,
    report,
) -> dict:
    """逐表回填: 每张表独立拉取 → 与已有数据并集合并 → 落盘。

    表间不共享内存帧, 单表中途失败不影响其他表 (失败表保留原有数据)。
    """
    from app.plugins.eastmoney.provider import EastmoneyProvider

    provider = EastmoneyProvider(workers=workers)
    total = len(targets) * len(tables)
    done = 0
    with_data_total = 0
    fetched_total = 0
    written_total = 0
    try:
        for index, table in enumerate(tables):
            frames: list[pl.DataFrame] = []
            table_done = 0
            table_with_data = 0
            table_fetched = 0
            if report is not None:
                report(current_table=table, message=f"{table}: 准备拉取 {len(targets)} 只")
            for start in range(0, len(targets), _BATCH):
                chunk = targets[start : start + _BATCH]
                try:
                    frame = provider.get_financials(table, chunk, latest_only=latest_only)
                except Exception as exc:  # noqa: BLE001 — 单批失败不放弃整轮
                    logger.warning("东财 %s 回填批次失败 %s..: %s", table, chunk[0], exc)
                    frame = pl.DataFrame()
                if not frame.is_empty():
                    frames.append(frame)
                    table_fetched += frame.height
                    table_with_data += frame["symbol"].n_unique()
                table_done += len(chunk)
                done += len(chunk)
                if report is not None:
                    report(
                        done=done,
                        symbols_with_data=with_data_total + table_with_data,
                        rows_fetched=fetched_total + table_fetched,
                        message=f"{table}: 已拉取 {table_done}/{len(targets)} 只, "
                        f"{table_fetched} 行",
                    )

            if not frames:
                logger.warning("东财 %s 未取得任何数据, 保留原有数据", table)
                if report is not None:
                    report(tables_done=index + 1, current_table=table)
                continue

            fresh = pl.concat(frames, how="diagonal_relaxed")
            existing = get_financial_df(data_dir, table)
            # 顺序 (existing, fresh): 同一报告期同一列, 东财值覆盖旧值 —— 保证历史
            # 序列单一口径, 避免"早年东财、最新 fuyao"在增长率上出现跳变。
            merged = _merge_report_history(existing, fresh) if not existing.is_empty() else fresh
            written = _write_table(table, merged, data_dir)
            written_total += written
            with_data_total += table_with_data
            fetched_total += table_fetched
            logger.info(
                "东财 %s 回填完成: 标的 %d/%d, 拉取 %d 行, 合并后落盘 %d 行",
                table, table_with_data, len(targets), table_fetched, written,
            )
            try:
                from app.services import preferences

                preferences.set_financial_sync_time(table, _now())
            except Exception:  # noqa: BLE001 — 同步时间只是 UI 展示, 失败不影响数据
                logger.debug("写入 financial_sync_times 失败", exc_info=True)
            if report is not None:
                report(tables_done=index + 1, current_table=table)
    finally:
        provider.close()

    if written_total == 0:
        logger.warning("东财回填未取得任何数据")

    logger.info(
        "东财财务补充完成: %d 张表, 标的 %d, 拉取 %d 行, 落盘 %d 行",
        len(tables), with_data_total, fetched_total, written_total,
    )
    return {
        "done": done,
        "symbols_with_data": with_data_total,
        "rows_fetched": fetched_total,
        "rows_written": written_total,
    }
