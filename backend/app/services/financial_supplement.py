"""财务指标补充回填 — 用东财 F10 补全 metrics 表的历史期与缺失列。

与 financial_sync 的分工:
  - financial_sync 走「当前选中的财务源」(fuyao / TickFlow / 东财), 语义是该源的
    权威快照, 由用户在设置页切换;
  - 本模块是**补充通道**, 固定使用东财 F10, 与选中的源无关, 只写 metrics 一张表,
    通过 _merge_report_history 并集合并 —— 新增列(扣非净利润/扣非同比/经营现金流
    净额)由东财提供, 三表科目明细仍归 fuyao/TickFlow, 互不覆盖。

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


def start_backfill(
    data_dir: Path,
    *,
    latest_only: bool = False,
    scope: str = "all",
    symbols: list[str] | None = None,
    workers: int | None = None,
) -> dict:
    """启动后台回填线程, 立即返回状态快照。

    latest_only=True 只补最新一期 (日常刷新, 数分钟);
    False 回填最近 50 期 (首次建库, 全市场约 6-10 分钟)。
    scope: all=全市场 / missing=仅本地 metrics 里没有的标的。
    """
    global _WORKER
    with _STATE_LOCK:
        if _STATE["state"] == "running":
            return dict(_STATE)
    targets = symbols or _instruments_symbols(data_dir)
    if not targets:
        return {"state": "failed", "error": "本地 instruments 为空, 请先同步标的列表"}
    if scope == "missing":
        existing = get_financial_df(data_dir, "metrics")
        if not existing.is_empty() and "symbol" in existing.columns:
            known = set(existing["symbol"].drop_nulls().to_list())
            targets = [s for s in targets if s not in known]
        if not targets:
            return {"state": "failed", "error": "所有标的均已有 metrics 记录, 无需补全"}
    _update(
        state="running",
        scope=scope,
        latest_only=latest_only,
        total=len(targets),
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
        args=(data_dir, targets, latest_only, workers),
        name="fin-supplement",
        daemon=True,
    )
    _WORKER.start()
    return status()


def backfill_sync(
    data_dir: Path,
    *,
    latest_only: bool = False,
    symbols: list[str] | None = None,
    workers: int | None = None,
) -> dict:
    """同步执行回填 (CLI / 测试用, 不经过后台线程与状态机)。"""
    targets = symbols or _instruments_symbols(data_dir)
    return _backfill(data_dir, targets, latest_only=latest_only, workers=workers, report=None)


def _run(
    data_dir: Path,
    targets: list[str],
    latest_only: bool,
    workers: int | None,
) -> None:
    try:
        result = _backfill(
            data_dir,
            targets,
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
    latest_only: bool,
    workers: int | None,
    report,
) -> dict:
    from app.plugins.eastmoney.provider import EastmoneyProvider

    provider = EastmoneyProvider(workers=workers)
    frames: list[pl.DataFrame] = []
    done = 0
    with_data = 0
    rows_fetched = 0
    try:
        for start in range(0, len(targets), _BATCH):
            chunk = targets[start : start + _BATCH]
            try:
                frame = provider.get_financials("metrics", chunk, latest_only=latest_only)
            except Exception as exc:  # noqa: BLE001 — 单批失败不放弃整轮
                logger.warning("东财回填批次失败 %s..: %s", chunk[0], exc)
                frame = pl.DataFrame()
            if not frame.is_empty():
                frames.append(frame)
                rows_fetched += frame.height
                with_data += frame["symbol"].n_unique()
            done += len(chunk)
            if report is not None:
                report(
                    done=done,
                    symbols_with_data=with_data,
                    rows_fetched=rows_fetched,
                    message=f"已拉取 {done}/{len(targets)} 只, {rows_fetched} 行",
                )
    finally:
        provider.close()

    if not frames:
        logger.warning("东财回填未取得任何数据")
        return {"done": done, "symbols_with_data": with_data, "rows_fetched": 0, "rows_written": 0}

    fresh = pl.concat(frames, how="diagonal_relaxed")
    existing = get_financial_df(data_dir, "metrics")
    # 顺序 (existing, fresh): 同一报告期同一列, 东财值覆盖旧值 —— 保证历史序列
    # 单一口径, 避免"早年东财、最新 fuyao"在增长率上出现跳变。
    merged = _merge_report_history(existing, fresh) if not existing.is_empty() else fresh
    written = _write_table("metrics", merged, data_dir)

    try:
        from app.services import preferences

        preferences.set_financial_sync_time("metrics", _now())
    except Exception:  # noqa: BLE001 — 同步时间只是 UI 展示, 失败不影响数据
        logger.debug("写入 financial_sync_times 失败", exc_info=True)

    logger.info(
        "东财财务补充完成: 标的 %d/%d, 拉取 %d 行, 合并后落盘 %d 行 (含历史期)",
        with_data, len(targets), rows_fetched, written,
    )
    return {
        "done": done,
        "symbols_with_data": with_data,
        "rows_fetched": rows_fetched,
        "rows_written": written,
    }
