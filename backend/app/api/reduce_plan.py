"""减持计划事件 API — 公告同步、任务状态与事件概览。

东财公告是公开数据, 不做套餐门控; 访问控制由全局密码会话中间件负责。
"""
from __future__ import annotations

import json
import logging
from datetime import date, timedelta

import polars as pl
from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/reduce-plan", tags=["reduce-plan"])

_DEFAULT_LOOKBACK_DAYS = 3 * 365


def _known_symbols(data_dir) -> set[str] | None:
    path = data_dir / "instruments" / "instruments.parquet"
    if not path.is_file():
        return None
    try:
        frame = pl.read_parquet(path, glob=False, columns=["symbol"])
    except Exception as exc:  # noqa: BLE001 — 标的表损坏时不阻断同步, 退化为不过滤
        logger.warning("读取 instruments 失败, 减持计划同步不做标的过滤: %s", exc)
        return None
    return {str(value) for value in frame["symbol"].drop_nulls().to_list()}


@router.post("/sync")
def reduce_plan_sync(request: Request, start: str | None = None, end: str | None = None):
    """同步减持计划公告到 data/events/reduce_plan。

    start/end 为 YYYY-MM-DD, 默认回看 3 年。区间越大耗时越长 (每月约 6 页公告),
    任务在后台线程跑, 进度查 /status。
    """
    from app.services import reduce_plan_sync as service

    if service.is_running():
        return {"status": "running", "job": service.status()}

    data_dir = request.app.state.repo.store.data_dir
    try:
        end_date = date.fromisoformat(end) if end else date.today()
        start_date = (
            date.fromisoformat(start) if start
            else end_date - timedelta(days=_DEFAULT_LOOKBACK_DAYS)
        )
    except ValueError as exc:
        raise HTTPException(400, f"日期格式应为 YYYY-MM-DD: {exc}") from exc
    if start_date >= end_date:
        raise HTTPException(400, "start 必须早于 end")

    snapshot = service.start_background(
        data_dir, start_date, end_date, known_symbols=_known_symbols(data_dir)
    )
    return {"status": "ok", "job": snapshot}


@router.get("/status")
def reduce_plan_status():
    """减持计划同步任务状态 (前端轮询)。"""
    from app.services import reduce_plan_sync as service

    return service.status()


@router.get("/overview")
def reduce_plan_overview(request: Request, limit: int = 20):
    """已落地的减持计划事件概览: 覆盖区间、规模、今日仍在执行的数量、最近 N 笔。"""
    from app.services.reduce_plan_sync import dataset_dir

    root = dataset_dir(request.app.state.repo.store.data_dir)
    path = root / "part.parquet"
    if not path.is_file():
        return {
            "available": False, "rows": 0, "symbols": 0, "meta": None,
            "active_today": 0, "recent": [],
        }

    meta = None
    meta_path = root / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
    try:
        frame = pl.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"读取减持计划表失败: {exc}") from exc

    today = date.today()
    active = frame.filter(
        (pl.col("plan_start") <= today) & (pl.col("plan_end") >= today)
    )
    cols = ["symbol", "announce_date", "plan_start", "plan_end", "title"]
    size = max(1, min(limit, 500))
    recent = frame.sort("announce_date", descending=True).head(size).select(cols)
    # 在执行中的明细: 按结束日升序 —— 最先到期的排在前面, 供给压力更紧迫
    active_rows = active.sort("plan_end").head(size).select(cols)

    def _serialize(df: pl.DataFrame) -> list[dict]:
        return [
            {
                **row,
                "announce_date": str(row["announce_date"]),
                "plan_start": str(row["plan_start"]),
                "plan_end": str(row["plan_end"]),
            }
            for row in df.to_dicts()
        ]

    return {
        "available": True,
        "rows": frame.height,
        "symbols": int(frame["symbol"].n_unique()) if frame.height else 0,
        "meta": meta,
        "active_today": active.height,
        "active_symbols": int(active["symbol"].n_unique()) if active.height else 0,
        "active": _serialize(active_rows),
        "recent": _serialize(recent),
    }
