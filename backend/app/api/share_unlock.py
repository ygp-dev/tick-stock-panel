"""限售股解禁日历 API — 同步、状态与命中概览。

东财公开数据中心, 不做套餐门控; 访问控制由全局密码会话中间件负责。
"""
from __future__ import annotations

import json
from datetime import date

import polars as pl
from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/share-unlock", tags=["share-unlock"])


@router.post("/sync")
def share_unlock_sync(
    request: Request,
    start: str | None = None,
    end: str | None = None,
    min_ratio: float = 0.0,
):
    """同步解禁日历并重建命中区间表。

    start/end 为 YYYY-MM-DD, 默认最近 3 年 + 未来 18 个月 (全量覆盖式)。
    min_ratio 为占流通股本比例下限, 0 = 收录全部解禁, 0.01 = 只保留 >=1% 的大额解禁。
    后台线程执行, 进度查 /status。
    """
    from app.services.share_unlock_sync import share_unlock_scheduler

    try:
        start_date = date.fromisoformat(start) if start else None
        end_date = date.fromisoformat(end) if end else None
    except ValueError as exc:
        raise HTTPException(400, f"日期格式应为 YYYY-MM-DD: {exc}") from exc
    if not 0.0 <= min_ratio <= 1.0:
        raise HTTPException(400, "min_ratio 应在 0 ~ 1 之间")

    data_dir = request.app.state.repo.store.data_dir
    share_unlock_scheduler.start(data_dir)
    return share_unlock_scheduler.trigger_async(
        start=start_date, end=end_date, min_ratio=min_ratio
    )


@router.get("/status")
def share_unlock_status():
    from app.services.share_unlock_sync import share_unlock_scheduler

    return share_unlock_scheduler.status()


@router.get("/overview")
def share_unlock_overview(request: Request, limit: int = 20):
    """已落地的解禁日历概览: 覆盖区间、当前命中股票数、最近 N 笔解禁。"""
    from app.services.share_unlock_sync import dataset_dir

    root = dataset_dir(request.app.state.repo.store.data_dir)
    path = root / "part.parquet"
    if not path.is_file():
        return {"available": False, "rows": 0, "symbols": 0, "meta": None, "active_today": 0}

    meta = None
    meta_path = root / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
    try:
        frame = pl.read_parquet(path, glob=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"读取解禁日历失败: {exc}") from exc

    today = date.today()
    active = frame.filter(
        (pl.col("plan_start") <= today) & (pl.col("plan_end") >= today)
    )
    size = max(1, min(limit, 500))
    cols = ["symbol", "security_name", "free_date", "plan_start", "plan_end", "free_ratio_pct"]
    recent = (
        frame.sort("free_date", descending=True).head(size).select(cols)
    )
    upcoming = (
        frame.filter(pl.col("free_date") >= today)
        .sort("free_date").head(size).select(cols)
    )

    def _serialize(df: pl.DataFrame) -> list[dict]:
        return [
            {key: (str(value) if key.endswith("date") or key.startswith("plan_") else value)
             for key, value in row.items()}
            for row in df.to_dicts()
        ]

    return {
        "available": True,
        "rows": frame.height,
        "symbols": int(frame["symbol"].n_unique()) if frame.height else 0,
        "meta": meta,
        "active_today": int(active["symbol"].n_unique()) if active.height else 0,
        "active_rows": active.height,
        "recent": _serialize(recent),
        "upcoming": _serialize(upcoming),
    }
