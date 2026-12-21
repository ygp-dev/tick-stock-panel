"""研报评级因子: 东财研报点评级 (latest rating) 的无未来函数接入。

数据契约:
- 输入 data/ratings/date=YYYY-MM-DD/part.parquet (见 services/rating_sync.py),
  每行 = 一条研报: symbol, publish_date, rating_value(3买入/2增持/1中性/0减持/-1卖出),
  rating_name, org_sname, target_price, info_code;
- 时点语义 (与财务因子一致): 评级只在 **严格晚于 publish_date 的交易日** 才生效,
  发布日当天保持 null (研报多在盘后发布, 保守取 T+1), 避免未来函数;
- 同一标的同一天多篇研报时取评级码最高 (买入优先于增持), 目标价取非空最大;
- 早于 meta.json 的 coverage_start 的面板一律 null —— 那时"还没开始采集",
  不是"没有评级"; 无数据的标的/日期保持 null, 绝不填 0。

因子:
- rating_latest_value: 最新评级码 (3/2/1/0/-1), Float64;
- rating_is_buy_increase: 最新评级是否买入或增持 (码>=2) → 1.0/0.0, Float64;
  供选后审第 9 条「机构观点, 关注评级」使用。
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

logger = logging.getLogger(__name__)

RATING_FACTORS: dict[str, dict[str, Any]] = {
    "rating_latest_value": {"source": "rating_value"},
    "rating_is_buy_increase": {"source": "rating_value", "buy_threshold": 2},
}
RATING_FACTOR_NAMES = frozenset(RATING_FACTORS)

_BUY_CODES = {"3", "2"}  # 买入 / 增持

# screener 每请求 / monitor 每轮评估都会读评级快照; 以分区与 meta 的
# (mtime_ns, size) 指纹做缓存, 文件未变化时免全量 read_parquet。
_SNAPSHOT_CACHE: dict[str, tuple[tuple, pl.DataFrame | None, str | None]] = {}
_SNAPSHOT_CACHE_LOCK = threading.Lock()
_SNAPSHOT_CACHE_MAX = 8


def _snapshot_signature(paths: list[Path], meta: Path) -> tuple:
    parts: list[tuple] = []
    try:
        st = meta.stat()
        parts.append(("meta", st.st_mtime_ns, st.st_size))
    except OSError:
        parts.append(("meta", None, None))
    for p in paths:
        try:
            st = p.stat()
            parts.append((p.parent.name, st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append((p.parent.name, None, None))
    return tuple(parts)


def load_rating_snapshot(data_dir: Path | None) -> tuple[pl.DataFrame | None, str | None]:
    """读取研报评级长表, 返回 (snapshot, coverage_start)。

    snapshot 列: symbol, _announce(Date), rating_value(Utf8), rating_name, target_price。
    文件缺失/无有效行返回 (None, None)。按文件指纹做短缓存, 写入新分区后自动失效。
    """
    if data_dir is None:
        return None, None
    root = data_dir / "ratings"
    paths = sorted(root.glob("date=*/part.parquet")) if root.exists() else []
    meta = root / "meta.json"
    signature = _snapshot_signature(paths, meta)
    cache_key = str(root.resolve())
    with _SNAPSHOT_CACHE_LOCK:
        hit = _SNAPSHOT_CACHE.get(cache_key)
        if hit is not None and hit[0] == signature:
            return hit[1], hit[2]

    coverage: str | None = None
    frame: pl.DataFrame | None = None
    if meta.exists():
        try:
            coverage = json.loads(meta.read_text(encoding="utf-8")).get("coverage_start")
        except (OSError, ValueError):
            coverage = None
    if paths:
        try:
            raw = pl.read_parquet(paths)
        except Exception as exc:  # noqa: BLE001
            logger.warning("load rating snapshot failed: %s", exc)
            raw = None
        if (
            raw is not None
            and not raw.is_empty()
            and "symbol" in raw.columns
            and "publish_date" in raw.columns
        ):
            # publish_date 归一为 Date; 非法日期剔除
            normalized = raw.with_columns(
                pl.col("publish_date").cast(pl.Utf8).str.to_date(strict=False).alias("_announce")
            ).drop_nulls(["symbol", "_announce"])
            if not normalized.is_empty():
                # 同标的同日多篇: 取评级码最高(买入>增持>中性...), 目标价取最大
                keep = [
                    c for c in ("rating_value", "rating_name", "org_sname", "target_price", "info_code")
                    if c in normalized.columns
                ]
                frame = (
                    normalized.sort(["symbol", "_announce", "rating_value"], descending=[False, False, True])
                    .unique(subset=["symbol", "_announce"], keep="first")
                    .select(["symbol", "_announce", *keep])
                )
    with _SNAPSHOT_CACHE_LOCK:
        if len(_SNAPSHOT_CACHE) >= _SNAPSHOT_CACHE_MAX:
            _SNAPSHOT_CACHE.clear()
        _SNAPSHOT_CACHE[cache_key] = (signature, frame, coverage)
    return frame, coverage


def attach_rating_factors(
    panel: pl.DataFrame,
    snapshot: pl.DataFrame | None,
    names: Any,
    coverage_start: str | None = None,
) -> pl.DataFrame:
    """把评级因子以 join_asof(T+1 生效) 挂到日频面板。

    - snapshot=None / 缺列: 产出全 null 列;
    - coverage_start 之前的日期强制 null (未采集期, 不是无评级);
    - 已存在的列不覆盖。
    """
    requested = [str(n) for n in names if str(n) in RATING_FACTOR_NAMES]
    missing = [n for n in requested if n not in panel.columns]
    if not missing:
        return panel

    null_exprs = [pl.lit(None, dtype=pl.Float64).alias(n) for n in missing]
    if snapshot is None or "symbol" not in snapshot.columns or "_announce" not in snapshot.columns:
        return panel.with_columns(null_exprs)

    right = snapshot.select(["symbol", "_announce", "rating_value"]).with_columns(
        pl.col("_announce").cast(pl.Date)
    )
    if "date" not in panel.columns:
        return panel.with_columns(null_exprs)

    base = panel.with_columns(pl.col("date").cast(pl.Date).alias("_rating_date"))
    # 严格晚于公告日才生效: asof 允许 equal 时把 publish_date 当日也算进来,
    # 因此把右表公告日 +1 天, 再用 asof(strategy="backward") 取 <= 当日的最新一条。
    right = right.with_columns(
        (pl.col("_announce") + pl.duration(days=1)).alias("_effective")
    ).drop("_announce")

    joined = base.join_asof(
        right.sort("_effective"),
        left_on="_rating_date",
        right_on="_effective",
        by="symbol",
        strategy="backward",
    ).drop("_effective")

    cov = None
    if coverage_start:
        try:
            cov = pl.lit(date.fromisoformat(coverage_start))
        except ValueError:
            cov = None

    expressions: list[pl.Expr] = []
    for n in missing:
        spec = RATING_FACTORS[n]
        val = pl.col("rating_value").cast(pl.Int32, strict=False)
        if spec.get("buy_threshold") is not None:
            expr = pl.when(val.is_not_null()).then((val >= int(spec["buy_threshold"])).cast(pl.Float64)).otherwise(None)
        else:
            expr = val.cast(pl.Float64)
        # 未采集期 → null
        if cov is not None:
            expr = pl.when(pl.col("_rating_date") >= cov).then(expr).otherwise(None)
        expressions.append(expr.alias(n))

    return joined.with_columns(expressions).drop("_rating_date")
