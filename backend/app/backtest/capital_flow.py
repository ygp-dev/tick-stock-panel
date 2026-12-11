"""资金流因子: 东财 push2his 逐只日级资金流的时点接入。

与财务因子 (join_asof 前向填充) 不同, 资金流是 **当日截面**: 每个交易日有独立一行
(symbol, date), 不存在"沿用上一期"的语义 —— 昨天的资金流不能当成今天的。因此按
(symbol, date) 精确 join, 缺失日保持 null (不填 0, 避免污染截面排名)。

数据契约 (`data/capital_flow/date=YYYY-MM-DD/part.parquet`):
- symbol, date, main_net_inflow, super_large_net_inflow, ... (单位: 元)
- 由 services/capital_flow_sync.py 采集, 覆盖式写回 (同日重跑取最新)。

因子定义 (占比在挂载时用面板当日成交额 amount 归一计算, 上游无成交额字段):
- capital_main_net_pct_latest: 主力净流入 / 当日成交额 x 100 (%), 适合截面排名;
- capital_main_net_inflow_latest: 主力净流入额 (元), 绝对值;
- capital_super_large_net_pct_latest: 超大单净额 / 当日成交额 x 100 (%)。

无数据降级: 快照缺失或成交额为 0 时产出全 null 列, 策略里自行判空回退到代理项。
"""
from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any

import polars as pl

# column: 源列 (落库); ratio: 是否用当日成交额归一成百分比
CAPITAL_FLOW_FACTORS: dict[str, dict[str, Any]] = {
    "capital_main_net_pct_latest": {"column": "main_net_inflow", "ratio": True},
    "capital_main_net_inflow_latest": {"column": "main_net_inflow", "ratio": False},
    "capital_super_large_net_pct_latest": {"column": "super_large_net_inflow", "ratio": True},
}
CAPITAL_FLOW_FACTOR_NAMES = frozenset(CAPITAL_FLOW_FACTORS)


def load_capital_flow_snapshot(data_dir: Path | None) -> pl.DataFrame | None:
    """读取全部资金流分区并纵向拼接, 返回 (symbol, date, <原始列>) 长表。

    分区数 = 交易日数 (当前约半年内累积), 读全量对内存压力小 (每交易日约 5500 行)。
    无分区或读取失败返回 None。
    """
    if data_dir is None:
        return None
    root = data_dir / "capital_flow"
    if not root.exists():
        return None
    paths = sorted(root.glob("date=*/part.parquet"))
    if not paths:
        return None
    try:
        frame = pl.read_parquet(paths)
    except Exception:  # noqa: BLE001
        return None
    if frame.is_empty():
        return None
    return frame


def attach_capital_flow_factors(
    panel: pl.DataFrame,
    snapshot: pl.DataFrame | None,
    names: Any,
) -> pl.DataFrame:
    """把资金流因子精确 join 到日频面板 (symbol + date)。

    - snapshot=None 或缺列: 产出全 null 列, 保持面板形状;
    - 面板须含 symbol/date; 已按 (symbol, date) 排序不是必须 (精确 join)。
    """
    requested = [str(n) for n in names if str(n) in CAPITAL_FLOW_FACTOR_NAMES]
    missing = [n for n in requested if n not in panel.columns]
    if not missing:
        return panel

    if snapshot is None or "symbol" not in snapshot.columns or "date" not in snapshot.columns:
        return panel.with_columns([
            pl.lit(None, dtype=pl.Float64).alias(n) for n in missing
        ])

    src_cols = sorted({CAPITAL_FLOW_FACTORS[n]["column"] for n in missing})
    avail = [c for c in src_cols if c in snapshot.columns]
    if not avail:
        return panel.with_columns([
            pl.lit(None, dtype=pl.Float64).alias(n) for n in missing
        ])

    right = snapshot.select(["symbol", "date", *avail]).unique(subset=["symbol", "date"], keep="last")
    joined = panel.join(right, on=["symbol", "date"], how="left")
    # 占比因子用面板当日成交额(amount)归一; amount 缺失或 <=0 时为 null。
    amount = pl.col("amount") if "amount" in joined.columns else pl.lit(None)
    expressions = []
    for n in missing:
        spec = CAPITAL_FLOW_FACTORS[n]
        if spec["column"] not in avail:
            expressions.append(pl.lit(None, dtype=pl.Float64).alias(n))
        elif spec.get("ratio"):
            src = pl.col(spec["column"]).cast(pl.Float64)
            expressions.append(
                pl.when(amount.is_not_null() & (amount > 0))
                .then(src / amount * 100.0)
                .otherwise(None)
                .alias(n)
            )
        else:
            expressions.append(pl.col(spec["column"]).cast(pl.Float64).alias(n))
    return joined.with_columns(expressions)
