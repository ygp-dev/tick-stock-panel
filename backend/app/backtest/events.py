"""事件因子: 区间型事件 (执行期覆盖型) 的时点接入。

与财务因子 (`fundamentals.py`) 的区别:
- 财务因子是 **点时快照 + 前向填充** (join_asof): 一个公告日之后一直沿用该期数值;
- 事件因子是 **区间命中** (interval hit): 事件只在 [生效日, 结束日] 内成立,
  区间外必须归零而不是沿用 —— 减持计划执行完毕后再挂着 "正在执行" 会直接
  污染截面排名。

数据契约 (`data/events/<dataset>/part.parquet`):
- ``symbol``       标的代码, 与行情面板同格式 (如 600519.SH)
- ``announce_date`` 公告日 (YYYY-MM-DD); 没有 ``plan_start`` 时按公告日次一交易日
  生效 (公告多在盘后发布, 保守取 T+1, 与财务因子同口径)
- ``plan_start``   执行期首日 (含当日); 有值时直接采用, 不再整体后移一天 ——
  该列自身已经表达"从哪一天起真的开始执行"(如减持预披露后 15 个交易日)
- ``plan_end``     执行期末日 (含当日); 为空表示未披露结束日 → 不产生关闭标记
- ``plan_ratio_pct`` 等数值列按因子定义取用
- ``data/events/<dataset>/meta.json`` 的 ``coverage_start`` 声明该数据集
  **从哪一天起是完整覆盖**的。早于该日期的面板一律为 null: 那时不是"没有
  减持计划", 而是"还没开始采集", 二者必须区分 (填 0 会造出假信号)。

聚合口径:
区间命中用 "差分 + 累计" 实现 —— 每个事件在生效日 +1、在结束日次日 -1,
按 (symbol, date) 累加后对面板做 join_asof 取当日累计值。复杂度 O(事件数)
而与被覆盖的面板行数无关, 百万行面板为毫秒级, 且天然支持区间重叠
(同一标的多个计划并行时累计为 2)。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

# 事件因子名 -> (数据集, 聚合方式, 取数列)
# aggregate:
#   "count"    命中事件条数, 再按 transform 转成 0/1 状态
#   "sum"      对 amount_column 求和 (区间重叠时累加)
# fill: 覆盖期内无事件时的取值; None 表示保持 null (稀疏因子, 只做过滤)
EVENT_FACTORS: dict[str, dict[str, Any]] = {
    "reduce_plan_active": {
        "dataset": "reduce_plan",
        "aggregate": "count",
        "transform": "flag",
        "fill": 0.0,
    },
    "reduce_plan_count_active": {
        "dataset": "reduce_plan",
        "aggregate": "count",
        "fill": 0.0,
    },
    # 拟减持比例: 引擎已支持按 amount_column 求和, 但公告正文里的 "占总股本 X%"
    # 与 "持股比例 X%" 用同一措辞, 正则抽取错误率高 (实测 25 份样本命中 13 份,
    # 且存在把持股比例当减持比例的假阳性), 在拿到可靠的比例来源前不注册为因子,
    # 避免产出一个恒为 0 的假因子。
    "reduce_plan_ratio_active": {
        "dataset": "reduce_plan",
        "aggregate": "sum",
        "amount_column": "plan_ratio_pct",
        "fill": 0.0,
    },
    # 解禁窗口: 每笔解禁在 part.parquet 里已展开为
    # [解禁日 - 1 个自然月, 解禁日 + 1 个自然月] 的区间, 命中即为 1。
    # 与「减持计划执行期」共用同一套区间命中逻辑, 但数据集独立, 不会互相叠加。
    "share_unlock_window_active": {
        "dataset": "share_unlock",
        "aggregate": "count",
        "transform": "flag",
        "fill": 0.0,
    },
    "share_unlock_window_count": {
        "dataset": "share_unlock",
        "aggregate": "count",
        "fill": 0.0,
    },
    # F10 风险事件 (处罚/诉讼/问询函/业绩预亏/大比例质押):
    # f10_risk_sync 把每类风险展开为 [公告日, 公告日 + 风险窗口] 的区间,
    # 区间内命中为 1, 选后审据此硬淘汰。风险窗口默认 60 个自然日 (meta 可调)。
    "f10_risk_active": {
        "dataset": "f10_risk",
        "aggregate": "count",
        "transform": "flag",
        "fill": 0.0,
    },
}

EVENT_FACTOR_NAMES = frozenset(EVENT_FACTORS)

# 事件表读取后统一的三列内部名
_START = "_start"
_END = "_end"


@dataclass(frozen=True)
class EventSnapshot:
    """一个数据集的区间事件表。

    frame 列: symbol, _start (Date), _end (Date|null), 以及各 amount 列 (Float64)。
    """

    dataset: str
    frame: pl.DataFrame
    coverage_start: Any = None  # datetime.date | None


def event_datasets() -> tuple[str, ...]:
    return tuple(sorted({str(spec["dataset"]) for spec in EVENT_FACTORS.values()}))


def _parse_date(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Utf8).str.slice(0, 10).str.to_date(strict=False)


def _read_coverage_start(root: Path, frame: pl.DataFrame) -> Any:
    meta_path = root / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        raw = meta.get("coverage_start") if isinstance(meta, dict) else None
        if raw:
            try:
                from datetime import date

                return date.fromisoformat(str(raw)[:10])
            except ValueError:
                logger.warning("事件数据集 %s 的 coverage_start 无法解析: %s", root.name, raw)
    # 没有 meta 时以最早公告日兜底: 至少不会给出早于首个事件的信号
    earliest = frame[_START].min() if _START in frame.columns else None
    return earliest


def _load_dataset(data_dir: Path, dataset: str) -> EventSnapshot | None:
    root = data_dir / "events" / dataset
    path = root / "part.parquet"
    if not path.is_file():
        return None
    try:
        raw = pl.read_parquet(path, glob=False)
    except Exception as exc:  # noqa: BLE001 — 单数据集损坏不应拖垮整个回测
        logger.warning("读取事件数据集 %s 失败: %s", dataset, exc)
        return None
    if not {"symbol", "announce_date"}.issubset(raw.columns):
        logger.warning("事件数据集 %s 缺少 symbol/announce_date, 视为无数据", dataset)
        return None

    amount_columns = sorted(
        {
            str(spec["amount_column"])
            for spec in EVENT_FACTORS.values()
            if str(spec["dataset"]) == dataset and spec.get("amount_column")
        }
    )
    present_amounts = [column for column in amount_columns if column in raw.columns]
    absent_amounts = sorted(set(amount_columns) - set(present_amounts))
    if absent_amounts:
        logger.info("事件数据集 %s 缺少取数列, 按 null 参与: %s", dataset, absent_amounts)

    keep = ["symbol", "announce_date", "plan_start", "plan_end", *present_amounts]
    keep = [column for column in keep if column in raw.columns]
    for missing, dtype in (("plan_start", pl.Utf8), ("plan_end", pl.Utf8)):
        if missing not in keep:
            raw = raw.with_columns(pl.lit(None, dtype=dtype).alias(missing))
            keep.append(missing)

    frame = (
        raw.select(keep)
        .with_columns(
            _parse_date("announce_date").alias("_announce"),
            _parse_date("plan_start").alias("_plan_start"),
            _parse_date("plan_end").alias(_END),
        )
        .with_columns(
            # 执行期首日: 有 plan_start 直接用 (该列已表达真正可执行的起点),
            # 否则按公告日次一交易日生效。
            pl.coalesce(
                pl.col("_plan_start"),
                pl.col("_announce") + pl.duration(days=1),
            ).alias(_START)
        )
        .with_columns(
            [
                pl.col(column).cast(pl.Float64, strict=False)
                for column in present_amounts
            ]
            + [
                pl.lit(None, dtype=pl.Float64).alias(column)
                for column in absent_amounts
            ]
        )
        .filter(
            pl.col("symbol").is_not_null()
            & pl.col(_START).is_not_null()
            # 结束日早于生效日是脏数据, 直接丢弃
            & (pl.col(_END).is_null() | (pl.col(_END) >= pl.col(_START)))
        )
        .select(["symbol", _START, _END, *amount_columns])
        .sort(["symbol", _START])
    )
    if frame.is_empty():
        return None
    return EventSnapshot(
        dataset=dataset,
        frame=frame,
        coverage_start=_read_coverage_start(root, frame),
    )


def load_event_snapshots(data_dir: Path | None) -> dict[str, EventSnapshot]:
    """读取全部已注册数据集的事件表; 全部缺失时返回空 dict。"""
    if data_dir is None:
        return {}
    snapshots: dict[str, EventSnapshot] = {}
    for dataset in event_datasets():
        snapshot = _load_dataset(data_dir, dataset)
        if snapshot is not None:
            snapshots[dataset] = snapshot
    return snapshots


def _running_state(
    snapshot: EventSnapshot, amount_columns: list[str], needed: set[str]
) -> tuple[pl.DataFrame, str, list[str]]:
    """把区间事件转成逐日累计状态表 (symbol, date, 前缀列...)。

    只保留事件边界日; 面板侧用 join_asof backward 取当日累计值。
    列名带数据集前缀, 多个数据集并入同一面板时不会互相覆盖。
    返回 (状态表, 计数列名, 实际取用的 amount 列名)。
    """
    frame = snapshot.frame
    prefix = f"__{snapshot.dataset}__"
    count_column = f"{prefix}count"
    amounts = [column for column in amount_columns if column in needed]
    amount_names = {column: f"{prefix}{column}" for column in amounts}
    opened = frame.select(
        pl.col("symbol"),
        pl.col(_START).alias("date"),
        pl.lit(1, dtype=pl.Int64).alias(count_column),
        *[pl.col(column).fill_null(0.0).alias(amount_names[column]) for column in amounts],
    )
    closed = (
        frame.filter(pl.col(_END).is_not_null())
        .select(
            pl.col("symbol"),
            # 结束日当天仍算"执行期内", 次日撤销
            (pl.col(_END) + pl.duration(days=1)).alias("date"),
            pl.lit(-1, dtype=pl.Int64).alias(count_column),
            *[-pl.col(column).fill_null(0.0).alias(amount_names[column]) for column in amounts],
        )
    )
    state_columns = [count_column, *amount_names.values()]
    marks = (
        pl.concat([opened, closed], how="vertical_relaxed")
        .group_by(["symbol", "date"])
        .agg([pl.col(column).sum() for column in state_columns])
        .sort(["symbol", "date"])
        # 同日多事件已在上一步合并; 这里按标的一次累计出"当日仍有效"的存量
        .with_columns([pl.col(column).cum_sum().over("symbol") for column in state_columns])
    )
    return marks, count_column, [amount_names[column] for column in amounts]


def _coverage_expr(coverage_start: Any, column: str = "date") -> pl.Expr:
    if coverage_start is None:
        return pl.lit(True)
    return pl.col(column) >= pl.lit(coverage_start, dtype=pl.Date)


def attach_event_factors(
    panel: pl.DataFrame,
    snapshots: dict[str, EventSnapshot] | None,
    names: Any,
) -> pl.DataFrame:
    """把区间型事件因子并入日频面板。

    - 无事件数据文件: 产出全 null 列, 保持面板形状;
    - 覆盖期外 (早于 coverage_start) 为 null, 覆盖期内无事件则按 fill 取值;
    - 面板必须已按 (symbol, date) 排序 (存储与挖掘路径均满足)。
    """
    requested = [str(name) for name in names if str(name) in EVENT_FACTOR_NAMES]
    missing_columns = [name for name in requested if name not in panel.columns]
    if not missing_columns:
        return panel

    if not snapshots:
        return panel.with_columns([
            pl.lit(None, dtype=pl.Float64).alias(name)
            for name in missing_columns
        ])

    by_dataset: dict[str, list[str]] = {}
    for name in missing_columns:
        by_dataset.setdefault(str(EVENT_FACTORS[name]["dataset"]), []).append(name)

    expressions: list[pl.Expr] = []
    joined = panel
    scratch_columns: list[str] = []
    for dataset, factor_names in by_dataset.items():
        snapshot = snapshots.get(dataset)
        if snapshot is None:
            expressions.extend(
                pl.lit(None, dtype=pl.Float64).alias(name) for name in factor_names
            )
            continue
        specs = [EVENT_FACTORS[name] for name in factor_names]
        amount_columns = sorted({str(spec["amount_column"]) for spec in specs if spec.get("amount_column")})
        marks, count_column, state_columns = _running_state(
            snapshot, amount_columns, set(amount_columns)
        )
        joined = joined.join_asof(
            marks.select(["symbol", "date", count_column, *state_columns]),
            left_on="date",
            right_on="date",
            by="symbol",
            strategy="backward",
            check_sortedness=False,  # 双侧均已按 (symbol, 日期) 排序
        )
        scratch_columns.extend([count_column, *state_columns])
        in_coverage = _coverage_expr(snapshot.coverage_start)
        for name, spec in zip(factor_names, specs, strict=True):
            if spec["aggregate"] == "count":
                base = pl.col(count_column).cast(pl.Float64).fill_null(0.0)
                value = (
                    (base > 0).cast(pl.Float64)
                    if spec.get("transform") == "flag"
                    else base
                )
            else:
                value = (
                    pl.col(f"__{dataset}__{spec['amount_column']}")
                    .fill_null(0.0)
                    .clip(lower_bound=0.0)
                )
            fill = spec.get("fill")
            value = value.fill_null(fill) if fill is not None else value
            expressions.append(
                pl.when(in_coverage).then(value).otherwise(None).cast(pl.Float64).alias(name)
            )

    result = joined.with_columns(expressions)
    return result.drop([column for column in scratch_columns if column in result.columns])


def build_event_matrices(
    market: Any,
    snapshots: dict[str, EventSnapshot] | None,
    names: Any,
) -> dict[str, np.ndarray]:
    """为 MarketDataMatrix 构建区间事件因子的 TxN float32 字段。

    与 attach_event_factors 同口径: 差分 + 累计, 覆盖期外为 NaN。
    """
    requested = [str(name) for name in names if str(name) in EVENT_FACTOR_NAMES]
    if not requested:
        return {}

    shape = market.shape
    result: dict[str, np.ndarray] = {}
    if not snapshots:
        for name in requested:
            result[name] = np.full(shape, np.nan, dtype=np.float32)
        return result

    asset_index = {symbol: index for index, symbol in enumerate(market.symbols)}
    label_dates = np.array(
        [str(label)[:10] for label in market.timestamp_labels], dtype="datetime64[D]"
    )

    by_dataset: dict[str, list[str]] = {}
    for name in requested:
        by_dataset.setdefault(str(EVENT_FACTORS[name]["dataset"]), []).append(name)

    for dataset, factor_names in by_dataset.items():
        snapshot = snapshots.get(dataset)
        if snapshot is None:
            for name in factor_names:
                result[name] = np.full(shape, np.nan, dtype=np.float32)
            continue
        specs = [EVENT_FACTORS[name] for name in factor_names]
        amount_columns = sorted({str(spec["amount_column"]) for spec in specs if spec.get("amount_column")})
        state = _accumulate_matrix(snapshot, asset_index, label_dates, amount_columns)
        in_coverage = _coverage_mask(snapshot.coverage_start, label_dates)
        for name, spec in zip(factor_names, specs, strict=True):
            if spec["aggregate"] == "count":
                values = state["_event_count"]
                matrix = (values > 0).astype(np.float32) if spec.get("transform") == "flag" else values
            else:
                matrix = np.clip(state[str(spec["amount_column"])], 0.0, None)
            matrix = matrix.astype(np.float32).copy()
            matrix[~in_coverage] = np.nan
            result[name] = matrix
    return result


def _coverage_mask(coverage_start: Any, label_dates: np.ndarray) -> np.ndarray:
    if coverage_start is None:
        return np.ones(label_dates.shape, dtype=bool)
    return label_dates >= np.datetime64(coverage_start, "D")


def _accumulate_matrix(
    snapshot: EventSnapshot,
    asset_index: dict[str, int],
    label_dates: np.ndarray,
    amount_columns: list[str],
) -> dict[str, np.ndarray]:
    """差分数组 + 沿时间轴累计, 得到每 (日期, 标的) 的区间命中状态。"""
    n_dates = label_dates.shape[0]
    n_assets = len(asset_index)
    buffers = {
        column: np.zeros((n_dates + 1, n_assets), dtype=np.float64)
        for column in ["_event_count", *amount_columns]
    }
    if n_dates == 0 or n_assets == 0:
        return {column: buf[:n_dates].astype(np.float32) for column, buf in buffers.items()}

    frame = snapshot.frame
    symbols = frame["symbol"].to_list()
    starts = frame[_START].to_list()
    ends = frame[_END].to_list()
    amounts = {
        column: [_finite_or_zero(v) for v in frame[column].to_list()]
        for column in amount_columns
        if column in frame.columns
    }
    open_idx: list[int] = []
    close_idx: list[int] = []
    open_asset: list[int] = []
    close_asset: list[int] = []
    open_rows: list[int] = []
    close_rows: list[int] = []
    for row, (symbol, start, end) in enumerate(zip(symbols, starts, ends, strict=True)):
        asset = asset_index.get(symbol)
        if asset is None or start is None:
            continue
        begin = int(np.searchsorted(label_dates, np.datetime64(start, "D"), side="left"))
        if begin < n_dates:
            open_idx.append(begin)
            open_asset.append(asset)
            open_rows.append(row)
        if end is None:
            continue
        stop = int(np.searchsorted(label_dates, np.datetime64(end, "D") + np.timedelta64(1, "D"), side="left"))
        if stop < n_dates:
            close_idx.append(stop)
            close_asset.append(asset)
            close_rows.append(row)

    if open_idx:
        np.add.at(buffers["_event_count"], (np.array(open_idx), np.array(open_asset)), 1.0)
        for column, values in amounts.items():
            np.add.at(
                buffers[column],
                (np.array(open_idx), np.array(open_asset)),
                np.array([values[row] for row in open_rows], dtype=np.float64),
            )
    if close_idx:
        np.add.at(buffers["_event_count"], (np.array(close_idx), np.array(close_asset)), -1.0)
        for column, values in amounts.items():
            np.add.at(
                buffers[column],
                (np.array(close_idx), np.array(close_asset)),
                -np.array([values[row] for row in close_rows], dtype=np.float64),
            )
    return {
        column: np.cumsum(buf, axis=0)[:n_dates].astype(np.float32)
        for column, buf in buffers.items()
    }


def _finite_or_zero(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return numeric if np.isfinite(numeric) else 0.0


def attach_matrix_event_fields(market: Any, data_dir: Path | None, names: Any, *, evidence=None) -> Any:
    """把区间事件因子作为 matrix fields 附加到 (frozen) MarketDataMatrix 副本。"""
    import dataclasses

    requested = [str(name) for name in names if str(name) in EVENT_FACTOR_NAMES]
    if not requested:
        return market
    snapshots = load_event_snapshots(data_dir)
    if evidence is not None:
        for snapshot in snapshots.values():
            evidence.record_frame(f"event_calendar_{snapshot.dataset}", snapshot.frame)
    extra = build_event_matrices(market, snapshots, requested)
    if not extra:
        return market
    merged = {**dict(market.fields), **extra}
    for array in extra.values():
        array.flags.writeable = False
    return dataclasses.replace(market, fields=MappingProxyType(merged))
