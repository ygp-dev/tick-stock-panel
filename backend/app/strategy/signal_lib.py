"""策略共用实现: 信号计算 + 五维评分 + 硬过滤。

九个叶子策略 (倍量阳/放量突破/涨停 × MA25/MA120 × 3日/10日) 共用本模块,
避免评分段在多个策略文件里复制导致口径漂移。

设计约束:
- 评分区逐字节取自 ai_mxe9dolx.py 的历史实现 (362 行), 已与 ai_bk25x2.py 核对一致;
- 本模块属于框架侧信任代码, 已加入 AIStrategyGenerator._ALLOWED_IMPORT_MODULES;
- 本模块只做纯 Polars 计算, 不读文件、不访问网络、不做任何副作用。
"""
from __future__ import annotations

import polars as pl

# 三种信号类型
SIGNAL_DY = "doubled_yang"      # 倍量阳: 当日收阳且量 >= 前一日 x 倍数
SIGNAL_BK = "vol_breakout"      # 放量突破: 前收在均线下/压线, 当日收盘上穿且放量
SIGNAL_LU = "limit_up"          # 涨停: 当日收盘触及涨停 (consecutive_limit_ups > 0)


def read_params(params: dict | None) -> dict:
    """统一参数解析, 九个策略共用同一套默认值。"""
    p = params or {}
    return {
        "min_price": float(p.get("min_price", 1.0)),
        "max_price": float(p.get("max_price", 50.0)),
        "min_float_cap": float(p.get("min_float_cap", 1_000_000_000.0)),
        "max_float_cap": float(p.get("max_float_cap", 30_000_000_000.0)),
        "volume_ratio_min": float(p.get("volume_ratio_min", 2.0)),
        "ma_diff_max": max(float(p.get("ma_diff_max", p.get("ma25_max_diff", 1.0))), 0.0),
        "score_min": float(p.get("score_min", 5.5)),
        "score_top_pct": float(p.get("score_top_pct", 0.0) or 0.0),
        "use_capital_flow": float(p.get("use_capital_flow", 1.0) or 0.0) > 0.5,
    }


def prepare_base(hist: pl.DataFrame, p: dict, ma_period: int = 25) -> pl.DataFrame:
    """计算均线 / 量能基线 / 代码 / 三信号, 供评分与硬过滤使用。

    ma_period: 25 或 120。评分区固定用 _ma25 保持跨策略可比, 本函数额外算 _ma_target
    作为「收盘价在均线上方附近」的判定均线。
    """
    hist = hist.with_columns([
        pl.col("close").rolling_mean(window_size=25, min_periods=25).over("symbol").alias("_ma25"),
        pl.col("close").rolling_mean(window_size=ma_period, min_periods=ma_period).over("symbol").alias("_ma_target"),
        pl.col("volume").rolling_mean(window_size=5, min_periods=5).shift(1).over("symbol").alias("_vol_ma5"),
        pl.col("volume").shift(1).over("symbol").alias("_prev_volume"),
        pl.col("close").shift(1).over("symbol").alias("_prev_close"),
        pl.col("close").shift(5).over("symbol").alias("_close_5d"),
        pl.col("symbol").str.extract(r"(\d{6})").alias("_code"),
    ])
    hist = hist.with_columns([
        (pl.col("close") / pl.col("_ma25") - 1.0).alias("_ma25_bias"),
        (pl.col("volume") / pl.col("_vol_ma5")).alias("_vol_ratio5"),
        (pl.col("close") / pl.col("_close_5d") - 1.0).alias("_mom5"),
        pl.col("_ma25").shift(1).over("symbol").alias("_prev_ma25"),
        pl.col("_ma_target").shift(1).over("symbol").alias("_prev_ma_target"),
    ])
    ratio = p["volume_ratio_min"]
    hist = hist.with_columns([
        (
            (pl.col("close") > pl.col("open"))
            & (pl.col("_prev_volume") > 0)
            & (pl.col("volume") >= pl.col("_prev_volume") * ratio)
        ).alias("_is_doubled_yang"),
        (
            (pl.col("_prev_volume") > 0)
            & (pl.col("_prev_ma_target").is_not_null())
            & (pl.col("_prev_close") <= pl.col("_prev_ma_target"))
            & (pl.col("close") > pl.col("_ma_target"))
            & (pl.col("volume") >= pl.col("_prev_volume") * ratio)
        ).alias("_is_vol_breakout"),
        (pl.col("consecutive_limit_ups") > 0).alias("_is_limit_up"),
    ])
    return hist


def attach_signal_age(hist: pl.DataFrame, signal: str, window: int) -> tuple[pl.DataFrame, str]:
    """按信号类型计算距最近一次信号交易日数, 返回 (df, 信号列名)。

    信号列: _sig_age (距今天数, 0=当日), _sig_vol_ratio (信号当日量比), _sig_body (信号当日实体)。
    同时写一份别名 (_dy_* / _bk_* / _lu_*) 兼容前端「信号日」列。
    """
    col = {
        SIGNAL_DY: "_is_doubled_yang",
        SIGNAL_BK: "_is_vol_breakout",
        SIGNAL_LU: "_is_limit_up",
    }[signal]
    prefix = {
        SIGNAL_DY: "_dy",
        SIGNAL_BK: "_bk",
        SIGNAL_LU: "_lu",
    }[signal]
    hist = hist.with_columns(pl.col("symbol").cum_count().over("symbol").alias("_pos"))
    hist = hist.with_columns([
        (
            pl.col("_pos")
            - pl.when(pl.col(col)).then(pl.col("_pos")).otherwise(None)
            .forward_fill().over("symbol")
        ).alias("_sig_age"),
    ])
    hist = hist.with_columns([
        (pl.col("_sig_age").is_not_null() & (pl.col("_sig_age") <= window - 1)).alias("_sig_active"),
        pl.when(pl.col(col)).then(pl.col("_vol_ratio5")).otherwise(None)
          .forward_fill().over("symbol").alias("_sig_vol_ratio"),
        pl.when(pl.col(col)).then(pl.col("close") / pl.col("open") - 1.0).otherwise(None)
          .forward_fill().over("symbol").alias("_sig_body"),
    ])
    hist = hist.with_columns([
        pl.col("_sig_age").alias(f"{prefix}_age"),
        pl.col("_sig_active").alias(f"{prefix}_{window}d"),
    ])
    return hist, f"{prefix}_{window}d"




def apply_filters(hist: pl.DataFrame, p: dict, signal_col: str, ma_period: int = 25) -> pl.DataFrame:
    """共用硬过滤: 均线位置 + 信号 + 价格/市值/板块/财务/减持 + 评分阈值。"""
    min_price = p["min_price"]
    max_price = p["max_price"]
    min_float_cap = p["min_float_cap"]
    max_float_cap = p["max_float_cap"]
    ma_diff_max = p["ma_diff_max"]
    score_min = p["score_min"]
    score_top_pct = p["score_top_pct"]
    float_cap = pl.col("raw_close") * pl.col("float_shares")
    ma_col = "_ma25" if ma_period == 25 else "_ma_target"

    cond = (
        pl.col(ma_col).is_not_null()
        & (pl.col("close") > pl.col(ma_col))
        & (pl.col("close") < pl.col(ma_col) + pl.lit(ma_diff_max))
        & pl.col(signal_col)
        & (pl.col("raw_close") >= min_price)
        & (pl.col("raw_close") <= max_price)
        & pl.col("float_shares").is_not_null()
        & (float_cap >= min_float_cap)
        & (float_cap <= max_float_cap)
        & ~pl.col("symbol").str.ends_with(".BJ").fill_null(False)
        & ~pl.col("_code").str.slice(0, 2).is_in(["68", "92"]).fill_null(False)
        & ~pl.col("name").str.to_uppercase().str.contains("ST|退").fill_null(False)
        & (pl.col("revenue_yoy_latest") > 0)
        & (pl.col("net_income_yoy_latest") > 0)
        & (pl.col("deducted_net_income_yoy_latest") > 0)
        & (pl.col("deducted_net_income_latest") > 0)
        & (pl.col("operating_cash_flow_latest") > 0)
        & (pl.col("debt_ratio_latest") < 65)
        & (pl.col("reduce_plan_active").fill_null(0.0) == 0.0)
    )
    out = hist.filter(cond)
    if score_top_pct > 0:
        out = (
            out.with_columns(
                pl.col("score").rank("ordinal", descending=True).over("date").alias("_rk"),
                pl.len().over("date").alias("_n"),
            )
            .filter(pl.col("_rk") <= (pl.col("_n") * score_top_pct / 100.0).ceil().clip(lower_bound=1))
            .drop("_rk", "_n")
        )
    else:
        out = out.filter(pl.col("score") >= score_min)
    return out


def run(df: pl.DataFrame, params: dict | None, *, signal: str,
        ma_period: int = 25, window: int = 10) -> pl.DataFrame:
    """九策略统一入口。"""
    if df.is_empty() or "date" not in df.columns:
        return df
    p = read_params(params)
    hist = df.sort(["symbol", "date"])
    hist = prepare_base(hist, p, ma_period)
    hist, sig_col = attach_signal_age(hist, signal, window)
    hist = score_history(hist, p)
    return apply_filters(hist, p, sig_col, ma_period)


def score_history(hist: pl.DataFrame, p: dict) -> pl.DataFrame:
    """五维评分 (原文逐字节抽取, 与历史策略评分一致)。"""
    min_price = p["min_price"]
    max_price = p["max_price"]
    min_float_cap = p["min_float_cap"]
    max_float_cap = p["max_float_cap"]
    volume_ratio_min = p["volume_ratio_min"]
    ma_diff_max = p["ma_diff_max"]
    score_min = p["score_min"]
    score_top_pct = p["score_top_pct"]
    use_capital_flow = p["use_capital_flow"]

    # ---------------- 五维评分 (结构对齐同花顺牛叉诊股) ----------------
    # 牛叉诊股 = 技术面/资金面/消息面/行业面/基本面 五项各 0~10 加权;
    # 权重未公开, 用官方页面两例反推 (美的 7.6/5.5/6.1/3.9/7.3 -> 6.5;
    # 越秀 2.4/4.7/5.9/3.5/5.5 -> 4.3), 取 技术.30 资金.25 消息.15 行业.10 基本面.20
    # 拟合误差 <0.1。本实现无大单/DDE、无新闻资讯; 行业/概念已接扩展分类,
    # 资金/消息仍为代理项, 行业评分在扩展数据缺失时降级为相对强度代理。
    # --- 行业面/概念面评分辅助 (自包含, 不依赖外部模块) ---
    _INDUSTRY_COL = "ext_ext_hy_ths_所属同花顺行业"
    _CONCEPT_COL = "ext_ext_gn_ths_所属概念"
    _MAX_CONCEPTS = 3
    _INDUSTRY_WEIGHT = 0.6
    _CONCEPT_WEIGHT = 0.4

    def _pct_rank(ranked: pl.Expr, denom: pl.Expr) -> pl.Expr:
        return ((ranked - 1.0) / (denom - 1.0).clip(lower_bound=1.0) * 10.0)


    def _attach_sector_scores(hist: pl.DataFrame, mom_col: str = "_mom20") -> pl.DataFrame:
        """把行业/概念评分列附着到帧; 无扩展列时仅附 null 列。"""
        has_industry = _INDUSTRY_COL in hist.columns
        has_concept = _CONCEPT_COL in hist.columns
        if not has_industry and not has_concept:
            return hist.with_columns([
                pl.lit(None, dtype=pl.Float64).alias("_industry_score"),
                pl.lit(None, dtype=pl.Float64).alias("_concept_score"),
                pl.lit(None, dtype=pl.Float64).alias("_sector_composite"),
            ])

        work = hist.with_columns(pl.int_range(pl.len()).alias("_row_id"))
        work = work.with_columns([
            (
                pl.col(_INDUSTRY_COL).cast(pl.Utf8).str.strip_chars()
                if has_industry else pl.lit(None, dtype=pl.Utf8)
            ).alias("_ind_label"),
            (
                pl.col(_CONCEPT_COL).cast(pl.Utf8).str.strip_chars()
                if has_concept else pl.lit(None, dtype=pl.Utf8)
            ).alias("_con_label"),
        ])

        # ---- 行业面: 板块动量分位 + 行业内个股相对强度分位 ----
        work = work.with_columns(
            pl.col(mom_col).mean().over(["date", "_ind_label"]).alias("_ind_mom")
        )
        ind_rank = (
            work.filter(pl.col("_ind_label").is_not_null() & (pl.col("_ind_label") != ""))
            .select("date", "_ind_label", "_ind_mom")
            .unique(subset=["date", "_ind_label"], keep="first")
            .with_columns([
                pl.when(pl.col("_ind_mom").count().over("date") <= 1)
                .then(5.0)
                .otherwise(_pct_rank(
                    pl.col("_ind_mom").rank("average").over("date"),
                    pl.col("_ind_mom").count().over("date"),
                ))
                .alias("_ind_group_score"),
            ])
        )
        work = work.join(
            ind_rank.select("date", "_ind_label", "_ind_group_score"),
            on=["date", "_ind_label"], how="left", maintain_order="left",
        )
        work = work.with_columns([
            pl.when(
                pl.col("_ind_label").is_null()
                | (pl.col("_ind_label") == "")
                | (pl.col(mom_col).count().over(["date", "_ind_label"]) <= 1)
            )
            .then(5.0)
            .otherwise(
                _pct_rank(
                    pl.col(mom_col).rank("average").over(["date", "_ind_label"]),
                    pl.col(mom_col).count().over(["date", "_ind_label"]),
                )
            )
            .alias("_ind_stock_score"),
        ])
        work = work.with_columns([
            pl.when(
                pl.col("_ind_label").is_null()
                | (pl.col("_ind_label") == "")
                | pl.col("_ind_group_score").is_null()
            )
            .then(None)
            .otherwise(
                pl.col("_ind_group_score") * _INDUSTRY_WEIGHT
                + pl.col("_ind_stock_score") * _CONCEPT_WEIGHT
            )
            .alias("_industry_score"),
        ])

        # ---- 概念面: 概念分组动量, 多概念取动量最高的前 3 个 ----
        work = work.with_columns(pl.lit(None, dtype=pl.Float64).alias("_concept_score"))
        if has_concept:
            con_exp = (
                work.select([
                    "_row_id", "date", pl.col(mom_col).alias("_con_mom"),
                    pl.col("_con_label").fill_null("").str.split(";").alias("_concept"),
                ])
                .explode("_concept")
                .with_columns(pl.col("_concept").fill_null("").str.strip_chars().alias("_concept"))
                .filter(pl.col("_concept") != "")
            )
            if not con_exp.is_empty():
                con_rank = (
                    con_exp.group_by(["date", "_concept"])
                    .agg(pl.col("_con_mom").mean().alias("_con_group_mom"))
                    .with_columns([
                        pl.when(pl.col("_con_group_mom").count().over("date") <= 1)
                        .then(5.0)
                        .otherwise(
                            _pct_rank(
                                pl.col("_con_group_mom").rank("average").over("date"),
                                pl.col("_con_group_mom").count().over("date"),
                            )
                        )
                        .alias("_con_group_score"),
                    ])
                )
                con_scored = (
                    con_exp.join(con_rank, on=["date", "_concept"], how="left")
                    .filter(pl.col("_con_group_score").is_not_null())
                    .with_columns(
                        pl.col("_con_group_score")
                        .rank("average", descending=True)
                        .over("_row_id")
                        .alias("_con_rank")
                    )
                    .filter(pl.col("_con_rank") <= _MAX_CONCEPTS)
                )
                if not con_scored.is_empty():
                    stock_con = con_scored.group_by("_row_id").agg(
                        pl.col("_con_group_score").mean().alias("_concept_score")
                    )
                    work = (
                        work.drop("_concept_score")
                        .join(stock_con, on="_row_id", how="left", maintain_order="left")
                    )

        work = work.with_columns([
            pl.when(pl.col("_industry_score").is_not_null() & pl.col("_concept_score").is_not_null())
            .then(
                pl.col("_industry_score") * _INDUSTRY_WEIGHT
                + pl.col("_concept_score") * _CONCEPT_WEIGHT
            )
            .when(pl.col("_industry_score").is_not_null())
            .then(pl.col("_industry_score"))
            .when(pl.col("_concept_score").is_not_null())
            .then(pl.col("_concept_score"))
            .otherwise(None)
            .alias("_sector_composite"),
        ])
        return work.drop("_row_id")


    n_by_date = pl.len().over("date").cast(pl.Float64)

    # 60 日均线: 直接取引擎/增强面板的 ma60 (compute_indicators 在完整历史上算好)。
    # 旧实现用 rolling_mean(60, min_periods=60) 自算, 而当时历史窗口只有 40 根,
    # 永远凑不满 60 根 -> _ma60 全为空 -> 「多头排列」4 项求和遇 null 整项归零,
    # 该 3 分从上线起没有任何股票拿到过 (技术面名义 10 分、实际上限 7.0)。
    # 列缺失时 (理论上只有老面板) 才回退自算。
    if "ma60" in hist.columns:
        _ma60_expr = pl.col("ma60").cast(pl.Float64).alias("_ma60")
    else:
        _ma60_expr = (
            pl.col("close").rolling_mean(60, min_periods=60).over("symbol").alias("_ma60")
        )

    hist = hist.with_columns([
        pl.col("close").rolling_mean(5, min_periods=5).over("symbol").alias("_ma5"),
        pl.col("close").rolling_mean(10, min_periods=10).over("symbol").alias("_ma10"),
        pl.col("close").rolling_mean(20, min_periods=20).over("symbol").alias("_ma20"),
        _ma60_expr,
        pl.col("high").rolling_max(9, min_periods=9).over("symbol").alias("_hh9"),
        pl.col("low").rolling_min(9, min_periods=9).over("symbol").alias("_ll9"),
        pl.col("close").rolling_max(30, min_periods=30).over("symbol").alias("_hh30"),
        pl.col("high").rolling_max(20, min_periods=20).shift(1).over("symbol").alias("_hh20_prev"),
        pl.col("turnover_rate").rolling_mean(5, min_periods=5).over("symbol").alias("_to5"),
        pl.col("amount").rolling_mean(20, min_periods=20).over("symbol").alias("_amt20"),
        pl.col("close").shift(20).over("symbol").alias("_close_20d_ago"),
        pl.col("consecutive_limit_ups").rolling_max(20, min_periods=1).over("symbol").alias("_limup20"),
        pl.col("consecutive_limit_downs").rolling_max(5, min_periods=1).over("symbol").alias("_limdn5"),
    ])

    # KDJ (9,3,3) 与 MACD (12,26,9), 均按个股分组
    hist = hist.with_columns([
        (
            (pl.col("close") - pl.col("_ll9"))
            / (pl.col("_hh9") - pl.col("_ll9")).replace(0, None)
            * 100.0
        ).alias("_rsv"),
    ])
    hist = hist.with_columns([
        pl.col("_rsv").ewm_mean(alpha=1 / 3, adjust=False).over("symbol").alias("_kdj_k"),
    ])
    hist = hist.with_columns([
        pl.col("_kdj_k").ewm_mean(alpha=1 / 3, adjust=False).over("symbol").alias("_kdj_d"),
        pl.col("close").ewm_mean(span=12, adjust=False).over("symbol").alias("_ema12"),
        pl.col("close").ewm_mean(span=26, adjust=False).over("symbol").alias("_ema26"),
    ])
    hist = hist.with_columns([
        (pl.col("_ema12") - pl.col("_ema26")).alias("_dif"),
    ])
    hist = hist.with_columns([
        pl.col("_dif").ewm_mean(span=9, adjust=False).over("symbol").alias("_dea"),
        (pl.col("close") / pl.col("_close_20d_ago") - 1.0).alias("_mom20"),
    ])

    # --- 技术面 (0~10): 多头排列 3 + KDJ 1.5 + MACD 1.5 + 新高 1.5 + 突破 1.5 + 放量 .5 + 乖离 .5
    hist = hist.with_columns([
        (
            (pl.col("close") > pl.col("_ma5")).cast(pl.Float64).fill_null(0.0)
            + (pl.col("_ma5") > pl.col("_ma10")).cast(pl.Float64).fill_null(0.0)
            + (pl.col("_ma10") > pl.col("_ma20")).cast(pl.Float64).fill_null(0.0)
            + (pl.col("_ma20") > pl.col("_ma60")).cast(pl.Float64).fill_null(0.0)
        ).mul(0.75).alias("_t_trend"),
        (pl.col("_kdj_k") > pl.col("_kdj_d")).cast(pl.Float64).mul(1.5).alias("_t_kdj"),
        (pl.col("_dif") > pl.col("_dea")).cast(pl.Float64).mul(1.5).alias("_t_macd"),
        (pl.col("close") >= pl.col("_hh30")).cast(pl.Float64).mul(1.5).alias("_t_high"),
        (pl.col("close") > pl.col("_hh20_prev")).cast(pl.Float64).mul(1.5).alias("_t_break"),
        (
            (pl.col("_vol_ratio5").is_between(1.2, 3.0)).cast(pl.Float64) * 0.5
        ).alias("_t_vol"),
        (
            ((pl.col("close") / pl.col("_ma20") - 1.0).abs() <= 0.08).cast(pl.Float64) * 0.5
        ).alias("_t_bias"),
    ])
    hist = hist.with_columns([
        (
            pl.col("_t_trend").fill_null(0.0)
            + pl.col("_t_kdj").fill_null(0.0)
            + pl.col("_t_macd").fill_null(0.0)
            + pl.col("_t_high").fill_null(0.0)
            + pl.col("_t_break").fill_null(0.0)
            + pl.col("_t_vol").fill_null(0.0)
            + pl.col("_t_bias").fill_null(0.0)
        ).clip(0.0, 10.0).alias("_s_tech"),
    ])

    # --- 资金面 (0~10)
    # 有东财资金流快照时: 主力净占比分位 6 + 超大单净占比分位 2 + 当日量比 2。
    # 无快照(历史日期/未采集)时降级到原代理: 换手4 + 成交额2 + OBV2 + 量比2。
    # 逐行判空, 兼容「当日有数据、历史无数据」的渐进累积场景。
    hist = hist.with_columns([
        ((pl.col("close") > pl.col("close").shift(1).over("symbol")) * pl.col("volume")).alias("_obv_step"),
    ])
    hist = hist.with_columns([
        pl.col("_obv_step").rolling_sum(20, min_periods=5).over("symbol").alias("_obv20"),
        ((pl.col("_vol_ratio5").fill_null(1.0) - 1.0) / 2.0).clip(0.0, 1.0).alias("_vr_score"),
    ])
    hist = hist.with_columns([
        ((pl.col("_to5").rank("average").over("date") - 1.0) / (n_by_date - 1.0).clip(lower_bound=1.0)).alias("_p_to"),
        ((pl.col("_amt20").rank("average").over("date") - 1.0) / (n_by_date - 1.0).clip(lower_bound=1.0)).alias("_p_amt"),
        ((pl.col("_obv20").rank("average").over("date") - 1.0) / (n_by_date - 1.0).clip(lower_bound=1.0)).alias("_p_obv"),
    ])

    _cap_ok = use_capital_flow and "capital_main_net_pct_latest" in hist.columns
    if _cap_ok:
        hist = hist.with_columns([
            ((pl.col("capital_main_net_pct_latest").rank("average").over("date") - 1.0)
             / (n_by_date - 1.0).clip(lower_bound=1.0)).alias("_p_cap_main"),
            ((pl.col("capital_super_large_net_pct_latest").rank("average").over("date") - 1.0)
             / (n_by_date - 1.0).clip(lower_bound=1.0)).alias("_p_cap_super"),
        ])
        _proxy = (
            pl.col("_p_to").fill_null(0.5) * 4.0
            + pl.col("_p_amt").fill_null(0.5) * 2.0
            + pl.col("_p_obv").fill_null(0.5) * 2.0
            + pl.col("_vr_score").fill_null(0.0) * 2.0
        )
        _capital = (
            pl.col("_p_cap_main").fill_null(0.5) * 6.0
            + pl.col("_p_cap_super").fill_null(0.5) * 2.0
            + pl.col("_vr_score").fill_null(0.0) * 2.0
        )
        # 当日主力净占比有值 -> 用真实资金流; 否则降级到代理。
        _has_capital = pl.col("capital_main_net_pct_latest").is_not_null()
        hist = hist.with_columns(
            pl.when(_has_capital).then(_capital).otherwise(_proxy).clip(0.0, 10.0).alias("_s_fund")
        )
    else:
        hist = hist.with_columns([
            (
                pl.col("_p_to").fill_null(0.5) * 4.0
                + pl.col("_p_amt").fill_null(0.5) * 2.0
                + pl.col("_p_obv").fill_null(0.5) * 2.0
                + pl.col("_vr_score").fill_null(0.0) * 2.0
            ).clip(0.0, 10.0).alias("_s_fund"),
        ])

    # --- 基本面 (0~10): ROE/毛利率/营收增速/现金流含量 正向, 负债率 反向, 各占 2 分
    hist = hist.with_columns([
        ((pl.col("debt_ratio_latest").rank("average", descending=True).over("date") - 1.0)
         / (n_by_date - 1.0).clip(lower_bound=1.0)).alias("_p_debt"),
    ])
    for _col, _alias in [
        ("roe_latest", "_p_roe"),
        ("gross_margin_latest", "_p_gm"),
        ("revenue_yoy_latest", "_p_rev"),
        ("ocf_to_revenue_latest", "_p_ocf"),
    ]:
        hist = hist.with_columns([
            ((pl.col(_col).rank("average").over("date") - 1.0)
             / (n_by_date - 1.0).clip(lower_bound=1.0)).alias(_alias),
        ])
    hist = hist.with_columns([
        (
            (pl.col("_p_roe").fill_null(0.5) + pl.col("_p_gm").fill_null(0.5)
             + pl.col("_p_rev").fill_null(0.5) + pl.col("_p_ocf").fill_null(0.5)
             + pl.col("_p_debt").fill_null(0.5)) * 2.0
        ).clip(0.0, 10.0).alias("_s_fundamental"),
    ])

    # --- 行业面 (0~10): 同花顺行业/概念真实分类优先, 缺失时降级为相对强度代理
    hist = _attach_sector_scores(hist, "_mom20")
    hist = hist.with_columns([
        (pl.col("_mom20") - pl.col("_mom20").median().over("date")).alias("_rel_str"),
    ])
    hist = hist.with_columns([
        pl.col("_sector_composite").fill_null(
            (pl.col("_rel_str").rank("average").over("date") - 1.0)
            / (n_by_date - 1.0).clip(lower_bound=1.0) * 10.0
        ).alias("_s_industry"),
    ])

    # --- 消息面 (0~10): 无新闻/公告/调研数据, 用涨停与跌停事件代理, 中性 5 分起
    hist = hist.with_columns([
        (
            5.0
            + (pl.col("_limup20") >= 1).cast(pl.Float64) * 1.0
            + (pl.col("_limup20") >= 3).cast(pl.Float64) * 1.0
            - (pl.col("_limdn5") >= 1).cast(pl.Float64) * 2.0
        ).clip(0.0, 10.0).alias("_s_news"),
    ])

    # --- 统一映射到截面百分位 (0~10): 牛叉是相对诊断, 技术面 8.0 代表打败 95% 的股票 ---
    hist = hist.with_columns([
        (
            (pl.col("_s_tech").rank("average").over("date") - 1.0)
            / (n_by_date - 1.0).clip(lower_bound=1.0) * 10.0
        ).alias("_p_tech"),
        (
            (pl.col("_s_fund").rank("average").over("date") - 1.0)
            / (n_by_date - 1.0).clip(lower_bound=1.0) * 10.0
        ).alias("_p_fund"),
        (
            (pl.col("_s_fundamental").rank("average").over("date") - 1.0)
            / (n_by_date - 1.0).clip(lower_bound=1.0) * 10.0
        ).alias("_p_fundamental"),
    ])

    # --- 综合评分: 技术30 资金25 基本面20 消息15 行业10 (牛叉两例反推权重)
    hist = hist.with_columns([
        (
            pl.col("_p_tech") * 0.30
            + pl.col("_p_fund") * 0.25
            + pl.col("_p_fundamental") * 0.20
            + pl.col("_s_news") * 0.15
            + pl.col("_s_industry") * 0.10
        ).round(2).alias("score"),
    ])
    return hist
