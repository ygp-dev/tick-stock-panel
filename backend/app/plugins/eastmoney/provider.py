"""东财 F10 财务指标 provider — 方法签名对齐 custom.GenericHTTPProvider。

插件被 loader 扫描注册后, financial_sync 无需改动即可把东财选为财务源。

为什么需要这个源 (2026-12 实测对比):
  - fuyao 利润表只有 net_profit / parent_holder_net_profit, **没有扣非净利润**;
    指标接口是"单股单期", 只能拉到最新一期, 无法回填历史 → metrics 表历史上
    永远只有同步之后的几期, 回测到早年财务因子全是 null。
  - 东财 F10 单标的可一次拿 50 期 (≈12.5 年), 且直接带扣非绝对值/扣非同比/
    经营现金流净额/资产负债率, 有公告日 (NOTICE_DATE) 可喂点时门控。

字段口径 (全部来自实测值, 不凭字段名推断):
  - 金额列均为**元** (TOTALOPERATEREVE 1332.8 亿 = 133283652508.95)
  - 比率列中 ZCFZL / ROEJQ / ZZCJLL / XSJLL / XSMLL / *_TZ 为**百分数** (11.90 表示 11.90%)
  - JYXJLYYSR 为**小数** (0.64 表示经营现金流/营收 64%), 与上组不同, 勿混
  - REPORT_DATE 为报告期末, NOTICE_DATE 为公告日, 均含 " 00:00:00" 需截日期
  - 财报是**年初至今累计**口径 (Q3 的现金流是 1-9 月合计), 不做单季差分
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Mapping

import polars as pl

from app.plugins.eastmoney.client import (
    MAX_PAGE_SIZE,
    EastmoneyClient,
    EastmoneyConfig,
    EastmoneyError,
    symbol_to_secucode,
)

logger = logging.getLogger(__name__)

_DATASETS = ("financial",)

# 单标的回填的历史期数上限 (50 期 = 12.5 年, 也是接口单页上限)
_HISTORY_PERIODS = MAX_PAGE_SIZE
# 并发数: 实测单请求 ~0.2s, 4 并发下整体只有 ~2.4 只/秒 (服务端 QPS 限制),
# 调到 8 能明显提速; 再高容易触发东财风控, 用 TSP_EM_WORKERS 可覆盖
_DEFAULT_WORKERS = 8
_DEFAULT_INTERVAL = 0.15

# 东财原始字段 → 本项目 canonical 列名 (与 fuyao/TickFlow 对齐, 便于并集合并)
_FIELD_MAP: dict[str, str] = {
    "TOTALOPERATEREVE": "revenue",
    "TOTALOPERATEREVETZ": "revenue_yoy",
    "PARENTNETPROFIT": "net_income_attributable",
    "PARENTNETPROFITTZ": "net_income_yoy",
    "KCFJCXSYJLR": "deducted_net_income",
    "KCFJCXSYJLRTZ": "deducted_net_income_yoy",
    "NETCASH_OPERATE_PK": "net_operating_cash_flow",
    "JYXJLYYSR": "operating_cash_to_revenue",
    "ZCFZL": "debt_to_asset_ratio",
    "ROEJQ": "roe",
    "ZZCJLL": "roa",
    "ROIC": "roic",
    "XSJLL": "net_margin",
    "XSMLL": "gross_margin",
    "EPSJB": "eps_basic",
    "BPS": "bps",
    "CHZZL": "inventory_turnover",
    "TOTAL_ASSETS_PK": "total_assets",
    "TOTAL_EQUITY_PK": "total_equity",
    "LIABILITY": "total_liabilities",
    "TOTAL_SHARE": "total_share",
}

_REPORT_TYPE_LABEL = {
    "一季报": "Q1",
    "中报": "H1",
    "三季报": "Q3",
    "年报": "A",
}

# 与 client._REPORT_NAME 保持一致 (主指标表), 这里显式写死是为了让 spec 表自洽
_MAIN_REPORT_NAME = "RPT_F10_FINANCE_MAINFINADATA"

# 报表列白名单: 只取本项目 canonical 列覆盖到的科目。三张报表原始列数分别为
# 203 / 319 / 254, 全量返回会让单标的 50 期的响应体膨胀 4-6 倍。
_ID_COLUMNS: tuple[str, ...] = ("SECUCODE", "REPORT_DATE", "REPORT_TYPE", "NOTICE_DATE")

# 利润表 (RPT_F10_FINANCE_GINCOME)。revenue 取「营业总收入」而非「营业收入」:
# 与 metrics 的 TOTALOPERATEREVE 同口径, 避免同一标的在两张表里营收对不上。
_INCOME_FIELD_MAP: dict[str, str] = {
    "TOTAL_OPERATE_INCOME": "revenue",
    "OPERATE_INCOME": "operating_income",
    "OPERATE_COST": "operating_cost",
    "OPERATE_PROFIT": "operating_profit",
    "SALE_EXPENSE": "selling_expense",
    "MANAGE_EXPENSE": "admin_expense",
    "RESEARCH_EXPENSE": "rd_expense",
    "FINANCE_EXPENSE": "financial_expense",
    "NONBUSINESS_INCOME": "non_operating_income",
    "NONBUSINESS_EXPENSE": "non_operating_expense",
    "TOTAL_PROFIT": "total_profit",
    "INCOME_TAX": "income_tax",
    "NETPROFIT": "net_income",
    "PARENT_NETPROFIT": "net_income_attributable",
    "DEDUCT_PARENT_NETPROFIT": "deducted_net_income",
    "BASIC_EPS": "basic_eps",
    "DILUTED_EPS": "diluted_eps",
}

# 资产负债表 (RPT_F10_FINANCE_GBALANCE)
_BALANCE_FIELD_MAP: dict[str, str] = {
    "MONETARYFUNDS": "cash_and_equivalents",
    "ACCOUNTS_RECE": "accounts_receivable",
    "INVENTORY": "inventory",
    "TOTAL_CURRENT_ASSETS": "total_current_assets",
    "FIXED_ASSET": "fixed_assets",
    "INTANGIBLE_ASSET": "intangible_assets",
    "GOODWILL": "goodwill",
    "TOTAL_NONCURRENT_ASSETS": "total_non_current_assets",
    "TOTAL_ASSETS": "total_assets",
    "SHORT_LOAN": "short_term_borrowing",
    "ACCOUNTS_PAYABLE": "accounts_payable",
    "TOTAL_CURRENT_LIAB": "total_current_liabilities",
    "LONG_LOAN": "long_term_borrowing",
    "TOTAL_NONCURRENT_LIAB": "total_non_current_liabilities",
    "TOTAL_LIABILITIES": "total_liabilities",
    "TOTAL_PARENT_EQUITY": "equity_attributable",
    "MINORITY_EQUITY": "minority_interest",
    "TOTAL_EQUITY": "total_equity",
    "UNASSIGN_RPOFIT": "retained_earnings",
}

# 现金流量表 (RPT_F10_FINANCE_GCASHFLOW)。net_cash_change 由期末-期初现金等价物
# 派生: 接口没有直接的「现金净增加额」列, 而这两列都是年初至今的时点余额, 相减
# 即为本期净增加额, 与报表口径一致。
_CASHFLOW_FIELD_MAP: dict[str, str] = {
    "NETCASH_OPERATE": "net_operating_cash_flow",
    "NETCASH_INVEST": "net_investing_cash_flow",
    "NETCASH_FINANCE": "net_financing_cash_flow",
    "CONSTRUCT_LONG_ASSET": "capex",
    "END_CASH_EQUIVALENTS": "_end_cash",
    "BEGIN_CASH_EQUIVALENTS": "_begin_cash",
}

# 股本结构 (RPT_F10_EH_EQUITY): 不是财报, 无 REPORT_DATE/NOTICE_DATE,
# 时间列是股权变动登记日 END_DATE, 故 period_end / announce_date 都取它。
_SHARES_FIELD_MAP: dict[str, str] = {
    "TOTAL_SHARES": "total_shares",
    "UNLIMITED_SHARES": "float_shares",
}


def _derive_metrics(_raw: Mapping, row: dict) -> None:
    """metrics 的派生比率 (与改造前逐字一致)。"""
    revenue = row.get("revenue")
    deducted = row.get("deducted_net_income")
    if deducted is not None and revenue:
        row["deducted_net_margin"] = deducted / revenue * 100.0
    ocf = row.get("net_operating_cash_flow")
    net_income = row.get("net_income_attributable")
    if ocf is not None and net_income:
        row["ocf_to_net_income"] = ocf / net_income


def _derive_cashflow(_raw: Mapping, row: dict) -> None:
    end_cash = row.pop("_end_cash", None)
    begin_cash = row.pop("_begin_cash", None)
    if end_cash is not None and begin_cash is not None:
        row["net_cash_change"] = end_cash - begin_cash


def _derive_none(_raw: Mapping, _row: dict) -> None:
    return None


@dataclass(frozen=True)
class _ReportSpec:
    """一张财务表的采集规格: 报表名 + 列白名单 + 字段映射 + 后处理。"""

    report_name: str
    columns: tuple[str, ...]
    field_map: Mapping[str, str]
    derive: Callable[[Mapping, dict], None] = _derive_none
    sort_column: str = "REPORT_DATE"
    date_field: str = "REPORT_DATE"
    notice_field: str | None = "NOTICE_DATE"
    # 部分报表 (股本) 没有 report_type 概念, 不写这一列, 免得整列 null
    report_type_field: str | None = "REPORT_TYPE"
    # 金融企业 (银行/保险/券商) 用专用报表名, 字段集合与通用表不同 ——
    # 通用表查不到时按序回退, 回退查询用 columns=ALL (白名单里的通用科目
    # 如 MONETARYFUNDS 在银行表里不存在, 指定列会直接报"返回字段不存在")
    fallback_reports: tuple[str, ...] = ()


def _spec(
    report_name: str,
    field_map: Mapping[str, str],
    *,
    derive: Callable[[Mapping, dict], None] = _derive_none,
    cols: tuple[str, ...] = _ID_COLUMNS,
    sort_column: str = "REPORT_DATE",
    date_field: str = "REPORT_DATE",
    notice_field: str | None = "NOTICE_DATE",
    report_type_field: str | None = "REPORT_TYPE",
    fallback_reports: tuple[str, ...] = (),
) -> _ReportSpec:
    columns = tuple(dict.fromkeys((*cols, *field_map)))
    return _ReportSpec(
        report_name=report_name,
        columns=columns,
        field_map=field_map,
        derive=derive,
        sort_column=sort_column,
        date_field=date_field,
        notice_field=notice_field,
        report_type_field=report_type_field,
        fallback_reports=fallback_reports,
    )


_TABLE_SPECS: dict[str, _ReportSpec] = {
    "metrics": _spec(_MAIN_REPORT_NAME, _FIELD_MAP, derive=_derive_metrics),
    "income": _spec(
        "RPT_F10_FINANCE_GINCOME",
        _INCOME_FIELD_MAP,
        fallback_reports=("RPT_F10_FINANCE_IINCOME", "RPT_F10_FINANCE_SINCOME"),
    ),
    "balance_sheet": _spec(
        "RPT_F10_FINANCE_GBALANCE",
        _BALANCE_FIELD_MAP,
        fallback_reports=(
            "RPT_F10_FINANCE_BBALANCE",
            "RPT_F10_FINANCE_IBALANCE",
            "RPT_F10_FINANCE_SBALANCE",
        ),
    ),
    "cash_flow": _spec(
        "RPT_F10_FINANCE_GCASHFLOW",
        _CASHFLOW_FIELD_MAP,
        derive=_derive_cashflow,
        fallback_reports=(
            "RPT_F10_FINANCE_BCASHFLOW",
            "RPT_F10_FINANCE_ICASHFLOW",
            "RPT_F10_FINANCE_SCASHFLOW",
        ),
    ),
    "shares": _spec(
        "RPT_F10_EH_EQUITY",
        _SHARES_FIELD_MAP,
        cols=("SECUCODE", "END_DATE"),
        sort_column="END_DATE",
        date_field="END_DATE",
        notice_field="END_DATE",
        report_type_field=None,
    ),
}

FINANCIAL_TABLES: tuple[str, ...] = tuple(_TABLE_SPECS)


def availability() -> tuple[bool, str]:
    """插件自检: 东财 datacenter 是公开接口, 无需 Key, 恒可用。"""
    return True, ""


def _to_float(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _day(value) -> str | None:
    """'2026-09-30 00:00:00' → '2026-09-30'。"""
    if not value:
        return None
    text = str(value).strip()
    if len(text) < 10:
        return None
    return text[:10]


class EastmoneyProvider:
    """东财 F10 财务源。只实现 financial 数据集。"""

    builtin = True

    def __init__(
        self,
        *,
        workers: int | None = None,
        interval: float | None = None,
    ) -> None:
        self._client: EastmoneyClient | None = None
        self._workers = workers or int(os.environ.get("TSP_EM_WORKERS", _DEFAULT_WORKERS))
        self._interval = (
            interval
            if interval is not None
            else float(os.environ.get("TSP_EM_INTERVAL", _DEFAULT_INTERVAL))
        )

    # ------------------------------------------------------------------ 生命周期
    def close(self) -> None:  # loader.load_all 重建注册表时会对每个 provider 调 close
        client, self._client = self._client, None
        if client is not None:
            client.close()

    def _get_client(self) -> EastmoneyClient:
        if self._client is None:
            self._client = EastmoneyClient(EastmoneyConfig(interval=self._interval))
        return self._client

    # ------------------------------------------------------------------ 数据接口
    def get_financials(
        self,
        table: str,
        symbols: list[str],
        latest_only: bool = True,
    ) -> pl.DataFrame:
        """拉取单张财务表, 映射为 canonical 列 (symbol/period_end/announce_date/科目)。

        支持 5 张表: metrics / income / balance_sheet / cash_flow / shares,
        全部来自东财 F10 单标的接口 (一次请求最多 50 期 ≈ 12.5 年)。
        未登记的表名返回空帧, 由 `_write_table` 保持已有数据不变。
        """
        spec = _TABLE_SPECS.get(table)
        if spec is None:
            logger.info("东财 F10 不支持 %s 表, 跳过 (已有数据保留)", table)
            return pl.DataFrame()
        if not symbols:
            return pl.DataFrame()

        limit = 1 if latest_only else _HISTORY_PERIODS
        rows: list[dict] = []
        workers = max(1, min(self._workers, len(symbols)))

        def fetch(symbol: str) -> list[dict]:
            secucode = symbol_to_secucode(symbol)
            if not secucode:
                return []
            raw_rows = self._fetch_raw(secucode, spec, table, symbol, limit)
            out: list[dict] = []
            for raw in raw_rows:
                mapped = self._map_row(symbol, raw, spec)
                if mapped is not None:
                    out.append(mapped)
            return out

        if workers == 1:
            for symbol in symbols:
                rows.extend(fetch(symbol))
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="em-fin") as pool:
                for chunk in pool.map(fetch, symbols):
                    rows.extend(chunk)

        if not rows:
            return pl.DataFrame()
        # 稀疏列(仅银行/保险有值的 roic、少数标的缺 total_share)前若干行可能全空,
        # 默认采样会把列推断成 Null 导致后续 append 失败 → 全量扫描推断
        return pl.DataFrame(rows, infer_schema_length=None)

    # ------------------------------------------------------------------ 行映射
    def _fetch_raw(
        self,
        secucode: str,
        spec: _ReportSpec,
        table: str,
        symbol: str,
        limit: int,
    ) -> list[dict]:
        """按通用表 → 金融企业专用表的顺序取原始行, 第一个非空即采用。

        银行/保险/券商的资产负债表与现金流量表挂在专用 reportName 上, 通用表
        返回空 (不是故障)。回退查询传 columns="ALL": 专用表科目集合不同, 沿用
        通用列白名单会被服务端直接拒绝 (如 "MONETARYFUNDS返回字段不存在")。
        """
        chain: list[tuple[str, tuple[str, ...]]] = [(spec.report_name, spec.columns)]
        chain += [(name, ("ALL",)) for name in spec.fallback_reports]
        last_exc: EastmoneyError | None = None
        for report_name, columns in chain:
            try:
                rows = self._get_client().history(
                    secucode,
                    report_name=report_name,
                    columns=columns,
                    sort_column=spec.sort_column,
                    limit=limit,
                )
            except EastmoneyError as exc:
                last_exc = exc
                continue
            if rows:
                return rows
        if last_exc is not None:
            logger.warning("东财 %s %s 失败: %s", table, symbol, last_exc)
        return []

    # ------------------------------------------------------------------ 行映射
    def _map_row(self, symbol: str, raw: Mapping, spec: _ReportSpec) -> dict | None:
        period_end = _day(raw.get(spec.date_field))
        if not period_end:
            return None
        row: dict = {
            "symbol": symbol,
            "period_end": period_end,
            "announce_date": _day(raw.get(spec.notice_field)) if spec.notice_field else None,
        }
        if spec.report_type_field:
            report_type = _REPORT_TYPE_LABEL.get(
                str(raw.get(spec.report_type_field) or "").strip()
            )
            if report_type:
                row["report_type"] = report_type
        for src, dst in spec.field_map.items():
            value = _to_float(raw.get(src))
            if value is not None:
                row[dst] = value
        spec.derive(raw, row)
        return row
