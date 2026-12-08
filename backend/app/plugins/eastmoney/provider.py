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
_DEFAULT_WORKERS = 4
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
        """拉取财务指标, 映射为 canonical 列 (symbol/period_end/announce_date/指标)。

        只有 metrics 有数据:
          - 东财 F10 主指标表一个接口就覆盖了三表里回测真正会用到的量,
            三表全字段 (科目级明细) 仍由 fuyao/TickFlow 提供;
          - income / balance_sheet / cash_flow / shares 恒返回空, `_write_table`
            对空帧不落盘, 已有数据原样保留 (与 fuyao 的 shares 行为一致)。
        """
        if table != "metrics":
            logger.info("东财 F10 无 %s 表数据, 跳过 (已有数据保留)", table)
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
            try:
                raw_rows = self._get_client().metrics_history(secucode, limit=limit)
            except EastmoneyError as exc:
                logger.warning("东财财务 %s 失败: %s", symbol, exc)
                return []
            out: list[dict] = []
            for raw in raw_rows:
                mapped = self._map_row(symbol, raw)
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
    def _map_row(self, symbol: str, raw: dict) -> dict | None:
        period_end = _day(raw.get("REPORT_DATE"))
        if not period_end:
            return None
        row: dict = {
            "symbol": symbol,
            "period_end": period_end,
            "announce_date": _day(raw.get("NOTICE_DATE")),
            "report_type": _REPORT_TYPE_LABEL.get(str(raw.get("REPORT_TYPE") or "").strip()),
        }
        for src, dst in _FIELD_MAP.items():
            value = _to_float(raw.get(src))
            if value is not None:
                row[dst] = value

        revenue = row.get("revenue")
        deducted = row.get("deducted_net_income")
        if deducted is not None and revenue:
            row["deducted_net_margin"] = deducted / revenue * 100.0

        ocf = row.get("net_operating_cash_flow")
        net_income = row.get("net_income_attributable")
        if ocf is not None and net_income:
            row["ocf_to_net_income"] = ocf / net_income
        return row
