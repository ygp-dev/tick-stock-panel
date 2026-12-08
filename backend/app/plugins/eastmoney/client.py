"""东方财富 F10 主要财务指标客户端 (datacenter-web 公开接口)。

职责单一: 按标的或按报告期拉取 RPT_F10_FINANCE_MAINFINADATA 原始行,
字段口径解释全部留给 provider.py 的映射表 (本项目 CONTRIBUTING §3:
单位与口径不可凭字段名推断)。

接口特征 (2026-12 实测, 均为实测结论而非文档推断):
  - GET https://datacenter-web.eastmoney.com/api/data/v1/get
  - reportName=RPT_F10_FINANCE_MAINFINADATA, columns=ALL 返回 165 列
  - pageSize 上限 **50**: 50/100/200/500 实测均只返回 50 行, 故分页按 50 切
  - 按 SECUCODE 过滤可拉单标的全历史: 600519.SH 共 104 期, 最早 1998 年报
  - 按 REPORT_DATE 过滤 + 翻页可整市场拉同一报告期 (约 118 页/期)
  - 无数据时返回 success=false + result=null, 不是 HTTP 错误, 需按空结果处理
  - 高频请求偶发 5xx, 故带指数退避重试 + 请求间隔 (礼貌限速)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Iterator

import httpx

logger = logging.getLogger(__name__)

_API_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_REPORT_NAME = "RPT_F10_FINANCE_MAINFINADATA"

# 实测上限, 超过会被服务端静默截断到 50
MAX_PAGE_SIZE = 50

DEFAULT_TIMEOUT = 20.0
DEFAULT_RETRIES = 3
DEFAULT_INTERVAL = 0.15  # 单请求间隔(秒), 配合并发数控制整体速率

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Referer": "https://emweb.securities.eastmoney.com/",
    "Accept": "application/json, text/plain, */*",
}

# provider 需要的列。用白名单而非 ALL: 165 列里大半是周转天数等衍生指标,
# 全量返回会让单标的 50 期的响应体膨胀数倍, 全市场回填时是纯浪费。
F10_COLUMNS: tuple[str, ...] = (
    # 标识与时间
    "SECUCODE",
    "SECURITY_CODE",
    "SECURITY_NAME_ABBR",
    "REPORT_DATE",
    "REPORT_TYPE",
    "REPORT_DATE_NAME",
    "NOTICE_DATE",
    "UPDATE_DATE",
    "CURRENCY",
    # 规模与利润
    "TOTALOPERATEREVE",
    "TOTALOPERATEREVETZ",
    "PARENTNETPROFIT",
    "PARENTNETPROFITTZ",
    "KCFJCXSYJLR",  # 扣非净利润(绝对值)
    "KCFJCXSYJLRTZ",  # 扣非净利润同比(%)
    # 现金流
    "NETCASH_OPERATE_PK",  # 经营活动现金流净额
    "JYXJLYYSR",  # 经营现金流 / 营业收入 (小数)
    # 资产负债与回报
    "ZCFZL",  # 资产负债率(%)
    "ROEJQ",  # 加权 ROE(%)
    "ZZCJLL",  # 总资产净利率(%)
    "ROIC",  # 投入资本回报率(%)
    "XSJLL",  # 销售净利率(%)
    "XSMLL",  # 销售毛利率(%)
    "EPSJB",  # 基本每股收益(元)
    "BPS",  # 每股净资产(元)
    "CHZZL",  # 存货周转率(次)
    "TOTAL_ASSETS_PK",
    "TOTAL_EQUITY_PK",
    "LIABILITY",
    "TOTAL_SHARE",
)


class EastmoneyError(RuntimeError):
    """东财接口不可用或返回体结构异常 (区别于"该标的无数据")。"""


@dataclass(frozen=True)
class EastmoneyConfig:
    timeout: float = DEFAULT_TIMEOUT
    retries: int = DEFAULT_RETRIES
    interval: float = DEFAULT_INTERVAL


def _as_dict(payload: Any) -> dict:
    return payload if isinstance(payload, dict) else {}


class EastmoneyClient:
    """datacenter-web 轻量客户端 (线程安全: httpx.Client 可跨线程共享)。"""

    def __init__(self, config: EastmoneyConfig | None = None) -> None:
        self._cfg = config or EastmoneyConfig()
        self._http = httpx.Client(
            timeout=self._cfg.timeout,
            headers=_HEADERS,
            follow_redirects=True,
        )

    # ------------------------------------------------------------------ 生命周期
    def close(self) -> None:
        try:
            self._http.close()
        except Exception:  # noqa: BLE001 — 关闭失败不影响调用方
            logger.debug("东财 client 关闭异常", exc_info=True)

    def __enter__(self) -> "EastmoneyClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ------------------------------------------------------------------ 底层请求
    def _get(self, params: dict[str, Any]) -> dict:
        """带退避重试的 GET。返回 payload (空结果时为 {})。"""
        last: Exception | None = None
        for attempt in range(self._cfg.retries + 1):
            if self._cfg.interval:
                time.sleep(self._cfg.interval)
            try:
                resp = self._http.get(_API_URL, params=params)
                if resp.status_code >= 500:
                    raise EastmoneyError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                payload = _as_dict(resp.json())
            except (httpx.HTTPError, ValueError, EastmoneyError) as exc:
                last = exc
                if attempt < self._cfg.retries:
                    time.sleep(min(0.5 * (2**attempt), 4.0))
                continue
            # success=false 且 result 为空 = 该条件无数据, 不是故障
            if payload.get("result") is None:
                return {}
            return payload
        raise EastmoneyError(f"东财请求失败: {last}")

    def _page(
        self,
        *,
        secucode: str | None = None,
        report_date: str | None = None,
        page: int = 1,
        page_size: int = MAX_PAGE_SIZE,
        report_name: str = _REPORT_NAME,
        columns: tuple[str, ...] = F10_COLUMNS,
        sort_column: str = "REPORT_DATE",
    ) -> tuple[list[dict], int]:
        """拉一页, 返回 (行列表, 总页数)。

        report_name/columns/sort_column 可替换: 三张报表 (GINCOME/GBALANCE/
        GCASHFLOW) 与股本 (RPT_F10_EH_EQUITY) 共用同一套分页逻辑, 只是报表名、
        列白名单和时间列不同 —— 股本表没有 REPORT_DATE, 排序键是 END_DATE。
        """
        filters: list[str] = []
        if secucode:
            filters.append(f'(SECUCODE="{secucode}")')
        if report_date:
            filters.append(f"({sort_column}='{report_date}')")
        params: dict[str, Any] = {
            "reportName": report_name,
            "columns": ",".join(columns),
            "pageNumber": page,
            "pageSize": min(page_size, MAX_PAGE_SIZE),
            "sortColumns": sort_column,
            "sortTypes": -1,
        }
        if filters:
            params["filter"] = "".join(filters)
        payload = self._get(params)
        result = _as_dict(payload.get("result"))
        rows = result.get("data") or []
        pages = int(result.get("pages") or 0)
        return [r for r in rows if isinstance(r, dict)], pages

    # ------------------------------------------------------------------ 对外接口
    def metrics_history(self, secucode: str, limit: int = MAX_PAGE_SIZE) -> list[dict]:
        """单标的历史指标, 按报告期倒序, 最多 limit 期 (跨页自动翻完)。"""
        rows: list[dict] = []
        page = 1
        while len(rows) < limit:
            batch, pages = self._page(secucode=secucode, page=page)
            if not batch:
                break
            rows.extend(batch)
            if page >= max(pages, 1) or len(batch) < MAX_PAGE_SIZE:
                break
            page += 1
        return rows[:limit]

    def metrics_latest(self, secucode: str) -> list[dict]:
        """单标的最新一期 (只 1 行; 未披露时返回空列表)。"""
        batch, _ = self._page(secucode=secucode, page=1, page_size=1)
        return batch[:1]

    def history(
        self,
        secucode: str,
        *,
        report_name: str,
        columns: tuple[str, ...],
        sort_column: str = "REPORT_DATE",
        limit: int = MAX_PAGE_SIZE,
    ) -> list[dict]:
        """任意报表的单标的历史行, 按时间列倒序, 最多 limit 条。

        与 metrics_history 同一套翻页逻辑, 供三张报表与股本表复用。limit <= 50
        时只发一次请求 (pageSize=limit), 保证单标的回填的请求数与 metrics 一致。
        """
        rows: list[dict] = []
        page = 1
        while len(rows) < limit:
            want = min(limit - len(rows), MAX_PAGE_SIZE)
            batch, pages = self._page(
                secucode=secucode,
                page=page,
                page_size=want,
                report_name=report_name,
                columns=columns,
                sort_column=sort_column,
            )
            if not batch:
                break
            rows.extend(batch)
            if page >= max(pages, 1) or len(batch) < want:
                break
            page += 1
        return rows[:limit]

    def iter_metrics_by_report_date(
        self, report_date: str, *, page_size: int = MAX_PAGE_SIZE
    ) -> Iterator[list[dict]]:
        """按报告期整市场翻页迭代, 每页 yield 一批行。

        report_date 形如 "2026-09-30" (季度末)。
        """
        page = 1
        while True:
            batch, pages = self._page(
                report_date=report_date, page=page, page_size=page_size
            )
            if not batch:
                return
            yield batch
            if page >= max(pages, 1) or len(batch) < page_size:
                return
            page += 1


def symbol_to_secucode(symbol: str) -> str:
    """本地 symbol → 东财 SECUCODE。

    本地存储约定为 "600519.SH"; 无后缀时按代码段推断交易所:
    6/9 → SH, 0/3 → SZ, 4/8 → BJ。
    """
    text = (symbol or "").strip().upper()
    if not text:
        return ""
    if "." in text:
        return text
    if text[0] in "69":
        return f"{text}.SH"
    if text[0] in "03":
        return f"{text}.SZ"
    if text[0] in "48":
        return f"{text}.BJ"
    return f"{text}.SH"
