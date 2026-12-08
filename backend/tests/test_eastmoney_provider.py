"""东财 F10 provider 的行映射与报表回退 — 纯内存单测, 不联网。

覆盖 2026-12 扩表改造的关键语义:
  - 三表字段按 canonical 名映射, 未被映射的原始列不得漏出
  - 现金流量表 net_cash_change 直接取东财 CCE_ADD (期初期末等价物列不可靠)
  - 股本表以 END_DATE 作为 period_end, 且不带 report_type
  - 银行/保险/券商的专用报表回退: 通用表空 → 专用表 → columns=ALL
"""
from __future__ import annotations

from app.plugins.eastmoney import provider as em


class _FakeClient:
    """替身: 按 reportName 返回预置行, 记录调用序列。"""

    def __init__(self, batches: dict[str, list[dict]] | None = None) -> None:
        self.batches = batches or {}
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def history(
        self,
        secucode: str,
        *,
        report_name: str,
        columns: tuple[str, ...],
        sort_column: str = "REPORT_DATE",
        limit: int = 50,
    ) -> list[dict]:
        self.calls.append((report_name, columns))
        return list(self.batches.get(report_name, []))

    def close(self) -> None:
        return None


def _provider(batches: dict[str, list[dict]]) -> tuple[em.EastmoneyProvider, _FakeClient]:
    provider = em.EastmoneyProvider(workers=1, interval=0)
    client = _FakeClient(batches)
    provider._client = client  # noqa: SLF001 — 单测注入替身, 避免真实网络
    return provider, client


_INCOME_ROW = {
    "SECUCODE": "600519.SH",
    "REPORT_DATE": "2026-09-30 00:00:00",
    "REPORT_TYPE": "三季报",
    "NOTICE_DATE": "2026-10-31 00:00:00",
    "TOTAL_OPERATE_INCOME": 133283652508.95,
    "OPERATE_COST": 13645718932.9,
    "OPERATE_PROFIT": 88979846257.79,
    "TOTAL_PROFIT": 89017661971.63,
    "INCOME_TAX": 22300518753.59,
    "NETPROFIT": 66717143218.04,
    "PARENT_NETPROFIT": 64467425981.95,
    "DEDUCT_PARENT_NETPROFIT": 64324824599.18,
    "BASIC_EPS": 51.53,
    # 未映射的原始列: 不得出现在输出里
    "INTEREST_INCOME": 2312908859.91,
}


def test_income_maps_canonical_columns() -> None:
    provider, _ = _provider({"RPT_F10_FINANCE_GINCOME": [_INCOME_ROW]})

    frame = provider.get_financials("income", ["600519.SH"], latest_only=False)

    assert frame.height == 1
    row = frame.to_dicts()[0]
    assert row["symbol"] == "600519.SH"
    assert row["period_end"] == "2026-09-30"
    assert row["announce_date"] == "2026-10-31"
    assert row["report_type"] == "Q3"
    assert row["revenue"] == 133283652508.95
    assert row["deducted_net_income"] == 64324824599.18
    assert row["net_income_attributable"] == 64467425981.95
    assert "INTEREST_INCOME" not in frame.columns


def test_cash_flow_maps_net_cash_change() -> None:
    provider, _ = _provider({
        "RPT_F10_FINANCE_GCASHFLOW": [{
            "SECUCODE": "600519.SH",
            "REPORT_DATE": "2026-09-30 00:00:00",
            "NOTICE_DATE": "2026-10-31 00:00:00",
            "NETCASH_OPERATE": 84058979832.29,
            "NETCASH_INVEST": 25825156841.9,
            "NETCASH_FINANCE": -40316159517.78,
            "CONSTRUCT_LONG_ASSET": 1449998414.96,
            "CCE_ADD": 69565494580.54,
            # 通用表这两列常年为空且个别期数值错误, 必须忽略, 不得参与派生
            "END_CASH_EQUIVALENTS": 100.0,
            "BEGIN_CASH_EQUIVALENTS": 60.5,
        }]
    })

    frame = provider.get_financials("cash_flow", ["600519.SH"], latest_only=False)

    row = frame.to_dicts()[0]
    assert row["net_operating_cash_flow"] == 84058979832.29
    assert row["net_investing_cash_flow"] == 25825156841.9
    assert row["net_financing_cash_flow"] == -40316159517.78
    assert row["capex"] == 1449998414.96
    # 直接取东财 CCE_ADD, 不用期初期末相减
    assert row["net_cash_change"] == 69565494580.54
    assert "_end_cash" not in frame.columns
    assert "_begin_cash" not in frame.columns


def test_shares_uses_end_date_without_report_type() -> None:
    provider, _ = _provider({
        "RPT_F10_EH_EQUITY": [{
            "SECUCODE": "600519.SH",
            "END_DATE": "2026-05-28 00:00:00",
            "TOTAL_SHARES": 1250081601,
            "UNLIMITED_SHARES": 1250081601,
        }]
    })

    frame = provider.get_financials("shares", ["600519.SH"], latest_only=False)

    row = frame.to_dicts()[0]
    assert row["period_end"] == "2026-05-28"
    assert row["announce_date"] == "2026-05-28"
    assert row["total_shares"] == 1250081601
    assert row["float_shares"] == 1250081601
    assert "report_type" not in frame.columns


def test_balance_sheet_falls_back_to_bank_report() -> None:
    """通用表返回空 → 银行专用表; 回退查询必须放开 columns 白名单。"""
    provider, client = _provider({
        "RPT_F10_FINANCE_GBALANCE": [],
        "RPT_F10_FINANCE_BBALANCE": [{
            "SECUCODE": "000001.SZ",
            "REPORT_DATE": "2026-09-30 00:00:00",
            "NOTICE_DATE": "2026-10-25 00:00:00",
            "TOTAL_ASSETS": 5952354000000,
            "TOTAL_LIABILITIES": 5395653000000,
            "TOTAL_EQUITY": 556701000000,
            "TOTAL_PARENT_EQUITY": 556701000000,
        }],
    })

    frame = provider.get_financials("balance_sheet", ["000001.SZ"], latest_only=False)

    row = frame.to_dicts()[0]
    assert row["total_assets"] == 5952354000000
    assert row["equity_attributable"] == 556701000000
    names = [name for name, _ in client.calls]
    assert names == ["RPT_F10_FINANCE_GBALANCE", "RPT_F10_FINANCE_BBALANCE"]
    assert client.calls[1][1] == ("ALL",)


def test_unsupported_table_returns_empty() -> None:
    provider, client = _provider({})

    frame = provider.get_financials("no_such_table", ["600519.SH"])

    assert frame.is_empty()
    assert client.calls == []
