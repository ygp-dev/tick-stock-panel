"""AI 精选: 事实包与排序合并逻辑的单测 (不触网, 模型调用被 monkeypatch)。"""
from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from app.services import ai_pick


def _panel(symbol: str, closes: list[float], volumes: list[float] | None = None) -> pl.DataFrame:
    start = date(2026, 6, 1)
    n = len(closes)
    vols = volumes or [1_000_000.0] * n
    return pl.DataFrame({
        "symbol": [symbol] * n,
        "date": [start + timedelta(days=i) for i in range(n)],
        "open": [c * 0.99 for c in closes],
        "high": [c * 1.01 for c in closes],
        "low": [c * 0.98 for c in closes],
        "close": closes,
        "raw_close": closes,
        "volume": vols,
        "amount": [v * c for v, c in zip(vols, closes)],
        "turnover_rate": [2.0] * n,
        "consecutive_limit_ups": [0] * n,
        "consecutive_limit_downs": [0] * n,
    })


def test_extract_json_handles_fence_and_trailing_comma():
    text = '```json\n{"market": "ok", "picks": [{"symbol": "000001.SZ",}],}\n```'
    data = ai_pick._extract_json(text)
    assert data["market"] == "ok"
    assert data["picks"][0]["symbol"] == "000001.SZ"


def test_panel_metrics_basic_shape():
    closes = [10 + i * 0.1 for i in range(80)]
    panel = _panel("000001.SZ", closes)
    metrics = ai_pick._panel_metrics(panel, panel["date"][-1])
    row = metrics.to_dicts()[0]
    assert row["symbol"] == "000001.SZ"
    assert row["ma25"] == pytest.approx(sum(closes[-25:]) / 25, rel=1e-6)
    # 20 日涨幅 = 最新收盘 / 20 根之前的收盘 - 1
    assert row["ret20"] == pytest.approx(closes[-1] / closes[-21] - 1, rel=1e-6)
    assert row["vma20"] == pytest.approx(1_000_000.0)


async def test_rank_fills_missing_and_sorts(monkeypatch):
    facts = [
        {"symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "float_cap_yi": 50.0,
         "ma25_bias": 0.01, "ret20": 0.02, "score": 6.0, "dy_age": 0},
        {"symbol": "000002.SZ", "name": "乙", "raw_close": 20.0, "float_cap_yi": 80.0,
         "ma25_bias": 0.02, "ret20": -0.03, "score": 5.0, "dy_age": 3},
    ]

    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        # 只给一只结论, 另一只必须被补到末尾
        return '{"market": "震荡", "picks": [{"symbol": "000002.SZ", "score": 81, ' \
               '"verdict": "重点关注", "thesis": "量能配合", "top_risk": "位置偏高"}]}'

    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank(facts, date(2026, 12, 8), "测试策略")

    assert out["coverage"] == 1
    assert [p["symbol"] for p in out["picks"]] == ["000002.SZ", "000001.SZ"]
    assert out["picks"][0]["score"] == 81.0
    assert out["picks"][1]["verdict"] == "观望"


async def test_rank_rejects_unknown_verdict(monkeypatch):
    facts = [{"symbol": "000001.SZ", "name": "甲", "raw_close": 10.0, "float_cap_yi": 50.0,
              "ma25_bias": 0.01, "ret20": 0.02, "score": 6.0, "dy_age": 0}]

    async def fake_generate(messages, **kwargs):  # noqa: ANN001, ARG001
        return '{"market": "", "picks": [{"symbol": "000001.SZ", "score": 10, "verdict": "买入"}]}'

    monkeypatch.setattr(ai_pick.ai_provider, "generate_ai_text", fake_generate)
    out = await ai_pick.rank(facts, date(2026, 12, 8), "测试策略")
    assert out["picks"][0]["verdict"] == "可跟踪"
