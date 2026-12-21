"""AI 精选：传入选股页筛选后的标的时，候选与缓存都应限于这批标的。

用桩替换策略引擎/行情面板/模型调用，测试不触网、不消耗模型额度。
"""
from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import polars as pl
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import ai_pick as api
from app.services import ai_pick


class _FakeEngine:
    def list_strategies(self, include_research=False):
        return [{
            "id": "daily", "name": "日线策略", "research_only": False,
            "asset_types": ["stock"], "timeframes": ["1d"],
        }]

    def has(self, sid):
        return sid == "daily"

    def get(self, sid):
        return SimpleNamespace(meta={"id": sid, "name": "日线策略"})

    def run(self, sid, context, params=None, overrides=None):
        # 返回全部候选，供路由层按 symbols 做筛选
        return SimpleNamespace(rows=[
            {"symbol": "000001.SZ", "name": "平安银行", "_sig_age": 0},
            {"symbol": "300750.SZ", "name": "宁德时代", "_sig_age": 0},
            {"symbol": "600000.SH", "name": "浦发银行", "_sig_age": 0},
        ])


class _FakeScreener:
    def latest_date(self):
        return date(2026, 12, 18)

    def build_strategy_context(self, *args, **kwargs):
        return SimpleNamespace(market=None)

    def _load_enriched_history(self, as_of, bars):
        # build_facts 需要 date/close/volume 等列；象征性构造 1 行/标的
        syms = ["000001.SZ", "300750.SZ", "600000.SH"]
        return pl.DataFrame({
            "symbol": syms,
            "date": [as_of] * len(syms),
            "open": [10.0] * len(syms),
            "high": [11.0] * len(syms),
            "low": [9.0] * len(syms),
            "close": [10.5] * len(syms),
            "raw_close": [10.5] * len(syms),
            "volume": [1_000_000.0] * len(syms),
            "amount": [10_500_000.0] * len(syms),
            "turnover_rate": [2.0] * len(syms),
            "consecutive_limit_ups": [0] * len(syms),
            "consecutive_limit_downs": [0] * len(syms),
        })


def _client(tmp_path, monkeypatch) -> TestClient:
    app = FastAPI()
    app.include_router(api.router)
    app.state.repo = SimpleNamespace(store=SimpleNamespace(data_dir=tmp_path))
    app.state.strategy_engine = _FakeEngine()
    monkeypatch.setattr(api, "_screener", lambda request: _FakeScreener())
    async def fake_rank(facts, as_of, strategy_name):
        return {
            "market": "测试", "coverage": len(facts),
            "picks": [
                {
                    "symbol": f["symbol"], "name": f.get("name") or "", "score": 50,
                    "verdict": "观望", "thesis": "", "top_risk": "",
                    "raw_close": f.get("raw_close"), "float_cap_yi": None,
                    "ma25_bias": None, "ret20": None, "sig_age": None, "dy_age": None,
                    "hit_strategies": [],
                }
                for f in facts
            ],
        }

    monkeypatch.setattr(ai_pick, "rank", fake_rank)
    return TestClient(app)


def test_scoped_run_returns_only_selected_symbols_and_keeps_full_cache(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    symbols = ["300750.SZ", "000001.SZ"]
    r = client.post("/api/ai-pick/run", json={
        "strategy_id": api.ALL_STRATEGIES_ID,
        "as_of": "2026-12-18",
        "symbols": symbols,
    })
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    assert [p["symbol"] for p in result["picks"]] == symbols
    assert result["total"] == 2
    scope = ai_pick.scope_for_symbols(symbols)
    assert result["scope"] == scope
    assert "选股筛选" in result["strategy_name"]

    day = date(2026, 12, 18)
    assert ai_pick.load_result(tmp_path, api.ALL_STRATEGIES_ID, day, scope)["total"] == 2
    assert ai_pick.load_result(tmp_path, api.ALL_STRATEGIES_ID, day) is None

    # 同(scope, 日期)重复请求直接复用缓存，不会再次跑策略/模型
    r2 = client.post("/api/ai-pick/run", json={
        "strategy_id": api.ALL_STRATEGIES_ID,
        "as_of": "2026-12-18",
        "symbols": symbols,
    })
    assert r2.json()["cached"] is True
    assert r2.json()["result"]["total"] == 2

    # 不传 symbols 的全量排序不受筛选结果污染
    r3 = client.post("/api/ai-pick/run", json={
        "strategy_id": api.ALL_STRATEGIES_ID,
        "as_of": "2026-12-18",
    })
    assert r3.json()["result"]["total"] == 3
    assert ai_pick.load_result(tmp_path, api.ALL_STRATEGIES_ID, day)["total"] == 3


def test_scoped_latest_and_history_do_not_fall_back_to_full_result(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    day = date(2026, 12, 18)
    ai_pick.save_result(tmp_path, api.ALL_STRATEGIES_ID, day, {"total": 3, "picks": [], "details": {}})
    scope = ai_pick.scope_for_symbols(["000001.SZ"])

    latest = client.get("/api/ai-pick/latest", params={
        "strategy_id": api.ALL_STRATEGIES_ID,
        "as_of": "2026-12-18",
        "symbols": "000001.SZ",
    })
    assert latest.status_code == 200
    assert latest.json()["result"] is None

    hist = client.get("/api/ai-pick/history", params={
        "strategy_id": api.ALL_STRATEGIES_ID, "symbols": "000001.SZ",
    })
    assert hist.json()["history"] == []
    assert scope not in ("", None)


def test_old_prompt_cache_is_not_reused_and_latest_is_marked_stale(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    day = date(2026, 12, 18)

    # 写入一份旧提示词版本的结果, 版本号缺失
    ai_pick.save_result(tmp_path, api.ALL_STRATEGIES_ID, day, {
        "strategy_id": api.ALL_STRATEGIES_ID, "as_of": str(day),
        "total": 1, "picks": [], "details": {},
    })

    # latest 读到旧结果, 标记 stale_prompt
    latest = client.get("/api/ai-pick/latest", params={
        "strategy_id": api.ALL_STRATEGIES_ID, "as_of": "2026-12-18",
    })
    assert latest.json()["stale_prompt"] is True

    # run 不应复用旧缓存, 应实际重算 (cached=False) 并写回当前版本号
    r = client.post("/api/ai-pick/run", json={
        "strategy_id": api.ALL_STRATEGIES_ID, "as_of": "2026-12-18",
    })
    assert r.status_code == 200, r.text
    assert r.json()["cached"] is False
    assert r.json()["result"]["prompt_version"] == ai_pick.PROMPT_VERSION

    # 重算后再读 latest, stale 标记消失
    latest2 = client.get("/api/ai-pick/latest", params={
        "strategy_id": api.ALL_STRATEGIES_ID, "as_of": "2026-12-18",
    })
    assert latest2.json()["stale_prompt"] is False
