# -*- coding: utf-8 -*-
"""已有策略 AI 参数迭代的定向测试 (stub AI + stub 回测, 不依赖真实 key 与数据)。

覆盖:
  1. _sanitize_params 白名单/类型/clamp
  2. _pick_best 方向 (越大越好 / 越小越好) + 交易数降权
  3. AIParamIterator.iterate 完整流转: 基线 + N 次试验 + 选最优, 且从不改代码/落盘
"""
from __future__ import annotations

import asyncio

from app.strategy import param_iterator as pi
from app.strategy.param_iterator import AIParamIterator


PARAM_DEFS = [
    {"id": "vol_mult", "type": "float", "default": 1.5, "min": 1.0, "max": 3.0},
    {"id": "hold_days", "type": "int", "default": 5, "min": 2, "max": 10},
    {"id": "strict", "type": "bool", "default": False},
]


def test_sanitize_whitelist_types_clamp():
    out = AIParamIterator._sanitize_params(
        {"vol_mult": 9.9, "hold_days": 99, "strict": "yes", "unknown": 1},
        PARAM_DEFS, [p["id"] for p in PARAM_DEFS],
    )
    assert out["vol_mult"] == 3.0          # clamp 到 max
    assert out["hold_days"] == 10          # clamp 到 max, int
    assert out["strict"] is True           # bool 转换
    assert "unknown" not in out            # 白名单外丢弃


def test_sanitize_select_invalid_skipped():
    defs = [{"id": "mode", "type": "select", "options": ["a", "b"]}]
    assert AIParamIterator._sanitize_params({"mode": "z"}, defs, ["mode"]) == {}
    assert AIParamIterator._sanitize_params({"mode": "a"}, defs, ["mode"]) == {"mode": "a"}


def test_pick_best_higher_is_better():
    trials = [
        {"trial": 0, "params": {"x": 1}, "stats": {"sharpe": 1.0, "n_trades": 30}, "is_baseline": True},
        {"trial": 1, "params": {"x": 2}, "stats": {"sharpe": 1.5, "n_trades": 20}, "is_baseline": False},
        {"trial": 2, "params": {"x": 3}, "stats": {"sharpe": 9.9, "n_trades": 2}, "is_baseline": False},
    ]
    best = pi._pick_best(trials, "sharpe")
    # x=3 夏普最高但只有 2 笔交易, 被降权排除 → 选 x=2
    assert best["params"] == {"x": 2}


def test_pick_best_lower_is_better():
    trials = [
        {"trial": 0, "params": {"x": 1}, "stats": {"max_drawdown": 0.2, "n_trades": 30}},
        {"trial": 1, "params": {"x": 2}, "stats": {"max_drawdown": 0.1, "n_trades": 20}},
    ]
    best = pi._pick_best(trials, "max_drawdown")
    assert best["params"] == {"x": 2}


class _FakeEngine:
    def __init__(self):
        self.reload_calls = 0

    def has(self, sid):
        return True

    def get(self, sid):
        raise AssertionError("参数迭代不应触碰策略定义")

    def reload(self):
        self.reload_calls += 1


def test_iterate_end_to_end_with_stubs(monkeypatch):
    """用 stub 的 execute_tool + generate_ai_text_with_tools 跑完整流转。"""
    engine = _FakeEngine()

    # stub 回测: 按 vol_mult 给不同夏普, 记录调用 (验证基线 + 试验)
    calls = []

    async def fake_execute_tool(name, args, **kwargs):
        calls.append((name, dict(args)))
        vm = args.get("params", {}).get("vol_mult", 1.5)
        stats = {
            "sharpe": float(vm), "total_return": 0.1, "max_drawdown": 0.15,
            "win_rate": 0.5, "n_trades": 30,
        }
        return {"ok": True, "result": {"stats": stats}}

    async def fake_gen(messages, tools, *, execute_tool, **kwargs):
        # 模拟 AI 两次工具调用: vol_mult=2.0 与 2.8
        for vm in (2.0, 2.8):
            await execute_tool("run_backtest", {"params": {"vol_mult": vm}})
        return messages

    monkeypatch.setattr(pi.tool_catalog, "execute_tool", fake_execute_tool)
    monkeypatch.setattr(pi, "generate_ai_text_with_tools", fake_gen)

    it = AIParamIterator(max_trials=6)
    result = asyncio.run(it.iterate(
        "test prompt",
        engine=engine, data_dir="/tmp/none", repo=None,
        strategy_id="custom_x", param_defs=PARAM_DEFS,
        base_params={"vol_mult": 1.5, "hold_days": 5, "strict": False},
        objective="sharpe", start="2025-01-01", end="2025-06-30",
    ))

    # 1 次基线 + 2 次试验
    assert len(result["trials"]) == 3
    assert result["trials"][0]["is_baseline"] is True
    assert result["baseline_stats"]["sharpe"] == 1.5
    # 选 vol_mult 最大的 2.8 (sharpe 2.8)
    assert result["best_params"]["vol_mult"] == 2.8
    assert result["best_stats"]["sharpe"] == 2.8
    # 未改动代码、未 reload
    assert engine.reload_calls == 0
    # 每次调用都带完整参数 (基线值补齐未改的键)
    assert all("hold_days" in c[1]["params"] for c in calls)
