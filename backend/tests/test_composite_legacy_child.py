"""叠加回测允许动态历史(Python filter_history)子策略 —— 回归锁。

历史背景: 叠加回测首版只支持 matrix_native 子策略, 对 python_history_legacy
直接 fail-closed("叠加回测暂仅支持矩阵子策略")。实际使用的两个策略都是动态
历史策略, 导致叠加一律无法回测。现在面板类子策略在 polars 面板上求值后编码成
信号矩阵, 与 matrix 子策略共用同一合并器。

这里锁死两件事:
1. 解析阶段把动态历史子策略识别为 "panel" 而不是抛错;
2. 不支持的子策略类型(分钟/嵌套叠加)仍 fail-closed, 不允许静默降级。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.backtest.strategy import StrategyBacktestService
from app.strategy.engine import StrategyEngine

_LEGACY_CHILD = '''
import polars as pl

META = {
    "id": "legacy_demo",
    "name": "动态历史子策略",
    "asset_types": ["stock"],
    "timeframes": ["1d"],
    "params": [],
    "scoring": {},
}


def filter_history(hist: pl.DataFrame, params: dict) -> pl.DataFrame:
    return hist
'''

_COMPOSITE = '''
META = {
    "id": "comp_demo",
    "name": "叠加演示",
    "asset_types": ["stock"],
    "timeframes": ["1d"],
    "params": [
        {"id": "merge_mode", "label": "合并模式", "type": "select",
         "options": ["union", "intersect"], "default": "intersect"},
        {"id": "min_confirm", "label": "最少确认数", "type": "int", "default": 0, "min": 0},
    ],
    "scoring": {},
    "children": [{"strategy_id": "legacy_demo", "weight": 1.0}],
}
EXECUTION_BACKEND = "composite"
'''

_MINUTE_CHILD = '''
META = {
    "id": "minute_demo",
    "name": "分钟子策略",
    "asset_types": ["stock"],
    "timeframes": ["1m"],
    "params": [],
    "scoring": {},
}
EXECUTION_BACKEND = "minute_filter"
ENTRY_SIGNALS = []
EXIT_SIGNALS = []


def filter_minute_history(hist, params):
    return hist
'''

_COMPOSITE_MINUTE = _COMPOSITE.replace('"id": "comp_demo"', '"id": "comp_minute"').replace(
    '"strategy_id": "legacy_demo"', '"strategy_id": "minute_demo"'
)


def _write(tmp_path: Path, name: str, source: str) -> None:
    (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")


def _service(tmp_path: Path) -> tuple[StrategyBacktestService, StrategyEngine]:
    engine = StrategyEngine(strategy_dirs=[tmp_path])
    return StrategyBacktestService(engine=None, strategy_engine=engine), engine


def test_legacy_child_resolves_as_panel_kind(tmp_path: Path):
    _write(tmp_path, "legacy_demo", _LEGACY_CHILD)
    _write(tmp_path, "comp_demo", _COMPOSITE)
    service, engine = _service(tmp_path)

    strategy = engine.get("comp_demo")
    plan, children = service._resolve_composite_feature_plan(
        strategy, params={}, basic_filter={}, overrides={}, asset_type="stock"
    )

    assert len(children) == 1
    child_def, _params, pipeline_cfg, kind, _override = children[0]
    assert child_def.meta["id"] == "legacy_demo"
    assert kind == "panel"
    assert pipeline_cfg is None  # 面板类子策略不走矩阵流水线
    # 计划必须覆盖到 filter_history 所需的列(动态依赖走全量兜底)
    assert plan.base_columns
    assert plan.execution_backend == "composite"


def test_minute_child_is_rejected_at_load(tmp_path: Path):
    """分钟子策略与日线叠加不兼容: 加载期即拒绝, 不允许静默降级。"""
    _write(tmp_path, "minute_demo", _MINUTE_CHILD)
    _write(tmp_path, "comp_minute", _COMPOSITE_MINUTE)
    engine = StrategyEngine(strategy_dirs=[tmp_path])

    with pytest.raises(ValueError):
        engine.get("comp_minute")
