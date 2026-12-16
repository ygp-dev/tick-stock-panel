"""已有策略的 AI 参数迭代 — 只读回测 + 参数寻优, 不生成/修改任何策略代码。

与 ai_iterator (面向新建策略的代码闭环) 的区别:
  - 输入是一份**已存在**的策略 + 它的可调参数定义;
  - 唯一工具是 run_backtest(params=...), 每轮试一组参数, 收集真实回测指标;
  - 输出是「哪组参数更好」的证据与推荐值, 由人决定是否应用;
  - 全程不落盘草稿、不 reload 引擎、不写 override —— 守住建档纪律:
    AI 只做参数寻优的重复劳动, 回测与采用由人拍板。
"""
from __future__ import annotations

import json
from typing import Any

from app.services import tool_catalog
from app.services.ai_provider import generate_ai_text_with_tools

# 目标指标方向: 少数「越小越好」的指标需要反置排序。
_LOWER_IS_BETTER = {"max_drawdown"}

# 传给 LLM 的 stats 键 (与 tool_catalog 白名单一致, 控制 token)。
_INTERESTING_STATS = (
    "total_return", "annual_return", "max_drawdown", "sharpe", "sortino",
    "calmar", "win_rate", "profit_factor", "n_trades",
)

_SYSTEM_PROMPT = """你是一名量化研究员, 任务是**只通过调整参数**让给定策略在回测上更稳健。

规则 (不可违反):
1. 你不能修改策略代码, 也不能新增/删除参数。唯一能做的是调用 run_backtest 尝试不同的参数组合。
2. 每轮只改动 1~2 个参数, 改动要有依据 (上一轮的指标), 不做无依据的乱猜。
3. 优先追求稳健: 关注目标指标的同时, 留意最大回撤与交易次数 (交易过少的指标不可信)。
4. 不要为了单次最高分把参数推到边界孤峰; 相邻参数表现接近的「高原」更可取。
5. 你已经有一个基线参数组合 (baseline), 先在同一区间回测它作为对照, 再尝试改进。
6. 回测工具是只读的, 不会修改策略文件; 你只需给出参数组合与简短理由。
7. 试验次数用尽或你认为无改进空间时, 停止调用工具, 用一句话总结结论。

回测区间与策略 id 已由系统固定注入, 你传 params 即可 (其余参数会自动补齐)。
"""


class AIParamIterator:
    """对已有策略做有界参数寻优, 只回测、不改代码。"""

    def __init__(self, *, max_trials: int = 6) -> None:
        self._max_trials = max_trials

    async def iterate(
        self,
        prompt: str,
        *,
        engine,
        data_dir: str,
        repo=None,
        strategy_id: str,
        param_defs: list[dict],
        base_params: dict,
        objective: str,
        start: str | None,
        end: str | None,
        asset_type: str = "stock",
    ) -> dict[str, Any]:
        """执行参数迭代, 返回:

        {
          "strategy_id": str,
          "objective": str,
          "start": str | None, "end": str | None,
          "trials": [{"trial": int, "params": dict, "stats": dict | None,
                      "backtest_error": str | None, "is_baseline": bool}],
          "best_params": dict | None, "best_stats": dict | None,
          "baseline_stats": dict | None, "summary": str,
        }
        """
        if not engine.has(strategy_id):
            raise ValueError(f"策略 {strategy_id} 不存在")
        allowed_ids = [str(p.get("id")) for p in param_defs if p.get("id")]
        if not allowed_ids:
            raise ValueError("该策略没有可调参数, 无法进行参数迭代")
        base_params = self._sanitize_params(base_params or {}, param_defs, allowed_ids)

        trials: list[dict[str, Any]] = []
        call_index = {"n": 0}

        async def _execute(name: str, args: dict) -> dict:
            if name != tool_catalog.RUN_BACKTEST:
                return {"ok": False, "error": f"参数迭代只允许 run_backtest, 收到 {name}"}
            if call_index["n"] >= self._max_trials:
                return {
                    "ok": False,
                    "error": f"已达到试验上限 ({self._max_trials} 次), 请停止调用工具并给出结论。",
                }
            call_index["n"] += 1
            candidate = self._sanitize_params(args.get("params") or {}, param_defs, allowed_ids)
            # 以基线为底覆盖 —— 未提到的参数保持现值, AI 只需给要改的键。
            merged = {**base_params, **candidate}
            payload = await tool_catalog.execute_tool(
                tool_catalog.RUN_BACKTEST,
                {
                    "strategy_id": strategy_id,
                    "params": merged,
                    "start": start,
                    "end": end,
                    "asset_type": asset_type,
                },
                engine=engine, repo=repo, data_dir=data_dir,
            )
            stats = _extract_stats(payload)
            trials.append({
                "trial": call_index["n"],
                "params": merged,
                "stats": stats,
                "backtest_error": None if stats is not None else (
                    payload.get("error") or "回测未返回可用指标"
                ),
                "is_baseline": False,
            })
            return payload

        # 1) 先无条件跑一次基线作为对照, 并把结果喂给模型作为判断起点。
        baseline_payload = await tool_catalog.execute_tool(
            tool_catalog.RUN_BACKTEST,
            {
                "strategy_id": strategy_id,
                "params": base_params,
                "start": start,
                "end": end,
                "asset_type": asset_type,
            },
            engine=engine, repo=repo, data_dir=data_dir,
        )
        baseline_stats = _extract_stats(baseline_payload)
        trials.append({
            "trial": 0,
            "params": dict(base_params),
            "stats": baseline_stats,
            "backtest_error": None if baseline_stats is not None else (
                baseline_payload.get("error") or "基线回测未返回可用指标"
            ),
            "is_baseline": True,
        })

        baseline_note = (
            f"基线参数已完成回测 (对照): {json.dumps(baseline_stats or {}, ensure_ascii=False)}。"
            if baseline_stats else
            f"基线回测失败: {baseline_payload.get('error') or '无可用指标'}, 请直接尝试参数组合。"
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"{prompt}\n\n{baseline_note}\n\n现在开始尝试改进的参数组合。"},
        ]

        # 2) 让 AI 有界地试参数 (每轮一次工具调用)。轮次预算多给一点用于收尾总结。
        backtest_tool = next(
            t for t in tool_catalog.build_tool_schemas()
            if t.get("function", {}).get("name") == tool_catalog.RUN_BACKTEST
        )
        try:
            await generate_ai_text_with_tools(
                messages,
                [backtest_tool],
                execute_tool=_execute,
                max_rounds=min(self._max_trials + 2, 24),
                temperature=0.3,
                max_tokens=None,
            )
        except Exception:
            # 迭代中模型报错也保留已收集的证据, 由调用方决定是否返回部分结果。
            pass

        # 3) 从所有有效试验里选目标指标最优的一组。
        best = _pick_best(trials, objective)
        return {
            "strategy_id": strategy_id,
            "objective": objective,
            "start": start,
            "end": end,
            "trials": trials,
            "best_params": best["params"] if best else None,
            "best_stats": best["stats"] if best else None,
            "baseline_stats": baseline_stats,
            "summary": _make_summary(best, baseline_stats, objective),
        }

    @staticmethod
    def _sanitize_params(raw: dict, param_defs: list[dict], allowed_ids: list[str]) -> dict:
        """只保留声明过的参数, 按类型/clamp 到合法范围, 防 AI 传非法值。"""
        defs = {str(p.get("id")): p for p in param_defs if p.get("id")}
        out: dict[str, Any] = {}
        for k, v in (raw or {}).items():
            k = str(k)
            if k not in defs or k not in allowed_ids:
                continue
            p = defs[k]
            ptype = p.get("type", "")
            try:
                if ptype == "bool":
                    val = bool(v)
                elif ptype in ("int", "float", "number"):
                    val = float(v)
                    lo, hi = p.get("min"), p.get("max")
                    if lo is not None:
                        val = max(val, float(lo))
                    if hi is not None:
                        val = min(val, float(hi))
                    if ptype == "int":
                        val = int(round(val))
                elif ptype == "select":
                    options = [str(o) for o in (p.get("options") or [])]
                    sval = str(v)
                    if options and sval not in options:
                        continue
                    val = sval
                else:
                    val = v
            except (TypeError, ValueError):
                continue
            out[k] = val
        return out


def _extract_stats(payload: dict) -> dict | None:
    if not payload.get("ok"):
        return None
    stats = (payload.get("result") or {}).get("stats")
    if not isinstance(stats, dict) or not stats:
        return None
    return {k: stats[k] for k in _INTERESTING_STATS if k in stats}


def _pick_best(trials: list[dict], objective: str) -> dict | None:
    valid = [t for t in trials if t.get("stats") and objective in t["stats"] and t["stats"][objective] is not None]
    if not valid:
        return None
    lower = objective in _LOWER_IS_BETTER
    # 交易数过少的试验指标不可信, 降权: 若 n_trades < 5 直接排除 (基线除外, 保留对照)。
    reliable = [t for t in valid if (t.get("is_baseline") or (t["stats"].get("n_trades") or 0) >= 5)]
    pool = reliable or valid
    return max(
        pool,
        key=lambda t: (-t["stats"][objective] if lower else t["stats"][objective]),
    )


def _make_summary(best: dict | None, baseline: dict | None, objective: str) -> str:
    if best is None:
        return "没有拿到有效回测指标, 无法给出参数建议。"
    bval = best["stats"].get(objective)
    baseval = (baseline or {}).get(objective)
    if isinstance(bval, (int, float)) and isinstance(baseval, (int, float)):
        delta = float(bval) - float(baseval)
        direction = "降低" if objective in _LOWER_IS_BETTER else "提升"
        return f"推荐参数相比基线, {objective} {direction} {abs(delta):.4f} (基线 {baseval:.4f} → {bval:.4f})。"
    return f"推荐参数 {objective} = {bval}。"
