import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Bot, CheckCircle2, Loader2, Play, Sparkles } from 'lucide-react'
import { api, type AiParamIterateResult, type StrategyDetail } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { toast } from '@/components/Toast'
import { DatePicker } from '@/components/DatePicker'
import { applyStrategyParams } from '@/lib/strategyOverrides'
import { visibleParams, paramDisplayLabel } from '@/lib/strategyParams'
import {
  INPUT_CLS,
  PRIMARY_OBJECTIVES,
  StrategySelect,
} from './components/paramSweep'

const TODAY = new Date().toISOString().slice(0, 10)
const ONE_YEAR_AGO = new Date(Date.now() - 365 * 864e5).toISOString().slice(0, 10)

function fmtStat(key: string, v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return '—'
  if (key === 'n_trades') return String(Math.round(v))
  if (['total_return', 'annual_return', 'max_drawdown', 'win_rate'].includes(key)) {
    return (v * 100).toFixed(2) + '%'
  }
  return v.toFixed(3)
}

const STAT_COLS: { key: string; label: string }[] = [
  { key: 'sharpe', label: '夏普' },
  { key: 'sortino', label: '索提诺' },
  { key: 'max_drawdown', label: '最大回撤' },
  { key: 'total_return', label: '总收益' },
  { key: 'win_rate', label: '胜率' },
  { key: 'n_trades', label: '交易数' },
]

/** 已有策略的 AI 参数迭代 — AI 只读回测试参数, 人决定是否应用。 */
export function AiParamOptimizer() {
  const { data: stratData } = useQuery({
    queryKey: QK.strategyList(),
    queryFn: () => api.strategyList(),
  })
  const strategies: StrategyDetail[] = stratData?.strategies ?? []

  const [strategyId, setStrategyId] = useState('')
  const [objective, setObjective] = useState('sharpe')
  const [start, setStart] = useState(ONE_YEAR_AGO)
  const [end, setEnd] = useState(TODAY)
  const [maxTrials, setMaxTrials] = useState(6)
  const [instruction, setInstruction] = useState('')
  // null = 默认全选; 数组 = 用户自定义 (可为空, 表示不迭代任何参数)
  const [enabledParams, setEnabledParams] = useState<string[] | null>(null)
  const [running, setRunning] = useState(false)
  const [applying, setApplying] = useState(false)
  const [result, setResult] = useState<AiParamIterateResult | null>(null)
  const [error, setError] = useState('')

  const selected = strategies.find(s => s.id === strategyId)
  const params = selected ? visibleParams(selected.params, selected.params_defaults) : []
  const allParamIds = params.map(p => p.id)
  const chosenIds = enabledParams === null ? allParamIds : enabledParams

  const toggleParam = (id: string) => {
    setEnabledParams(prev => {
      const effective = prev === null ? allParamIds : prev
      const next = effective.includes(id) ? effective.filter(x => x !== id) : [...effective, id]
      return next.length === allParamIds.length ? null : next
    })
  }

  const onRun = async () => {
    if (!strategyId || running) return
    setRunning(true); setError(''); setResult(null)
    try {
      const res = await api.strategyAiIterateParams({
        strategy_id: strategyId,
        objective,
        max_trials: maxTrials,
        instruction: instruction.trim(),
        param_ids: chosenIds,
        start, end,
      })
      setResult(res)
      if (!res.best_params) toast('未取得有效回测指标, 可调整区间或重试', 'error')
    } catch (e) {
      setError(String((e as Error)?.message || e))
    } finally {
      setRunning(false)
    }
  }

  const onApply = async () => {
    if (!result?.best_params || !selected || applying) return
    const note = result.summary || `AI 参数迭代推荐 (目标: ${objective})`
    if (!window.confirm(`将推荐参数应用到策略「${selected.name}」?\n${note}\n(写入策略配置, 可在策略页查看/还原)`)) return
    setApplying(true)
    try {
      await applyStrategyParams(selected, result.best_params)
      toast('已应用到策略配置 (策略页可还原)', 'success')
    } catch (e) {
      toast(`应用失败 · ${String((e as Error)?.message || e)}`, 'error')
    } finally {
      setApplying(false)
    }
  }

  const bestTrial = result?.trials.find(t => t.is_baseline === false
    && result.best_params
    && JSON.stringify(t.params) === JSON.stringify(result.best_params))

  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-[320px_minmax(0,1fr)] h-full min-h-0 overflow-hidden">
      {/* ── 配置面板 ── */}
      <div className="space-y-3 rounded-card border border-border bg-surface p-4 overflow-y-auto min-h-0">
        <div className="flex items-center gap-2 text-xs text-secondary">
          <Bot className="h-4 w-4 text-emerald-400" />
          <span>AI 只读回测试参数, 不改动策略代码; 结果需你确认后才应用</span>
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-medium text-secondary">策略</label>
          <StrategySelect strategies={strategies} value={strategyId} onChange={id => { setStrategyId(id); setResult(null) }} />
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-medium text-secondary">优化目标</label>
          <select value={objective} onChange={e => setObjective(e.target.value)} className={INPUT_CLS}>
            {PRIMARY_OBJECTIVES.map(o => <option key={o.id} value={o.id}>{o.label}</option>)}
          </select>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-secondary">起始</label>
            <DatePicker value={start} onChange={setStart} />
          </div>
          <div>
            <label className="mb-1.5 block text-xs font-medium text-secondary">结束</label>
            <DatePicker value={end} onChange={setEnd} />
          </div>
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-medium text-secondary">试验次数 (含基线对照)</label>
          <select value={maxTrials} onChange={e => setMaxTrials(Number(e.target.value))} className={INPUT_CLS}>
            {[4, 6, 8, 10].map(n => <option key={n} value={n}>{n} 次</option>)}
          </select>
          <div className="mt-1 text-[10px] text-muted">每轮回测耗时较长, 次数越多越慢</div>
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-medium text-secondary">补充优化意图 (可选)</label>
          <textarea
            value={instruction}
            onChange={e => setInstruction(e.target.value)}
            placeholder="例如: 更看重夏普, 最大回撤控制在 15% 以内, 交易数不要少于 20"
            className={`${INPUT_CLS} h-20 resize-none`}
          />
        </div>

        {params.length > 0 && (
          <div>
            <label className="mb-1.5 block text-xs font-medium text-secondary">
              参与迭代的参数 (默认全选)
            </label>
            <div className="space-y-1 rounded-input border border-border/60 bg-elevated/30 p-2">
              {params.map(p => (
                <label key={p.id} className="flex items-center gap-2 text-[11px] text-secondary cursor-pointer">
                  <input
                    type="checkbox"
                    checked={chosenIds.includes(p.id)}
                    onChange={() => toggleParam(p.id)}
                    className="accent-accent"
                  />
                  <span className="truncate">{paramDisplayLabel(p)}</span>
                  <span className="ml-auto text-muted">当前 {String(selected?.params_defaults?.[p.id] ?? p.default)}</span>
                </label>
              ))}
            </div>
          </div>
        )}

        {error && (
          <div className="rounded-input border border-red-500/30 bg-red-500/10 px-3 py-2 text-[11px] text-red-400">{error}</div>
        )}

        <button
          onClick={onRun}
          disabled={!strategyId || running || chosenIds.length === 0 || start >= end}
          className="inline-flex w-full items-center justify-center gap-1.5 rounded-btn bg-accent px-3 py-2 text-xs font-medium text-white hover:opacity-90 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          {running ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
          {running ? 'AI 迭代中…' : '开始 AI 参数迭代'}
        </button>
      </div>

      {/* ── 结果面板 ── */}
      <div className="min-h-0 rounded-card border border-border bg-surface p-4 overflow-y-auto">
        {!result && !running && (
          <div className="flex h-full flex-col items-center justify-center gap-2 text-center text-secondary">
            <Sparkles className="h-7 w-7 text-muted" />
            <div className="text-sm font-medium">AI 参数迭代</div>
            <div className="max-w-md text-xs text-muted leading-relaxed">
              选择策略与优化目标后, AI 会在你指定的区间内先用当前参数回测基线,
              再有界地尝试参数组合; 每轮的指标都会列在下表, 由你判断是否应用最优参数。
            </div>
          </div>
        )}

        {running && (
          <div className="flex h-full flex-col items-center justify-center gap-2 text-center text-secondary">
            <Loader2 className="h-7 w-7 animate-spin text-accent" />
            <div className="text-sm">AI 正在回测试参数…</div>
            <div className="text-xs text-muted">耗时取决于试验次数与数据量, 请稍候</div>
          </div>
        )}

        {result && (
          <div className="space-y-4">
            {result.best_params && (
              <div className="rounded-card border border-accent/30 bg-accent/5 p-3">
                <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-accent">
                  <CheckCircle2 className="h-3.5 w-3.5" /> AI 推荐参数
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(result.best_params).map(([k, v]) => (
                    <span key={k} className="rounded-full border border-border bg-surface px-2 py-0.5 text-[11px]">{k}: {String(v)}</span>
                  ))}
                </div>
                {result.summary && <div className="mt-2 text-[11px] text-secondary">{result.summary}</div>}
                <button
                  onClick={onApply}
                  disabled={applying}
                  className="mt-2.5 inline-flex items-center gap-1.5 rounded-btn bg-accent px-3 py-1.5 text-[11px] font-medium text-white hover:opacity-90 disabled:opacity-40"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" /> {applying ? '应用中…' : '应用参数到策略'}
                </button>
              </div>
            )}

            <div className="text-xs text-secondary">
              共 {result.trials.length} 次回测 · 目标 {result.objective}
              {result.start && result.end && ` · ${result.start} ~ ${result.end}`}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border text-secondary">
                    <th className="px-2 py-1.5 text-left">轮次</th>
                    <th className="px-2 py-1.5 text-left">参数</th>
                    {STAT_COLS.map(c => <th key={c.key} className="px-2 py-1.5 text-right">{c.label}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {result.trials.map(t => {
                    const isBest = result.best_params && bestTrial?.trial === t.trial
                    return (
                      <tr key={t.trial} className={`border-b border-border/40 ${isBest ? 'bg-accent/5' : ''}`}>
                        <td className="px-2 py-1.5 text-secondary">
                          {t.is_baseline ? '基线' : `#${t.trial}`}
                          {isBest && <span className="ml-1 text-accent">★</span>}
                        </td>
                        <td className="px-2 py-1.5">
                          <span className="text-foreground">
                            {Object.entries(t.params).filter(([k]) => chosenIds.includes(k)).map(([k, v]) => `${k}=${String(v)}`).join(', ')}
                          </span>
                          {t.backtest_error && <span className="ml-2 text-red-400">{t.backtest_error.slice(0, 40)}</span>}
                        </td>
                        {STAT_COLS.map(c => (
                          <td key={c.key} className="px-2 py-1.5 text-right">{fmtStat(c.key, t.stats?.[c.key])}</td>
                        ))}
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            <div className="text-[10px] text-muted">
              注: 交易数过少的试验在选优时会被降权排除; 相邻参数表现接近的「高原」比孤峰更稳健。
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
