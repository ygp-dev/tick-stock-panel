// 新建策略「默认基础参数」设置: 策略页右上角齿轮入口。
// 保存后, 之后新建的策略 (自定义模板 + AI 生成) 的 META.basic_filter 默认使用这套值。
// 「一键应用到全部策略」: 二次确认后把基础过滤项 PATCH 到所有股票策略的 override;
// 乖离角例外 —— 它是策略层参数, 只写 params.bias_angle_max (按策略自身 ma_period 计算),
// 不写进 basic_filter, 也不碰各策略其它已调参数/评分。并同步存为默认配置。
import { useEffect, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, SlidersHorizontal, RotateCcw, Save, Zap } from 'lucide-react'
import { Modal } from '@/components/Modal'
import { toast } from '@/components/Toast'
import { storage, type DefaultStrategyBasicFilter } from '@/lib/storage'
import { color } from '@/lib/colors'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { selectableStrategies } from '@/lib/strategyLibrary'
import { RangeField, ALL_BOARDS } from './StrategySettingsDialog'

/** 与自定义策略模板内置默认一致 (CUSTOM_TEMPLATE 的 basic_filter 段) */
export const BUILTIN_DEFAULT_BASIC_FILTER: DefaultStrategyBasicFilter = {
  price_min: 5, price_max: 200,
  float_cap_min: 30e8, float_cap_max: 1500e8,
  amount_min: null, amount_max: null,
  turnover_min: 1, turnover_max: null,
  ma25_slope_min: null, ma25_gap_max: null,
  bias_angle_max: 1,
  exclude_st: true,
  boards: ['沪主板', '深主板', '创业板', '科创板'],
}

export function loadDefaultBasicFilter(): DefaultStrategyBasicFilter {
  const saved = storage.defaultStrategyBasicFilter.get(null)
  // 已下线的字段一律置空/剥除, 避免历史配置里的残留条件继续静默过滤:
  // ma25_slope_min / ma25_gap_max / price_angle_diff_max (旧价差角度口径)
  const cleaned = saved
    ? { ...BUILTIN_DEFAULT_BASIC_FILTER, ...saved, ma25_gap_max: null, ma25_slope_min: null }
    : { ...BUILTIN_DEFAULT_BASIC_FILTER }
  delete (cleaned as Record<string, any>).price_angle_diff_max
  return cleaned
}

interface Props {
  show: boolean
  onClose: () => void
  /** 应用完成回调 (带上被应用的策略 ID): 供选股页立即重跑, 否则页面仍显示旧缓存。 */
  onApplied?: (strategyIds: string[]) => void
}

export function DefaultStrategyParamsDialog({ show, onClose, onApplied }: Props) {
  const [bf, setBf] = useState<DefaultStrategyBasicFilter>(() => loadDefaultBasicFilter())
  // 一键应用: idle → confirm (二次确认) → applying (分批 PATCH) → idle
  const [applyPhase, setApplyPhase] = useState<'idle' | 'confirm' | 'applying'>('idle')
  const [applyProgress, setApplyProgress] = useState({ done: 0, total: 0, failed: 0 })
  /** 正在逐项应用的字段标签 (null = 空闲) */
  const [applyingField, setApplyingField] = useState<string | null>(null)
  const qc = useQueryClient()

  // 全部股票策略 (与策略页同一 query key, 复用缓存); 仅弹窗打开时启用
  const strategiesQuery = useQuery({
    queryKey: [...QK.screenerStrategies('all'), 'all'],
    queryFn: () => api.screenerStrategies(undefined, 'all'),
    enabled: show,
  })
  const strategyChoices = selectableStrategies(strategiesQuery.data?.presets ?? [])
  const strategyCount = strategyChoices.length

  // 重新打开时重置表单与一键应用状态
  useEffect(() => {
    if (show) {
      setBf(loadDefaultBasicFilter())
      setApplyPhase('idle')
      setApplyProgress({ done: 0, total: 0, failed: 0 })
      setApplyingField(null)
    }
  }, [show])

  if (!show) return null

  const set = <K extends keyof DefaultStrategyBasicFilter>(key: K, value: DefaultStrategyBasicFilter[K]) =>
    setBf(prev => ({ ...prev, [key]: value }))

  const save = () => {
    storage.defaultStrategyBasicFilter.set(bf)
    toast('默认基础参数已保存，之后新建的策略将默认使用', 'success')
    onClose()
  }

  const applyToAll = async () => {
    const ids = strategyChoices.map(p => p.id)
    if (!ids.length) return
    setApplyPhase('applying')
    setApplyProgress({ done: 0, total: ids.length, failed: 0 })
    // 小并发分批 PATCH: 基础过滤项整体写入, 但乖离角从 basic_filter 中剥离 ——
    // 它只作为策略参数 params.bias_angle_max 生效, 按策略自身 ma_period (MA25/MA120) 计算。
    // 后端 basic_filter / params 都做字段级合并, 不会冲掉策略其它已调项。
    let failed = 0
    const CHUNK = 8
    const { bias_angle_max, ...basicOnly } = bf
    const paramPatch = { bias_angle_max }
    for (let i = 0; i < ids.length; i += CHUNK) {
      const results = await Promise.allSettled(
        ids.slice(i, i + CHUNK).map(id => api.strategyPatchConfig(id, { basic_filter: basicOnly, params: paramPatch })),
      )
      failed += results.filter(r => r.status === 'rejected').length
      setApplyProgress({ done: Math.min(i + CHUNK, ids.length), total: ids.length, failed })
    }
    // 应用即所见: 当前参数同时存为默认配置, 新建策略与存量策略保持一致
    storage.defaultStrategyBasicFilter.set(bf)
    qc.invalidateQueries({ queryKey: ['screener-strategies'] })
    setApplyPhase('idle')
    // 配置变了但结果缓存不会自动作废 (后端已摘掉这批策略的旧结果),
    // 这里触发一次重跑, 让页面数字立刻反映新参数。
    onApplied?.(ids)
    if (failed === 0) {
      toast(`已应用到全部 ${ids.length} 个策略，并保存为默认配置；正在重跑`, 'success')
    } else {
      toast(`已应用 ${ids.length - failed}/${ids.length} 个策略（${failed} 个失败），并保存为默认配置`, 'error')
    }
  }

  /** 把单个字段 (或一组字段, 如价格的 min/max) 应用到全部策略。 */
  const applyFields = async (keys: (keyof DefaultStrategyBasicFilter)[], label: string) => {
    const ids = strategyChoices.map(p => p.id)
    if (!ids.length || applyingField) return
    const patch: Record<string, any> = {}
    for (const k of keys) patch[k] = bf[k]
    // 乖离角只属于策略层: 单项应用时只写 params, 不进 basic_filter。
    const isBias = keys.includes('bias_angle_max')
    const paramPatch = isBias ? { bias_angle_max: bf.bias_angle_max } : null
    setApplyingField(label)
    let failed = 0
    const CHUNK = 8
    for (let i = 0; i < ids.length; i += CHUNK) {
      const results = await Promise.allSettled(
        ids.slice(i, i + CHUNK).map(id => api.strategyPatchConfig(id,
          isBias
            ? { params: paramPatch! }
            : { basic_filter: patch },
        )),
      )
      failed += results.filter(r => r.status === 'rejected').length
    }
    // 同步该项到默认配置, 之后新建策略沿用; 其它未应用的编辑不写入。
    const saved = loadDefaultBasicFilter()
    storage.defaultStrategyBasicFilter.set({ ...saved, ...patch })
    qc.invalidateQueries({ queryKey: ['screener-strategies'] })
    setApplyingField(null)
    onApplied?.(ids)
    if (failed === 0) {
      toast(`已把「${label}」应用到全部 ${ids.length} 个策略，正在重跑`, 'success')
    } else {
      toast(`「${label}」已应用 ${ids.length - failed}/${ids.length} 个策略（${failed} 失败）`, 'error')
    }
  }

  const ApplyFieldButton = ({ label, keys }: { label: string; keys: (keyof DefaultStrategyBasicFilter)[] }) => (
    <button
      type="button"
      onClick={() => void applyFields(keys, label)}
      disabled={!strategyCount || applyingField !== null}
      title={`把「${label}」当前值应用到全部股票策略`}
      className="inline-flex shrink-0 items-center gap-1 rounded border border-border bg-base px-1.5 py-0.5 text-[10px] text-muted hover:text-accent hover:border-accent/40 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
    >
      {applyingField === label
        ? <span className="h-2.5 w-2.5 rounded-full border border-accent/30 border-t-accent animate-spin" />
        : <Check className="h-2.5 w-2.5" />}
      应用
    </button>
  )

  return (
    <Modal
      onClose={onClose}
      labelledBy="default-strategy-params-title"
      overlayClassName="fixed inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-sm"
      panelClassName="w-[520px] max-w-[94vw] max-h-[86vh] bg-surface/95 backdrop-blur-xl border border-border/50 rounded-2xl shadow-2xl flex flex-col overflow-hidden"
    >
      {/* 标题 */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-border/50">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-accent" />
          <span id="default-strategy-params-title" className="text-sm font-semibold text-foreground">默认基础参数</span>
        </div>
        <button onClick={onClose} className="p-1 rounded hover:bg-elevated text-muted hover:text-foreground transition-colors cursor-pointer" title="关闭">
          <svg className="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M18 6 6 18M6 6l12 12" /></svg>
        </button>
      </div>

      {/* 内容 */}
      <div className="flex-1 overflow-y-auto px-4 py-3 space-y-2">
        <p className="text-[11px] text-muted leading-relaxed">
          之后新建的策略（含 AI 生成）将默认使用以下基础过滤参数；已存在的策略不受影响。
          每行右侧「应用」只把该项同步到全部存量策略，底部「一键应用」则同步全部参数。
        </p>
        <div className="space-y-2">
          <div className="flex items-center gap-1.5">
            <div className="min-w-0 flex-1">
              <RangeField label="价格" minVal={bf.price_min} maxVal={bf.price_max} onMinChange={v => set('price_min', v)} onMaxChange={v => set('price_max', v)} unit="元" step="1" />
            </div>
            <ApplyFieldButton label="价格" keys={['price_min', 'price_max']} />
          </div>
          <div className="flex items-center gap-1.5">
            <div className="min-w-0 flex-1">
              <RangeField label="流通市值" minVal={bf.float_cap_min != null ? bf.float_cap_min / 1e8 : null} maxVal={bf.float_cap_max != null ? bf.float_cap_max / 1e8 : null} onMinChange={v => set('float_cap_min', v != null ? v * 1e8 : null)} onMaxChange={v => set('float_cap_max', v != null ? v * 1e8 : null)} unit="亿" step="5" />
            </div>
            <ApplyFieldButton label="流通市值" keys={['float_cap_min', 'float_cap_max']} />
          </div>
          <div className="flex items-center gap-1.5">
            <div className="min-w-0 flex-1">
              <RangeField label="成交额" minVal={bf.amount_min != null ? bf.amount_min / 1e8 : null} maxVal={bf.amount_max != null ? bf.amount_max / 1e8 : null} onMinChange={v => set('amount_min', v != null ? v * 1e8 : null)} onMaxChange={v => set('amount_max', v != null ? v * 1e8 : null)} unit="亿" step="0.5" />
            </div>
            <ApplyFieldButton label="成交额" keys={['amount_min', 'amount_max']} />
          </div>
          <div className="flex items-center gap-1.5">
            <div className="min-w-0 flex-1">
              <RangeField label="换手率" minVal={bf.turnover_min} maxVal={bf.turnover_max} onMinChange={v => set('turnover_min', v)} onMaxChange={v => set('turnover_max', v)} unit="%" step="0.5" />
            </div>
            <ApplyFieldButton label="换手率" keys={['turnover_min', 'turnover_max']} />
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-[88px] shrink-0 text-right text-[11px] leading-4 text-secondary">乖离角</span>
            <input
              type="number"
              value={bf.bias_angle_max ?? ''}
              onChange={e => set('bias_angle_max', e.target.value === '' ? null : Number(e.target.value))}
              placeholder="1"
              step="0.5"
              title="乖离角 = ATAN((股价−MA)/MA)×180/π, 属策略层参数, 按策略自身 MA 计算: MA120 策略用 MA120, MA25 策略用 MA25。点应用只写各策略的策略参数, 不影响基础过滤。留空=不限。1° ≈ 乖离率 1.75%。"
              className="h-7 w-[84px] rounded-[6px] border border-border bg-base px-2 text-center text-xs font-mono text-foreground focus:outline-none focus:border-accent/50"
            />
            <span className="shrink-0 text-[10px] text-muted">°</span>
            <span className="min-w-0 flex-1 text-[10px] leading-tight text-muted">
              策略层参数，按策略自身 MA 计算；应用只写策略参数
            </span>
            <ApplyFieldButton label="乖离角" keys={['bias_angle_max']} />
          </div>
          <div className="flex items-start gap-1.5">
            <span className="text-[11px] text-secondary w-16 shrink-0 text-right pt-0.5">板块</span>
            <div className="flex flex-1 flex-wrap gap-0.5">
              {ALL_BOARDS.map(b => {
                const active = bf.boards.includes(b)
                return (
                  <button key={b} onClick={() => { const next = active ? bf.boards.filter(x => x !== b) : [...bf.boards, b]; set('boards', next.length === 0 ? [...ALL_BOARDS] : next) }}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-medium border transition-colors cursor-pointer ${active ? `${color.select.border} ${color.select.bgLight} ${color.select.text}` : `border-border bg-base text-muted ${color.select.borderHover}`}`}>{b}</button>
                )
              })}
            </div>
            <ApplyFieldButton label="板块" keys={['boards']} />
          </div>
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-secondary w-16 shrink-0 text-right">ST</span>
            <button onClick={() => set('exclude_st', !bf.exclude_st)}
              className={`px-1.5 py-0.5 rounded text-[10px] font-medium border transition-colors cursor-pointer ${bf.exclude_st ? 'border-danger/40 bg-danger/10 text-danger' : 'border-border bg-base text-muted hover:border-danger/30'}`}>{bf.exclude_st ? '排除' : '包含'}</button>
            <span className="flex-1" />
            <ApplyFieldButton label="ST" keys={['exclude_st']} />
          </div>
        </div>
      </div>

      {/* 一键应用到全部存量策略 */}
      <div className="px-4 py-3 border-t border-border/50">
        {applyPhase === 'idle' && (
          <button onClick={() => setApplyPhase('confirm')} disabled={!strategyCount}
            title="把当前参数写入全部股票策略的基础参数（不影响各策略已调的其他配置）"
            className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-btn text-xs font-medium
              border border-amber-500/40 bg-amber-500/10 text-amber-500 hover:bg-amber-500/20
              transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed">
            <Zap className="h-3 w-3" />
            一键应用到全部策略{strategyCount ? `（${strategyCount} 个）` : ''}
          </button>
        )}
        {applyPhase === 'confirm' && (
          <div className="flex items-center gap-2">
            <span className="flex-1 text-[11px] text-muted leading-tight">
              将覆盖全部 <span className="text-amber-500 font-medium">{strategyCount}</span> 个策略的基础参数（只动基础过滤，不碰各策略的参数/评分），重跑后生效。
            </span>
            <button onClick={() => setApplyPhase('idle')}
              className="px-2.5 py-1.5 rounded-btn text-xs text-secondary border border-border hover:text-foreground transition-colors cursor-pointer shrink-0">取消</button>
            <button onClick={applyToAll}
              className="px-3 py-1.5 rounded-btn text-xs font-medium text-white bg-amber-500 hover:bg-amber-500/90 transition-colors cursor-pointer shrink-0">确认覆盖</button>
          </div>
        )}
        {applyPhase === 'applying' && (
          <div className="flex items-center justify-center gap-2 px-3 py-1.5 rounded-btn text-xs text-muted border border-border/50 bg-elevated/50">
            <span className="h-3 w-3 rounded-full border-2 border-amber-500/30 border-t-amber-500 animate-spin" />
            应用中 {applyProgress.done}/{applyProgress.total}
            {applyProgress.failed > 0 && <span className="text-danger">（{applyProgress.failed} 失败）</span>}
          </div>
        )}
      </div>

      {/* 底部按钮 */}
      <div className="flex items-center justify-between gap-2 px-4 py-3 border-t border-border/50">
        <button onClick={() => setBf({ ...BUILTIN_DEFAULT_BASIC_FILTER })}
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-btn text-xs text-muted border border-border hover:text-foreground hover:border-accent/40 transition-colors cursor-pointer">
          <RotateCcw className="h-3 w-3" />
          恢复默认
        </button>
        <div className="flex items-center gap-2">
          <button onClick={onClose} className="px-3 py-1.5 rounded-btn text-xs text-secondary border border-border hover:text-foreground transition-colors cursor-pointer">取消</button>
          <button onClick={save}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-btn text-xs font-medium text-white bg-accent hover:bg-accent/90 transition-colors cursor-pointer">
            <Save className="h-3 w-3" />
            保存
          </button>
        </div>
      </div>
    </Modal>
  )
}
