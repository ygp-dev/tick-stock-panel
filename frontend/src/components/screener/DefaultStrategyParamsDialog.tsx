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
  // 选后审: 开关默认全关 (不影响现有结果), 阈值给默认值, 打开开关即按默认值生效
  post_macd_enabled: false,
  post_quarter_low_enabled: false, post_quarter_low_max: 0.3,
  post_daily_low_enabled: false, post_daily_low_max: 0.3,
  post_chip_low_enabled: false, post_chip_low_max: 0.3,
  post_chip_single_peak: false,
  post_f10_risk_exclude: false,
  post_interval_gain_enabled: false, post_interval_gain_max: 0.2, post_interval_days: 20,
  post_turnover_enabled: false, post_turnover_min: 3, post_turnover_max: 15,
  post_main_inflow_positive: false,
  post_stand_firm: false,
}

/** 归属策略层 params 的键 (其余键写入 basic_filter)。乖离角 + 全部选后审字段。 */
export const PARAM_LAYER_KEYS = new Set<keyof DefaultStrategyBasicFilter>([
  'bias_angle_max',
  'post_macd_enabled',
  'post_quarter_low_enabled', 'post_quarter_low_max',
  'post_daily_low_enabled', 'post_daily_low_max',
  'post_chip_low_enabled', 'post_chip_low_max',
  'post_chip_single_peak',
  'post_f10_risk_exclude',
  'post_interval_gain_enabled', 'post_interval_gain_max', 'post_interval_days',
  'post_turnover_enabled', 'post_turnover_min', 'post_turnover_max',
  'post_main_inflow_positive',
  'post_stand_firm',
])

/** 把待应用的字段拆成 basic_filter 与 params 两包 (后端两者都是字段级合并)。 */
function splitFields(
  bf: DefaultStrategyBasicFilter,
  keys?: (keyof DefaultStrategyBasicFilter)[],
): { basic: Record<string, any>; params: Record<string, any> } {
  const basic: Record<string, any> = {}
  const params: Record<string, any> = {}
  const list = keys ?? (Object.keys(bf) as (keyof DefaultStrategyBasicFilter)[])
  for (const k of list) {
    if (PARAM_LAYER_KEYS.has(k)) params[k] = bf[k]
    else basic[k] = bf[k]
  }
  return { basic, params }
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

// 选后审行的小控件: 开关 + 数值输入
function PostToggle({ checked, onChange }: { checked: boolean; onChange: () => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={onChange}
      className={`relative inline-flex h-4 w-7 shrink-0 items-center rounded-full transition-colors cursor-pointer ${
        checked ? 'bg-accent' : 'bg-elevated'
      }`}
    >
      <span className={`inline-block h-3 w-3 rounded-full bg-white shadow-sm transition-transform duration-200 ${
        checked ? 'translate-x-[14px]' : 'translate-x-0.5'
      }`} />
    </button>
  )
}

function PostNumInput({
  value, onChange, step = 0.05, title, width = 'w-[64px]',
}: {
  value: number | null
  onChange: (v: number | null) => void
  step?: number
  title: string
  width?: string
}) {
  return (
    <input
      type="number"
      value={value ?? ''}
      step={step}
      title={title}
      onChange={e => onChange(e.target.value === '' ? null : Number(e.target.value))}
      className={`h-7 ${width} rounded-[6px] border border-border bg-base px-2 text-center text-xs font-mono text-foreground focus:outline-none focus:border-accent/50`}
    />
  )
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
    // 小并发分批 PATCH: 基础过滤项写入 basic_filter; 乖离角与选后审字段属策略层,
    // 写入 params (后端 basic_filter / params 都做字段级合并, 不冲掉策略其它已调项)。
    let failed = 0
    const CHUNK = 8
    const { basic, params } = splitFields(bf)
    for (let i = 0; i < ids.length; i += CHUNK) {
      const results = await Promise.allSettled(
        ids.slice(i, i + CHUNK).map(id => api.strategyPatchConfig(id, { basic_filter: basic, params })),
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

  /** 把单个字段 (或一组字段) 应用到全部策略: 自动分流 basic_filter / params。 */
  const applyFields = async (keys: (keyof DefaultStrategyBasicFilter)[], label: string) => {
    const ids = strategyChoices.map(p => p.id)
    if (!ids.length || applyingField) return
    const { basic, params } = splitFields(bf, keys)
    const payload: Record<string, any> = {}
    if (Object.keys(basic).length) payload.basic_filter = basic
    if (Object.keys(params).length) payload.params = params
    setApplyingField(label)
    let failed = 0
    const CHUNK = 8
    for (let i = 0; i < ids.length; i += CHUNK) {
      const results = await Promise.allSettled(
        ids.slice(i, i + CHUNK).map(id => api.strategyPatchConfig(id, payload)),
      )
      failed += results.filter(r => r.status === 'rejected').length
    }
    // 同步该项到默认配置, 之后新建策略沿用; 其它未应用的编辑不写入。
    const saved = loadDefaultBasicFilter()
    const patch: Record<string, any> = {}
    for (const k of keys) patch[k] = bf[k]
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
          每行右侧「应用」只把该项同步到全部存量策略（含乖离角与选后审开关/阈值），底部「一键应用」则同步全部参数。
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

          {/* ── 选后审过滤: 策略层 params, 开关默认全关, 阈值带默认值 ── */}
          <div className="mt-3 border-t border-border/40 pt-2 space-y-1.5">
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-[11px] font-medium text-foreground">选后审过滤</span>
              <span className="text-[10px] leading-tight text-muted text-right">开关默认全关；打开后按右侧默认阈值生效，可逐项或一键同步到全部策略</span>
            </div>

            <div className="flex items-center gap-1.5" title="DIF > DEA (多头排列) 且 MACD 柱 > 0">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">MACD多头</span>
              <PostToggle checked={bf.post_macd_enabled} onChange={() => set('post_macd_enabled', !bf.post_macd_enabled)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_macd_enabled ? '开' : '关'}</span>
              <span className="min-w-0 flex-1 truncate text-[10px] text-muted/70">DIF&gt;DEA 且柱&gt;0</span>
              <ApplyFieldButton label="MACD多头" keys={['post_macd_enabled']} />
            </div>

            <div className="flex items-center gap-1.5" title="现价处于近 60 交易日的价格区间分位 ≤ 阈值 (0~1, 越小越低位)">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">季K低位</span>
              <PostToggle checked={bf.post_quarter_low_enabled} onChange={() => set('post_quarter_low_enabled', !bf.post_quarter_low_enabled)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_quarter_low_enabled ? '开' : '关'}</span>
              <span className="text-[10px] text-muted">分位≤</span>
              <PostNumInput value={bf.post_quarter_low_max} onChange={v => set('post_quarter_low_max', v)} title="季K低位分位上限 (0~1)" />
              <span className="flex-1" />
              <ApplyFieldButton label="季K低位" keys={['post_quarter_low_enabled', 'post_quarter_low_max']} />
            </div>

            <div className="flex items-center gap-1.5" title="现价处于近 250 交易日的价格区间分位 ≤ 阈值 (0~1, 越小越低位)">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">日K低位</span>
              <PostToggle checked={bf.post_daily_low_enabled} onChange={() => set('post_daily_low_enabled', !bf.post_daily_low_enabled)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_daily_low_enabled ? '开' : '关'}</span>
              <span className="text-[10px] text-muted">分位≤</span>
              <PostNumInput value={bf.post_daily_low_max} onChange={v => set('post_daily_low_max', v)} title="日K低位分位上限 (0~1)" />
              <span className="flex-1" />
              <ApplyFieldButton label="日K低位" keys={['post_daily_low_enabled', 'post_daily_low_max']} />
            </div>

            <div className="flex items-center gap-1.5" title="筹码峰位所处价格区间分位 ≤ 阈值 (0~1, 越小越低位)">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">筹码低位</span>
              <PostToggle checked={bf.post_chip_low_enabled} onChange={() => set('post_chip_low_enabled', !bf.post_chip_low_enabled)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_chip_low_enabled ? '开' : '关'}</span>
              <span className="text-[10px] text-muted">分位≤</span>
              <PostNumInput value={bf.post_chip_low_max} onChange={v => set('post_chip_low_max', v)} title="筹码峰位分位上限 (0~1)" />
              <span className="flex-1" />
              <ApplyFieldButton label="筹码低位" keys={['post_chip_low_enabled', 'post_chip_low_max']} />
            </div>

            <div className="flex items-center gap-1.5" title="单峰密集且峰位价 < 平均成本">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">筹码单峰</span>
              <PostToggle checked={bf.post_chip_single_peak} onChange={() => set('post_chip_single_peak', !bf.post_chip_single_peak)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_chip_single_peak ? '开' : '关'}</span>
              <span className="min-w-0 flex-1 truncate text-[10px] text-muted/70">单峰且峰位&lt;平均成本</span>
              <ApplyFieldButton label="筹码单峰" keys={['post_chip_single_peak']} />
            </div>

            <div className="flex items-center gap-1.5" title="处罚/诉讼/问询函/业绩预亏/高比例质押等风险公告命中即剔除">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">F10风险</span>
              <PostToggle checked={bf.post_f10_risk_exclude} onChange={() => set('post_f10_risk_exclude', !bf.post_f10_risk_exclude)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_f10_risk_exclude ? '开' : '关'}</span>
              <span className="min-w-0 flex-1 truncate text-[10px] text-muted/70">风险公告命中即剔除</span>
              <ApplyFieldButton label="F10风险" keys={['post_f10_risk_exclude']} />
            </div>

            <div className="flex items-center gap-1.5" title="近 N 个交易日区间涨幅 ≤ 阈值 (0.2 = 20%)">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">区间涨幅</span>
              <PostToggle checked={bf.post_interval_gain_enabled} onChange={() => set('post_interval_gain_enabled', !bf.post_interval_gain_enabled)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_interval_gain_enabled ? '开' : '关'}</span>
              <span className="text-[10px] text-muted">涨幅≤</span>
              <PostNumInput value={bf.post_interval_gain_max} onChange={v => set('post_interval_gain_max', v)} title="区间涨幅上限 (0.2=20%)" />
              <PostNumInput value={bf.post_interval_days} onChange={v => set('post_interval_days', v)} step={1} width="w-[48px]" title="区间交易日数 (如 20)" />
              <span className="text-[10px] text-muted">日</span>
              <span className="flex-1" />
              <ApplyFieldButton label="区间涨幅" keys={['post_interval_gain_enabled', 'post_interval_gain_max', 'post_interval_days']} />
            </div>

            <div className="flex items-center gap-1.5" title="当日换手率落在 [下限, 上限] 百分数区间 (默认 3~15%)">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">换手率</span>
              <PostToggle checked={bf.post_turnover_enabled} onChange={() => set('post_turnover_enabled', !bf.post_turnover_enabled)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_turnover_enabled ? '开' : '关'}</span>
              <PostNumInput value={bf.post_turnover_min} onChange={v => set('post_turnover_min', v)} step={1} width="w-[56px]" title="换手率下限 (%)" />
              <span className="text-[10px] text-muted">~</span>
              <PostNumInput value={bf.post_turnover_max} onChange={v => set('post_turnover_max', v)} step={1} width="w-[56px]" title="换手率上限 (%)" />
              <span className="text-[10px] text-muted">%</span>
              <span className="flex-1" />
              <ApplyFieldButton label="选后审换手率" keys={['post_turnover_enabled', 'post_turnover_min', 'post_turnover_max']} />
            </div>

            <div className="flex items-center gap-1.5" title="主力净流入 > 0 (近似外盘 > 内盘; 依赖资金流数据覆盖)">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">主力净流入</span>
              <PostToggle checked={bf.post_main_inflow_positive} onChange={() => set('post_main_inflow_positive', !bf.post_main_inflow_positive)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_main_inflow_positive ? '开' : '关'}</span>
              <span className="min-w-0 flex-1 truncate text-[10px] text-muted/70">&gt;0 近似外盘&gt;内盘</span>
              <ApplyFieldButton label="主力净流入" keys={['post_main_inflow_positive']} />
            </div>

            <div className="flex items-center gap-1.5" title="信号次日收阳且收盘 ≥ 信号日最高价">
              <span className="w-[68px] shrink-0 text-right text-[11px] leading-4 text-secondary">站稳新高</span>
              <PostToggle checked={bf.post_stand_firm} onChange={() => set('post_stand_firm', !bf.post_stand_firm)} />
              <span className="w-3 text-[10px] text-muted/60">{bf.post_stand_firm ? '开' : '关'}</span>
              <span className="min-w-0 flex-1 truncate text-[10px] text-muted/70">次日阳线且破信号日高</span>
              <ApplyFieldButton label="站稳新高" keys={['post_stand_firm']} />
            </div>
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
              将覆盖全部 <span className="text-amber-500 font-medium">{strategyCount}</span> 个策略的基础参数与选后审开关/阈值（逐项合并，不碰各策略其它参数/评分），重跑后生效。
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
