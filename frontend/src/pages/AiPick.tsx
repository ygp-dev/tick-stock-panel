import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, BarChart3, ChevronDown, ChevronRight, Loader2, Play, RefreshCw, Sparkles, X } from 'lucide-react'
import { api, type AiPickItem, type AiPickHorizonStat, type AiPickResult, type AiPickTrackingReport } from '@/lib/api'
import { storage } from '@/lib/storage'
import { PageHeader } from '@/components/PageHeader'
import { EmptyState } from '@/components/EmptyState'
import { MarkdownRenderer } from '@/components/financials/MarkdownRenderer'
import { cn } from '@/lib/cn'

/**
 * AI 精选 — 把全部策略当日候选按个股去重后交给模型做一次横截面比较并排序,
 * 再按需逐只深挖。
 *
 * 默认视图是「全部策略」(ALL_STRATEGIES_ID): 一次看全所有策略选出的股票, 不再
 * 按策略分开跑。若从选股页带着筛选后的标的过来, 则只对这批标的排序 (结果单独缓存);
 * 仍保留单策略下拉, 方便回看某个策略自己的历史排序结果。
 *
 * 两个约束决定了这个页面的形态:
 * 1. 排序必须一次看完全部候选 (相对比较才有意义), 因此"运行"是一次长请求,
 *    4 分钟量级, 用已耗时提示代替假进度;
 * 2. 逐只分析按需流式生成并回写缓存, 第二次点开同一只不再耗 token。
 */

/** 与后端 api/ai_pick.py 的 ALL_STRATEGIES_ID 保持一致 */
const ALL_STRATEGIES_ID = '__all__'

const VERDICT_STYLE: Record<string, string> = {
  重点关注: 'text-accent border-accent/40 bg-accent/10',
  可跟踪: 'text-warning border-warning/40 bg-warning/10',
  观望: 'text-muted border-border bg-surface',
  回避: 'text-danger border-danger/40 bg-danger/10',
}

const pct = (v: number | null | undefined, nd = 2) =>
  v == null || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(nd)}%`

const num = (v: number | null | undefined, nd = 2) =>
  v == null || Number.isNaN(v) ? '—' : v.toFixed(nd)

function VerdictBadge({ verdict }: { verdict: string }) {
  return (
    <span
      className={cn(
        'inline-block whitespace-nowrap rounded border px-1.5 py-0.5 text-[10px]',
        VERDICT_STYLE[verdict] ?? VERDICT_STYLE.观望,
      )}
    >
      {verdict}
    </span>
  )
}

const BUY_STATUS_STYLE: Record<string, string> = {
  '当前可买入候选': 'text-accent border-accent/40 bg-accent/10',
  '较好机会(待确认)': 'text-warning border-warning/40 bg-warning/10',
  '等待回踩': 'text-warning border-warning/30 bg-warning/5',
  '等待突破': 'text-secondary border-border bg-surface',
  '暂不适合参与': 'text-muted border-border bg-surface',
}

function BuyStatusBadge({ item }: { item: AiPickItem }) {
  const status = item.buy_decision?.status ?? item.buy_status ?? ''
  const grade = item.buy_decision?.grade ?? item.buy_grade ?? ''
  if (!status) return <span className="text-[10px] text-muted">—</span>
  return (
    <span className="inline-flex flex-col items-start gap-0.5">
      <span
        className={cn(
          'inline-block whitespace-nowrap rounded border px-1.5 py-0.5 text-[10px]',
          BUY_STATUS_STYLE[status] ?? 'text-muted border-border bg-surface',
        )}
      >
        {status}
      </span>
      {grade && (
        <span className="whitespace-nowrap text-[9px] text-muted">
          {grade}{item.hard_gates_ok === false ? ' · 门槛未过' : ''}
        </span>
      )}
    </span>
  )
}

const pctText = (v: number | null | undefined) =>
  v == null ? '—' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`

function StatCell({ stat }: { stat: AiPickHorizonStat | undefined }) {
  if (!stat || !stat.count) return <td className="px-2 py-1.5 text-right text-muted">—</td>
  return (
    <td className="px-2 py-1.5 text-right tabular-nums">
      <span style={{ color: stat.avg_return != null && stat.avg_return >= 0 ? '#e5484d' : '#30a46c' }}>
        {pctText(stat.avg_return)}
      </span>
      <span className="ml-1.5 text-[10px] text-muted">胜{pctText(stat.win_rate)}</span>
      <span className="ml-1 text-[10px] text-muted">n{stat.count}</span>
      <div className="text-[10px] text-muted">
        {stat.pl_ratio != null && <span className="mr-1.5">盈亏{stat.pl_ratio.toFixed(2)}</span>}
        {stat.invalid_rate != null && <span>失效{(stat.invalid_rate * 100).toFixed(0)}%</span>}
      </div>
      {(stat.stop_hit_rate != null || stat.take_hit_rate != null) && (
        <div className="text-[10px] text-muted">
          {stat.stop_hit_rate != null && <span className="mr-1.5">止损触{(stat.stop_hit_rate * 100).toFixed(0)}%</span>}
          {stat.take_hit_rate != null && <span>目标触{(stat.take_hit_rate * 100).toFixed(0)}%</span>}
        </div>
      )}
      {(stat.avg_mfe != null || stat.avg_mae != null) && (
        <div className="text-[10px] text-muted">
          MFE {pctText(stat.avg_mfe)} / MAE {pctText(stat.avg_mae)}
        </div>
      )}
    </td>
  )
}

const SCORE_DIMS = [
  { key: 'trend_structure', label: '趋势结构', max: 25 },
  { key: 'entry_position', label: '买入位置', max: 25 },
  { key: 'volume_price', label: '量价配合', max: 15 },
  { key: 'rr_space', label: '盈亏比与空间', max: 20 },
  { key: 'fundamental_risk', label: '基本面与风险', max: 15 },
] as const

const BREAKOUT_STYLE: Record<string, string> = {
  突破确认: 'border-accent/40 bg-accent/10 text-accent',
  初步突破: 'border-warning/40 bg-warning/10 text-warning',
  临界观察: 'border-warning/40 bg-warning/5 text-warning',
  突破失败: 'border-danger/40 bg-danger/10 text-danger',
  未突破: 'border-border bg-surface text-muted',
  数据不足: 'border-border/60 text-muted/70',
}

function ScoreBreakdown({ p }: { p: AiPickItem }) {
  const levels = p.trade_levels
  const comp = p.data_completeness
  const bd = p.score_breakdown
  const scoreSum = bd
    ? bd.total
    : p.scores && SCORE_DIMS.every(d => p.scores?.[d.key] != null)
      ? SCORE_DIMS.reduce((sum, d) => sum + (p.scores?.[d.key] ?? 0), 0)
      : null
  const compRow = (label: string, g?: { available: number; total: number; missing: string[] }) => {
    if (!g) return null
    const miss = g.missing.length ? `（缺 ${g.missing.join('、')}）` : ''
    return (
      <span className={g.available < g.total ? 'text-warning' : 'text-muted'}>
        {label} {g.available}/{g.total}{miss}
      </span>
    )
  }
  const levelCell = (label: string, value: number | null | undefined) => (
    <div>
      <div className="text-[10px] text-muted">{label}</div>
      <div className="font-mono text-foreground">{value == null ? '—' : value.toFixed(2)}</div>
    </div>
  )
  const dec = p.buy_decision ?? null
  const gates = dec?.gates ?? p.hard_gates ?? {}
  const buyStatus = dec?.status ?? p.buy_status ?? ''
  const buyGrade = dec?.grade ?? p.buy_grade ?? ''
  const waitFor = dec?.wait_for ?? p.wait_for ?? ''
  const entryMethod = dec?.entry_method ?? p.entry_method ?? ''
  const gateEntries = Object.entries(gates)
  const ext = comp?.extended
  const signalDate = p.signal_trigger_date ?? null
  const breakoutDate = p.breakout_trigger_date ?? p.breakout_date ?? null
  const layers = p.breakout_layers ?? {}
  // 历史突破信号(只判断历史信号是否成立) vs 当前入场条件(判断当前交易机会), 严格分层。
  const historicalPrice = layers.historical_price_confirmed ?? layers.price_confirmed ?? (p.breakout_status === '突破确认')
  const historicalVolOk = layers.historical_volume_ok ?? (p.breakout_volume_ok === true)
  const historicalConfirmed = layers.historical_breakout_confirmed
    ?? (historicalPrice && historicalVolOk)
  const currentPriceReady = layers.current_price_breakout_ready
    ?? (p.raw_close != null && p.current_breakout_level != null ? p.raw_close > p.current_breakout_level : null)
  const currentVpReady = layers.current_volume_price_breakout_ready
    ?? (p.current_volume_price_breakout_ready ?? null)
  const currentEntryReady = layers.current_breakout_entry_ready
    ?? (p.current_breakout_entry_ready ?? null)
  const pullbackReady = layers.pullback_entry_ready ?? (p.pullback_entry_ready ?? null)
  const tradeMature = layers.trade_mature ?? (p.opportunity === '成熟')
  const layerChip = (label: string, ok: boolean | null | undefined, onText: string, offText: string) => (
    <span className={cn(
      'rounded border px-1.5 py-0.5 text-[10px]',
      ok === true && 'border-accent/40 bg-accent/10 text-accent',
      ok === false && 'border-border bg-surface text-muted',
      ok == null && 'border-border/60 text-muted/70',
    )}>
      {label}：{ok === true ? onText : ok === false ? offText : '—'}
    </span>
  )
  const renderItems = (items: { item: string; delta: number; detail: string }[]) => (
    items.length > 0 ? (
      items.map((it, idx) => (
        <div key={idx} className="flex items-start gap-1 text-[10px]">
          <span className="w-9 shrink-0 text-right font-mono text-warning">{it.delta > 0 ? `+${it.delta}` : it.delta}</span>
          <span className="text-secondary">{it.item}</span>
          <span className="text-muted">· {it.detail}</span>
        </div>
      ))
    ) : (
      <div className="text-[10px] text-muted">未触发扣分项</div>
    )
  )
  return (
    <div className="grid gap-4 px-5 py-3 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
      <div>
        <div className="mb-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] font-medium text-secondary">
          <span>五维波段评分与逐项扣分（程序统一规则计算）</span>
          {bd?.rule_version && <span className="font-normal text-muted">评分规则 {bd.rule_version}</span>}
          {(p.score_rule_hash || bd?.rule_hash) && (
            <span className="font-mono font-normal text-muted" title="规则代码哈希：评分/机会规则函数源码+版本；哈希变化说明规则实现变化">
              规则哈希 {(p.score_rule_hash || bd?.rule_hash || '').slice(0, 8)}
            </span>
          )}
          {(p.data_as_of || bd?.data_as_of) && <span className="font-normal text-muted">数据快照 {p.data_as_of || bd?.data_as_of}</span>}
          {(p.score_input_digest || bd?.input_digest) && (
            <span className="font-mono font-normal text-muted" title="评分输入指纹：相同数据+相同规则必得相同分数，指纹变化表示数据变化">
              指纹 {(p.score_input_digest || bd?.input_digest || '').slice(0, 8)}
            </span>
          )}
        </div>
        {comp && (
          <div className="mb-2 space-y-0.5 rounded border border-border/60 bg-surface/40 px-2 py-1.5 text-[10px]">
            <div className="flex flex-wrap gap-x-2">
              <span className="text-secondary">核心评分数据完整度 {(comp.core_pct ?? comp.overall_pct).toFixed(1)}%</span>
              {compRow('技术', comp.technical)}
              {compRow('财务', comp.financial)}
              {compRow('信号', comp.signal)}
            </div>
            <div className="flex flex-wrap gap-x-2">
              {ext?.checked && comp.extended_pct != null ? (
                <>
                  <span className={comp.extended_pct < 100 ? 'text-warning' : 'text-secondary'}>
                    扩展信息完整度 {comp.extended_pct.toFixed(1)}%
                  </span>
                  {compRow('估值', ext.groups?.valuation)}
                  {compRow('主力资金', ext.groups?.capital_flow)}
                  {compRow('机构评级', ext.groups?.ratings)}
                  {compRow('解禁/风险公告', ext.groups?.events)}
                </>
              ) : (
                <span className="text-muted">扩展信息完整度：单股分析时补齐（批量评分不含估值/机构/资金流/事件）</span>
              )}
            </div>
          </div>
        )}
        {SCORE_DIMS.map(d => {
          const val = p.scores?.[d.key]
          const dim = bd?.[d.key]
          const w = val == null ? 0 : Math.max(0, Math.min(100, (val / d.max) * 100))
          return (
            <div key={d.key} className="mb-2">
              <div className="flex items-center gap-2 text-[11px]">
                <span className="w-20 shrink-0 text-muted">{d.label}</span>
                <div className="h-1.5 flex-1 overflow-hidden rounded bg-surface">
                  <div className="h-1.5 rounded bg-accent" style={{ width: `${w}%` }} />
                </div>
                <span className="w-14 shrink-0 text-right font-mono text-foreground">
                  {val == null ? '—' : val}/{d.max}
                </span>
              </div>
              {dim ? (
                <div className="mt-0.5 space-y-0.5 leading-relaxed">
                  <div className="text-[10px] text-muted">核对：{dim.basis}</div>
                  {dim.subs && dim.subs.length > 0 ? (
                    <div className="space-y-1">
                      {dim.subs.map(sub => (
                        <div key={sub.key} className="rounded border border-border/50 bg-surface/30 px-1.5 py-1">
                          <div className="flex items-center justify-between text-[10px]">
                            <span className="text-secondary">{sub.label}</span>
                            <span className="font-mono text-foreground">{sub.score}/{sub.max}</span>
                          </div>
                          {renderItems(sub.items)}
                        </div>
                      ))}
                    </div>
                  ) : renderItems(dim.items)}
                </div>
              ) : (
                <div className="mt-0.5 text-[10px] leading-relaxed text-muted">
                  {p.score_notes?.[d.key] || '该维度无评分明细'}
                </div>
              )}
            </div>
          )
        })}
        <div className="mt-2 flex items-center justify-between border-t border-border/60 pt-1.5 text-[11px]">
          <span className="text-muted">总分（趋势25 + 位置25 + 量价15 + 盈亏空间20 + 基本面风险15）</span>
          <span className="font-mono font-semibold text-foreground">
            {scoreSum != null ? scoreSum : (p.score != null ? p.score.toFixed(0) : '—')} / 100
          </span>
        </div>
      </div>
      <div className="space-y-2.5 text-[11px]">
        <div>
          <div className="mb-1 font-medium text-secondary">波段买入决策（当前是否值得买，与质量标签独立）</div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span
              className={cn(
                'inline-block whitespace-nowrap rounded border px-1.5 py-0.5 text-[10px]',
                BUY_STATUS_STYLE[buyStatus] ?? 'text-muted border-border bg-surface',
              )}
            >
              {buyStatus || '—'}
            </span>
            <span className="text-[10px] text-muted">档位 {buyGrade || '—'} · 入场方式 {entryMethod || '—'}</span>
          </div>
          {gateEntries.length > 0 && (
            <div className="mt-1.5 space-y-1">
              {gateEntries.map(([key, g]) => (
                <div key={key} className="flex items-start gap-1 text-[10px]">
                  <span className={cn('shrink-0 rounded border px-1', g.ok ? 'border-accent/40 bg-accent/10 text-accent' : 'border-danger/40 bg-danger/10 text-danger')}>
                    {g.ok ? '通过' : '未过'}·{g.label}
                  </span>
                  <span className="text-muted">{g.detail}</span>
                </div>
              ))}
            </div>
          )}
          {waitFor && (
            <div className="mt-1 rounded border border-border/50 bg-surface/30 px-1.5 py-1 text-[10px] leading-relaxed text-secondary">
              <span className="text-muted">等待条件及对应价格：</span>{waitFor}
            </div>
          )}
          <div className="mt-1 text-[10px] leading-relaxed text-muted">
            只有五条硬性门槛（有效入场路径 / 盈亏比≥1.5:1 / 位置未严重偏离 / 关键支撑有效 / 无重大风险事项）全部通过且评分≥85，才是「当前可买入候选」；任一门槛不满足最高只能归为等待机会，评分高不代表一定可以买。
          </div>
        </div>
        <div>
          <div className="mb-1 font-medium text-secondary">历史突破信号（只用于判断历史信号是否成立，不代表当前入场）</div>
          <div className="mb-1 flex flex-wrap gap-1">
            {layerChip('历史价格突破', historicalPrice, '已确认', '未确认')}
            {layerChip('触发日量能', historicalVolOk, '已达标', '未达标')}
            {layerChip('历史信号成立', historicalConfirmed, '成立', '未成立')}
            {p.breakout_status && (
              <span className={cn(
                'rounded border px-1.5 py-0.5 text-[10px]',
                BREAKOUT_STYLE[p.breakout_status] ?? BREAKOUT_STYLE['数据不足'],
              )}>
                系统状态·{p.breakout_status}
              </span>
            )}
          </div>
          <div className="mb-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[10px] text-muted">
            {p.breakout_level != null && <span>历史突破位 {p.breakout_level.toFixed(2)}</span>}
            {(p.historical_confirm_line ?? p.breakout_buffer_price) != null && (
              <span>历史确认线 {(p.historical_confirm_line ?? p.breakout_buffer_price)!.toFixed(2)}（只判历史信号）</span>
            )}
            {p.breakout_volume_ok != null && (
              <span className={p.breakout_volume_ok ? '' : 'text-warning'}>
                触发日量能{p.breakout_volume_ok ? '达标' : '未达标'}
              </span>
            )}
          </div>
          <div className="mb-1 mt-1.5 font-medium text-secondary">当前入场条件（判断当前交易机会，不得用历史确认线）</div>
          <div className="mb-1 flex flex-wrap gap-1">
            {layerChip('当前价格突破', currentPriceReady, '已满足', '未满足')}
            {layerChip('当前量价突破', currentVpReady, '已满足', '未满足')}
            {layerChip('当前突破入场', currentEntryReady, '成立', '未成立')}
            {layerChip('回踩入场', pullbackReady, '成立', '未成立')}
            {layerChip('交易机会成熟', tradeMature, '是', '否')}
          </div>
          <div className="mb-1 flex flex-wrap gap-x-3 gap-y-0.5 rounded border border-border/50 bg-surface/30 px-1.5 py-1 text-[10px] text-muted">
            <span>当前观察突破位 current_breakout_level：<b className="font-mono text-secondary">{num(p.current_breakout_level)}</b></span>
            <span>当前收盘：<b className="font-mono text-secondary">{num(p.raw_close)}</b></span>
            <span>额/20日均额：<b className="font-mono text-secondary">{p.amount_ratio_20d != null ? `${p.amount_ratio_20d.toFixed(2)}倍` : '—'}</b></span>
            <span>量比(仅参考)：<b className="font-mono text-secondary">{num(p.volume_ratio)}</b></span>
          </div>
          {p.plan_mode && (
            <div className="mb-1 rounded border border-border/50 bg-surface/30 px-1.5 py-1 text-[10px] leading-relaxed text-secondary">
              <span className="text-muted">系统交易计划模式：</span>{p.plan_mode}
            </div>
          )}
          <div className="mb-1 flex flex-wrap gap-x-3 gap-y-0.5 rounded border border-border/50 bg-surface/30 px-1.5 py-1 text-[10px] text-muted">
            <span>策略信号 signal_trigger_date：<b className="font-mono text-secondary">{signalDate || '—'}</b></span>
            <span>突破信号 breakout_trigger_date：<b className="font-mono text-secondary">{breakoutDate || '—'}</b></span>
            <span className="text-[9px]">（两套独立信号，不合并日期）</span>
          </div>
          <div className="text-[10px] text-muted">
            历史突破信号成立不代表当前入场成立。当前价格突破=收盘&gt;当前观察突破位(前20日高,不含当日)；当前量价突破=再叠加当日成交额≥20日均额1.3倍；当前突破入场=当前量价突破且突破已次日确认；交易机会成熟=再叠加趋势/位置/信号/盈亏比全部满足。
          </div>
          <div className="mb-1 mt-1.5 font-medium text-secondary">统一盈亏比口径（固定公式）</div>
          <div className="grid grid-cols-3 gap-x-3 gap-y-1.5 sm:grid-cols-6">
            {levelCell('参考观察价', levels?.observe_price)}
            {levelCell('第一防守位', levels?.support1)}
            {levelCell('第二防守位', levels?.support2)}
            {levelCell('第一目标位', levels?.target1)}
            {levelCell('第二目标位', levels?.target2)}
            <div>
              <div className="text-[10px] text-muted">盈亏比</div>
              <div className="font-mono text-foreground">
                {levels?.rr != null ? `${levels.rr.toFixed(2)}:1` : '—'}
              </div>
            </div>
          </div>
          <div className="mt-1 text-[10px] text-muted">
            计算状态：{levels?.status || '数据不足'}
            {levels?.status === '上方无压力位' ? '（上方无压力位，不阻塞机会判定）' : ''}
          </div>
        </div>
        <div>
          <div className="mb-1 font-medium text-secondary">三周期趋势与流动性</div>
          <div className="space-y-0.5 leading-relaxed text-muted">
            <div>短期：{p.trend_short || '—'}</div>
            <div>中期：{p.trend_mid || '—'}</div>
            <div>长期：{p.trend_long || '—'}</div>
            <div>
              流动性：{p.liquidity || '—'}
              {p.liquidity_note ? `（${p.liquidity_note}）` : ''}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function TrackingPanel({ report, loading }: { report: AiPickTrackingReport | null; loading: boolean }) {
  const horizons = [1, 3, 5, 10, 20]
  if (loading) {
    return <div className="flex items-center gap-2 py-10 text-xs text-muted"><Loader2 size={14} className="animate-spin" /> 正在汇总跟踪数据…</div>
  }
  if (!report || !report.evaluated_count) {
    return (
      <div className="rounded-md border border-border bg-surface/50 px-4 py-10 text-center text-xs text-muted">
        还没有可评估的推荐记录。先点「AI 排序」生成结果，系统会自动留存快照；等后续交易日行情到位后，这里会显示 1/3/5/10/20 日前瞻收益、胜率与止损/止盈触发率。
      </div>
    )
  }
  const groupRows = (groups: Record<string, { count: number } & Record<string, AiPickHorizonStat>>) =>
    Object.entries(groups).map(([name, g]) => (
      <tr key={name} className="border-t border-border/60">
        <td className="px-2 py-1.5 text-left font-medium">{name}<span className="ml-1 text-[10px] text-muted">n{g.count}</span></td>
        {horizons.map(h => <StatCell key={h} stat={g[`d${h}`]} />)}
      </tr>
    ))
  return (
    <div className="space-y-5">
      <div className="text-[11px] text-muted">
        已留存 {report.snapshot_count} 份推荐快照 / {report.recommendation_count} 条推荐，其中 {report.evaluated_count} 条已有足够后续行情可评估。收益为复权收盘价口径，胜率=正收益占比，MFE/MAE=窗口内最大有利/不利波动。
      </div>
      {report.batch_outcome && report.batch_outcome.batch_count > 0 && (
        <div className="rounded-md border border-border bg-surface/50 px-3 py-2 text-[11px]">
          <div className="mb-1 font-medium text-secondary">
            批次分布（累计 {report.batch_outcome.batch_count} 批 / {report.batch_outcome.total_candidates} 只候选）
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-muted">
            <span>当前可买入候选 <b className="font-mono text-accent">{report.batch_outcome.buyable_count ?? 0}</b></span>
            <span>质量重点关注 <b className="font-mono text-foreground">{report.batch_outcome.focus_count}</b></span>
            <span>旧·成熟 <b className="font-mono text-foreground">{report.batch_outcome.mature_count}</b></span>
            <span>旧·待确认 <b className="font-mono text-foreground">{report.batch_outcome.pending_count}</b></span>
            <span>旧·暂不成熟 <b className="font-mono text-foreground">{report.batch_outcome.not_mature_count}</b></span>
            <span>旧·不适合 <b className="font-mono text-foreground">{report.batch_outcome.unsuitable_count}</b></span>
            <span>实际满足全部条件 <b className="font-mono text-accent">{report.batch_outcome.actually_qualified}</b></span>
            {report.batch_outcome.mature_share != null && (
              <span>成熟占比 <b className="font-mono text-foreground">{(report.batch_outcome.mature_share * 100).toFixed(1)}%</b></span>
            )}
          </div>
        </div>
      )}
      {report.breakout_t1 && report.breakout_t1.sample_count > 0 && (
        <div className="rounded-md border border-border bg-surface/50 px-3 py-2 text-[11px] text-secondary">
          T+1 突破确认验证：初始突破样本 {report.breakout_t1.sample_count} 条，次日收盘站上确认线 {report.breakout_t1.confirmed} 条
          {report.breakout_t1.rate != null && `（确认率 ${(report.breakout_t1.rate * 100).toFixed(1)}%）`}。
        </div>
      )}
      {report.by_batch && report.by_batch.length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">每批候选分布（波段可买入候选 / 质量重点关注 / 旧口径交易机会）</h3>
          <table className="w-full max-w-4xl text-xs">
            <thead>
              <tr className="text-left text-muted">
                <th className="px-2 py-1.5 font-medium">批次</th>
                <th className="px-2 py-1.5 font-medium">策略</th>
                <th className="px-2 py-1.5 text-right font-medium">候选</th>
                <th className="px-2 py-1.5 text-right font-medium">可买入候选</th>
                <th className="px-2 py-1.5 text-right font-medium">重点关注</th>
                <th className="px-2 py-1.5 text-right font-medium">成熟</th>
                <th className="px-2 py-1.5 text-right font-medium">待确认</th>
                <th className="px-2 py-1.5 text-right font-medium">暂不成熟</th>
                <th className="px-2 py-1.5 text-right font-medium">不适合</th>
                <th className="px-2 py-1.5 text-right font-medium">实际满足</th>
              </tr>
            </thead>
            <tbody>
              {report.by_batch.map((b, i) => (
                <tr key={`${b.as_of}-${b.scope}-${i}`} className="border-t border-border/60">
                  <td className="px-2 py-1.5 font-mono">{b.as_of}</td>
                  <td className="px-2 py-1.5 text-muted">{b.strategy_name || b.strategy_id || '—'}{b.scope ? ' · 筛选' : ''}</td>
                  <td className="px-2 py-1.5 text-right font-mono">{b.total}</td>
                  <td className="px-2 py-1.5 text-right font-mono text-accent">{b.buyable_count ?? 0}</td>
                  <td className="px-2 py-1.5 text-right font-mono">{b.focus_count}</td>
                  <td className="px-2 py-1.5 text-right font-mono">{b.mature_count}</td>
                  <td className="px-2 py-1.5 text-right font-mono">{b.pending_count}</td>
                  <td className="px-2 py-1.5 text-right font-mono">{b.not_mature_count}</td>
                  <td className="px-2 py-1.5 text-right font-mono">{b.unsuitable_count}</td>
                  <td className="px-2 py-1.5 text-right font-mono text-accent">{b.actually_qualified}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {report.opportunity_upgrades && report.opportunity_upgrades.pending_total > 0 && (
        <div className="rounded-md border border-border bg-surface/50 px-3 py-2 text-[11px] text-secondary">
          机会升级验证：{report.opportunity_upgrades.window_days} 个自然日内，待确认样本 {report.opportunity_upgrades.pending_total} 条，
          后续升级为「成熟」{report.opportunity_upgrades.upgraded_to_mature} 条
          {report.opportunity_upgrades.rate != null && `（升级率 ${(report.opportunity_upgrades.rate * 100).toFixed(1)}%）`}。
        </div>
      )}
      <div>
        <h3 className="mb-2 text-xs font-medium">整体前瞻表现</h3>
        <table className="w-full max-w-3xl text-xs">
          <thead>
            <tr className="text-left text-muted">
              <th className="px-2 py-1.5 font-medium">持有窗口</th>
              {horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}
            </tr>
          </thead>
          <tbody>
            <tr className="border-t border-border/60">
              <td className="px-2 py-1.5 text-left">平均收益 / 胜率</td>
              {horizons.map(h => <StatCell key={h} stat={report.by_horizon[String(h)]} />)}
            </tr>
          </tbody>
        </table>
      </div>
      {report.by_buy_status && Object.keys(report.by_buy_status).length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">按波段买入状态（验证"当前可买入候选"是否真的优于等待回踩/等待突破/暂不适合参与）</h3>
          <table className="w-full max-w-3xl text-xs">
            <thead>
              <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">买入状态</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
            </thead>
            <tbody>{groupRows(report.by_buy_status)}</tbody>
          </table>
        </div>
      )}
      {report.by_buy_grade && Object.keys(report.by_buy_grade).length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">按波段评分档位（可买入候选 / 较好机会 / 等待机会 / 观察 / 排除）</h3>
          <table className="w-full max-w-3xl text-xs">
            <thead>
              <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">波段评分档位</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
            </thead>
            <tbody>{groupRows(report.by_buy_grade)}</tbody>
          </table>
        </div>
      )}
      <div>
        <h3 className="mb-2 text-xs font-medium">按交易机会等级（旧口径，验证"成熟"是否真的更优）</h3>
        <table className="w-full max-w-3xl text-xs">
          <thead>
            <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">机会等级</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
          </thead>
          <tbody>{groupRows(report.by_opportunity)}</tbody>
        </table>
      </div>
      <div>
        <h3 className="mb-2 text-xs font-medium">按质量标签（重点关注 / 可跟踪 / 观望 / 回避）</h3>
        <table className="w-full max-w-3xl text-xs">
          <thead>
            <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">质量分档</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
          </thead>
          <tbody>{groupRows(report.by_quality)}</tbody>
        </table>
      </div>
      {report.by_breakout && Object.keys(report.by_breakout).length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">按突破状态（验证“突破确认”是否优于“初步突破/失败”）</h3>
          <table className="w-full max-w-3xl text-xs">
            <thead>
              <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">突破状态</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
            </thead>
            <tbody>{groupRows(report.by_breakout)}</tbody>
          </table>
        </div>
      )}
      {report.by_breakout_layer && Object.keys(report.by_breakout_layer).length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">按突破分层（历史信号确认 / 历史确认但当前未成立 / 当前突破入场成立 / 交易成熟）</h3>
          <table className="w-full max-w-3xl text-xs">
            <thead>
              <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">突破分层</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
            </thead>
            <tbody>{groupRows(report.by_breakout_layer)}</tbody>
          </table>
        </div>
      )}
      {report.by_pl_ratio && Object.keys(report.by_pl_ratio).length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">按系统盈亏比（验证高盈亏比是否真的更优）</h3>
          <table className="w-full max-w-3xl text-xs">
            <thead>
              <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">盈亏比分档</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
            </thead>
            <tbody>{groupRows(report.by_pl_ratio)}</tbody>
          </table>
        </div>
      )}
      {report.by_entry_path && Object.keys(report.by_entry_path).length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">按入场路径（突破路径 / 回踩路径分别验证）</h3>
          <table className="w-full max-w-3xl text-xs">
            <thead>
              <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">入场路径</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
            </thead>
            <tbody>{groupRows(report.by_entry_path)}</tbody>
          </table>
        </div>
      )}
      {report.by_verdict && Object.keys(report.by_verdict).length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">按质量结论分档</h3>
          <table className="w-full max-w-3xl text-xs">
            <thead>
              <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">质量结论</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
            </thead>
            <tbody>{groupRows(report.by_verdict)}</tbody>
          </table>
        </div>
      )}
      {report.by_strategy && Object.keys(report.by_strategy).length > 0 && (
        <div>
          <h3 className="mb-2 text-xs font-medium">按命中策略（一只票可同时计入多条策略）</h3>
          <table className="w-full max-w-3xl text-xs">
            <thead>
              <tr className="text-left text-muted"><th className="px-2 py-1.5 font-medium">策略</th>{horizons.map(h => <th key={h} className="px-2 py-1.5 text-right font-medium">{h} 日</th>)}</tr>
            </thead>
            <tbody>{groupRows(report.by_strategy)}</tbody>
          </table>
        </div>
      )}
      <p className="text-[11px] text-muted">
        说明：前瞻收益仅为历史推荐的事后统计，样本量小时波动大，不代表策略实盘胜率；盈亏比=盈利样本平均收益/亏损样本平均亏损绝对值，失效=窗口内收盘跌破快照MA60支撑价；突破状态/盈亏比/入场路径分档按快照当时的系统判定分组；T+1 突破确认率=初始突破样本中次日收盘站上确认线的比例；止损触/目标触=窗口内最低价触及快照第一防守位/最高价触及第一目标位的样本占比；{report.score_rule_versions && report.score_rule_versions.length > 0 && (
          <>快照评分规则版本：{report.score_rule_versions.join('、')}；跨版本对比时请注意口径差异；</>
        )}波段买入状态、波段评分与质量标签均为辅助判断，不构成投资建议。
      </p>
    </div>
  )
}

export function AiPick() {
  const [strategyId, setStrategyId] = useState(ALL_STRATEGIES_ID)
  const [scope, setScope] = useState(() => storage.aiPickScope.get(null))
  const [asOf, setAsOf] = useState(() => storage.aiPickScope.get(null)?.as_of ?? '')
  const [result, setResult] = useState<AiPickResult | null>(null)
  const [running, setRunning] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [error, setError] = useState('')
  const [fallback, setFallback] = useState(false)
  const [stalePrompt, setStalePrompt] = useState(false)
  const [latestDate, setLatestDate] = useState('')
  const [showTracking, setShowTracking] = useState(false)
  const [expanded, setExpanded] = useState<string | null>(null)

  const [active, setActive] = useState<AiPickItem | null>(null)
  const [detail, setDetail] = useState('')
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  /** 跨日复用时记录分析来源交易日 */
  const [detailSource, setDetailSource] = useState<{ as_of: string; stale: boolean } | null>(null)
  /** 当前详情是首次生成, 还是已有结果 */
  const [detailFresh, setDetailFresh] = useState(false)
  const streamToken = useRef(0)

  const strategies = useQuery({
    queryKey: ['strategies', 'stock', '1d'],
    queryFn: () => api.strategyList('stock', '1d'),
    staleTime: 60_000,
  })

  // 筛选范围来自选股页时, 所有查询都限定在同一批标的; 空集合视作全量候选。
  const scopeSymbols = useMemo(
    () => (scope?.symbols?.length ? scope.symbols : undefined),
    [scope],
  )

  // 已落盘的历史结果索引: 切策略 / 跑完新结果后都要刷新
  const history = useQuery({
    queryKey: ['ai-pick-history', strategyId, scopeSymbols?.join(',') ?? ''],
    queryFn: () => api.aiPickHistory(strategyId, scopeSymbols),
    enabled: !!strategyId,
    staleTime: 30_000,
  })

  const refetchHistory = history.refetch

  // 效果跟踪: 切到"效果跟踪"视图时才拉取, 按当前策略与筛选范围隔离。
  const tracking = useQuery({
    queryKey: ['ai-pick-tracking', strategyId, scopeSymbols?.join(',') ?? ''],
    queryFn: () => api.aiPickTracking(
      strategyId === ALL_STRATEGIES_ID ? undefined : strategyId, scopeSymbols,
    ),
    enabled: showTracking,
    staleTime: 60_000,
  })

  const list = useMemo(
    () => (strategies.data?.strategies ?? []).filter(s => !s.research_only),
    [strategies.data],
  )

  // strategyId 默认就是全部策略; 仅当被意外清空时兜底回全部策略。
  useEffect(() => {
    if (!strategyId) setStrategyId(ALL_STRATEGIES_ID)
  }, [strategyId])

  // 首次进入 / 切换策略 / 切换日期时读已有结果, 避免每次都重跑。
  // 最新行情日还没跑过排序时后端会回退到最近一次历史结果, 这里同步提示。
  useEffect(() => {
    if (!strategyId) return
    let alive = true
    setError('')
    setFallback(false)
    setStalePrompt(false)
    api.aiPickLatest(strategyId, asOf || undefined, scopeSymbols)
      .then(r => {
        if (!alive) return
        setResult(r.result)
        setFallback(Boolean(r.fallback) && !asOf)
        setStalePrompt(Boolean(r.stale_prompt) && Boolean(r.result))
        setLatestDate(r.latest_date || '')
      })
      .catch(() => {
        if (!alive) return
        setResult(null)
        setFallback(false)
        setStalePrompt(false)
      })
    return () => { alive = false }
  }, [strategyId, asOf, scopeSymbols])

  useEffect(() => {
    if (!running) return
    const t = setInterval(() => setElapsed(s => s + 1), 1000)
    return () => clearInterval(t)
  }, [running])

  const run = useCallback(async (refresh: boolean) => {
    if (!strategyId || running) return
    setRunning(true)
    setElapsed(0)
    setError('')
    try {
      const r = await api.aiPickRun({
        strategy_id: strategyId,
        as_of: asOf || undefined,
        refresh,
        symbols: scopeSymbols,
      })
      setResult(r.result)
      setFallback(false)
      setStalePrompt(false)
      void refetchHistory()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'AI 排序失败')
    } finally {
      setRunning(false)
    }
  }, [strategyId, asOf, running, scopeSymbols, refetchHistory])

  const openDetail = useCallback(async (item: AiPickItem, force = false) => {
    setActive(item)
    setDetailError('')
    setDetailSource(null)
    setDetailFresh(false)
    const token = ++streamToken.current
    const cached = force ? undefined : result?.details?.[item.symbol]
    if (cached) {
      if (cached.from_as_of) setDetailSource({ as_of: cached.from_as_of, stale: true })
      setDetail(cached.content)
      setDetailLoading(false)
      return
    }
    setDetail('')
    setDetailLoading(true)
    setDetailFresh(true)
    let acc = ''
    let reusedFrom: string | undefined
    try {
      for await (const ev of api.aiPickAnalyzeStream({
        strategy_id: strategyId,
        symbol: item.symbol,
        as_of: result?.as_of,
        extra: force ? '请换一个角度重新审视, 重点给出与上次不同的风险点' : '',
        symbols: scopeSymbols,
      })) {
        if (streamToken.current !== token) return
        if (ev.type === 'cached' && ev.content) {
          // 命中当日或历史落盘缓存: 一次给全正文, 不走逐字生成过程
          acc = ev.content
          setDetail(ev.content)
          setDetailLoading(false)
          setDetailFresh(false)
          if (ev.stale && ev.as_of) {
            reusedFrom = ev.as_of
            setDetailSource({ as_of: ev.as_of, stale: true })
          }
          continue
        }
        if (ev.type === 'chunk' && ev.text) {
          acc += ev.text
          setDetail(prev => prev + ev.text)
        }
        if (ev.type === 'error') setDetailError(ev.message || 'AI 分析失败')
      }
      // 只回写本次真实生成的正文; 跨日复用的内容仍属于它原来的交易日, 不冒充当日分析
      if (acc.trim() && !reusedFrom && streamToken.current === token) {
        const content = acc
        setResult(prev => prev ? {
          ...prev,
          details: {
            ...(prev.details || {}),
            [item.symbol]: {
              content,
              generated_at: new Date().toISOString(),
              extra: force ? '换角度重审' : '',
            },
          },
        } : prev)
      }
    } catch (e) {
      if (streamToken.current === token) {
        setDetailError(e instanceof Error ? e.message : 'AI 分析失败')
      }
    } finally {
      if (streamToken.current === token) setDetailLoading(false)
    }
  }, [result, strategyId, scopeSymbols])

  const closeDetail = () => {
    streamToken.current += 1
    setActive(null)
    setDetail('')
    setDetailError('')
    setDetailSource(null)
    setDetailFresh(false)
  }

  const [board, setBoard] = useState<'buy' | 'wait'>('buy')
  const picks = result?.picks ?? []
  const buyPicks = useMemo(() => picks.filter(p => p.buyable === true), [picks])
  const waitPicks = useMemo(() => picks.filter(p => p.buyable !== true), [picks])
  const boardPicks = board === 'buy' ? buyPicks : waitPicks
  const topCount = picks.filter(p => p.verdict === '重点关注').length

  const clearScope = () => {
    storage.aiPickScope.remove()
    setScope(null)
    setAsOf('')
    setResult(null)
    setActive(null)
    setDetail('')
  }

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        title="AI 精选"
        subtitle="全部策略候选去重 → AI 横截面排序 → 逐只深挖（只读本地行情/财务/减持数据，不引入外部消息）"
        right={
          <div className="flex items-center gap-2">
            <select
              value={strategyId}
              onChange={e => {
                setStrategyId(e.target.value)
                setAsOf('')
                setResult(null)
                setActive(null)
              }}
              title="默认汇总全部策略; 也可切到单个策略回看其自己的历史排序"
              className="h-8 max-w-[190px] rounded-input border border-border bg-surface px-2 text-xs text-foreground"
            >
              <option value={ALL_STRATEGIES_ID}>全部策略</option>
              {list.map(s => (
                <option key={s.id} value={s.id}>{s.name}</option>
              ))}
            </select>
            <select
              value={asOf}
              onChange={e => {
                setAsOf(e.target.value)
                setResult(null)
                setFallback(false)
                setActive(null)
                setDetail('')
              }}
              title="已落盘的历史结果（按交易日倒序）"
              className="h-8 max-w-[220px] rounded-input border border-border bg-surface px-2 text-xs text-foreground"
            >
              <option value="">最新交易日</option>
              {(history.data?.history ?? []).map(h => (
                <option key={h.as_of} value={h.as_of}>
                  {h.as_of} · {h.picks}只 · {h.details}份详情
                </option>
              ))}
            </select>
            <input
              type="date"
              value={asOf}
              onChange={e => {
                setAsOf(e.target.value)
                setResult(null)
                setActive(null)
              }}
              title="直接输入日期可查看/生成该交易日的排序"
              className="h-8 rounded-input border border-border bg-surface px-2 text-xs text-foreground"
            />
            <button
              type="button"
              onClick={() => void run(false)}
              disabled={running || !strategyId}
              className="inline-flex h-8 items-center gap-1.5 rounded-btn bg-accent px-3 text-xs font-medium text-white disabled:opacity-50"
            >
              {running ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
              {running ? `分析中 ${elapsed}s` : 'AI 排序'}
            </button>
            {result && (
              <button
                type="button"
                onClick={() => void run(true)}
                disabled={running}
                title="忽略当天缓存, 重新调用模型"
                className="inline-flex h-8 items-center gap-1.5 rounded-btn border border-border px-2.5 text-xs text-secondary hover:text-foreground disabled:opacity-50"
              >
                <RefreshCw size={13} /> 重算
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowTracking(v => !v)}
              title="查看历史推荐的前瞻收益、胜率与分档表现"
              className={cn(
                'inline-flex h-8 items-center gap-1.5 rounded-btn border px-2.5 text-xs',
                showTracking
                  ? 'border-accent bg-accent/10 text-accent'
                  : 'border-border text-secondary hover:text-foreground',
              )}
            >
              <BarChart3 size={13} /> 效果跟踪
            </button>
          </div>
        }
      />

      {scope && scope.symbols.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 border-b border-border bg-accent/5 px-5 py-2 text-xs text-secondary">
          <Sparkles size={13} className="text-accent" />
          <span>
            当前只对选股页筛选后的 <span className="font-medium text-accent">{scope.symbols.length}</span> 只标的排序
            （{scope.as_of || '最新交易日'}）· {scope.label || '选股筛选'}，与全部策略候选的结果分开保存。
          </span>
          <button
            type="button"
            onClick={clearScope}
            className="ml-auto inline-flex items-center gap-1 text-muted hover:text-foreground"
            title="清除选股筛选范围，恢复全部策略候选"
          >
            <X size={13} /> 恢复全部策略候选
          </button>
        </div>
      )}

      <div className="min-h-0 flex-1 overflow-auto px-5 py-4">
        {error && !showTracking && (
          <div className="mb-3 flex items-start gap-2 rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {showTracking ? (
          <TrackingPanel report={tracking.data ?? null} loading={tracking.isLoading} />
        ) : (
          <>
        {stalePrompt && result && (
          <div className="mb-3 flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-warning">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            <span>
              这份结果由旧版提示词生成（旧评分体系）。点右上角「AI 排序」重新运行，即可按新的五维波段交易机会评分（趋势结构25/买入位置25/量价配合15/盈亏比与空间20/基本面与风险15）生成结果。
            </span>
          </div>
        )}

        {fallback && result && (
          <div className="mb-3 flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-warning">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            <span>
              当前展示最近一次结果（{result.as_of}），最新行情日 {latestDate || '—'} 尚未跑过 AI 排序。
              可在上方「历史结果」切换日期，或点「AI 排序」生成 {latestDate || '当日'} 的结果。
            </span>
          </div>
        )}

        {running && (
          <div className="mb-3 rounded-md border border-accent/30 bg-accent/5 px-3 py-2 text-xs text-secondary">
            {scopeSymbols?.length
              ? `正在对选股页筛选后的 ${scopeSymbols.length} 只标的做横向比较（需要 2~5 分钟）。`
              : '正在汇总全部策略当日候选并按个股去重，模型一次横向比较全部候选（需要 2~5 分钟）。'}
            期间可以离开页面，结果会落盘，下次进入直接读取。
          </div>
        )}

        {!result && !running && (
          <EmptyState
            icon={Sparkles}
            title="还没有 AI 排序结果"
            hint={scopeSymbols?.length
              ? `当前范围是选股筛选后的 ${scopeSymbols.length} 只，点右上角「AI 排序」只对这批标的比较；结果单独落盘，不影响全部策略的历史。`
              : '默认汇总全部策略的当日候选，点右上角「AI 排序」。第一次运行要 2~5 分钟，结果会落盘，之后进入页面直接读取。'}
          />
        )}

        {result && (
          <>
            <div className="mb-3 rounded-md border border-border bg-surface/60 px-3 py-2.5">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted">
                <span className="text-secondary">
                  {result.strategy_name || result.strategy_id} · {result.as_of}
                </span>
                <span>候选 {result.total} 只</span>
                {strategyId === ALL_STRATEGIES_ID && (
                  <span>来自 {new Set(picks.flatMap(p => p.hit_strategies ?? [])).size} 个策略</span>
                )}
                <span className="text-accent">当前可买入候选 {result.buyable_count ?? buyPicks.length} 只</span>
                <span>等待/观察/不适合 {waitPicks.length} 只</span>
                <span>质量标签·重点关注 {topCount} 只</span>
                {result.coverage != null && result.total > 0 && result.coverage < result.total && (
                  <span className="text-warning">模型只覆盖 {result.coverage} 只</span>
                )}
                <span>生成于 {result.generated_at?.replace('T', ' ')}</span>
                {result.score_rule_version && (
                  <span title="相同数据 + 相同评分规则版本与规则代码哈希必得相同分数；分数变化可追溯到数据、规则版本或规则哈希变化">
                    评分规则 {result.score_rule_version}
                    {result.score_rule_hash ? ` · ${result.score_rule_hash.slice(0, 8)}` : ''}
                  </span>
                )}
                {result.data_as_of && <span>数据快照 {result.data_as_of}</span>}
              </div>
              {result.market && (
                <p className="mt-1.5 text-xs leading-relaxed text-foreground">{result.market}</p>
              )}
            </div>

            {picks.length === 0 ? (
              <EmptyState icon={Sparkles} title="策略当日没有候选" hint={result.note} />
            ) : (
              <>
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <div className="inline-flex overflow-hidden rounded-btn border border-border text-xs">
                    <button
                      type="button"
                      onClick={() => setBoard('buy')}
                      className={cn(
                        'h-8 px-3',
                        board === 'buy' ? 'bg-accent text-white' : 'bg-surface text-secondary hover:text-foreground',
                      )}
                    >
                      ① 当前可买入候选 ({buyPicks.length}) · 五条硬性门槛全过 + 评分≥85
                    </button>
                    <button
                      type="button"
                      onClick={() => setBoard('wait')}
                      className={cn(
                        'h-8 border-l border-border px-3',
                        board === 'wait' ? 'bg-accent text-white' : 'bg-surface text-secondary hover:text-foreground',
                      )}
                    >
                      ② 等待机会与观察 ({waitPicks.length}) · 含等待条件及触发价格
                    </button>
                  </div>
                  <span className="text-[10px] text-muted">
                    当前展示：{board === 'buy' ? '当前可买入排行榜' : '等待机会排行榜'}（按波段评分从高到低；评分高不等于现在能买，只影响同榜内的研究优先级）
                  </span>
                </div>

                {boardPicks.length === 0 ? (
                  <div className="rounded-md border border-border bg-surface/50 px-4 py-8 text-center text-xs text-muted">
                    {board === 'buy'
                      ? '本批没有五条硬性门槛全部通过的可买入候选。切到「等待机会与观察」查看哪些票在等回踩/等突破，以及对应触发价格。'
                      : '本批所有候选都已进入当前可买入候选。'}
                  </div>
                ) : (
                  <div className="overflow-hidden rounded-md border border-border">
                    <table className="w-full text-xs">
                      <thead className="bg-surface text-[11px] text-muted">
                        <tr>
                          <th className="w-7 px-2 py-2" aria-label="展开评分明细" />
                          <th className="w-10 px-3 py-2 text-right font-medium">#</th>
                          <th className="px-3 py-2 text-left font-medium">股票</th>
                          <th className="px-2 py-2 text-right font-medium">波段评分</th>
                          <th className="px-2 py-2 text-left font-medium">当前状态</th>
                          <th className="px-2 py-2 text-left font-medium">入场方式</th>
                          <th className="px-2 py-2 text-left font-medium">质量标签</th>
                          {strategyId === ALL_STRATEGIES_ID && (
                            <th className="px-2 py-2 text-left font-medium">命中策略</th>
                          )}
                          <th className="px-3 py-2 text-left font-medium">排序理由</th>
                          <th className="px-3 py-2 text-left font-medium">主要风险</th>
                          <th className="px-2 py-2 text-right font-medium">现价</th>
                          <th className="px-2 py-2 text-right font-medium">距MA25</th>
                          <th className="px-2 py-2 text-right font-medium">流通(亿)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {boardPicks.map((p, i) => {
                          const waitFor = p.wait_for || p.buy_decision?.wait_for || ''
                          return (
                          <Fragment key={p.symbol}>
                          <tr
                            onClick={() => void openDetail(p)}
                            className={cn(
                              'cursor-pointer border-t border-border/60 hover:bg-surface/60',
                              active?.symbol === p.symbol && 'bg-accent/5',
                            )}
                          >
                            <td className="px-1 py-2 text-center">
                              <button
                                type="button"
                                aria-label="展开五维波段评分与扣分依据"
                                title="展开五维波段评分与扣分依据"
                                onClick={e => {
                                  e.stopPropagation()
                                  setExpanded(expanded === p.symbol ? null : p.symbol)
                                }}
                                className="rounded p-0.5 text-muted hover:bg-surface hover:text-foreground"
                              >
                                {expanded === p.symbol ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                              </button>
                            </td>
                            <td className="px-3 py-2 text-right font-mono text-muted">{i + 1}</td>
                            <td className="px-3 py-2">
                              <div className="font-mono text-foreground">{p.symbol}</div>
                              <div className="text-[10px] text-muted">{p.name}</div>
                            </td>
                            <td className="px-2 py-2 text-right">
                              <div className="font-mono font-semibold text-accent">
                                {p.score == null ? '—' : p.score.toFixed(0)}
                              </div>
                              {p.scores && (
                                <div
                                  className="mt-0.5 whitespace-nowrap font-mono text-[9px] text-muted"
                                  title="五维分项：趋势结构/25 · 买入位置/25 · 量价配合/15 · 盈亏比与空间/20 · 基本面与风险/15"
                                >
                                  趋{p.scores.trend_structure ?? '—'} 位{p.scores.entry_position ?? '—'} 量{p.scores.volume_price ?? '—'} 盈{p.scores.rr_space ?? '—'} 基{p.scores.fundamental_risk ?? '—'}
                                </div>
                              )}
                            </td>
                            <td className="px-2 py-2"><BuyStatusBadge item={p} /></td>
                            <td className="max-w-[14rem] px-2 py-2">
                              <div className="text-secondary">{p.entry_method || '—'}</div>
                              {waitFor && (
                                <div className="mt-0.5 line-clamp-2 text-[9px] leading-snug text-muted" title={waitFor}>
                                  {waitFor}
                                </div>
                              )}
                            </td>
                            <td className="px-2 py-2"><VerdictBadge verdict={p.verdict} /></td>
                            {strategyId === ALL_STRATEGIES_ID && (
                              <td className="max-w-[14rem] px-2 py-2 text-muted">
                                <span className="line-clamp-2" title={(p.hit_strategies ?? []).join('、')}>
                                  {(p.hit_strategies ?? []).join('、') || '—'}
                                </span>
                              </td>
                            )}
                            <td className="max-w-[26rem] px-3 py-2 text-secondary">
                              <span className="line-clamp-2">{p.thesis || '—'}</span>
                            </td>
                            <td className="max-w-[16rem] px-3 py-2 text-muted">
                              <span className="line-clamp-2">{p.top_risk || '—'}</span>
                            </td>
                            <td className="px-2 py-2 text-right font-mono tabular-nums text-secondary">
                              {num(p.raw_close)}
                            </td>
                            <td className="px-2 py-2 text-right font-mono tabular-nums text-secondary">
                              {pct(p.ma25_bias)}
                            </td>
                            <td className="px-2 py-2 text-right font-mono tabular-nums text-muted">
                              {num(p.float_cap_yi, 0)}
                            </td>
                          </tr>
                          {expanded === p.symbol && (
                            <tr className="border-t border-border/60 bg-surface/40">
                              <td colSpan={12 + (strategyId === ALL_STRATEGIES_ID ? 1 : 0)} className="p-0">
                                <ScoreBreakdown p={p} />
                              </td>
                            </tr>
                          )}
                          </Fragment>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            )}

            <p className="mt-2 text-[10px] leading-relaxed text-muted">
              点任意一行查看完整分析：优先取当日结果，没有就复用该股最近一次历史分析并标注来源日期；确实没有时才首次生成（约 1 分钟）。双排行榜：① 当前可买入候选=五条硬性门槛（有效入场路径 / 盈亏比≥1.5:1 / 位置未严重偏离 / 关键支撑有效 / 无重大风险事项）全部通过且波段评分≥85；② 等待机会与观察=门槛未过或评分未到，列内给出等待条件及对应触发价格。质量标签只判断是否值得研究和持续跟踪，与当前是否可买相互独立；波段评分为五维规则分，高分不代表现在能买。
            </p>
          </>
        )}
          </>
        )}
      </div>

      {active && (
        <div className="fixed inset-0 z-40 flex justify-end bg-black/40" onClick={closeDetail}>
          <aside
            className="flex h-full w-[560px] max-w-[92vw] flex-col border-l border-border bg-base"
            onClick={e => e.stopPropagation()}
          >
            <header className="flex items-start justify-between gap-3 border-b border-border px-4 py-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-sm text-foreground">{active.symbol}</span>
                  <span className="text-sm font-medium text-foreground">{active.name}</span>
                  <VerdictBadge verdict={active.verdict} />
                  <BuyStatusBadge item={active} />
                </div>
                <div className="mt-1 flex flex-wrap gap-x-3 text-[11px] text-muted">
                  {active.score != null && <span>波段评分 {active.score.toFixed(0)}/100</span>}
                  {active.buy_grade && <span>档位 {active.buy_grade}</span>}
                  {active.entry_method && <span>入场方式 {active.entry_method}</span>}
                  <span>现价 {num(active.raw_close)}</span>
                  <span>距MA25 {pct(active.ma25_bias)}</span>
                  <span>20日 {pct(active.ret20)}</span>
                </div>
                {active.scores && (
                  <div className="mt-1 flex flex-wrap gap-x-3 text-[10px] text-muted" title="五维波段评分：趋势结构25 / 买入位置25 / 量价配合15 / 盈亏比与空间20 / 基本面与风险15">
                    <span>趋势结构 {active.scores.trend_structure ?? '—'}/25</span>
                    <span>买入位置 {active.scores.entry_position ?? '—'}/25</span>
                    <span>量价配合 {active.scores.volume_price ?? '—'}/15</span>
                    <span>盈亏比与空间 {active.scores.rr_space ?? '—'}/20</span>
                    <span>基本面与风险 {active.scores.fundamental_risk ?? '—'}/15</span>
                  </div>
                )}
                {active.buy_decision?.gates && (
                  <div className="mt-1 flex flex-wrap gap-1 text-[10px]">
                    {Object.entries(active.buy_decision.gates).map(([key, g]) => (
                      <span
                        key={key}
                        title={g.detail}
                        className={cn(
                          'rounded border px-1.5 py-0.5',
                          g.ok ? 'border-accent/40 bg-accent/10 text-accent' : 'border-danger/40 bg-danger/10 text-danger',
                        )}
                      >
                        {g.ok ? '✓' : '✗'} {g.label}
                      </span>
                    ))}
                  </div>
                )}
                {(active.buy_decision?.wait_for || active.wait_for) && (
                  <div className="mt-1 rounded border border-border/50 bg-surface/30 px-2 py-1 text-[10px] leading-relaxed text-secondary">
                    <span className="text-muted">等待条件及对应价格：</span>{active.buy_decision?.wait_for || active.wait_for}
                  </div>
                )}
                <div className="mt-1 flex flex-wrap gap-x-3 text-[10px] text-muted">
                  <span>
                    历史突破信号 {(active.historical_breakout_confirmed ?? active.breakout_layers?.historical_breakout_confirmed) ? '成立' : '未成立'}
                  </span>
                  <span>
                    当前突破入场 {(active.current_breakout_entry_ready ?? active.breakout_layers?.current_breakout_entry_ready) ? '成立' : '未成立'}
                  </span>
                  <span>
                    当前入场路径 {({ breakout: '当前突破', pullback: '回踩', both: '当前突破+回踩', none: '无' } as Record<string, string>)[active.entry_path || ''] || '—'}
                  </span>
                  {active.current_breakout_level != null && (
                    <span>观察突破位 {num(active.current_breakout_level)} / 现价 {num(active.raw_close)}</span>
                  )}
                  {active.amount_ratio_20d != null && (
                    <span>额/20日均额 {active.amount_ratio_20d.toFixed(2)}倍</span>
                  )}
                  {(active.signal_trigger_date || active.breakout_trigger_date || active.breakout_date) && (
                    <span>
                      策略信号 {active.signal_trigger_date || '—'} / 突破信号 {active.breakout_trigger_date || active.breakout_date || '—'}
                    </span>
                  )}
                  {active.trade_levels?.rr != null && <span>盈亏比 {active.trade_levels.rr.toFixed(2)}:1</span>}
                </div>
                {active.plan_mode && (
                  <div className="mt-1 rounded border border-border/50 bg-surface/30 px-2 py-1 text-[10px] leading-relaxed text-secondary">
                    <span className="text-muted">交易计划模式：</span>{active.plan_mode}
                  </div>
                )}
              </div>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => void openDetail(active, true)}
                  disabled={detailLoading}
                  title="基于当前交易日重新生成（忽略当日及历史缓存）"
                  className="rounded-btn border border-border p-1.5 text-muted hover:text-foreground disabled:opacity-50"
                >
                  <RefreshCw size={13} className={detailLoading ? 'animate-spin' : ''} />
                </button>
                <button
                  type="button"
                  onClick={closeDetail}
                  className="rounded-btn border border-border p-1.5 text-muted hover:text-foreground"
                >
                  <X size={13} />
                </button>
              </div>
            </header>

            <div className="min-h-0 flex-1 overflow-auto px-4 py-3">
              {detailSource && (
                <div className="mb-3 rounded-md border border-warning/40 bg-warning/10 px-3 py-2 text-[11px] leading-relaxed text-warning">
                  这份分析来自 {detailSource.as_of} 的历史结果（结论有时效，仅供复盘）。
                  需要基于 {result?.as_of} 数据的新结论，点右上角重新生成。
                </div>
              )}
              {active.thesis && (
                <div className="mb-3 rounded-md border border-border bg-surface/60 px-3 py-2 text-[11px] leading-relaxed text-secondary">
                  <span className="text-muted">排序理由：</span>{active.thesis}
                  {active.top_risk && (
                    <div className="mt-1"><span className="text-muted">主要风险：</span>{active.top_risk}</div>
                  )}
                </div>
              )}
              {detailError && (
                <div className="mb-2 rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger">
                  {detailError}
                </div>
              )}
              {detail ? (
                <div className="text-xs leading-relaxed">
                  <MarkdownRenderer content={detail} />
                </div>
              ) : detailLoading ? (
                <div className="flex items-center gap-2 text-xs text-muted">
                  <Loader2 size={14} className="animate-spin" />
                  {detailFresh
                    ? '该股尚无分析记录，正在首次生成（约 1 分钟）…'
                    : '模型正在分析…'}
                </div>
              ) : null}
            </div>
          </aside>
        </div>
      )}
    </div>
  )
}
