import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, Loader2, Play, RefreshCw, Sparkles, X } from 'lucide-react'
import { api, type AiPickItem, type AiPickResult } from '@/lib/api'
import { PageHeader } from '@/components/PageHeader'
import { EmptyState } from '@/components/EmptyState'
import { MarkdownRenderer } from '@/components/financials/MarkdownRenderer'
import { cn } from '@/lib/cn'

/**
 * AI 精选 — 把全部策略当日候选按个股去重后交给模型做一次横截面比较并排序,
 * 再按需逐只深挖。
 *
 * 默认视图是「全部策略」(ALL_STRATEGIES_ID): 一次看全所有策略选出的股票, 不再
 * 按策略分开跑。仍保留单策略下拉, 方便回看某个策略自己的历史排序结果。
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

export function AiPick() {
  const [strategyId, setStrategyId] = useState(ALL_STRATEGIES_ID)
  const [asOf, setAsOf] = useState('')
  const [result, setResult] = useState<AiPickResult | null>(null)
  const [running, setRunning] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [error, setError] = useState('')
  const [fallback, setFallback] = useState(false)
  const [latestDate, setLatestDate] = useState('')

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

  // 已落盘的历史结果索引: 切策略 / 跑完新结果后都要刷新
  const history = useQuery({
    queryKey: ['ai-pick-history', strategyId],
    queryFn: () => api.aiPickHistory(strategyId),
    enabled: !!strategyId,
    staleTime: 30_000,
  })

  const refetchHistory = history.refetch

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
    api.aiPickLatest(strategyId, asOf || undefined)
      .then(r => {
        if (!alive) return
        setResult(r.result)
        setFallback(Boolean(r.fallback) && !asOf)
        setLatestDate(r.latest_date || '')
      })
      .catch(() => {
        if (!alive) return
        setResult(null)
        setFallback(false)
      })
    return () => { alive = false }
  }, [strategyId, asOf])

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
      })
      setResult(r.result)
      setFallback(false)
      void refetchHistory()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'AI 排序失败')
    } finally {
      setRunning(false)
    }
  }, [strategyId, asOf, running, refetchHistory])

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
  }, [result, strategyId])

  const closeDetail = () => {
    streamToken.current += 1
    setActive(null)
    setDetail('')
    setDetailError('')
    setDetailSource(null)
    setDetailFresh(false)
  }

  const picks = result?.picks ?? []
  const topCount = picks.filter(p => p.verdict === '重点关注').length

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
          </div>
        }
      />

      <div className="min-h-0 flex-1 overflow-auto px-5 py-4">
        {error && (
          <div className="mb-3 flex items-start gap-2 rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            <span>{error}</span>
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
            正在汇总全部策略当日候选并按个股去重，模型一次横向比较全部候选（需要 2~5 分钟）。
            期间可以离开页面，结果会落盘，下次进入直接读取。
          </div>
        )}

        {!result && !running && (
          <EmptyState
            icon={Sparkles}
            title="还没有 AI 排序结果"
            hint="默认汇总全部策略的当日候选，点右上角「AI 排序」。第一次运行要 2~5 分钟，结果会落盘，之后进入页面直接读取。"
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
                <span>重点关注 {topCount} 只</span>
                {result.coverage != null && result.total > 0 && result.coverage < result.total && (
                  <span className="text-warning">模型只覆盖 {result.coverage} 只</span>
                )}
                <span>生成于 {result.generated_at?.replace('T', ' ')}</span>
              </div>
              {result.market && (
                <p className="mt-1.5 text-xs leading-relaxed text-foreground">{result.market}</p>
              )}
            </div>

            {picks.length === 0 ? (
              <EmptyState icon={Sparkles} title="策略当日没有候选" hint={result.note} />
            ) : (
              <div className="overflow-hidden rounded-md border border-border">
                <table className="w-full text-xs">
                  <thead className="bg-surface text-[11px] text-muted">
                    <tr>
                      <th className="w-10 px-3 py-2 text-right font-medium">#</th>
                      <th className="px-3 py-2 text-left font-medium">代码</th>
                      <th className="px-3 py-2 text-left font-medium">名称</th>
                      <th className="px-2 py-2 text-right font-medium">AI分</th>
                      <th className="px-2 py-2 text-left font-medium">结论</th>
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
                    {picks.map((p, i) => (
                      <tr
                        key={p.symbol}
                        onClick={() => void openDetail(p)}
                        className={cn(
                          'cursor-pointer border-t border-border/60 hover:bg-surface/60',
                          active?.symbol === p.symbol && 'bg-accent/5',
                        )}
                      >
                        <td className="px-3 py-2 text-right font-mono text-muted">{i + 1}</td>
                        <td className="px-3 py-2 font-mono text-foreground">{p.symbol}</td>
                        <td className="px-3 py-2 text-foreground">{p.name}</td>
                        <td className="px-2 py-2 text-right font-mono font-semibold text-accent">
                          {p.score == null ? '—' : p.score.toFixed(0)}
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
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <p className="mt-2 text-[10px] leading-relaxed text-muted">
              点任意一行查看完整分析：优先取当日结果，没有就复用该股最近一次历史分析并标注来源日期；确实没有时才首次生成（约 1 分钟）。AI 分是本批候选内的相对排序，不是策略评分。
            </p>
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
                </div>
                <div className="mt-1 flex flex-wrap gap-x-3 text-[11px] text-muted">
                  {active.score != null && <span>AI 分 {active.score.toFixed(0)}</span>}
                  <span>现价 {num(active.raw_close)}</span>
                  <span>距MA25 {pct(active.ma25_bias)}</span>
                  <span>20日 {pct(active.ret20)}</span>
                </div>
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
