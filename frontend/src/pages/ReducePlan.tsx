import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, Loader2, RefreshCw, Search, TrendingDown } from 'lucide-react'
import { api, type ReducePlanItem } from '@/lib/api'
import { PageHeader } from '@/components/PageHeader'
import { EmptyState } from '@/components/EmptyState'
import { cn } from '@/lib/cn'

/**
 * 减持计划 (区间型事件因子) 看板。
 *
 * 数据口径: 公告日 + 执行期 [plan_start, plan_end], 由后端按「公告后第 15 个
 * 交易日 → +3 个自然月」推算。区间内该标的的 reduce_plan_active 因子为 1,
 * 区间外为 0, 采集覆盖期之前为 null —— 这里只做展示, 不重算窗口。
 */

type TabKey = 'active' | 'recent'

const today = () => new Date().toISOString().slice(0, 10)

function dayDiff(a: string, b: string): number {
  const ms = new Date(`${b}T00:00:00`).getTime() - new Date(`${a}T00:00:00`).getTime()
  return Math.round(ms / 86_400_000)
}

/** 计划状态完全由日期推导, 避免依赖采集时的快照标记。 */
function statusOf(item: ReducePlanItem): { label: string; tone: 'active' | 'pending' | 'done' } {
  const t = today()
  if (item.plan_end < t) return { label: '已结束', tone: 'done' }
  if (item.plan_start > t) return { label: '待开始', tone: 'pending' }
  return { label: '执行中', tone: 'active' }
}

const TONE_CLASS: Record<'active' | 'pending' | 'done', string> = {
  active: 'text-warning border-warning/40 bg-warning/10',
  pending: 'text-secondary border-border bg-surface',
  done: 'text-muted border-border bg-transparent',
}

export function ReducePlan() {
  const qc = useQueryClient()
  const [tab, setTab] = useState<TabKey>('active')
  const [keyword, setKeyword] = useState('')
  const [polling, setPolling] = useState(false)
  const [progress, setProgress] = useState<string>('')

  const overview = useQuery({
    queryKey: ['reduce-plan-overview'],
    queryFn: () => api.reducePlanOverview(500),
    staleTime: 60_000,
  })

  const sync = useMutation({
    mutationFn: () => api.reducePlanSync(),
    onSuccess: () => {
      setProgress('已提交, 正在拉取公告…')
      setPolling(true)
    },
  })

  // 同步是后台线程, 这里轮询到结束再刷新概览
  useEffect(() => {
    if (!polling) return
    let cancelled = false
    const timer = setInterval(async () => {
      try {
        const s = await api.reducePlanStatus()
        if (cancelled) return
        setProgress(s.message || s.state)
        if (s.state !== 'running') {
          setPolling(false)
          void qc.invalidateQueries({ queryKey: ['reduce-plan-overview'] })
        }
      } catch {
        if (!cancelled) setPolling(false)
      }
    }, 2000)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [polling, qc])

  const data = overview.data
  const rows = useMemo(() => {
    const source = tab === 'active' ? data?.active ?? [] : data?.recent ?? []
    const kw = keyword.trim().toUpperCase()
    if (!kw) return source
    return source.filter(
      item =>
        item.symbol.toUpperCase().includes(kw) ||
        (item.title ?? '').toUpperCase().includes(kw),
    )
  }, [data, tab, keyword])

  const coverage = data?.meta?.coverage_start
    ? `${data.meta.coverage_start} ~ ${data.meta.coverage_end ?? '—'}`
    : '未采集'

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        title="减持计划"
        subtitle={`区间型事件因子 · 覆盖 ${coverage} · 窗口规则: 公告后第 15 个交易日起 3 个自然月`}
        titleExtra={
          polling ? (
            <span className="inline-flex items-center gap-1 rounded border border-border px-1.5 py-0.5 text-[10px] text-secondary">
              <Loader2 className="h-2.5 w-2.5 animate-spin" />
              同步中
            </span>
          ) : null
        }
        right={
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void qc.invalidateQueries({ queryKey: ['reduce-plan-overview'] })}
              className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-xs text-secondary transition-colors hover:text-foreground"
              title="刷新"
            >
              <RefreshCw className={cn('h-3.5 w-3.5', overview.isFetching && 'animate-spin')} />
              刷新
            </button>
            <button
              type="button"
              disabled={sync.isPending || polling}
              onClick={() => sync.mutate()}
              className="inline-flex items-center gap-1.5 rounded-md border border-accent/50 bg-accent/10 px-2.5 py-1.5 text-xs text-accent transition-colors hover:bg-accent/20 disabled:opacity-50"
            >
              {sync.isPending || polling ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <TrendingDown className="h-3.5 w-3.5" />
              )}
              同步公告
            </button>
          </div>
        }
      />

      <div className="flex-1 overflow-auto px-5 py-4">
        {progress && (
          <div className="mb-3 rounded-md border border-border bg-surface px-3 py-2 text-xs text-secondary">
            {progress}
          </div>
        )}

        {sync.isError && (
          <div className="mb-3 rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger">
            同步失败: {(sync.error as Error)?.message ?? '未知错误'}
          </div>
        )}

        {overview.isError && (
          <div className="mb-3 rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger">
            概览加载失败: {(overview.error as Error)?.message ?? '未知错误'}
          </div>
        )}

        {!overview.isLoading && data && !data.available && (
          <EmptyState
            icon={AlertTriangle}
            title="还没有减持计划数据"
            hint="点击右上角「同步公告」拉取最近 3 年的股东减持预披露公告, 完成后可用于区间型事件因子。"
          />
        )}

        {data?.available && (
          <>
            <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Stat label="累计公告" value={data.rows.toLocaleString()} unit="笔" />
              <Stat label="涉及标的" value={data.symbols.toLocaleString()} unit="只" />
              <Stat
                label="今日在执行"
                value={data.active_today.toLocaleString()}
                unit="笔"
                tone="active"
              />
              <Stat
                label="在执行标的"
                value={(data.active_symbols ?? 0).toLocaleString()}
                unit="只"
              />
            </div>

            <div className="mb-3 flex flex-wrap items-center gap-2">
              <div className="flex rounded-md border border-border p-0.5">
                {(
                  [
                    ['active', `今日在执行 ${data.active_today}`],
                    ['recent', '最近公告'],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setTab(key)}
                    className={cn(
                      'rounded px-2.5 py-1 text-xs transition-colors',
                      tab === key
                        ? 'bg-accent/15 text-accent'
                        : 'text-secondary hover:text-foreground',
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <label className="relative">
                <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                <input
                  value={keyword}
                  onChange={e => setKeyword(e.target.value)}
                  placeholder="代码或关键词"
                  className="w-52 rounded-md border border-border bg-base py-1.5 pl-7 pr-2 text-xs text-foreground placeholder:text-muted focus:border-accent focus:outline-none"
                />
              </label>
              <span className="text-[11px] text-muted">
                共 {rows.length} 条{keyword ? ' (已过滤)' : ''}
              </span>
            </div>

            {rows.length === 0 ? (
              <EmptyState
                icon={TrendingDown}
                title={tab === 'active' ? '当前没有执行中的减持计划' : '没有匹配的公告'}
                hint={
                  tab === 'active'
                    ? '股东减持预披露后第 15 个交易日才进入执行期, 可切到「最近公告」看最新披露。'
                    : '换个代码或关键词试试。'
                }
              />
            ) : (
              <div className="overflow-hidden rounded-md border border-border">
                <table className="w-full text-xs">
                  <thead className="bg-surface text-[11px] text-muted">
                    <tr>
                      <th className="px-3 py-2 text-left font-medium">代码</th>
                      <th className="px-3 py-2 text-left font-medium">状态</th>
                      <th className="px-3 py-2 text-left font-medium">公告日</th>
                      <th className="px-3 py-2 text-left font-medium">执行区间</th>
                      <th className="px-3 py-2 text-left font-medium">剩余</th>
                      <th className="px-3 py-2 text-left font-medium">公告标题</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map(item => {
                      const status = statusOf(item)
                      const remain = dayDiff(today(), item.plan_end)
                      return (
                        <tr
                          key={`${item.symbol}-${item.announce_date}-${item.plan_start}-${item.title}`}
                          className="border-t border-border/60 hover:bg-surface/60"
                        >
                          <td className="px-3 py-2 font-mono text-foreground">{item.symbol}</td>
                          <td className="px-3 py-2">
                            <span
                              className={cn(
                                'inline-block rounded border px-1.5 py-0.5 text-[10px]',
                                TONE_CLASS[status.tone],
                              )}
                            >
                              {status.label}
                            </span>
                          </td>
                          <td className="px-3 py-2 text-secondary">{item.announce_date}</td>
                          <td className="px-3 py-2 text-secondary">
                            {item.plan_start} ~ {item.plan_end}
                          </td>
                          <td className="px-3 py-2 tabular-nums text-secondary">
                            {status.tone === 'active'
                              ? `${remain} 天`
                              : status.tone === 'pending'
                                ? `${dayDiff(today(), item.plan_start)} 天后`
                                : '—'}
                          </td>
                          <td
                            className="max-w-[28rem] truncate px-3 py-2 text-secondary"
                            title={item.title}
                          >
                            {item.title || '—'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {data.meta?.synced_at && (
              <p className="mt-3 text-[11px] text-muted">
                数据同步于 {data.meta.synced_at.replace('T', ' ').slice(0, 19)} UTC · 来源: 东财公告
                (f_node=7 股东减持)
              </p>
            )}
          </>
        )}
      </div>
    </div>
  )
}

function Stat({
  label,
  value,
  unit,
  tone,
}: {
  label: string
  value: string
  unit: string
  tone?: 'active'
}) {
  return (
    <div className="rounded-md border border-border bg-surface/50 px-3 py-2.5">
      <div className="text-[11px] text-muted">{label}</div>
      <div className="mt-1 flex items-baseline gap-1">
        <span
          className={cn(
            'text-lg font-semibold tabular-nums',
            tone === 'active' ? 'text-warning' : 'text-foreground',
          )}
        >
          {value}
        </span>
        <span className="text-[11px] text-muted">{unit}</span>
      </div>
    </div>
  )
}
