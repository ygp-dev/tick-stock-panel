import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CloudDownload, Loader2, RefreshCw } from 'lucide-react'
import { api, type RatingsCoverage } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { Skeleton } from './Skeleton'

/**
 * 数据总览 · 机构评级覆盖卡片。
 * 统计来自 /api/data/status.ratings (按研报日分区轻量聚合), 不额外发起请求。
 */
export function RatingsCard({
  stats,
  loading,
  onRefresh,
}: {
  stats: RatingsCoverage | null | undefined
  loading: boolean
  onRefresh: () => void
}) {
  const qc = useQueryClient()
  const [notice, setNotice] = useState<string | null>(null)
  const prevRunning = useRef(false)
  const status = useQuery({
    queryKey: QK.ratingsStatus,
    queryFn: api.ratingsStatus,
    refetchInterval: (q) => (q.state.data?.running ? 2_000 : 15_000),
  })
  const sync = useMutation({
    mutationFn: () => api.ratingsSync(),
    onSuccess: (res) => {
      setNotice(res.started ? '已触发后台同步（近 90 天）' : '已有评级同步任务在运行')
      qc.invalidateQueries({ queryKey: QK.ratingsStatus })
      qc.invalidateQueries({ queryKey: QK.dataStatus })
    },
    onError: (err: any) => setNotice(err?.message || '触发失败'),
  })
  // 同步结束的那一帧刷新覆盖统计 (stats 来自父级 dataStatus)
  const syncing = !!status.data?.running
  useEffect(() => {
    if (prevRunning.current && !syncing) {
      qc.invalidateQueries({ queryKey: QK.ratingsStatus })
      qc.invalidateQueries({ queryKey: QK.dataStatus })
    }
    prevRunning.current = syncing
  }, [syncing, qc])

  const covered = stats?.symbols_covered ?? 0
  const total = stats?.symbols_total ?? 0
  const pct = stats && total > 0 ? Math.min(100, stats.coverage_ratio * 100) : 0
  const empty = loading || !stats

  return (
    <div className="rounded-card border border-border bg-surface flex flex-col">
      <div className="flex items-center justify-between px-4 pt-4 pb-2">
        <h3 className="text-sm font-medium text-foreground">机构评级</h3>
        <div className="flex items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[10px] font-medium">
            <span className={`inline-block h-1.5 w-1.5 rounded-full ${syncing ? 'bg-accent shadow-[0_0_4px_rgba(61,214,140,0.5)]' : 'bg-muted'}`} />
            <span className={syncing ? 'text-accent/70' : 'text-muted'}>{syncing ? '同步中' : '自动'}</span>
          </span>
          {syncing && <Loader2 className="h-3.5 w-3.5 text-accent animate-spin" />}
          <button
            type="button"
            onClick={() => sync.mutate()}
            disabled={syncing}
            className="rounded p-0.5 text-secondary transition-colors hover:bg-elevated hover:text-accent disabled:opacity-40"
            title="手动同步机构评级（近 90 天研报）"
            aria-label="手动同步机构评级"
          >
            <CloudDownload className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onRefresh}
            className="rounded p-0.5 text-secondary transition-colors hover:bg-elevated hover:text-accent"
            title="刷新评级覆盖统计"
            aria-label="刷新评级覆盖统计"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="px-4 pb-1 text-[10px] text-muted">东财研报 · 最新评级买入/增持</div>
      <div className="px-4 pb-2">
        <span className="text-[10px] text-secondary bg-elevated rounded px-1.5 py-px font-medium">
          东财 reportapi
        </span>
      </div>

      <div className="px-4 pb-2">
        {loading ? (
          <>
            <Skeleton w="w-24" h="h-8" />
            <Skeleton w="w-32" h="h-3" className="mt-1" />
          </>
        ) : empty ? (
          <>
            <div className="font-mono text-2xl font-bold tracking-tight tabular-nums text-foreground">—</div>
            <div className="text-[11px] text-muted mt-0.5">暂无研报数据</div>
          </>
        ) : (
          <>
            <div className="font-mono text-2xl font-bold tracking-tight tabular-nums text-foreground">
              {covered.toLocaleString()}
              <span className="text-sm font-medium text-muted"> / {total.toLocaleString()}</span>
            </div>
            <div className="text-[11px] text-muted mt-0.5">
              只标的覆盖 · {stats.rows.toLocaleString()} 篇研报 · {stats.trading_days} 日
            </div>
            <div className="mt-2 h-1.5 rounded-full bg-elevated overflow-hidden" title={`覆盖率 ${pct.toFixed(1)}%`}>
              <div
                className="h-full rounded-full bg-gradient-to-r from-accent/70 to-accent transition-all duration-300"
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className="mt-1 text-[10px] text-muted">
              覆盖率 {pct.toFixed(1)}%
              {stats.latest_date ? ` · 最新 ${stats.latest_date}` : ''}
            </div>
          </>
        )}
      </div>

      <div className="mt-auto px-4 pb-3 pt-2 border-t border-border space-y-1">
        {loading ? (
          <>
            <div className="flex justify-between"><Skeleton w="w-16" h="h-3" /><Skeleton w="w-16" h="h-3" /></div>
            <div className="flex justify-between"><Skeleton w="w-12" h="h-3" /><Skeleton w="w-20" h="h-3" /></div>
          </>
        ) : empty ? (
          <>
            <div className="flex justify-between text-[11px]"><span className="text-muted">买入/增持</span><span className="font-mono text-secondary">—</span></div>
            <div className="flex justify-between text-[11px]"><span className="text-muted">覆盖起点</span><span className="font-mono text-secondary">—</span></div>
          </>
        ) : (
          <>
            <div className="flex justify-between text-[11px]">
              <span className="text-muted">买入/增持</span>
              <span className="font-mono text-secondary">
                {stats.buy_increase_symbols.toLocaleString()} 只 / {stats.buy_increase_rows.toLocaleString()} 篇
              </span>
            </div>
            <div className="flex justify-between text-[11px]">
              <span className="text-muted">最新日研报</span>
              <span className="font-mono text-secondary">
                {stats.latest_symbols.toLocaleString()} 只 / {stats.latest_rows.toLocaleString()} 篇
              </span>
            </div>
            <div className="flex justify-between text-[11px]">
              <span className="text-muted">覆盖起点</span>
              <span className="font-mono text-secondary">{stats.coverage_start ?? stats.earliest_date ?? '—'}</span>
            </div>
          </>
        )}
        <div className="pt-0.5 text-[10px] text-muted">T+1 生效 · 供选后审第 9 条使用</div>
        {notice && <div className="pt-0.5 text-[10px] text-accent">{notice}</div>}
      </div>
    </div>
  )
}
