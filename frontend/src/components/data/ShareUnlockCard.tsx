import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CalendarClock, CloudDownload, Loader2 } from 'lucide-react'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { Skeleton } from './Skeleton'

function fmtTime(v?: string | null): string {
  if (!v) return '—'
  const d = new Date(v)
  if (Number.isNaN(d.getTime())) return v.slice(0, 16).replace('T', ' ')
  return `${d.getMonth() + 1}-${String(d.getDate()).padStart(2, '0')} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

/**
 * 限售股解禁日历卡片 (数据页): 覆盖画像 + 当前命中 + 手动同步。
 * 后端每日 15:40 自动同步最近 3 年 + 未来 18 个月解禁。
 */
export function ShareUnlockCard() {
  const qc = useQueryClient()
  const [notice, setNotice] = useState<string | null>(null)
  const status = useQuery({
    queryKey: QK.shareUnlockStatus,
    queryFn: api.shareUnlockStatus,
    refetchInterval: (q) => (q.state.data?.syncing ? 2_000 : 15_000),
  })
  const overview = useQuery({
    queryKey: QK.shareUnlockOverview(5),
    queryFn: () => api.shareUnlockOverview(5),
    refetchInterval: () => (status.data?.syncing ? 2_000 : 30_000),
  })
  const sync = useMutation({
    mutationFn: api.shareUnlockSync,
    onSuccess: (res) => {
      setNotice(res.status === 'running' ? '已有解禁同步任务在运行' : '已触发后台同步')
      qc.invalidateQueries({ queryKey: QK.shareUnlockStatus })
      qc.invalidateQueries({ queryKey: QK.shareUnlockOverview(5) })
    },
    onError: (err: any) => setNotice(err?.message || '触发失败'),
  })

  const s = status.data
  const o = overview.data
  const syncing = !!s?.syncing
  const meta = o?.meta
  const coverage = meta?.coverage_start && meta?.coverage_end
    ? `${meta.coverage_start} ~ ${meta.coverage_end}`
    : '—'

  return (
    <div className="rounded-card border border-border bg-surface flex flex-col">
      <div className="flex items-center justify-between px-4 pt-4 pb-2">
        <h3 className="text-sm font-medium text-foreground">解禁日历</h3>
        <div className="flex items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[10px] font-medium">
            <span className={`inline-block h-1.5 w-1.5 rounded-full ${syncing ? 'bg-accent shadow-[0_0_4px_rgba(61,214,140,0.5)]' : 'bg-muted'}`} />
            <span className={syncing ? 'text-accent/70' : 'text-muted'}>{syncing ? '同步中' : '自动 15:40'}</span>
          </span>
          {syncing && <Loader2 className="h-3.5 w-3.5 text-accent animate-spin" />}
        </div>
      </div>
      <div className="px-4 pb-1 text-[10px] text-muted">限售股解禁 · 历史 3 年 + 未来 18 个月 (东财)</div>
      <div className="px-4 pb-2 flex items-center gap-1.5 flex-wrap">
        <span className="text-[10px] text-secondary bg-elevated rounded px-1.5 py-px font-medium">东财 RPT_LIFT_STOCK</span>
        <span className="text-[10px] text-muted">事件窗口 解禁日 ±1 月</span>
      </div>

      <div className="px-4 pb-2">
        {overview.isLoading ? (
          <>
            <Skeleton w="w-20" h="h-8" />
            <Skeleton w="w-28" h="h-3" className="mt-1" />
          </>
        ) : (
          <>
            <div className="font-mono text-2xl font-bold tracking-tight tabular-nums text-foreground">
              {o?.active_today ?? 0}
              <span className="text-sm font-medium text-muted"> 只当前命中</span>
            </div>
            <div className="text-[11px] text-muted mt-0.5">
              {o?.rows ?? 0} 条解禁 · {o?.symbols ?? 0} 只 · 覆盖 {coverage}
            </div>
            <div className="text-[11px] text-muted mt-0.5">
              上次同步 {fmtTime(meta?.synced_at ?? s?.last_sync)}
              {typeof o?.upcoming?.length === 'number' ? ` · 待解禁 ${o.upcoming.length}+` : ''}
            </div>
          </>
        )}
      </div>

      {s?.last_error && (
        <div className="mx-4 mb-2 rounded-btn border border-danger/25 bg-danger/5 px-2 py-1 text-[10px] text-danger/90 leading-snug">
          {s.last_error}
        </div>
      )}
      {notice && (
        <div className="mx-4 mb-2 rounded-btn border border-border bg-elevated/50 px-2 py-1 text-[10px] text-secondary leading-snug">
          {notice}
        </div>
      )}

      <div className="px-4 pb-4 mt-auto flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          disabled={syncing || sync.isPending}
          onClick={() => { setNotice(null); sync.mutate() }}
          title="全量同步最近 3 年 + 未来 18 个月解禁日历"
          className="inline-flex items-center gap-1 rounded-btn border border-accent/35 bg-accent/10 px-2 py-1 text-[11px] text-accent hover:bg-accent/15 disabled:opacity-40 disabled:pointer-events-none transition-colors"
        >
          {syncing ? <Loader2 className="h-3 w-3 animate-spin" /> : <CloudDownload className="h-3 w-3" />}
          同步解禁日历
        </button>
        <button
          type="button"
          onClick={() => {
            qc.invalidateQueries({ queryKey: QK.shareUnlockStatus })
            qc.invalidateQueries({ queryKey: QK.shareUnlockOverview(5) })
          }}
          className="ml-auto inline-flex items-center gap-1 rounded-btn px-1.5 py-1 text-[10px] text-muted hover:text-accent transition-colors"
          title="刷新状态"
        >
          <CalendarClock className="h-3 w-3" />
          刷新
        </button>
      </div>
    </div>
  )
}
