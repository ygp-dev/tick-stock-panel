import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CloudDownload, Loader2, RefreshCw, ShieldAlert } from 'lucide-react'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { Skeleton } from './Skeleton'

function fmtTime(v?: string | null): string {
  if (!v) return '—'
  const d = new Date(v)
  if (Number.isNaN(d.getTime())) return v.slice(0, 16).replace('T', ' ')
  return `${d.getMonth() + 1}-${String(d.getDate()).padStart(2, '0')} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

function isoDaysAgo(days: number): string {
  const d = new Date(Date.now() - days * 86_400_000)
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

/**
 * F10 风险事件卡片 (数据页): 处罚/诉讼/问询函/业绩预亏/大比例质押。
 * 后端每日 15:50 增量同步最近 90 天; 修改策略选后审「F10风险」前可在此确认覆盖与新鲜度。
 */
export function F10RiskCard() {
  const qc = useQueryClient()
  const [notice, setNotice] = useState<string | null>(null)
  const status = useQuery({
    queryKey: QK.f10RiskStatus,
    queryFn: api.f10RiskStatus,
    refetchInterval: (q) => (q.state.data?.state === 'running' ? 2_000 : 15_000),
  })
  const overview = useQuery({
    queryKey: QK.f10RiskOverview(5),
    queryFn: () => api.f10RiskOverview(5),
    refetchInterval: () => (status.data?.state === 'running' ? 2_000 : 30_000),
  })
  const sync = useMutation({
    mutationFn: (days: number) => api.f10RiskSync({
      start: isoDaysAgo(days),
      end: isoDaysAgo(0),
    }),
    onSuccess: (res) => {
      setNotice(res.status === 'running' ? '已有 F10 风险同步任务在运行' : '已触发后台同步')
      qc.invalidateQueries({ queryKey: QK.f10RiskStatus })
      qc.invalidateQueries({ queryKey: QK.f10RiskOverview(5) })
    },
    onError: (err: any) => setNotice(err?.message || '触发失败'),
  })

  const st = status.data
  const o = overview.data
  const syncing = st?.state === 'running'
  const meta = o?.meta
  const progressPct = st && st.months_total > 0
    ? Math.min(100, (st.months_done / st.months_total) * 100)
    : 0
  const latest = o?.recent?.[0]

  return (
    <div className="rounded-card border border-border bg-surface flex flex-col">
      <div className="flex items-center justify-between px-4 pt-4 pb-2">
        <h3 className="text-sm font-medium text-foreground">F10 风险</h3>
        <div className="flex items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[10px] font-medium">
            <span className={`inline-block h-1.5 w-1.5 rounded-full ${syncing ? 'bg-accent shadow-[0_0_4px_rgba(61,214,140,0.5)]' : 'bg-muted'}`} />
            <span className={syncing ? 'text-accent/70' : 'text-muted'}>{syncing ? '同步中' : '自动 15:50'}</span>
          </span>
          {syncing && <Loader2 className="h-3.5 w-3.5 text-accent animate-spin" />}
        </div>
      </div>
      <div className="px-4 pb-1 text-[10px] text-muted">处罚 · 诉讼 · 问询函 · 业绩预亏 · 大比例质押 (东财公告)</div>
      <div className="px-4 pb-2 flex items-center gap-1.5 flex-wrap">
        <span className="text-[10px] text-secondary bg-elevated rounded px-1.5 py-px font-medium">东财公告</span>
        <span className="text-[10px] text-muted">风险窗口 公告日起 {meta?.risk_window_days ?? 60} 天</span>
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
              {o?.rows ?? 0}
              <span className="text-sm font-medium text-muted"> 条风险事件</span>
            </div>
            <div className="text-[11px] text-muted mt-0.5">
              {o?.symbols ?? 0} 只标的 · 覆盖自 {meta?.coverage_start ?? '—'}
            </div>
            <div className="text-[11px] text-muted mt-0.5">
              上次同步 {fmtTime(meta?.synced_at ?? st?.finished_at ?? st?.started_at)}
            </div>
            {latest && (
              <div className="text-[10px] text-muted mt-1 truncate" title={latest.title ?? ''}>
                最新：{latest.announce_date?.slice(5)} {latest.symbol} {latest.risk_type}
              </div>
            )}
          </>
        )}
      </div>

      {syncing && (
        <div className="px-4 pb-2">
          <div className="flex items-center justify-between text-[10px] text-secondary">
            <span>按月采集 {st?.start} ~ {st?.end}</span>
            <span className="font-mono">{st?.months_done ?? 0}/{st?.months_total ?? 0}</span>
          </div>
          <div className="mt-1 h-1 rounded-full bg-elevated overflow-hidden">
            <div className="h-full rounded-full bg-accent/80 transition-all duration-300" style={{ width: `${progressPct}%` }} />
          </div>
        </div>
      )}

      {(st?.error || st?.state === 'failed') && (
        <div className="mx-4 mb-2 flex items-center gap-1.5 rounded-btn border border-danger/25 bg-danger/5 px-2 py-1 text-[10px] text-danger/90 leading-snug">
          <ShieldAlert className="h-3 w-3 shrink-0" />
          <span className="truncate" title={st?.error ?? ''}>{st?.error || '上次同步失败'}</span>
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
          onClick={() => { setNotice(null); sync.mutate(90) }}
          title="增量: 最近 90 天公告 (日常自动调度同窗口)"
          className="inline-flex items-center gap-1 rounded-btn border border-accent/35 bg-accent/10 px-2 py-1 text-[11px] text-accent hover:bg-accent/15 disabled:opacity-40 disabled:pointer-events-none transition-colors"
        >
          <CloudDownload className="h-3 w-3" />
          增量 90 天
        </button>
        <button
          type="button"
          disabled={syncing || sync.isPending}
          onClick={() => { setNotice(null); sync.mutate(365) }}
          title="回填最近 1 年公告 (覆盖策略回测窗口)"
          className="inline-flex items-center gap-1 rounded-btn border border-border px-2 py-1 text-[11px] text-secondary hover:border-accent/40 hover:text-accent disabled:opacity-40 disabled:pointer-events-none transition-colors"
        >
          <CloudDownload className="h-3 w-3" />
          回填 1 年
        </button>
        <button
          type="button"
          onClick={() => {
            qc.invalidateQueries({ queryKey: QK.f10RiskStatus })
            qc.invalidateQueries({ queryKey: QK.f10RiskOverview(5) })
          }}
          className="ml-auto inline-flex items-center gap-1 rounded-btn px-1.5 py-1 text-[10px] text-muted hover:text-accent transition-colors"
          title="刷新状态"
        >
          <RefreshCw className="h-3 w-3" />
          刷新
        </button>
      </div>
    </div>
  )
}
