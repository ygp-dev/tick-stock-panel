import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CloudDownload, Loader2, ShieldAlert, Square } from 'lucide-react'
import { api } from '@/lib/api'
import { QK } from '@/lib/queryKeys'
import { Skeleton } from './Skeleton'

function fmtRemain(sec: number): string {
  if (sec <= 0) return '0s'
  const m = Math.floor(sec / 60)
  const s = Math.floor(sec % 60)
  if (m <= 0) return `${s}s`
  return `${m}分${String(s).padStart(2, '0')}秒`
}

/**
 * 资金流数据卡片 (数据页): 覆盖画像 + 后台同步进度 + 手动触发/停止。
 *
 * 防风控由后端保证 (串行节流 / 批间冷却 / 撞风控冷却期 / 断点续跑),
 * 卡片只负责展示状态与触发, 运行中每 2s 轮询, 空闲每 15s 轮询。
 */
export function CapitalFlowCard() {
  const qc = useQueryClient()
  const [notice, setNotice] = useState<string | null>(null)
  const prevSyncing = useRef(false)
  const status = useQuery({
    queryKey: QK.capitalFlowStatus,
    queryFn: api.capitalFlowStatus,
    refetchInterval: (q) => (q.state.data?.syncing ? 2_000 : 15_000),
  })

  const sync = useMutation({
    mutationFn: (payload: { lmt: number }) => api.capitalFlowSync(payload),
    onSuccess: (res) => {
      if (!res.started) {
        if (res.reason === 'cooldown') {
          setNotice(`冷却中，还需 ${fmtRemain(res.cooldown_remaining_s ?? 0)} 后可再试`)
        } else if (res.reason === 'already_syncing') {
          setNotice('已有资金流同步任务在运行')
        } else if (res.reason === 'complete') {
          setNotice('本轮已全部完成，无需重复同步')
        } else if (res.reason === 'no_symbols') {
          setNotice('未找到个股列表，请先同步个股维表')
        } else {
          setNotice('未启动')
        }
      } else {
        setNotice(res.progress?.lmt === 3 ? '增量同步已启动（后台执行）' : '全量补齐已启动（后台执行）')
      }
      qc.invalidateQueries({ queryKey: QK.capitalFlowStatus })
    },
    onError: (err: any) => setNotice(err?.message || '触发失败'),
  })

  const cancel = useMutation({
    mutationFn: api.capitalFlowCancel,
    onSuccess: () => {
      setNotice('已请求停止，当前请求完成后退出')
      qc.invalidateQueries({ queryKey: QK.capitalFlowStatus })
    },
    onError: (err: any) => setNotice(err?.message || '停止失败'),
  })

  const syncing = !!status.data?.syncing
  // 同步结束的那一帧刷新一次 (让覆盖数/最新日期更新)
  useEffect(() => {
    if (prevSyncing.current && !syncing) {
      qc.invalidateQueries({ queryKey: QK.capitalFlowStatus })
    }
    prevSyncing.current = syncing
  }, [syncing, qc])

  const s = status.data
  const cov = s?.coverage
  const p = s?.progress
  const loading = status.isLoading
  const cooldown = s?.cooldown_remaining_s ?? 0
  const covPct = cov && cov.symbols_total > 0
    ? Math.min(100, (cov.symbols_covered / cov.symbols_total) * 100)
    : 0
  const runPct = p && p.target > 0 && syncing
    ? Math.min(100, (p.done / p.target) * 100)
    : 0
  const latestDate = cov?.date_end ?? s?.last_as_of ?? null

  return (
    <div className="rounded-card border border-border bg-surface flex flex-col">
      <div className="flex items-center justify-between px-4 pt-4 pb-2">
        <h3 className="text-sm font-medium text-foreground">资金流</h3>
        <div className="flex items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[10px] font-medium">
            <span className={`inline-block h-1.5 w-1.5 rounded-full ${syncing ? 'bg-accent shadow-[0_0_4px_rgba(61,214,140,0.5)]' : 'bg-muted'}`} />
            <span className={syncing ? 'text-accent/70' : 'text-muted'}>{syncing ? '同步中' : '自动'}</span>
          </span>
          {syncing && <Loader2 className="h-3.5 w-3.5 text-accent animate-spin" />}
        </div>
      </div>
      <div className="px-4 pb-1 text-[10px] text-muted">主力净流入 · 全市场 (东财)</div>
      <div className="px-4 pb-2 flex items-center gap-1.5 flex-wrap">
        <span className="text-[10px] text-secondary bg-elevated rounded px-1.5 py-px font-medium">东财 push2his</span>
        <span className="text-[10px] text-muted">节流 {s?.throttle?.interval_s ?? 1.8}s/只 · 风控时自动切新浪备用源</span>
      </div>

      <div className="px-4 pb-2">
        {loading ? (
          <>
            <Skeleton w="w-20" h="h-8" />
            <Skeleton w="w-28" h="h-3" className="mt-1" />
          </>
        ) : (
          <>
            <div className="font-mono text-2xl font-bold tracking-tight tabular-nums text-foreground">
              {cov?.symbols_covered ?? 0}
              <span className="text-sm font-medium text-muted"> / {cov?.symbols_total ?? 0}</span>
            </div>
            <div className="text-[11px] text-muted mt-0.5">
              只已覆盖 · {cov?.partitions ?? 0} 个日期分区
              {latestDate ? ` · 最新 ${latestDate}` : ''}
              {cov?.latest_symbols ? ` (${cov.latest_symbols} 只)` : ''}
            </div>
            <div className="mt-2 h-1.5 rounded-full bg-elevated overflow-hidden" title={`覆盖率 ${(covPct).toFixed(1)}%`}>
              <div
                className="h-full rounded-full bg-gradient-to-r from-accent/70 to-accent transition-all duration-300"
                style={{ width: `${covPct}%` }}
              />
            </div>
          </>
        )}
      </div>

      {/* 同步进度 / 冷却 / 提示 */}
      {syncing && (
        <div className="px-4 pb-2">
          <div className="flex items-center justify-between text-[10px] text-secondary">
            <span>
              {p?.slot === 'auto' ? '自动增量' : `手动${p?.lmt === 3 ? '增量' : '全量'}`} · {p?.lmt} 日
            </span>
            <span className="font-mono">{p?.done ?? 0}/{p?.target ?? 0}</span>
          </div>
          <div className="mt-1 h-1 rounded-full bg-elevated overflow-hidden">
            <div className="h-full rounded-full bg-accent/80 transition-all duration-300" style={{ width: `${runPct}%` }} />
          </div>
          <div className="mt-1 flex items-center justify-between text-[10px] text-muted">
            <span className="truncate max-w-[140px]" title={p?.current ?? ''}>{p?.current ? `当前 ${p.current}` : '准备中…'}</span>
            <span className="font-mono">成功 {p?.ok ?? 0} · 失败 {p?.fail ?? 0}</span>
          </div>
        </div>
      )}

      {!syncing && cooldown > 0 && (
        <div className="mx-4 mb-2 flex items-center gap-1.5 rounded-btn border border-danger/30 bg-danger/8 px-2 py-1 text-[10px] text-danger">
          <ShieldAlert className="h-3 w-3 shrink-0" />
          <span>东财风控冷却中，还需 {fmtRemain(cooldown)} 后可重试</span>
        </div>
      )}

      {!syncing && cooldown <= 0 && s?.last_error && (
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
          disabled={syncing || sync.isPending || cooldown > 0}
          onClick={() => { setNotice(null); sync.mutate({ lmt: 3 }) }}
          title="增量: 拉最近 3 个交易日 (全市场逐只)"
          className="inline-flex items-center gap-1 rounded-btn border border-border px-2 py-1 text-[11px] text-secondary hover:border-accent/40 hover:text-accent disabled:opacity-40 disabled:pointer-events-none transition-colors"
        >
          <CloudDownload className="h-3 w-3" />
          增量 3 日
        </button>
        <button
          type="button"
          disabled={syncing || sync.isPending || cooldown > 0}
          onClick={() => { setNotice(null); sync.mutate({ lmt: 121 }) }}
          title="全量补齐: 全市场 × 最近 121 个交易日 (断点续跑, 约 3.5 小时)"
          className="inline-flex items-center gap-1 rounded-btn border border-accent/35 bg-accent/10 px-2 py-1 text-[11px] text-accent hover:bg-accent/15 disabled:opacity-40 disabled:pointer-events-none transition-colors"
        >
          <CloudDownload className="h-3 w-3" />
          全量补齐 121 日
        </button>
        {syncing && (
          <button
            type="button"
            disabled={cancel.isPending}
            onClick={() => cancel.mutate()}
            title="停止当前资金流同步"
            className="inline-flex items-center gap-1 rounded-btn border border-danger/30 px-2 py-1 text-[11px] text-danger hover:bg-danger/10 disabled:opacity-40 transition-colors"
          >
            <Square className="h-3 w-3 fill-current" />
            停止
          </button>
        )}
        <button
          type="button"
          onClick={() => qc.invalidateQueries({ queryKey: QK.capitalFlowStatus })}
          className="ml-auto rounded-btn px-1.5 py-1 text-[10px] text-muted hover:text-accent transition-colors"
          title="刷新状态"
        >
          刷新
        </button>
      </div>
    </div>
  )
}
