// @vitest-environment jsdom
// 回归: busy 降级期间 storage 为 null 时数据页整页崩溃
// (用户反馈桌面客户端 "Unexpected Application Error! Cannot read properties of
//  null (reading 'total_size_mb')" — 后端 /api/data/status 在预热/同步/修复期间
//  返回 storage=null, 前端 s.storage.xxx 未判空直接抛 TypeError)。
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { Data } from './Data'
import type { DataStatus } from '@/lib/api'

vi.mock('@/lib/api', () => ({ api: {
  dataStatus: vi.fn(),
  capitalFlowStatus: vi.fn(async () => ({
    syncing: false, last_sync: null, last_as_of: null, count: 0, last_error: null,
    blocked: false, blocked_until: null, cooldown_remaining_s: 0,
    progress: {
      phase: 'idle', slot: null, lmt: 0, target: 0, batch_target: 0,
      done: 0, ok: 0, fail: 0, rows: 0, current: null, started_at: null, updated_at: null,
    },
    throttle: { interval_s: 1.8, batch_size: 25, batch_sleep_s: 8, batch_gap_s: 30, max_symbols: 300, cooldown_s: 1800 },
    state: {
      manual: { date: null, lmt: null, done: 0, complete: false },
      auto: { date: null, lmt: null, done: 0, complete: false },
    },
    coverage: {
      symbols_total: 0, symbols_covered: 0, latest_symbols: 0, rows: 0,
      partitions: 0, date_start: null, date_end: null, coverage_ratio: 0,
    },
  })),
  shareUnlockStatus: vi.fn(async () => ({ syncing: false, last_sync: null, rows: 0, last_error: null })),
  shareUnlockOverview: vi.fn(async () => ({
    available: false, rows: 0, symbols: 0, active_today: 0, meta: null, upcoming: [],
  })),
  f10RiskStatus: vi.fn(async () => ({
    state: 'idle', start: null, end: null, months_total: 0, months_done: 0,
    announcements_seen: 0, events_found: 0, rows: 0, started_at: null, finished_at: null,
    message: '', error: null,
  })),
  f10RiskOverview: vi.fn(async () => ({
    available: false, rows: 0, symbols: 0, meta: null, recent: [],
  })),
  regimeCoverage: vi.fn(async () => ({ rows: 0, earliest_date: null, latest_date: null })),
  pipelineJobs: vi.fn(async () => ({ active_id: null, jobs: [] })),
  pipelineJob: vi.fn(async () => null),
  extDataList: vi.fn(async () => ({ items: [] })),
  dataSources: vi.fn(async () => []),
  settings: vi.fn(async () => ({ onboarding_completed: true, mode: 'api_key', has_tickflow_key: true })),
  preferences: vi.fn(async () => ({})),
  capabilities: vi.fn(async () => ({ capabilities: {} })),
  capabilityMatrix: vi.fn(async () => ({ capabilities: [] })),
  quoteStatus: vi.fn(async () => ({})),
  quoteInterval: vi.fn(async () => ({ interval: 5 })),
} }))
vi.mock('@/components/StockPreviewDialog', () => ({ StockPreviewDialog: () => null }))
vi.mock('@/components/EndpointTestDialog', () => ({ EndpointTestDialog: () => null }))

let host: HTMLDivElement
let root: Root
let client: QueryClient

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })
  sessionStorage.clear()
  host = document.createElement('div')
  document.body.append(host)
  root = createRoot(host)
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
})

afterEach(async () => {
  await act(async () => root.unmount())
  client.clear()
  host.remove()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

// busy 降级形态: status 非空但各统计与 storage 均为 null (冷启动缓存未热)
const busyStatus = {
  indicators_ready: false,
  stats_pending: true,
  daily: null,
  enriched: null,
  index_daily: null,
  index_enriched: null,
  etf_daily: null,
  etf_enriched: null,
  minute: null,
  adj_factor: null,
  instruments: null,
  financials: null,
  storage: null,
  next_pipeline_run: null,
  next_instruments_run: null,
  last_pipeline_run: null,
  last_instruments_run: null,
  checked_at: new Date().toISOString(),
} as unknown as DataStatus

async function renderPage() {
  const errors: unknown[] = []
  const spy = vi.spyOn(console, 'error').mockImplementation((...args) => { errors.push(args) })
  await act(async () => root.render(
    <MemoryRouter><QueryClientProvider client={client}><Data /></QueryClientProvider></MemoryRouter>,
  ))
  await act(async () => { await new Promise(r => setTimeout(r, 60)) })
  spy.mockRestore()
  return errors
}

it('storage 为 null 时不崩, 存储卡片降级为占位', async () => {
  const { api } = await import('@/lib/api')
  vi.mocked(api.dataStatus).mockResolvedValue(busyStatus)

  const errors = await renderPage()
  // 渲染期 TypeError 会被 React 记为 console.error("The above error occurred ...")
  const crashed = errors.some(e => String(e).includes('total_size_mb'))
  expect(crashed).toBe(false)
  expect(host.textContent).toContain('存储')
  expect(host.textContent).toContain('—')  // 总大小降级占位
  // 各 storage 数值区降级显示, 不出现 NaN/undefined
  expect(host.textContent).not.toContain('undefined')
  // busy 期间统计 null = 未知 (非"无数据"): 同步按钮不进首装引导呼吸态
  expect(host.querySelector('.animate-breath-sync')).toBeNull()
})

it('评级覆盖统计展示在数据总览卡片中', async () => {
  const { api } = await import('@/lib/api')
  vi.mocked(api.dataStatus).mockResolvedValue({
    ...busyStatus,
    indicators_ready: true,
    ratings: {
      rows: 2051,
      symbols_covered: 1134,
      symbols_total: 5000,
      coverage_ratio: 0.2268,
      earliest_date: '2026-09-19',
      latest_date: '2026-12-17',
      trading_days: 90,
      latest_rows: 12,
      latest_symbols: 11,
      buy_increase_rows: 2048,
      buy_increase_symbols: 1132,
      coverage_start: '2026-09-19',
    },
  })

  await renderPage()
  expect(host.textContent).toContain('机构评级')
  expect(host.textContent).toContain('1,134 / 5,000')
  expect(host.textContent).toContain('买入/增持')
  expect(host.textContent).toContain('22.7%')
})

it('非 busy 的空库 (stats_pending=false + 统计 null) 判为无数据, 显示首装引导', async () => {
  const { api } = await import('@/lib/api')
  // 后端空表返回 null (而非 rows:0) — 曾被误当"未知"导致真空库引导永不出现
  vi.mocked(api.dataStatus).mockResolvedValue({
    ...busyStatus,
    indicators_ready: true,
    stats_pending: false,
  })

  await renderPage()
  expect(host.querySelector('.animate-breath-sync')).not.toBeNull()
})

it('统计后台刷新时每 2 秒重查, 完成后恢复正常轮询间隔', async () => {
  vi.useFakeTimers()
  const { api } = await import('@/lib/api')
  vi.mocked(api.dataStatus).mockClear().mockResolvedValueOnce({
    ...busyStatus, indicators_ready: true,
  }).mockResolvedValue({
    ...busyStatus, indicators_ready: true, stats_pending: false,
  })
  await act(async () => root.render(
    <MemoryRouter><QueryClientProvider client={client}><Data /></QueryClientProvider></MemoryRouter>,
  ))
  await act(async () => { await vi.advanceTimersByTimeAsync(2_002) })
  expect(api.dataStatus).toHaveBeenCalledTimes(2)
  await act(async () => { await vi.advanceTimersByTimeAsync(5_000) })
  expect(api.dataStatus).toHaveBeenCalledTimes(2)
})
