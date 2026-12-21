// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { AiPick } from './AiPick'
import { api } from '@/lib/api'

vi.mock('@/lib/api', () => ({
  api: {
    strategyList: vi.fn(async () => ({ strategies: [] })),
    aiPickHistory: vi.fn(async () => ({ strategy_id: '__all__', history: [] })),
    aiPickLatest: vi.fn(async () => ({
      as_of: '2026-11-06', result: null, fallback: false, latest_date: '2026-11-06',
    })),
    aiPickRun: vi.fn(async () => ({
      cached: false,
      result: {
        strategy_id: '__all__', strategy_name: '全部策略', as_of: '2026-11-06',
        generated_at: '2026-11-06T18:00:00', total: 2, market: '', picks: [],
        coverage: 2, details: {},
      },
    })),
    aiPickAnalyzeStream: vi.fn(),
  },
}))

let host: HTMLDivElement
let root: Root

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })
  vi.clearAllMocks()
  localStorage.clear()
  localStorage.setItem('ai-pick-scope', JSON.stringify({
    symbols: ['000001.SZ', '300750.SZ'], as_of: '2026-11-06',
    label: '选股筛选 2 只', saved_at: '2026-11-06T17:00:00Z',
  }))
  host = document.createElement('div')
  document.body.append(host)
  root = createRoot(host)
})

afterEach(() => {
  act(() => root.unmount())
  host.remove()
})

it('uses the filtered symbols from screener for latest, history and ranking', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  await act(async () => root.render(
    <MemoryRouter><QueryClientProvider client={client}><AiPick /></QueryClientProvider></MemoryRouter>,
  ))
  await act(async () => { await Promise.resolve() })

  expect(api.aiPickLatest).toHaveBeenCalledWith('__all__', '2026-11-06', ['000001.SZ', '300750.SZ'])
  expect(api.aiPickHistory).toHaveBeenCalledWith('__all__', ['000001.SZ', '300750.SZ'])
  expect(host.textContent).toContain('当前只对选股页筛选后的 2 只标的排序')

  const runButton = [...host.querySelectorAll('button')].find(el => el.textContent?.includes('AI 排序'))
  expect(runButton).toBeTruthy()
  await act(async () => runButton!.click())

  expect(api.aiPickRun).toHaveBeenCalledWith({
    strategy_id: '__all__', as_of: '2026-11-06', refresh: false,
    symbols: ['000001.SZ', '300750.SZ'],
  })
})

it('clears the filtered scope and restores all-strategy candidates', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  await act(async () => root.render(
    <MemoryRouter><QueryClientProvider client={client}><AiPick /></QueryClientProvider></MemoryRouter>,
  ))
  await act(async () => { await Promise.resolve() })

  const clearButton = [...host.querySelectorAll('button')].find(el => el.textContent?.includes('恢复全部策略候选'))
  expect(clearButton).toBeTruthy()
  await act(async () => clearButton!.click())

  expect(localStorage.getItem('ai-pick-scope')).toBeNull()
  expect(host.textContent).not.toContain('当前只对选股页筛选后的')
  expect(api.aiPickLatest).toHaveBeenLastCalledWith('__all__', undefined, undefined)
})

it('splits results into a buyable board and a wait board with wait conditions', async () => {
  const base = {
    symbol: '002315.SZ', name: '科远智慧', score: 85,
    scores: { trend_structure: 25, entry_position: 13, volume_price: 15, rr_space: 17, fundamental_risk: 15 },
    verdict: '重点关注', opportunity: '成熟',
    buy_grade: '可买入候选', buy_status: '当前可买入候选', buyable: true,
    hard_gates_ok: true, entry_method: '平台突破',
    wait_for: '当前入场条件已满足(平台放量突破)',
    thesis: 't', top_risk: 'r', raw_close: 21.2, ma25_bias: 0.06, float_cap_yi: 120,
    hit_strategies: ['放量突破'],
  }
  const wait = {
    ...base, symbol: '603596.SH', name: '伯特利', score: 61,
    verdict: '回避', opportunity: '待确认',
    buy_grade: '观察', buy_status: '暂不适合参与', buyable: false,
    hard_gates_ok: false, entry_method: '无',
    wait_for: '暂不适合参与: 无有效回踩或突破入场路径',
    wait_for_detail: '', thesis: 't2', top_risk: 'r2', raw_close: 19.66, ma25_bias: 0.0519,
  }
  vi.mocked(api.aiPickLatest).mockResolvedValueOnce({
    as_of: '2026-11-06', fallback: false, latest_date: '2026-11-06', stale_prompt: false,
    result: {
      strategy_id: '__all__', strategy_name: '全部策略', as_of: '2026-11-06',
      generated_at: '2026-11-06T18:00:00', total: 2, market: '',
      picks: [base, wait], coverage: 2, buyable_count: 1, details: {},
    },
  } as never)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  await act(async () => root.render(
    <MemoryRouter><QueryClientProvider client={client}><AiPick /></QueryClientProvider></MemoryRouter>,
  ))
  await act(async () => { await Promise.resolve() })
  await act(async () => { await Promise.resolve() })

  // 默认展示当前可买入候选榜; 等待/观察只在另一个榜
  expect(host.textContent).toContain('当前可买入候选 (1)')
  expect(host.textContent).toContain('等待机会与观察 (1)')
  expect(host.textContent).toContain('科远智慧')
  expect(host.textContent).not.toContain('伯特利')

  const waitTab = [...host.querySelectorAll('button')].find(el => el.textContent?.includes('等待机会与观察'))
  expect(waitTab).toBeTruthy()
  await act(async () => waitTab!.click())
  expect(host.textContent).toContain('伯特利')
  expect(host.textContent).not.toContain('科远智慧')
  expect(host.textContent).toContain('暂不适合参与')
  expect(host.textContent).toContain('无有效回踩或突破入场路径')
})
