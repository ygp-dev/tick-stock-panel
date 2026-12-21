// @vitest-environment jsdom
import { act, useState } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  applyFilter,
  allTopicIds,
  defaultTopicSelection,
  countActiveFilters,
  defaultFilter,
  filterActive,
  FilterPanel,
  hasPendingFilterExtData,
  loadScreenerFilter,
  mergeExtColumnsParam,
  rowMatchesTopic,
  saveScreenerFilter,
  type ExtFilterTableSchema,
  type TopicGroup,
  type ScreenerCondition,
  type ScreenerFilter,
} from './ScreenerFilter'
import type { ColumnConfig } from '@/lib/list-columns'

const EXT_TABLES: ExtFilterTableSchema[] = [
  {
    id: 'ext_tdxrq',
    label: '通达信人气',
    mode: 'timeseries',
    market_level: false,
    granularity: 'daily',
    columns: [
      { name: 'symbol', type: 'VARCHAR', label: '代码' },
      { name: 'rank', type: 'BIGINT', label: '人气排名' },
      { name: 'rank_change', type: 'INTEGER', label: '排名变化' },
    ],
  },
  {
    id: 'ext_gn_ths',
    label: '扩展概念',
    mode: 'snapshot',
    market_level: false,
    columns: [
      { name: 'symbol', type: 'string', label: '代码' },
      { name: '所属概念', type: 'string', label: '所属概念' },
    ],
  },
  {
    id: 'ext_market_regime',
    label: '市场择时',
    mode: 'timeseries',
    market_level: true,
    columns: [{ name: 'state', type: 'string', label: '状态' }],
  },
]

const SAMPLE_ROWS = [
  {
    symbol: '300750.SZ', name: '宁德时代', close: 200, change_pct: 0.042,
    turnover_rate: 5.5, amount: 12e8, float_shares: 2e9, total_shares: 4e9,
    vol_ratio_5d: 1.8, rsi_14: 65, consecutive_limit_ups: 0, score: 0.9,
    ext_tdxrq__rank: 15, ext_gn_ths__所属概念: '锂电池;AI储能',
  },
  {
    symbol: '000001.SZ', name: '平安银行', close: 10, change_pct: 0.012,
    turnover_rate: 1.2, amount: 3e8, float_shares: 10e9, total_shares: 19e9,
    vol_ratio_5d: 0.9, rsi_14: 45, consecutive_limit_ups: 0, score: 0.5,
    ext_tdxrq__rank: 150, ext_gn_ths__所属概念: '银行;跨境支付',
  },
  {
    symbol: '600000.SH', name: 'ST示例', close: 8, change_pct: -0.02,
    turnover_rate: 2.0, amount: 1e8, float_shares: 5e9, total_shares: 5e9,
    vol_ratio_5d: 1.1, rsi_14: 30, consecutive_limit_ups: 2, score: 0.3,
    ext_tdxrq__rank: null, ext_gn_ths__所属概念: null,
  },
  {
    symbol: '688001.SH', name: '未上榜票', close: 50, change_pct: 0.06,
    turnover_rate: 8.0, amount: 6e8, float_shares: 1e8, total_shares: 2e8,
    vol_ratio_5d: 2.5, rsi_14: 72, consecutive_limit_ups: 1, score: 0.7,
    // 缺失 ext_tdxrq__rank (undefined)
  },
]

function makeFilter(conditions: ScreenerCondition[], extra?: Partial<ScreenerFilter>): ScreenerFilter {
  return { boards: [], excludeST: false, topics: [], conditions, ...extra }
}

describe('ScreenerFilter engine', () => {
  it('filters by numeric extension data (< 100) and fails closed on null/undefined', () => {
    const f = makeFilter([{
      id: 'c1', enabled: true,
      field: { type: 'ext', configId: 'ext_tdxrq', fieldName: 'rank', fieldType: 'BIGINT' },
      op: '<', value: '100',
    }])
    const out = applyFilter(SAMPLE_ROWS, f, EXT_TABLES)
    expect(out.map(r => r.symbol)).toEqual(['300750.SZ'])
    expect(filterActive(f, EXT_TABLES)).toBe(true)
    expect(countActiveFilters(f, EXT_TABLES)).toBe(1)
  })

  it('filters by string extension data (contains / not_contains / == / !=) with fail-closed null', () => {
    const contains = makeFilter([{
      id: 'c1', enabled: true,
      field: { type: 'ext', configId: 'ext_gn_ths', fieldName: '所属概念', fieldType: 'string' },
      op: 'contains', value: 'ai',
    }])
    expect(applyFilter(SAMPLE_ROWS, contains, EXT_TABLES).map(r => r.symbol)).toEqual(['300750.SZ'])

    const notContains = makeFilter([{
      id: 'c2', enabled: true,
      field: { type: 'ext', configId: 'ext_gn_ths', fieldName: '所属概念', fieldType: 'string' },
      op: 'not_contains', value: 'AI',
    }])
    // null/undefined rows fail closed even for not_contains
    expect(applyFilter(SAMPLE_ROWS, notContains, EXT_TABLES).map(r => r.symbol)).toEqual(['000001.SZ'])
  })

  it('applies exact unit conversions for builtin fields (change_pct %, turnover_rate %, amount 亿, float_cap 亿)', () => {
    // change_pct: 0.042 -> 4.2%, 0.06 -> 6%
    const fChg = makeFilter([{
      id: 'c1', enabled: true, field: { type: 'builtin', key: 'change_pct' }, op: '>=', value: '4',
    }])
    expect(applyFilter(SAMPLE_ROWS, fChg).map(r => r.symbol)).toEqual(['300750.SZ', '688001.SH'])

    // turnover_rate is already percentage (5.5 = 5.5%, must NOT multiply by 100)
    const fTurn = makeFilter([{
      id: 'c2', enabled: true, field: { type: 'builtin', key: 'turnover_rate' }, op: '>', value: '5',
    }])
    expect(applyFilter(SAMPLE_ROWS, fTurn).map(r => r.symbol)).toEqual(['300750.SZ', '688001.SH'])

    // amount: yuan -> 亿
    const fAmt = makeFilter([{
      id: 'c3', enabled: true, field: { type: 'builtin', key: 'amount' }, op: '>=', value: '6',
    }])
    expect(applyFilter(SAMPLE_ROWS, fAmt).map(r => r.symbol)).toEqual(['300750.SZ', '688001.SH'])

    // float_cap: 50 * 1e8 / 1e8 = 50 亿
    const fCap = makeFilter([{
      id: 'c4', enabled: true, field: { type: 'builtin', key: 'float_cap' }, op: '<=', value: '100',
    }])
    expect(applyFilter(SAMPLE_ROWS, fCap).map(r => r.symbol)).toEqual(['688001.SH'])
  })

  it('combines boards, excludeST, and multiple conditions with AND; ignores disabled or incomplete rules', () => {
    const f = makeFilter([
      { id: 'c1', enabled: false, field: { type: 'ext', configId: 'ext_tdxrq', fieldName: 'rank' }, op: '<', value: '10' },
      { id: 'c2', enabled: true, field: { type: 'ext', configId: 'ext_tdxrq', fieldName: 'rank' }, op: '<', value: '' },
      { id: 'c3', enabled: true, field: { type: 'builtin', key: 'close' }, op: '>=', value: '10' },
    ], { boards: ['创业板', '科创板'], excludeST: true })

    expect(countActiveFilters(f, EXT_TABLES)).toBe(3) // boards + excludeST + c3
    expect(applyFilter(SAMPLE_ROWS, f, EXT_TABLES).map(r => r.symbol)).toEqual(['300750.SZ', '688001.SH'])
  })

  it('merges filter ext fields into ext_columns with dedup and snapshotAt preservation', () => {
    const cols: ColumnConfig[] = [
      {
        id: 'ext:ext_auc:px', label: '竞价价', visible: false, align: 'right',
        source: { type: 'ext', configId: 'ext_auc', fieldName: 'px' },
        extDisplay: { displayMode: 'text', snapshotAt: '09:20:00' },
      },
    ]
    const f = makeFilter([
      { id: 'c1', enabled: true, field: { type: 'ext', configId: 'ext_tdxrq', fieldName: 'rank' }, op: '<', value: '100' },
      { id: 'c2', enabled: true, field: { type: 'ext', configId: 'ext_gn_ths', fieldName: '所属概念' }, op: 'contains', value: 'AI' },
      { id: 'c3', enabled: true, field: { type: 'ext', configId: 'ext_auc', fieldName: 'px' }, op: '>', value: '10' },
      { id: 'c4', enabled: false, field: { type: 'ext', configId: 'ext_tdxrq', fieldName: 'rank_change' }, op: '>', value: '0' },
    ])
    const merged = mergeExtColumnsParam('ext_gn_ths.所属概念', f, cols, EXT_TABLES)
    expect(merged).toBe('ext_gn_ths.所属概念,ext_tdxrq.rank,ext_auc.px@09:20:00')
  })

  it('detects pending ext fields on rows only when table exists in schema', () => {
    const f = makeFilter([
      { id: 'c1', enabled: true, field: { type: 'ext', configId: 'ext_tdxrq', fieldName: 'rank' }, op: '<', value: '100' },
    ])
    expect(hasPendingFilterExtData([{ symbol: '000001.SZ' }], f, EXT_TABLES)).toBe(true)
    expect(hasPendingFilterExtData([{ symbol: '000001.SZ', ext_tdxrq__rank: null }], f, EXT_TABLES)).toBe(false)

    const deletedTable = makeFilter([
      { id: 'c2', enabled: true, field: { type: 'ext', configId: 'deleted_tbl', fieldName: 'x' }, op: '<', value: '10' },
    ])
    expect(hasPendingFilterExtData([{ symbol: '000001.SZ' }], deletedTable, EXT_TABLES)).toBe(false)
  })

  it('persists and restores filter safely, ignoring corrupt storage', () => {
    localStorage.clear()
    const f = makeFilter([
      { id: 'c1', enabled: true, field: { type: 'ext', configId: 'ext_tdxrq', fieldName: 'rank', fieldLabel: '人气排名', tableLabel: '通达信人气', fieldType: 'BIGINT' }, op: '<', value: '100' },
    ], { excludeST: true })
    saveScreenerFilter(f)
    expect(loadScreenerFilter()).toEqual(f)

    saveScreenerFilter(defaultFilter)
    expect(loadScreenerFilter()).toEqual(defaultFilter)

    localStorage.setItem('screener_condition_filter', '{bad json')
    expect(loadScreenerFilter()).toEqual(defaultFilter)
  })
})

describe('FilterPanel UI', () => {
  let host: HTMLDivElement
  let root: Root

  beforeEach(() => {
    Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })
    host = document.createElement('div')
    document.body.append(host)
    root = createRoot(host)
  })

  afterEach(async () => {
    await act(async () => root.unmount())
    host.remove()
  })

  it('defaults new condition to stock-level ext field, hides market_level tables, and updates value/toggle', async () => {
    let latest: ScreenerFilter = defaultFilter
    function Harness() {
      const [val, setVal] = useState<ScreenerFilter>(defaultFilter)
      latest = val
      return (
        <FilterPanel
          value={val}
          onChange={setVal}
          onClose={() => {}}
          onReset={() => setVal({ ...defaultFilter, boards: [], conditions: [] })}
          extTables={EXT_TABLES}
        />
      )
    }

    await act(async () => root.render(<Harness />))

    const addBtn = [...host.querySelectorAll('button')].find(b => b.textContent?.includes('添加条件'))!
    await act(async () => addBtn.click())

    // 应默认选首个数值型扩展字段 (通达信人气 · 人气排名)
    expect(latest.conditions).toHaveLength(1)
    expect(latest.conditions[0].field).toMatchObject({ type: 'ext', configId: 'ext_tdxrq', fieldName: 'rank' })
    expect(latest.conditions[0].op).toBe('<')

    // 输入 100
    const valueInput = host.querySelector<HTMLInputElement>('input[aria-label="条件 1 比较值"]')!
    await act(async () => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!
      setter.call(valueInput, '100')
      valueInput.dispatchEvent(new Event('input', { bubbles: true }))
    })
    expect(latest.conditions[0].value).toBe('100')

    // 打开字段选择器：应展示通达信人气/扩展概念，不展示市场级表「市场择时」
    const fieldBtn = [...host.querySelectorAll('button')].find(b => b.textContent?.includes('通达信人气 · 人气排名'))!
    await act(async () => fieldBtn.click())
    expect(document.body.textContent).toContain('通达信人气')
    expect(document.body.textContent).toContain('扩展概念')
    expect(document.body.textContent).not.toContain('市场择时')
  })

  it('selects all available topics (excluding unavailable) and clears them, keeping the topics section expanded', async () => {
    const groups: TopicGroup[] = [
      { id: 'chip', label: '芯片', tokens: [{ field: 'concept', name: '芯片概念' }] },
      { id: 'semi', label: '半导体行业', tokens: [{ field: 'industry', name: '半导体' }] },
      { id: 'gone', label: '已下架', available: false, tokens: [] },
    ]
    let latest: ScreenerFilter = defaultFilter
    function Harness() {
      const [val, setVal] = useState<ScreenerFilter>({ ...defaultFilter, boards: [], topics: [], conditions: [] })
      latest = val
      return (
        <FilterPanel
          value={val}
          onChange={setVal}
          onClose={() => {}}
          onReset={() => setVal({ ...defaultFilter, boards: [], conditions: [] })}
          extTables={EXT_TABLES}
          topicGroups={groups}
        />
      )
    }

    await act(async () => root.render(<Harness />))
    const topicToggle = [...host.querySelectorAll('button')].find(b => b.textContent?.includes('题材'))!
    await act(async () => topicToggle.click())

    const selectAll = [...host.querySelectorAll('button')].find(b => b.textContent?.includes('全选题材'))!
    await act(async () => selectAll.click())
    expect(latest.topics).toEqual(['chip', 'semi'])

    // 已全选: 不再显示全选按钮; 题材区仍保持展开 (两个可选题材芯片都在)
    expect([...host.querySelectorAll('button')].some(b => b.textContent?.includes('全选题材'))).toBe(false)
    expect([...host.querySelectorAll('button')].some(b => b.textContent?.trim() === '半导体行业')).toBe(true)

    const clear = [...host.querySelectorAll('button')].find(b => b.textContent?.includes('清空题材'))!
    await act(async () => clear.click())
    expect(latest.topics).toEqual([])
  })
})

describe('ScreenerFilter topic filtering (OR within topics, AND with other filters)', () => {
  const TOPICS: TopicGroup[] = [
    { id: 'chip', label: '芯片', tokens: [{ field: 'concept', name: '芯片概念' }] },
    { id: 'litho', label: '光刻机', tokens: [{ field: 'concept', name: '光刻机' }] },
    { id: 'semi', label: '半导体行业', tokens: [{ field: 'industry', name: '半导体' }] },
    { id: 'electronics', label: '电子行业', tokens: [
      { field: 'industry', name: '半导体' }, { field: 'industry', name: '光学光电子' },
    ] },
  ]
  const ROWS = [
    { symbol: 'A', name: '芯片股', ext_gn_ths__所属概念: '芯片概念;存储芯片', ext_hy_ths__所属同花顺行业: '半导体-数字芯片设计' },
    { symbol: 'B', name: '光刻股', ext_gn_ths__所属概念: '光刻机;先进封装', ext_hy_ths__所属同花顺行业: '光学光电子-光学元件' },
    { symbol: 'C', name: '银行股', ext_gn_ths__所属概念: '银行', ext_hy_ths__所属同花顺行业: '银行-国有银行' },
    { symbol: 'D', name: '无题材', ext_gn_ths__所属概念: null, ext_hy_ths__所属同花顺行业: null },
  ]

  it('matches a topic by exact concept token (not substring)', () => {
    expect(rowMatchesTopic(ROWS[0], TOPICS[0])).toBe(true)   // 芯片概念 exact
    expect(rowMatchesTopic(ROWS[2], TOPICS[0])).toBe(false)
    expect(rowMatchesTopic(ROWS[3], TOPICS[0])).toBe(false)  // null fail-closed
  })

  it('matches industry tokens split by hyphen', () => {
    expect(rowMatchesTopic(ROWS[0], TOPICS[2])).toBe(true)   // 半导体
    expect(rowMatchesTopic(ROWS[1], TOPICS[3])).toBe(true)   // 光学光电子
  })

  it('OR across selected topics, AND with excludeST', () => {
    const f = makeFilter([], { topics: ['chip', 'litho'] })
    expect(applyFilter(ROWS, f, undefined, TOPICS).map(r => r.symbol)).toEqual(['A', 'B'])

    const withST = { ...ROWS[0], name: 'ST芯片股' }
    expect(applyFilter([withST, ROWS[1]], makeFilter([], { topics: ['chip', 'litho'], excludeST: true }), undefined, TOPICS).map(r => r.symbol)).toEqual(['B'])
  })

  it('merges required concept/industry ext columns only for selected topics', () => {
    const conceptOnly = makeFilter([], { topics: ['chip'] })
    expect(mergeExtColumnsParam('', conceptOnly, undefined, undefined, TOPICS)).toBe('ext_gn_ths.所属概念')

    const both = makeFilter([], { topics: ['chip', 'semi'] })
    expect(mergeExtColumnsParam('', both, undefined, undefined, TOPICS)).toBe('ext_gn_ths.所属概念,ext_hy_ths.所属同花顺行业')

    const none = makeFilter([], {})
    expect(mergeExtColumnsParam('', none, undefined, undefined, TOPICS)).toBe('')
  })

  it('persists topics through storage and counts them as active', () => {
    localStorage.clear()
    const f = makeFilter([], { topics: ['chip', 'litho'] })
    expect(filterActive(f)).toBe(true)
    expect(countActiveFilters(f)).toBe(1)
    saveScreenerFilter(f)
    expect(loadScreenerFilter().topics).toEqual(['chip', 'litho'])
  })
})

describe('topic default selection (seed all available once)', () => {
  const GROUPS: TopicGroup[] = [
    { id: 'chip', label: '芯片', tokens: [] },
    { id: 'litho', label: '光刻机', tokens: [] },
    { id: 'big_consume', label: '大消费', available: false, tokens: [] },
  ]

  it('allTopicIds excludes unavailable topics', () => {
    expect(allTopicIds(GROUPS)).toEqual(['chip', 'litho'])
  })

  it('returns all available ids only on first seed', () => {
    expect(defaultTopicSelection(GROUPS, false)).toEqual(['chip', 'litho'])
    expect(defaultTopicSelection(GROUPS, true)).toBeNull()   // 已播种: 尊重用户选择
  })

  it('waits for the topic list before seeding', () => {
    expect(defaultTopicSelection([], false)).toBeNull()
  })

  it('does not seed when no topic is available', () => {
    expect(defaultTopicSelection([GROUPS[2]], false)).toBeNull()
  })
})

describe('topic filter before the topic list is ready', () => {
  it('requests both topic ext columns when selected topics cannot be resolved yet', () => {
    const f = makeFilter([], { topics: ['chip'] })
    expect(mergeExtColumnsParam('', f, undefined, undefined, [])).toBe('ext_gn_ths.所属概念,ext_hy_ths.所属同花顺行业')
    expect(mergeExtColumnsParam('', f, undefined, undefined, undefined)).toBe('ext_gn_ths.所属概念,ext_hy_ths.所属同花顺行业')
  })

  it('treats missing topic columns as pending instead of filtering rows to zero', () => {
    const f = makeFilter([], { topics: ['chip'] })
    expect(hasPendingFilterExtData([{ symbol: '000001.SZ' }], f, undefined, [])).toBe(true)
    expect(hasPendingFilterExtData([{ symbol: '000001.SZ', ext_gn_ths__所属概念: '芯片概念' }], f, undefined, [])).toBe(true)
    expect(hasPendingFilterExtData([{
      symbol: '000001.SZ', ext_gn_ths__所属概念: '芯片概念', ext_hy_ths__所属同花顺行业: '半导体-数字芯片设计',
    }], f, undefined, [])).toBe(false)
  })
})
