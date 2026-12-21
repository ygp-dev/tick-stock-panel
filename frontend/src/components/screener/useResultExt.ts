import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api, type ScreenerResult } from '@/lib/api'
import { QK } from '@/lib/queryKeys'

export type ProjectedResult = ScreenerResult & { requestedExt: string }

/** 扩展列请求 token (configId.fieldName[@HH:MM]) 在结果行里的实际列名。 */
export function extTokenKey(token: string): string {
  return token.split('@')[0].replace('.', '__')
}

/**
 * 响应行里真正返回了的扩展列 token。
 * 后端若未带回某些列（旧缓存/投影失败），不能把这些 token 记成已满足，
 * 否则 useResultExt 不会补投影，过滤会因缺列把结果全部滤掉。
 */
export function presentExtTokens(rows: readonly Record<string, any>[], requested: string): string {
  if (!requested) return ''
  if (rows.length === 0) return requested
  const sample = rows[0]
  return requested.split(',').filter(token => extTokenKey(token) in sample).join(',')
}

// 已展示的结果更换方案、取盘时刻或过滤字段时，只补差集。
// 即使当前策略走日线缓存明细，过滤/换列导致 extColumns 变化时也先用轻量 result-ext
// 补齐缺失列，不依赖整包 cached-result 重拉是否及时返回；否则过滤会因缺列把结果全部滤空。
export function useResultExt(base: ProjectedResult | null, asset: string, requested: string) {
  const missing = useMemo(() => {
    if (!base?.rows.length || !requested || base.requestedExt === requested) return ''
    const available = new Set(base.requestedExt.split(','))
    return requested.split(',').filter(token => !available.has(token)).join(',')
  }, [base, requested])
  const symbols = useMemo(() => missing && base
    ? [...new Set(base.rows.map(row => String(row.symbol)))].sort() : [], [base, missing])
  const projection = useQuery({
    queryKey: QK.screenerResultExt(asset, base?.strategy ?? '', base?.as_of ?? '', missing, symbols),
    queryFn: () => api.screenerResultExt(symbols, base!.as_of, missing),
    enabled: symbols.length > 0,
    staleTime: 30_000,
    retry: false,
  })
  const result = useMemo(() => {
    if (!base || !missing) return base
    // 同一字段不同取盘时刻共用输出键，等待时不能展示上一个时刻的值。
    const keys = missing.split(',').map(extTokenKey)
    return {
      ...base,
      rows: base.rows.map(row => {
        const next = { ...row }
        for (const key of keys) delete next[key]
        return Object.assign(next, projection.data?.values[row.symbol])
      }),
    }
  }, [base, missing, projection.data])
  return { result, projection }
}
