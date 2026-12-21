import { describe, expect, it, vi } from 'vitest'
import { hardRedirectAfterLogin, resolveLoginRedirect } from './authRedirect'

describe('authRedirect', () => {
  it('只接受站内绝对路径作为登录后跳转目标', () => {
    expect(resolveLoginRedirect('?redirect=%2Fwatchlist%3Ftab%3D1')).toBe('/watchlist?tab=1')
    expect(resolveLoginRedirect('?redirect=/screener')).toBe('/screener')
    expect(resolveLoginRedirect('')).toBe('/')
    expect(resolveLoginRedirect('?redirect=')).toBe('/')
  })

  it('拒绝外跳与协议相对地址', () => {
    expect(resolveLoginRedirect('?redirect=https%3A%2F%2Fevil.example')).toBe('/')
    expect(resolveLoginRedirect('?redirect=%2F%2Fevil.example')).toBe('/')
    expect(resolveLoginRedirect('?redirect=javascript%3Aalert(1)')).toBe('/')
    // 浏览器把反斜杠/制表符按斜杠解析, "/\evil.example" 会外跳
    expect(resolveLoginRedirect('?redirect=%2F%5Cevil.example')).toBe('/')
    expect(resolveLoginRedirect('?redirect=%2F%09%2Fevil.example')).toBe('/')
  })

  it('登录成功后走整页跳转而不是前端路由', () => {
    const replace = vi.fn()
    hardRedirectAfterLogin('/screener', replace)
    expect(replace).toHaveBeenCalledWith('/screener')
  })
})
