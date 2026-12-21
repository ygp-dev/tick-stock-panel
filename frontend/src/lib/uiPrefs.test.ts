// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

describe('hydrateUiPrefs 页面缩放回填', () => {
  beforeEach(() => {
    localStorage.clear()
    vi.resetModules()
  })

  it('后端已有 page_zoom 时覆盖浏览器 localStorage 里的旧缩放值', async () => {
    // 浏览器缓存仍是旧端口时代的 125%, 后端已重置为 100%
    localStorage.setItem('tf-page-zoom', JSON.stringify(1.25))
    const fetchMock = vi.fn(async (url: string) => {
      if (url === '/api/settings/preferences') {
        return { ok: true, json: async () => ({ ui_prefs: { page_zoom: 1 } }) }
      }
      return { ok: true, json: async () => ({}) }
    })
    vi.stubGlobal('fetch', fetchMock)

    const { hydrateUiPrefs } = await import('./uiPrefs')
    await hydrateUiPrefs()

    expect(localStorage.getItem('tf-page-zoom')).toBe('1')
    vi.unstubAllGlobals()
  })
})
