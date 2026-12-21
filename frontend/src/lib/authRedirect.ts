/**
 * 登录成功后的跳转工具。
 *
 * 为什么必须整页跳转：登录页启动时还未携带有效会话，bootstrap 里的
 * loadRuntimePageExtensions() 拉 /api/ext-pages 拿到 401 后会 fail-open 跳过，
 * 运行时页面扩展（同花顺悬停、缠论结构等）在该次页面生命周期内都不会注册。
 * 只有 reload 让 bootstrap 重新带着新 cookie 拉取，插件才会回来。
 */

/** 登录后的目标地址：只允许站内绝对路径，防止 redirect 参数被用于外跳。 */
export function resolveLoginRedirect(search: string): string {
  const raw = new URLSearchParams(search).get('redirect') || '/'
  // 浏览器把反斜杠当作正斜杠解析: "/\evil.example" 会跳到 evil.example;
  // 控制字符同样可被 URL 解析器折叠。必须一并拒绝, 否则可绕过 "//" 外跳检查。
  if (!raw.startsWith('/') || raw.startsWith('//') || raw.includes('\\') || /[\u0000-\u001f\u007f]/.test(raw)) {
    return '/'
  }
  return raw
}

/** 整页跳转（replace 可在测试中注入）。 */
export function hardRedirectAfterLogin(
  target: string,
  replace: (url: string) => void = (url) => window.location.replace(url),
): void {
  replace(target)
}
