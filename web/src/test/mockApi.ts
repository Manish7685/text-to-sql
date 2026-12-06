/**
 * Replaces global `fetch` with a router of canned responses, so component tests exercise the
 * real client (URL building, status handling, error mapping) without a server.
 */
import { vi } from 'vitest'

export interface MockResponse {
  status?: number
  body?: unknown
  /** Raw text body instead of JSON (to test unreadable responses). */
  text?: string
  /** Reject like a network failure. */
  networkError?: boolean
  /** Resolve only when the returned release function is called. */
  deferred?: boolean
}

type Handler = MockResponse | ((init: RequestInit, url: string) => MockResponse)

export interface MockedFetch {
  calls: { method: string; url: string; body: unknown }[]
  /** Releases deferred responses, oldest first. */
  release: () => void
  set: (key: string, handler: Handler) => void
}

function toResponse(r: MockResponse): Response {
  const status = r.status ?? 200
  const body = r.text ?? JSON.stringify(r.body ?? null)
  return new Response(body, { status, headers: { 'Content-Type': 'application/json' } })
}

/** Keys are `"GET /v1/health"`; paths may end with `*` to match any suffix. */
export function mockApi(routes: Record<string, Handler>): MockedFetch {
  const table = new Map<string, Handler>(Object.entries(routes))
  const waiting: (() => void)[] = []
  const calls: MockedFetch['calls'] = []

  const fn = vi.fn((input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = String(input)
    const path = new URL(url).pathname
    const method = (init.method ?? 'GET').toUpperCase()
    calls.push({ method, url, body: init.body ? JSON.parse(String(init.body)) : undefined })
    let handler: Handler | undefined = table.get(`${method} ${path}`)
    if (handler === undefined) {
      for (const [key, h] of table) {
        const [m, p] = key.split(' ')
        if (m === method && p?.endsWith('*') && path.startsWith(p.slice(0, -1))) handler = h
      }
    }
    if (handler === undefined) return Promise.reject(new Error(`unmocked ${method} ${path}`))
    const r = typeof handler === 'function' ? handler(init, url) : handler
    if (r.networkError) return Promise.reject(new TypeError('Failed to fetch'))
    if (r.deferred) {
      return new Promise<Response>((resolve) => waiting.push(() => resolve(toResponse(r))))
    }
    return Promise.resolve(toResponse(r))
  })
  vi.stubGlobal('fetch', fn)
  return {
    calls,
    release: () => waiting.shift()?.(),
    set: (key, handler) => table.set(key, handler),
  }
}
