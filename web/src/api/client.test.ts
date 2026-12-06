import { afterEach, describe, expect, it, vi } from 'vitest'
import * as fx from '../test/fixtures'
import { mockApi } from '../test/mockApi'
import { CLIENT_TIMEOUT_MS, createClient } from './client'
import { ApiFailure } from './errors'

const client = createClient({ baseUrl: 'http://api.test/' })

async function failure(p: Promise<unknown>): Promise<ApiFailure> {
  try {
    await p
  } catch (e) {
    if (e instanceof ApiFailure) return e
    throw e
  }
  throw new Error('expected an ApiFailure')
}

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('createClient', () => {
  it('uses a 150 s timeout by default, above the server 120 s generation limit', () => {
    expect(CLIENT_TIMEOUT_MS).toBe(150_000)
    expect(client.timeoutMs).toBe(150_000)
    expect(client.baseUrl).toBe('http://api.test')
  })

  it('GETs each read endpoint and returns the parsed body', async () => {
    const m = mockApi({
      'GET /v1/health': { body: fx.health },
      'GET /v1/models': { body: fx.models },
      'GET /v1/databases': { body: fx.databases },
      'GET /v1/databases/concert_singer/schema': { body: fx.schemaConcertSinger },
    })
    expect(await client.health()).toEqual(fx.health)
    expect((await client.models()).default_model).toBe('base_q8_0')
    expect((await client.databases()).databases).toHaveLength(20)
    expect((await client.schema('concert_singer')).tables).toHaveLength(4)
    expect(m.calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      'GET http://api.test/v1/health',
      'GET http://api.test/v1/models',
      'GET http://api.test/v1/databases',
      'GET http://api.test/v1/databases/concert_singer/schema',
    ])
  })

  it('URL-encodes the database id', async () => {
    const m = mockApi({ 'GET /v1/databases/*': { body: fx.schemaConcertSinger } })
    await client.schema('a/b c')
    expect(m.calls[0]?.url).toBe('http://api.test/v1/databases/a%2Fb%20c/schema')
  })

  it('returns the readiness body for HTTP 503 instead of throwing', async () => {
    mockApi({ 'GET /v1/ready': { status: 503, body: fx.readyNotReady } })
    const r = await client.ready()
    expect(r.ready).toBe(false)
    expect(r.reasons).toEqual(['default model base_q8_0 GGUF not available'])
  })

  it('sends only question, db_id and model to /v1/generate (never schema_ddl)', async () => {
    const m = mockApi({ 'POST /v1/generate': { body: fx.generateOk } })
    const r = await client.generate({ question: 'How many singers?', db_id: 'concert_singer', model: 'base_q8_0' })
    expect(r.sql).toBe('SELECT count(*) FROM singer')
    expect(m.calls[0]?.body).toEqual({ question: 'How many singers?', db_id: 'concert_singer', model: 'base_q8_0' })
  })

  it('sends the SQL to /v1/execute unchanged', async () => {
    const m = mockApi({ 'POST /v1/execute': { body: fx.executeCount } })
    const sql = '  SELECT count(*)\nFROM singer  '
    await client.execute({ sql, db_id: 'concert_singer' })
    expect(m.calls[0]?.body).toEqual({ sql, db_id: 'concert_singer' })
  })

  it('turns the server error body into an ApiFailure with code, message and request id', async () => {
    mockApi({ 'POST /v1/execute': { status: 400, body: fx.errSqlRejected } })
    const f = await failure(client.execute({ sql: 'DROP TABLE singer', db_id: 'concert_singer' }))
    expect(f.kind).toBe('http')
    expect(f.status).toBe(400)
    expect(f.code).toBe('sql_rejected')
    expect(f.serverMessage).toBe('only SELECT queries are allowed, got Drop')
    expect(f.requestId).toBe(fx.errSqlRejected.error.request_id)
  })

  it('treats a 503 from any endpoint other than /ready as a failure', async () => {
    mockApi({ 'POST /v1/generate': { status: 503, body: { error: { code: 'busy', message: 'm', request_id: 'r1' } } } })
    const f = await failure(client.generate({ question: 'q', db_id: 'd', model: 'm' }))
    expect(f.code).toBe('busy')
  })

  it('reports an error status without the error shape as an HTTP failure with no code', async () => {
    mockApi({ 'GET /v1/health': { status: 500, text: 'Internal Server Error' } })
    const f = await failure(client.health())
    expect(f).toMatchObject({ kind: 'http', status: 500, code: null })
  })

  it('reports a JSON error body without a code as an HTTP failure with no code', async () => {
    mockApi({ 'GET /v1/health': { status: 502, body: { detail: 'bad gateway' } } })
    const f = await failure(client.health())
    expect(f).toMatchObject({ kind: 'http', status: 502, code: null })
  })

  it('reports an unreadable 200 body as bad_response', async () => {
    mockApi({ 'GET /v1/health': { status: 200, text: '<html>' } })
    expect((await failure(client.health())).kind).toBe('bad_response')
  })

  it('reports a rejected fetch as a network failure', async () => {
    mockApi({ 'GET /v1/health': { networkError: true } })
    expect((await failure(client.health())).kind).toBe('network')
  })

  it('aborts after the timeout and reports it as a timeout', async () => {
    vi.useFakeTimers()
    const short = createClient({ baseUrl: 'http://api.test', timeoutMs: 1000 })
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
          }),
      ),
    )
    const p = failure(short.health())
    await vi.advanceTimersByTimeAsync(1000)
    expect((await p).kind).toBe('timeout')
  })
})
