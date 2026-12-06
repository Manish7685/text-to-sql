import { describe, expect, it } from 'vitest'
import { ApiFailure, userMessage } from './errors'

const http = (status: number, code: string | null, serverMessage: string | null = null) =>
  new ApiFailure({ kind: 'http', status, code, serverMessage, requestId: 'rid' })

describe('userMessage', () => {
  // Every code app.py can return, with a fragment its message must contain.
  const cases: [number, string, RegExp][] = [
    [422, 'prompt_too_long', /too long for the model's context window/],
    [404, 'unknown_database', /does not have this database/],
    [404, 'unknown_model', /does not serve this model/],
    [400, 'sql_rejected', /only a single read-only SELECT/],
    [400, 'sql_denied', /read-only guard/],
    [400, 'sql_syntax_error', /not valid SQLite/],
    [400, 'sql_execution_error', /failed when it ran/],
    [503, 'busy', /busy with another request/],
    [503, 'model_unavailable', /GGUF file is not available/],
    [504, 'generation_timeout', /longer than the server's time limit/],
    [500, 'generation_failed', /failed to produce an answer/],
    [500, 'database_unavailable', /database file is not available/],
    [413, 'payload_too_large', /too large/],
    [500, 'internal_error', /unexpected error/],
  ]
  it.each(cases)('HTTP %i %s has a specific message', (status, code, re) => {
    expect(userMessage(http(status, code)).title).toMatch(re)
  })

  it('every specific message is distinct', () => {
    const titles = cases.map(([s, c]) => userMessage(http(s, c)).title)
    expect(new Set(titles).size).toBe(titles.length)
  })

  it('invalid_request shows the server field message', () => {
    const m = userMessage(http(422, 'invalid_request', 'question: Value error, must not be blank'))
    expect(m.title).toMatch(/rejected the request as invalid/)
    expect(m.detail).toBe('question: Value error, must not be blank')
  })

  it('SQL errors show the server message as detail', () => {
    expect(userMessage(http(400, 'sql_execution_error', 'no such column: nope')).detail).toBe('no such column: nope')
    expect(userMessage(http(400, 'sql_syntax_error', 'parse error')).detail).toBe('parse error')
  })

  it('sql_timeout shows the server limit', () => {
    const m = userMessage(http(504, 'sql_timeout', 'query exceeded 5s'))
    expect(m.title).toMatch(/longer than the server's limit/)
    expect(m.detail).toBe('query exceeded 5s')
  })

  it("non-SQL codes never show the server message (no internals)", () => {
    expect(userMessage(http(500, 'internal_error', 'Traceback ...')).detail).toBeNull()
    expect(userMessage(http(503, 'busy', 'x')).detail).toBeNull()
  })

  it('insufficient_memory names the free RAM the model needs when known', () => {
    expect(userMessage(http(503, 'insufficient_memory'), { minFreeGib: 4.5 }).title).toMatch(/at least 4.5 GiB free/)
    expect(userMessage(http(503, 'insufficient_memory')).title).toMatch(/Not enough free RAM/)
  })

  it('falls back on the HTTP status when there is no code', () => {
    expect(userMessage(http(413, null)).title).toMatch(/too large/)
    expect(userMessage(http(500, null)).title).toMatch(/unexpected error/)
    expect(userMessage(http(502, null)).title).toMatch(/unexpected error/)
    expect(userMessage(http(404, 'not_found')).title).toMatch(/Unexpected response from the API \(HTTP 404, not_found\)/)
    expect(userMessage(new ApiFailure({ kind: 'http' })).title).toMatch(/HTTP \?/)
  })

  it('network, timeout and unreadable responses have their own messages', () => {
    expect(userMessage(new ApiFailure({ kind: 'network' }), { baseUrl: 'http://127.0.0.1:8000' }).title).toBe(
      'Cannot reach the API at http://127.0.0.1:8000. Is the server running?',
    )
    expect(userMessage(new ApiFailure({ kind: 'network' })).title).toBe('Cannot reach the API. Is the server running?')
    expect(userMessage(new ApiFailure({ kind: 'timeout' }), { timeoutMs: 150_000 }).title).toBe(
      'No response from the API after 150 seconds.',
    )
    expect(userMessage(new ApiFailure({ kind: 'timeout' })).title).toBe('No response from the API.')
    expect(userMessage(new ApiFailure({ kind: 'bad_response' })).title).toMatch(/could not read/)
  })
})
