/**
 * One failure type for every way an API call can go wrong, and the user-facing message for each.
 *
 * The server sends every error as `{"error": {"code", "message", "request_id"}}` (app.py). The
 * codes below are the ones app.py actually emits; the UI maps each to a specific message. Server
 * messages are shown only where they are written for users (SQL errors, validation details);
 * they never contain stack traces (app.py logs those server-side and returns "internal_error").
 */

export type FailureKind = 'http' | 'network' | 'timeout' | 'bad_response'

export class ApiFailure extends Error {
  readonly kind: FailureKind
  readonly status: number | null
  readonly code: string | null
  readonly serverMessage: string | null
  readonly requestId: string | null

  constructor(init: {
    kind: FailureKind
    status?: number | null
    code?: string | null
    serverMessage?: string | null
    requestId?: string | null
    message?: string
  }) {
    super(init.message ?? init.code ?? init.kind)
    this.name = 'ApiFailure'
    this.kind = init.kind
    this.status = init.status ?? null
    this.code = init.code ?? null
    this.serverMessage = init.serverMessage ?? null
    this.requestId = init.requestId ?? null
  }
}

export interface UserMessage {
  title: string
  detail: string | null
}

export interface MessageContext {
  /** Base URL the client calls, shown for network failures. */
  baseUrl?: string
  /** Client timeout, shown for timeouts. */
  timeoutMs?: number
  /** Free RAM the selected model needs (from /v1/models), shown for insufficient_memory. */
  minFreeGib?: number
}

const fixed = {
  prompt_too_long:
    "The question plus this database's schema is too long for the model's context window. Try a shorter question.",
  unknown_database: 'The server does not have this database. Pick another one from the list.',
  unknown_model: 'The server does not serve this model. Pick another one.',
  sql_rejected: 'Rejected before running: only a single read-only SELECT statement is allowed.',
  sql_denied:
    'Blocked by the read-only guard: the query tried an operation other than reading data.',
  sql_syntax_error: 'The generated SQL is not valid SQLite.',
  sql_execution_error: 'The query failed when it ran on the database.',
  busy: 'The model is busy with another request. Wait for it to finish, then retry.',
  model_unavailable: "This model's GGUF file is not available on the server, so it cannot be used.",
  generation_timeout:
    "Generation took longer than the server's time limit. The model may still be finishing in the background; wait a moment before retrying.",
  generation_failed: 'The model failed to produce an answer. Retry, or pick another model.',
  database_unavailable:
    'The database file is not available on the server (a server configuration problem).',
  payload_too_large: 'The request is too large for the server.',
  internal_error: 'The server hit an unexpected error.',
} as const satisfies Record<string, string>

const fixedByCode: Record<string, string | undefined> = fixed

/** Codes whose server message is useful detail for the user. */
const showServerDetail = new Set([
  'invalid_request',
  'sql_rejected',
  'sql_denied',
  'sql_syntax_error',
  'sql_execution_error',
  'sql_timeout',
])

export function userMessage(failure: ApiFailure, ctx: MessageContext = {}): UserMessage {
  if (failure.kind === 'network') {
    const where = ctx.baseUrl ? ` at ${ctx.baseUrl}` : ''
    return { title: `Cannot reach the API${where}. Is the server running?`, detail: null }
  }
  if (failure.kind === 'timeout') {
    const secs = ctx.timeoutMs ? ` after ${Math.round(ctx.timeoutMs / 1000)} seconds` : ''
    return {
      title: `No response from the API${secs}.`,
      detail: 'The server may still be working. Check the status bar before retrying.',
    }
  }
  if (failure.kind === 'bad_response') {
    return { title: 'The API returned a response the UI could not read.', detail: null }
  }

  const code = failure.code
  const detail = code && showServerDetail.has(code) ? failure.serverMessage : null
  if (code === 'invalid_request') {
    return { title: 'The server rejected the request as invalid.', detail }
  }
  if (code === 'insufficient_memory') {
    const need = ctx.minFreeGib !== undefined ? ` (it needs at least ${ctx.minFreeGib} GiB free)` : ''
    return {
      title: `Not enough free RAM on the server to load this model${need}.`,
      detail: 'Try a smaller Q8_0 or Q4_K_M model, or close other applications on the server.',
    }
  }
  if (code === 'sql_timeout') {
    return { title: "The query ran longer than the server's limit and was stopped.", detail }
  }
  const known = code ? fixedByCode[code] : undefined
  if (known !== undefined) return { title: known, detail }
  // No (known) code: fall back on the HTTP status.
  if (failure.status === 413) return { title: fixed.payload_too_large, detail: null }
  if (failure.status !== null && failure.status >= 500) {
    return { title: fixed.internal_error, detail: null }
  }
  return {
    title: `Unexpected response from the API (HTTP ${failure.status ?? '?'}${code ? `, ${code}` : ''}).`,
    detail: null,
  }
}
