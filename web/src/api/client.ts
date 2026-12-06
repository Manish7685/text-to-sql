/**
 * The only module that talks HTTP. Every endpoint of the `/v1` API has one typed function here;
 * components and hooks never call `fetch` (an ESLint rule enforces it).
 *
 * Every non-2xx response, network failure, timeout or unreadable body becomes an ApiFailure.
 * Exception: `/v1/ready` returns 503 with a normal readiness body when the API is not ready, so
 * that status is returned as data, not thrown.
 *
 * Timeout: 150 s, above the server's 120 s generation limit, so a slow generation ends with the
 * server's own 504 `generation_timeout` rather than a client-side abort. Aborting only stops
 * waiting: the server cannot cancel a generation that has started.
 */

import { ApiFailure } from './errors'
import type {
  DatabaseList,
  ErrorBody,
  ExecuteRequest,
  ExecuteResponse,
  GenerateRequest,
  GenerateResponse,
  Health,
  ModelList,
  Ready,
  SchemaInfo,
} from './types'

export const CLIENT_TIMEOUT_MS = 150_000
const DEFAULT_BASE_URL = 'http://127.0.0.1:8000'

export interface ClientOptions {
  baseUrl: string
  timeoutMs?: number
}

export interface ApiClient {
  readonly baseUrl: string
  readonly timeoutMs: number
  health(): Promise<Health>
  ready(): Promise<Ready>
  models(): Promise<ModelList>
  databases(): Promise<DatabaseList>
  schema(dbId: string): Promise<SchemaInfo>
  generate(req: GenerateRequest): Promise<GenerateResponse>
  execute(req: ExecuteRequest): Promise<ExecuteResponse>
}

function isErrorBody(x: unknown): x is ErrorBody {
  if (typeof x !== 'object' || x === null || !('error' in x)) return false
  const e = (x as { error: unknown }).error
  return typeof e === 'object' && e !== null && typeof (e as { code?: unknown }).code === 'string'
}

export function createClient(opts: ClientOptions): ApiClient {
  const baseUrl = opts.baseUrl.replace(/\/+$/, '')
  const timeoutMs = opts.timeoutMs ?? CLIENT_TIMEOUT_MS

  async function request<T>(
    method: 'GET' | 'POST',
    path: string,
    body?: unknown,
    okStatuses: readonly number[] = [],
  ): Promise<T> {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeoutMs)
    let res: Response
    try {
      res = await fetch(`${baseUrl}${path}`, {
        method,
        headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
        body: body === undefined ? null : JSON.stringify(body),
        signal: controller.signal,
      })
    } catch (e) {
      const kind = controller.signal.aborted ? 'timeout' : 'network'
      throw new ApiFailure({ kind, message: e instanceof Error ? e.message : String(e) })
    } finally {
      clearTimeout(timer)
    }

    const headerId = res.headers.get('X-Request-ID')
    let data: unknown
    try {
      data = await res.json()
    } catch {
      if (res.ok) throw new ApiFailure({ kind: 'bad_response', status: res.status, requestId: headerId })
      throw new ApiFailure({ kind: 'http', status: res.status, requestId: headerId })
    }
    if (res.ok || okStatuses.includes(res.status)) return data as T
    if (isErrorBody(data)) {
      throw new ApiFailure({
        kind: 'http',
        status: res.status,
        code: data.error.code,
        serverMessage: data.error.message,
        requestId: data.error.request_id ?? headerId,
      })
    }
    throw new ApiFailure({ kind: 'http', status: res.status, requestId: headerId })
  }

  return {
    baseUrl,
    timeoutMs,
    health: () => request<Health>('GET', '/v1/health'),
    ready: () => request<Ready>('GET', '/v1/ready', undefined, [503]),
    models: () => request<ModelList>('GET', '/v1/models'),
    databases: () => request<DatabaseList>('GET', '/v1/databases'),
    schema: (dbId) => request<SchemaInfo>('GET', `/v1/databases/${encodeURIComponent(dbId)}/schema`),
    generate: (req) =>
      request<GenerateResponse>('POST', '/v1/generate', {
        question: req.question,
        db_id: req.db_id,
        model: req.model,
      }),
    execute: (req) => request<ExecuteResponse>('POST', '/v1/execute', { sql: req.sql, db_id: req.db_id }),
  }
}

/** The client the app uses, pointed at VITE_API_BASE_URL (see web/.env.example). */
export const api: ApiClient = createClient({
  baseUrl: import.meta.env.VITE_API_BASE_URL || DEFAULT_BASE_URL,
})
