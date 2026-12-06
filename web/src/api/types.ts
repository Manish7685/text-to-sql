/**
 * TypeScript mirror of the API contract in src/text2sql/api/schemas.py (`/v1`).
 *
 * Pydantic serialises every declared field, including optional ones as `null`, so optional
 * Python fields appear here as `T | null` rather than as missing keys. Keep this file in step
 * with schemas.py; nothing here may add a field the server does not send.
 */

export const API_VERSION = 'v1'

/** Limits enforced by schemas.py; the UI checks them before sending. */
export const MAX_QUESTION_CHARS = 1_000

// ------------------------------------------------------------------------------- errors
export interface ErrorDetail {
  code: string
  message: string
  request_id: string | null
}

export interface ErrorBody {
  error: ErrorDetail
}

// ----------------------------------------------------------------------------- requests
/** `/v1/generate` with a served database. `schema_ddl` exists in the API for COP only and is
 * deliberately not part of the UI's request type. */
export interface GenerateRequest {
  question: string
  db_id: string
  model: string
}

export interface ExecuteRequest {
  sql: string
  db_id: string
}

// ---------------------------------------------------------------------------- responses
export interface Health {
  status: 'ok'
  version: string
  loaded_model: string | null
}

/** Returned with HTTP 200 when ready and HTTP 503 when not; both carry this body. */
export interface Ready {
  ready: boolean
  default_model: string
  default_model_available: boolean
  databases: number
  loaded_model: string | null
  busy: boolean
  reasons: string[]
}

export interface PilotResult {
  n: number
  ex: number
  em: number
}

export type BenchmarkStatus = 'full' | 'partial' | 'pilot' | 'none'

export interface Benchmark {
  status: BenchmarkStatus
  n_total: number
  n_completed: number | null
  ex: number | null
  ex_ci95: number[] | null
  em: number | null
  median_latency_s: number | null
  peak_rss_gib: number | null
  pilot: PilotResult | null
  note: string
}

export interface ModelInfo {
  name: string
  source: 'base' | 'sft'
  quant: string
  file_name: string
  size_bytes: number | null
  sha256: string | null
  available: boolean
  loaded: boolean
  default: boolean
  min_free_gib: number
  benchmark: Benchmark
}

export interface ModelList {
  default_model: string
  loaded_model: string | null
  models: ModelInfo[]
}

export interface DatabaseInfo {
  db_id: string
  n_tables: number
}

export interface DatabaseList {
  databases: DatabaseInfo[]
}

export interface ColumnInfo {
  name: string
  type: string
  primary_key: boolean
}

export interface ForeignKey {
  column: string
  ref_table: string
  ref_column: string
}

export interface TableInfo {
  name: string
  columns: ColumnInfo[]
  foreign_keys: ForeignKey[]
}

export interface SchemaInfo {
  db_id: string
  tables: TableInfo[]
  /** Exactly the schema text the model sees. */
  ddl: string
}

export interface Timing {
  prompt_tokens: number | null
  gen_tokens: number | null
  stop: string | null
  ttft_ms: number | null
  latency_ms: number | null
  prompt_tok_s: number | null
  decode_tok_s: number | null
  /** Model load time, only when this request loaded the model. */
  load_ms: number | null
}

export interface GenerateResponse {
  request_id: string
  model: string
  status: 'ok' | 'no_sql'
  sql: string | null
  format_ok: boolean
  raw_output: string
  timing: Timing
}

export interface ExecuteResponse {
  request_id: string
  db_id: string
  columns: string[]
  rows: unknown[][]
  row_count: number
  truncated: boolean
  elapsed_ms: number
}
