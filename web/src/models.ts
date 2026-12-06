import type { Benchmark, ModelInfo, ModelList } from './api/types'
import { pct } from './format'

/** GRPO was trained (SQL-4) but no GGUF was built for it, so the API cannot serve it. The UI
 * lists it only as a disabled placeholder and never sends it to /v1/generate. */
export const GRPO_PLACEHOLDER = {
  value: '__grpo_not_served__',
  label: 'GRPO: Trained, not served (GGUF not built)',
} as const

export function modelLabel(m: ModelInfo): string {
  return `${m.source === 'sft' ? 'SFT' : 'Base'} ${m.quant.toUpperCase()}`
}

/** One-line benchmark provenance. Partial and pilot runs are never shown as full results. */
export function benchmarkLabel(b: Benchmark): string {
  switch (b.status) {
    case 'full':
      return `full benchmark (${b.n_completed ?? b.n_total} q): EX ${pct(b.ex)}`
    case 'partial':
      return `partial benchmark (${b.n_completed ?? 0}/${b.n_total}), no full-run metrics yet`
    case 'pilot':
      return b.pilot ? `pilot only (${b.pilot.n} q): EX ${pct(b.pilot.ex)}` : 'pilot only'
    case 'none':
      return 'no benchmark run'
  }
}

/** The model to preselect: the server default if available, else the first available one. */
export function initialModel(list: ModelList): string | null {
  const byName = new Map(list.models.map((m) => [m.name, m]))
  if (byName.get(list.default_model)?.available) return list.default_model
  return list.models.find((m) => m.available)?.name ?? null
}

/** True only for a model the API lists as available (the GRPO placeholder never is). */
export function isServable(list: ModelList | null, name: string | null): boolean {
  if (!list || !name) return false
  return list.models.some((m) => m.name === name && m.available)
}
