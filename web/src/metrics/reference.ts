/**
 * Hugging Face reference results from the committed result files of SQL-3 and SQL-4
 * (results/sql3/comparison.json, results/sql4/comparison.json), bundled at build time.
 * Every number shown on the metrics page comes from these files or from /v1/models.
 *
 * Step 4 note: because these files are imported at build time, a Docker build of the UI must
 * include the repository's results/ directory in its build context.
 */
import sql3 from '../../../results/sql3/comparison.json'
import sql4 from '../../../results/sql4/comparison.json'

export interface Difficulty {
  ex: number
  em: number
  n: number
}

export interface ReferenceRun {
  run: string
  model: string
  n: number
  ex: number
  ex_ci95: number[]
  em: number
  em_ci95: number[]
  valid_sql_rate: number
  execution_error_rate: number
  by_difficulty: Record<string, Difficulty>
  /** Which result files contain this run. */
  sources: string[]
}

export interface PairedComparison {
  a: string
  b: string
  ex_diff: number
  ci95: number[]
  mcnemar_p: number
  holm_significant: boolean
  sources: string[]
}

export interface ComparisonFile {
  full_split: {
    run: string
    model: string
    n: number
    ex_single_db: number
    ex_ci95: number[]
    em: number
    em_ci95: number[]
    valid_sql_rate: number
    execution_error_rate: number
    by_difficulty: Record<string, Difficulty>
  }[]
  full_split_paired: {
    a: string
    b: string
    ex_diff_b_minus_a: number
    ci95: number[]
    mcnemar_p: number
    holm_significant: boolean
  }[]
  metric_note: string
  split: string
}

export const REFERENCE_FILES: Record<string, ComparisonFile> = {
  'results/sql3/comparison.json': sql3,
  'results/sql4/comparison.json': sql4,
}

/** Merges the files by run name. A run that appears in several files must have identical
 * numbers in each; a conflict throws instead of silently picking one. */
export function mergeReference(files: Record<string, ComparisonFile>) {
  const runs = new Map<string, ReferenceRun>()
  const pairs = new Map<string, PairedComparison>()
  const notes = new Set<string>()
  for (const [path, f] of Object.entries(files)) {
    if (f.split !== 'test') throw new Error(`${path}: expected the test split, got ${f.split}`)
    notes.add(f.metric_note)
    for (const r of f.full_split) {
      const row: ReferenceRun = {
        run: r.run,
        model: r.model,
        n: r.n,
        ex: r.ex_single_db,
        ex_ci95: r.ex_ci95,
        em: r.em,
        em_ci95: r.em_ci95,
        valid_sql_rate: r.valid_sql_rate,
        execution_error_rate: r.execution_error_rate,
        by_difficulty: r.by_difficulty,
        sources: [path],
      }
      const seen = runs.get(r.run)
      if (seen) {
        if (JSON.stringify({ ...seen, sources: [] }) !== JSON.stringify({ ...row, sources: [] })) {
          throw new Error(`conflicting results for ${r.run} in ${path}`)
        }
        seen.sources.push(path)
      } else runs.set(r.run, row)
    }
    for (const p of f.full_split_paired) {
      const key = `${p.a}|${p.b}`
      const row: PairedComparison = {
        a: p.a,
        b: p.b,
        ex_diff: p.ex_diff_b_minus_a,
        ci95: p.ci95,
        mcnemar_p: p.mcnemar_p,
        holm_significant: p.holm_significant,
        sources: [path],
      }
      const seen = pairs.get(key)
      if (seen) {
        if (seen.ex_diff !== row.ex_diff || seen.mcnemar_p !== row.mcnemar_p) {
          throw new Error(`conflicting paired result ${key} in ${path}`)
        }
        seen.sources.push(path)
      } else pairs.set(key, row)
    }
  }
  return { runs: [...runs.values()], pairs: [...pairs.values()], notes: [...notes] }
}

const SYSTEM_LABELS: Record<string, string> = {
  base_zero_shot: 'Base, zero-shot',
  base_few_shot: 'Base, 3-shot',
  sft_zero_shot: 'SFT (QLoRA), zero-shot',
  grpo_zero_shot: 'GRPO, zero-shot',
}

/** Readable name for a run id such as `sft_zero_shot-9b5596c524`; unknown ids are shown as is. */
export function systemLabel(run: string): string {
  return SYSTEM_LABELS[run.split('-')[0] ?? ''] ?? run
}

export function isGrpo(run: string): boolean {
  return run.startsWith('grpo_')
}
