import type { GenerationRun } from '../hooks/useGeneration'

interface Props {
  run: GenerationRun | null
  onExecute: (run: GenerationRun) => void
  running: boolean
  disabled?: boolean
}

/** Enabled only when there is generated SQL. The server checks that it is a single read-only
 * SELECT before running it. */
export function ExecuteButton({ run, onExecute, running, disabled = false }: Props) {
  const sql = run?.response.sql ?? null
  return (
    <div className="flex items-center gap-2">
      <button
        type="button"
        disabled={!run || sql === null || running || disabled}
        onClick={() => run && onExecute(run)}
        className="rounded bg-emerald-700 px-3 py-1.5 text-sm font-medium text-white disabled:cursor-not-allowed disabled:bg-slate-400"
      >
        {running ? 'Executing…' : 'Execute SQL'}
      </button>
      {run && (
        <span className="text-xs text-slate-500">
          on <span className="font-mono">{run.dbId}</span>, read-only
        </span>
      )}
    </div>
  )
}
