import type { ModelList } from '../api/types'
import type { AsyncState } from '../hooks/useAsync'
import { bytes } from '../format'
import { GRPO_PLACEHOLDER, benchmarkLabel, modelLabel } from '../models'
import { ErrorMessage } from './ErrorMessage'
import { Spinner } from './Spinner'

interface Props {
  models: AsyncState<ModelList>
  value: string | null
  onChange: (name: string) => void
  label?: string
  disabled?: boolean
  /** Model names that may not be chosen here (e.g. the other side of a comparison). */
  exclude?: readonly string[]
}

/** Only models the API lists are offered; unavailable ones are disabled. GRPO appears as a
 * disabled placeholder because it was trained but has no GGUF to serve. */
export function ModelSelector({ models, value, onChange, label = 'Model', disabled = false, exclude = [] }: Props) {
  if (models.status === 'error') return <ErrorMessage failure={models.error} />
  if (models.status !== 'success') return <Spinner label="Loading models…" />
  const list = models.data
  const selected = list.models.find((m) => m.name === value) ?? null
  const needsLoad = selected !== null && list.loaded_model !== selected.name
  return (
    <div className="space-y-1">
      <label className="block text-sm font-medium">
        {label}
        <select
          className="mt-1 block w-full rounded border border-slate-300 bg-white px-2 py-1.5 text-sm"
          value={value ?? ''}
          disabled={disabled}
          onChange={(e) => {
            if (e.target.value && e.target.value !== GRPO_PLACEHOLDER.value) onChange(e.target.value)
          }}
        >
          {value === null && <option value="">Choose a model…</option>}
          {list.models.map((m) => (
            <option key={m.name} value={m.name} disabled={!m.available || exclude.includes(m.name)}>
              {modelLabel(m)} ({m.name}){m.default ? ', default' : ''}: {m.available ? benchmarkLabel(m.benchmark) : 'not available'}
            </option>
          ))}
          <option value={GRPO_PLACEHOLDER.value} disabled>
            {GRPO_PLACEHOLDER.label}
          </option>
        </select>
      </label>
      {selected && (
        <p className="text-xs text-slate-600">
          <span className="font-mono">{selected.file_name}</span>, {bytes(selected.size_bytes)}; needs at least{' '}
          {selected.min_free_gib} GiB free RAM to load. {selected.benchmark.note}
        </p>
      )}
      {needsLoad && (
        <p data-testid="load-note" className="text-xs text-amber-800">
          This model is not loaded yet. The server loads it on the first request, unloading{' '}
          {list.loaded_model ? <span className="font-mono">{list.loaded_model}</span> : 'nothing'} first. Allow
          approximately 20–40 seconds for model loading (F16 may take longer); actual time depends on available system
          resources.
        </p>
      )}
    </div>
  )
}
