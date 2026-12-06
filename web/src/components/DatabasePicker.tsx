import type { DatabaseList } from '../api/types'
import type { AsyncState } from '../hooks/useAsync'
import { ErrorMessage } from './ErrorMessage'
import { Spinner } from './Spinner'

interface Props {
  databases: AsyncState<DatabaseList>
  value: string | null
  onChange: (dbId: string | null) => void
  onRetry: () => void
  disabled?: boolean
}

export function DatabasePicker({ databases, value, onChange, onRetry, disabled = false }: Props) {
  if (databases.status === 'error') {
    return (
      <div className="space-y-2">
        <ErrorMessage failure={databases.error} />
        <button type="button" onClick={onRetry} className="rounded border border-slate-300 px-2 py-1 text-sm">
          Retry loading databases
        </button>
      </div>
    )
  }
  if (databases.status !== 'success') return <Spinner label="Loading databases…" />
  return (
    <label className="block text-sm font-medium">
      Database
      <select
        className="mt-1 block w-full rounded border border-slate-300 bg-white px-2 py-1.5 font-mono text-sm"
        value={value ?? ''}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value || null)}
      >
        <option value="">Choose a database…</option>
        {databases.data.databases.map((d) => (
          <option key={d.db_id} value={d.db_id}>
            {d.db_id} ({d.n_tables} tables)
          </option>
        ))}
      </select>
    </label>
  )
}
