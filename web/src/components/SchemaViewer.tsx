import { useState } from 'react'
import type { SchemaInfo } from '../api/types'
import type { AsyncState } from '../hooks/useAsync'
import { ErrorMessage } from './ErrorMessage'
import { Spinner } from './Spinner'

export function SchemaViewer({ schema }: { schema: AsyncState<SchemaInfo> }) {
  const [showDdl, setShowDdl] = useState(false)
  if (schema.status === 'idle') return <p className="text-sm text-slate-500">Pick a database to see its tables.</p>
  if (schema.status === 'loading') return <Spinner label="Loading schema…" />
  if (schema.status === 'error') return <ErrorMessage failure={schema.error} />
  const s = schema.data
  return (
    <section aria-label={`Schema of ${s.db_id}`} className="space-y-3">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold">
          {s.tables.length} tables in <span className="font-mono">{s.db_id}</span>
        </h2>
        <button
          type="button"
          aria-pressed={showDdl}
          onClick={() => setShowDdl((v) => !v)}
          className="rounded border border-slate-300 px-2 py-0.5 text-xs hover:bg-slate-100"
        >
          {showDdl ? 'Hide DDL' : 'Show DDL'}
        </button>
      </div>
      {showDdl && (
        <div>
          <p className="text-xs text-slate-500">Exactly the schema text the model sees:</p>
          <pre data-testid="ddl" className="mt-1 max-h-80 overflow-auto rounded bg-slate-900 p-2 text-xs text-slate-100">
            {s.ddl}
          </pre>
        </div>
      )}
      <ul className="space-y-2">
        {s.tables.map((t) => (
          <li key={t.name} className="rounded border border-slate-200 bg-white p-2">
            <h3 className="font-mono text-sm font-semibold">{t.name}</h3>
            <ul className="mt-1 grid grid-cols-1 gap-x-3 text-xs sm:grid-cols-2">
              {t.columns.map((c) => (
                <li key={c.name} className="flex items-center gap-1 font-mono">
                  <span>{c.name}</span>
                  <span className="text-slate-400">{c.type}</span>
                  {c.primary_key && (
                    <span title="Primary key" className="rounded bg-amber-100 px-1 text-[10px] font-semibold text-amber-900">
                      PK
                    </span>
                  )}
                </li>
              ))}
            </ul>
            {t.foreign_keys.length > 0 && (
              <ul aria-label={`Foreign keys of ${t.name}`} className="mt-1 text-xs text-slate-600">
                {t.foreign_keys.map((f) => (
                  <li key={`${f.column}-${f.ref_table}-${f.ref_column}`} className="font-mono">
                    FK {f.column} → {f.ref_table}.{f.ref_column}
                  </li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}
