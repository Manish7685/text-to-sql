import type { ReactNode } from 'react'
import type { Health, Ready } from '../api/types'
import type { AsyncState } from '../hooks/useAsync'
import { ErrorMessage } from './ErrorMessage'

interface Props {
  health: AsyncState<Health>
  ready: AsyncState<Ready>
  onRefresh: () => void
}

function Pill({ ok, children }: { ok: boolean | null; children: ReactNode }) {
  const tone = ok === null ? 'bg-slate-200 text-slate-700' : ok ? 'bg-emerald-100 text-emerald-900' : 'bg-red-100 text-red-900'
  return <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${tone}`}>{children}</span>
}

/** API liveness and readiness, shown separately: the API can be up but not ready (for example
 * when the default model's GGUF file is missing). */
export function StatusBar({ health, ready, onRefresh }: Props) {
  const r = ready.status === 'success' ? ready.data : null
  return (
    <section aria-label="API status" className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-slate-200 bg-white px-4 py-2 text-sm">
      <span className="flex items-center gap-1">
        API{' '}
        {health.status === 'success' ? (
          <Pill ok>up ({health.data.version})</Pill>
        ) : health.status === 'error' ? (
          <Pill ok={false}>unreachable</Pill>
        ) : (
          <Pill ok={null}>checking…</Pill>
        )}
      </span>
      <span className="flex items-center gap-1">
        Readiness{' '}
        {r ? <Pill ok={r.ready}>{r.ready ? 'ready' : 'not ready'}</Pill> : <Pill ok={null}>{ready.status === 'error' ? 'unknown' : 'checking…'}</Pill>}
      </span>
      {r && (
        <>
          <span>
            Loaded model: <span className="font-mono">{r.loaded_model ?? 'none (loads on the first request)'}</span>
          </span>
          {r.busy && <Pill ok={false}>busy: a request is using the model</Pill>}
        </>
      )}
      <button type="button" onClick={onRefresh} className="ml-auto rounded border border-slate-300 px-2 py-0.5 text-xs hover:bg-slate-100">
        Refresh status
      </button>
      {r && !r.ready && r.reasons.length > 0 && (
        <ul aria-label="Readiness problems" className="w-full list-disc pl-5 text-xs text-red-800">
          {r.reasons.map((x) => (
            <li key={x}>{x}</li>
          ))}
        </ul>
      )}
      {health.status === 'error' && (
        <div className="w-full">
          <ErrorMessage failure={health.error} />
        </div>
      )}
    </section>
  )
}
