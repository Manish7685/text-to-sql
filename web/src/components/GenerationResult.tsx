import type { MessageContext } from '../api/errors'
import type { AsyncState } from '../hooks/useAsync'
import { useLongWait } from '../hooks/useElapsed'
import type { GenerationRun } from '../hooks/useGeneration'
import { ErrorMessage } from './ErrorMessage'
import { LatencyBadge } from './LatencyBadge'
import { Spinner } from './Spinner'
import { SqlPanel } from './SqlPanel'

interface Props {
  state: AsyncState<GenerationRun>
  errorCtx?: MessageContext
  /** Shown while loading if the request will also load the model. */
  willLoadModel?: boolean
}

export function GenerationResult({ state, errorCtx = {}, willLoadModel = false }: Props) {
  const long = useLongWait(state.status === 'loading')
  if (state.status === 'idle') return null
  if (state.status === 'loading') {
    return (
      <div className="space-y-1">
        <Spinner label={willLoadModel ? 'Loading the model and generating SQL…' : 'Generating SQL…'} />
        {long && (
          <p data-testid="progress-note" className="text-xs text-slate-500">
            Still working. Generation runs on the CPU, one request at a time: the full benchmark measured a median of 6–12 s
            per question{willLoadModel ? ', plus the model load' : ''}. A request that has started cannot be cancelled on the
            server.
          </p>
        )}
      </div>
    )
  }
  if (state.status === 'error') return <ErrorMessage failure={state.error} ctx={errorCtx} />
  const r = state.data.response
  return (
    <section aria-label={`Answer from ${r.model}`} className="space-y-2">
      {r.status === 'ok' && r.sql !== null ? (
        <>
          <SqlPanel sql={r.sql} />
          {!r.format_ok && (
            <p className="text-xs text-amber-800">The model's output had extra text or more than one ```sql block; the SQL shown is its first block (see the raw output below).</p>
          )}
        </>
      ) : (
        <div role="note" className="rounded border border-amber-300 bg-amber-50 p-3 text-sm">
          <p className="font-medium">The model did not produce a SQL query, so there is nothing to execute.</p>
          <p className="mt-1 text-xs">Its raw output:</p>
          <pre data-testid="raw-output" className="mt-1 overflow-auto text-xs whitespace-pre-wrap">
            {r.raw_output}
          </pre>
        </div>
      )}
      <LatencyBadge timing={r.timing} />
      {r.status === 'ok' && (
        <details className="text-xs text-slate-600">
          <summary className="cursor-pointer">Raw model output</summary>
          <pre className="mt-1 overflow-auto whitespace-pre-wrap">{r.raw_output}</pre>
        </details>
      )}
    </section>
  )
}
