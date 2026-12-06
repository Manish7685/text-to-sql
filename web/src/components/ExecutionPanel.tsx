import type { AsyncState } from '../hooks/useAsync'
import type { ExecutionRun } from '../hooks/useExecution'
import type { GenerationRun } from '../hooks/useGeneration'
import { ErrorMessage } from './ErrorMessage'
import { ExecuteButton } from './ExecuteButton'
import { ResultTable } from './ResultTable'
import { Spinner } from './Spinner'

interface Props {
  generation: AsyncState<GenerationRun>
  execution: AsyncState<ExecutionRun>
  onExecute: (run: GenerationRun) => void
  disabled?: boolean
}

/** Execute button plus the result of executing the current generation's SQL. */
export function ExecutionPanel({ generation, execution, onExecute, disabled = false }: Props) {
  if (generation.status !== 'success' || generation.data.response.sql === null) return null
  const run = generation.data
  const current = execution.status === 'success' && execution.data.generationId === run.response.request_id
  return (
    <div className="space-y-2">
      <ExecuteButton run={run} onExecute={onExecute} running={execution.status === 'loading'} disabled={disabled} />
      {execution.status === 'loading' && <Spinner label="Running the query…" />}
      {execution.status === 'error' && <ErrorMessage failure={execution.error} />}
      {current && <ResultTable result={execution.data.result} />}
    </div>
  )
}
