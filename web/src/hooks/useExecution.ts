import { useCallback } from 'react'
import { api } from '../api/client'
import type { ExecuteResponse } from '../api/types'
import { useAsync } from './useAsync'
import type { GenerationRun } from './useGeneration'

/** An execution result tied to the generation it ran, identified by the generation's request
 * id, so a result can never be shown next to different SQL. */
export interface ExecutionRun {
  generationId: string
  result: ExecuteResponse
}

export function useExecution() {
  const { state, run, set } = useAsync<ExecutionRun>()

  /** Runs the generated SQL exactly as returned, on the database it was generated for. */
  const execute = useCallback(
    (gen: GenerationRun) => {
      const sql = gen.response.sql
      if (sql === null) return Promise.resolve(undefined)
      return run(async () => ({
        generationId: gen.response.request_id,
        result: await api.execute({ sql, db_id: gen.dbId }),
      }))
    },
    [run],
  )

  const clear = useCallback(() => set({ status: 'idle' }), [set])
  return { state, execute, clear }
}
