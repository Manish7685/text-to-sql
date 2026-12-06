import { useCallback, useState } from 'react'
import { api } from '../api/client'
import type { GenerateResponse } from '../api/types'
import { useAsync } from './useAsync'

export interface GenerationRequest {
  dbId: string
  model: string
  question: string
}

/** A generation together with the database and model it was made for, so the SQL can only ever
 * be executed against the database it was generated for. */
export interface GenerationRun extends GenerationRequest {
  response: GenerateResponse
}

export function useGeneration() {
  const { state, run, set } = useAsync<GenerationRun>()
  const [request, setRequest] = useState<GenerationRequest | null>(null)

  const generate = useCallback(
    async (req: GenerationRequest) => {
      setRequest(req)
      return run(async () => ({
        ...req,
        response: await api.generate({ question: req.question, db_id: req.dbId, model: req.model }),
      }))
    },
    [run],
  )

  const clear = useCallback(() => {
    setRequest(null)
    set({ status: 'idle' })
  }, [set])

  return { state, request, generate, clear }
}
