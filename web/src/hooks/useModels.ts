import { useCallback, useEffect } from 'react'
import { api } from '../api/client'
import type { ModelList } from '../api/types'
import { useAsync } from './useAsync'

/** /v1/models: availability, the loaded model and benchmark provenance. Refreshed after each
 * generation, because a generation can load a different model. */
export function useModels() {
  const { state, run } = useAsync<ModelList>()
  const reload = useCallback(() => void run(() => api.models()), [run])
  useEffect(() => {
    void run(() => api.models())
  }, [run])
  return { state, reload }
}
