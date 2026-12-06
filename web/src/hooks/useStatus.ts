import { useCallback, useEffect } from 'react'
import { api } from '../api/client'
import type { Health, Ready } from '../api/types'
import { useAsync } from './useAsync'

export const STATUS_POLL_MS = 30_000

/** Liveness (/v1/health) and readiness (/v1/ready), refreshed every 30 s and on demand. Both are
 * cheap: neither loads a model. */
export function useStatus(pollMs: number = STATUS_POLL_MS) {
  const health = useAsync<Health>()
  const ready = useAsync<Ready>()
  const { run: runHealth } = health
  const { run: runReady } = ready

  const refresh = useCallback(() => {
    void runHealth(() => api.health())
    void runReady(() => api.ready())
  }, [runHealth, runReady])

  useEffect(() => {
    refresh()
    const id = setInterval(refresh, pollMs)
    return () => clearInterval(id)
  }, [refresh, pollMs])

  return { health: health.state, ready: ready.state, refresh }
}
