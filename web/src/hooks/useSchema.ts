import { useEffect, useRef } from 'react'
import { api } from '../api/client'
import type { SchemaInfo } from '../api/types'
import { useAsync } from './useAsync'

/** The schema of `dbId`, fetched once per database and then served from a cache. Switching
 * databases while a fetch is in flight drops the old response (see useAsync). */
export function useSchema(dbId: string | null) {
  const cache = useRef(new Map<string, SchemaInfo>())
  const { state, run, set } = useAsync<SchemaInfo>()

  useEffect(() => {
    if (dbId === null) {
      set({ status: 'idle' })
      return
    }
    const hit = cache.current.get(dbId)
    if (hit) {
      set({ status: 'success', data: hit })
      return
    }
    void run(async () => {
      const s = await api.schema(dbId)
      cache.current.set(dbId, s)
      return s
    })
  }, [dbId, run, set])

  return state
}
