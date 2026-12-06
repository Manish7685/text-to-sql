import { useEffect } from 'react'
import { api } from '../api/client'
import type { DatabaseList } from '../api/types'
import { useAsync } from './useAsync'

export function useDatabases() {
  const { state, run } = useAsync<DatabaseList>()
  const reload = () => void run(() => api.databases())
  useEffect(() => {
    void run(() => api.databases())
  }, [run])
  return { state, reload }
}
