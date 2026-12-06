import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiFailure } from '../api/errors'

export type AsyncState<T> =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'success'; data: T }
  | { status: 'error'; error: ApiFailure }

export function toFailure(e: unknown): ApiFailure {
  if (e instanceof ApiFailure) return e
  return new ApiFailure({ kind: 'bad_response', message: e instanceof Error ? e.message : String(e) })
}

/**
 * Runs one async call at a time and keeps only the newest result: every `run` takes a ticket, and
 * a response whose ticket is no longer current is dropped, so a slow old response can never
 * overwrite a newer one (e.g. the schema of a database the user has already left).
 */
export function useAsync<T>(initial: AsyncState<T> = { status: 'idle' }) {
  const [state, setState] = useState<AsyncState<T>>(initial)
  const ticket = useRef(0)
  const mounted = useRef(true)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  const run = useCallback(async (fn: () => Promise<T>): Promise<T | undefined> => {
    const mine = ++ticket.current
    setState({ status: 'loading' })
    try {
      const data = await fn()
      if (mounted.current && mine === ticket.current) setState({ status: 'success', data })
      return mine === ticket.current ? data : undefined
    } catch (e) {
      if (mounted.current && mine === ticket.current) setState({ status: 'error', error: toFailure(e) })
      return undefined
    }
  }, [])

  /** Invalidates any call in flight and sets a state directly. */
  const set = useCallback((next: AsyncState<T>) => {
    ticket.current++
    setState(next)
  }, [])

  return { state, run, set }
}
