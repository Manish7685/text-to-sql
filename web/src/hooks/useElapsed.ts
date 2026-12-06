import { useEffect, useState } from 'react'

/** True once `active` has been true for `afterMs` (used for the "still working" note). */
export function useLongWait(active: boolean, afterMs = 5000): boolean {
  const [long, setLong] = useState(false)
  useEffect(() => {
    if (!active) return
    const id = setTimeout(() => setLong(true), afterMs)
    return () => {
      clearTimeout(id)
      setLong(false)
    }
  }, [active, afterMs])
  return active && long
}
