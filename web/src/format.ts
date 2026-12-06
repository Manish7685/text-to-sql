/** Display helpers. Missing values render as an em dash, never as 0. */
export const DASH = '—'

export function pct(x: number | null | undefined, digits = 1): string {
  return x === null || x === undefined ? DASH : `${(x * 100).toFixed(digits)}%`
}

export function ci(x: number[] | null | undefined, digits = 1): string {
  if (!x || x.length !== 2 || x[0] === undefined || x[1] === undefined) return DASH
  return `${(x[0] * 100).toFixed(digits)}–${(x[1] * 100).toFixed(digits)}%`
}

export function ms(x: number | null | undefined): string {
  if (x === null || x === undefined) return DASH
  return x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${Math.round(x)} ms`
}

export function num(x: number | null | undefined, digits = 1, unit = ''): string {
  return x === null || x === undefined ? DASH : `${x.toFixed(digits)}${unit}`
}

export function bytes(x: number | null | undefined): string {
  if (x === null || x === undefined) return DASH
  return `${(x / 2 ** 30).toFixed(2)} GiB`
}
