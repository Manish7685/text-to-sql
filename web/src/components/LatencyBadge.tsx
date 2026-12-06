import type { Timing } from '../api/types'
import { ms, num } from '../format'

/** Timings measured by the server for this request (not by the browser). Fields the server did
 * not report are left out rather than shown as zero. */
export function LatencyBadge({ timing }: { timing: Timing }) {
  const extra: [string, string][] = []
  if (timing.load_ms !== null) extra.push(['model load (this request)', ms(timing.load_ms)])
  if (timing.ttft_ms !== null) extra.push(['time to first token', ms(timing.ttft_ms)])
  if (timing.decode_tok_s !== null) extra.push(['decode speed', num(timing.decode_tok_s, 1, ' tok/s')])
  if (timing.prompt_tok_s !== null) extra.push(['prompt processing', num(timing.prompt_tok_s, 1, ' tok/s')])
  if (timing.prompt_tokens !== null) extra.push(['prompt tokens', String(timing.prompt_tokens)])
  if (timing.gen_tokens !== null) extra.push(['generated tokens', String(timing.gen_tokens)])
  if (timing.stop !== null) extra.push(['stop reason', timing.stop])
  return (
    <div aria-label="Server timing" className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-600">
      <span className="rounded-full bg-indigo-100 px-2 py-0.5 font-medium text-indigo-900">
        Latency {ms(timing.latency_ms)} <span className="font-normal">(measured on the server)</span>
      </span>
      {extra.map(([k, v]) => (
        <span key={k}>
          {k}: <span className="font-mono">{v}</span>
        </span>
      ))}
    </div>
  )
}
