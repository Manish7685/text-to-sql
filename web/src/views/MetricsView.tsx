import type { ReactNode } from 'react'
import type { BenchmarkStatus, ModelList } from '../api/types'
import { ErrorMessage } from '../components/ErrorMessage'
import { Spinner } from '../components/Spinner'
import type { AsyncState } from '../hooks/useAsync'
import { DASH, bytes, ci, num, pct } from '../format'
import { type ComparisonFile, REFERENCE_FILES, isGrpo, mergeReference, systemLabel } from '../metrics/reference'
import { GRPO_PLACEHOLDER, modelLabel } from '../models'

const STATUS_TEXT: Record<BenchmarkStatus, { label: string; tone: string }> = {
  full: { label: 'Full benchmark', tone: 'bg-emerald-100 text-emerald-900' },
  partial: { label: 'Partial (in progress)', tone: 'bg-amber-100 text-amber-900' },
  pilot: { label: 'Pilot only', tone: 'bg-sky-100 text-sky-900' },
  none: { label: 'No benchmark', tone: 'bg-slate-200 text-slate-700' },
}

const DIFFICULTIES = ['easy', 'medium', 'hard', 'extra'] as const

function Th({ children }: { children: ReactNode }) {
  return (
    <th scope="col" className="px-2 py-1 text-left font-semibold whitespace-nowrap">
      {children}
    </th>
  )
}

/** Cells stay on one line unless `wrap` is set; wrapping only the two longest text cells of the
 * Hugging Face table lets it fit the page width (horizontal scrolling remains for narrow screens). */
function Td({ children, mono = false, wrap = false }: { children: ReactNode; mono?: boolean; wrap?: boolean }) {
  return <td className={`px-2 py-1 ${wrap ? 'min-w-40' : 'whitespace-nowrap'} ${mono ? 'font-mono' : ''}`}>{children}</td>
}

function GgufTable({ list }: { list: ModelList }) {
  return (
    <div className="overflow-auto rounded border border-slate-200 bg-white">
      <table aria-label="GGUF benchmark" className="min-w-full text-xs">
        <thead className="bg-slate-100">
          <tr>
            <Th>Model</Th>
            <Th>Status</Th>
            <Th>Questions</Th>
            <Th>EX</Th>
            <Th>EX 95% CI</Th>
            <Th>EM</Th>
            <Th>Median latency</Th>
            <Th>Peak RSS</Th>
            <Th>File size</Th>
            <Th>Pilot (50 q) EX / EM</Th>
          </tr>
        </thead>
        <tbody>
          {list.models.map((m) => {
            const b = m.benchmark
            const st = STATUS_TEXT[b.status]
            return (
              <tr key={m.name} className="border-t border-slate-100 align-top">
                <Td>
                  {modelLabel(m)} <span className="font-mono text-slate-500">({m.name})</span>
                </Td>
                <Td>
                  <span className={`rounded-full px-2 py-0.5 font-medium ${st.tone}`}>{st.label}</span>
                </Td>
                <Td mono>
                  {b.status === 'full' || b.status === 'partial' ? `${b.n_completed ?? DASH} / ${b.n_total}` : DASH}
                </Td>
                <Td mono>{pct(b.ex)}</Td>
                <Td mono>{ci(b.ex_ci95)}</Td>
                <Td mono>{pct(b.em)}</Td>
                <Td mono>{num(b.median_latency_s, 2, ' s')}</Td>
                <Td mono>{num(b.peak_rss_gib, 2, ' GiB')}</Td>
                <Td mono>{bytes(m.size_bytes)}</Td>
                <Td mono>{b.pilot ? `${pct(b.pilot.ex)} / ${pct(b.pilot.em)}` : DASH}</Td>
              </tr>
            )
          })}
          <tr className="border-t border-slate-100 text-slate-500">
            <Td>GRPO</Td>
            <Td>
              <span className="rounded-full bg-slate-200 px-2 py-0.5 font-medium text-slate-700">{GRPO_PLACEHOLDER.label.replace('GRPO: ', '')}</span>
            </Td>
            <td colSpan={8} className="px-2 py-1">
              No GGUF benchmark: see its Hugging Face result below.
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  )
}

export function MetricsView({ models, files = REFERENCE_FILES }: { models: AsyncState<ModelList>; files?: Record<string, ComparisonFile> }) {
  const ref = mergeReference(files)
  return (
    <div className="space-y-6 text-sm">
      <section aria-labelledby="gguf-h" className="space-y-2">
        <h2 id="gguf-h" className="text-base font-semibold">
          GGUF benchmark (served models, laptop CPU)
        </h2>
        <p className="text-xs text-slate-600">
          Live from the stored SQL-5 benchmark runs, read by the API (<span className="font-mono">/v1/models</span>). Each
          run answers the 1,034 Spider test questions one at a time with llama.cpp on the laptop CPU. A <b>full</b> run has
          every question generated and scored. A <b>partial</b> run has started but not finished, so it has no accuracy yet.
          A <b>pilot</b> covers a fixed 50-question subset only and is not a full benchmark result. A dash means the value
          does not exist yet; it is never a zero.
        </p>
        {models.status === 'success' ? (
          <>
            <GgufTable list={models.data} />
            <ul className="list-disc pl-5 text-xs text-slate-600">
              {models.data.models.map((m) => (
                <li key={m.name}>
                  <span className="font-mono">{m.name}</span>: {m.benchmark.note}
                </li>
              ))}
            </ul>
          </>
        ) : models.status === 'error' ? (
          <ErrorMessage failure={models.error} />
        ) : (
          <Spinner label="Loading benchmark results…" />
        )}
      </section>

      <section aria-labelledby="hf-h" className="space-y-2">
        <h2 id="hf-h" className="text-base font-semibold">
          Hugging Face reference results (training-time evaluation)
        </h2>
        <p className="text-xs text-slate-600">
          From the committed result files {Object.keys(files).map((f, i) => (
            <span key={f}>
              {i > 0 && ' and '}
              <span className="font-mono">{f}</span>
            </span>
          ))}
          : the same 1,034 test questions, run with Hugging Face Transformers in SQL-3 and SQL-4. These are not GGUF
          measurements and are not timed on this laptop. {ref.notes.join(' ')}
        </p>
        <div className="overflow-auto rounded border border-slate-200 bg-white">
          <table aria-label="Hugging Face reference" className="min-w-full text-xs">
            <thead className="bg-slate-100">
              <tr>
                <Th>System</Th>
                <Th>Questions</Th>
                <Th>EX</Th>
                <Th>EX 95% CI</Th>
                <Th>EM</Th>
                <Th>Valid SQL</Th>
                <Th>Execution errors</Th>
                {DIFFICULTIES.map((d) => (
                  <Th key={d}>EX {d}</Th>
                ))}
                <Th>Served here?</Th>
              </tr>
            </thead>
            <tbody>
              {ref.runs.map((r) => (
                <tr key={r.run} className="border-t border-slate-100" title={r.model}>
                  <Td wrap>
                    {systemLabel(r.run)} <span className="block font-mono whitespace-nowrap text-slate-500">({r.run})</span>
                  </Td>
                  <Td mono>{r.n}</Td>
                  <Td mono>{pct(r.ex)}</Td>
                  <Td mono>{ci(r.ex_ci95)}</Td>
                  <Td mono>{pct(r.em)}</Td>
                  <Td mono>{pct(r.valid_sql_rate)}</Td>
                  <Td mono>{pct(r.execution_error_rate)}</Td>
                  {DIFFICULTIES.map((d) => {
                    const x = r.by_difficulty[d]
                    return (
                      <Td key={d} mono>
                        {x ? `${pct(x.ex)} (n=${x.n})` : DASH}
                      </Td>
                    )
                  })}
                  <Td wrap>{isGrpo(r.run) ? 'No: trained, not served (GGUF not built)' : 'As GGUF, see above'}</Td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h3 className="pt-2 text-sm font-semibold">Paired comparisons (same questions, B minus A)</h3>
        <div className="overflow-auto rounded border border-slate-200 bg-white">
          <table aria-label="Paired comparisons" className="min-w-full text-xs">
            <thead className="bg-slate-100">
              <tr>
                <Th>A</Th>
                <Th>B</Th>
                <Th>EX difference</Th>
                <Th>95% CI</Th>
                <Th>McNemar p</Th>
                <Th>Significant (Holm)</Th>
              </tr>
            </thead>
            <tbody>
              {ref.pairs.map((p) => (
                <tr key={`${p.a}|${p.b}`} className="border-t border-slate-100">
                  <Td>{systemLabel(p.a)}</Td>
                  <Td>{systemLabel(p.b)}</Td>
                  <Td mono>{`${p.ex_diff >= 0 ? '+' : ''}${(p.ex_diff * 100).toFixed(1)} pts`}</Td>
                  <Td mono>
                    {p.ci95[0] !== undefined && p.ci95[1] !== undefined
                      ? `${(p.ci95[0] * 100).toFixed(1)} to ${(p.ci95[1] * 100).toFixed(1)} pts`
                      : DASH}
                  </Td>
                  <Td mono>{p.mcnemar_p < 0.001 ? p.mcnemar_p.toExponential(1) : p.mcnemar_p.toFixed(3)}</Td>
                  <Td>{p.holm_significant ? 'yes' : 'no'}</Td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
