import type { ExecuteResponse } from '../api/types'
import { ms } from '../format'

export const ROW_CAP = 1000 // configs/sql5_api.yaml row_cap

function Cell({ value }: { value: unknown }) {
  if (value === null || value === undefined) return <span className="text-slate-400 italic">NULL</span>
  if (typeof value === 'object') return <>{JSON.stringify(value)}</>
  return <>{String(value)}</>
}

export function ResultTable({ result }: { result: ExecuteResponse }) {
  const n = result.rows.length
  return (
    <section aria-label="Query result" className="space-y-2">
      <p className="text-xs text-slate-600">
        {result.row_count.toLocaleString('en-US')} {result.row_count === 1 ? 'row' : 'rows'} · executed in {ms(result.elapsed_ms)} on the server
      </p>
      {result.truncated && (
        <p role="note" className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          Result truncated: showing only the first {n.toLocaleString('en-US')} rows. The server stops at its row cap of{' '}
          {ROW_CAP.toLocaleString('en-US')} rows, so the full result is larger.
        </p>
      )}
      {n === 0 ? (
        <p className="text-sm text-slate-500">The query returned no rows.</p>
      ) : (
        <div className="max-h-96 overflow-auto rounded border border-slate-200 bg-white">
          <table className="min-w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-100">
              <tr>
                {result.columns.map((c, i) => (
                  <th key={`${c}-${i}`} scope="col" className="px-2 py-1 font-mono font-semibold">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.rows.map((row, r) => (
                <tr key={r} className="border-t border-slate-100">
                  {row.map((v, c) => (
                    <td key={c} className="px-2 py-1 font-mono">
                      <Cell value={v} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
