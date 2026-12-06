import hljs from 'highlight.js/lib/core'
import sql from 'highlight.js/lib/languages/sql'
import 'highlight.js/styles/github.css'
import { useMemo, useState } from 'react'

hljs.registerLanguage('sql', sql)

/** The SQL exactly as the model returned it: highlighted for reading, never reformatted.
 * highlight.js escapes the text, so the rendered characters are the original ones. */
export function SqlPanel({ sql: text }: { sql: string }) {
  const html = useMemo(() => hljs.highlight(text, { language: 'sql', ignoreIllegals: true }).value, [text])
  const [copy, setCopy] = useState<'idle' | 'copied' | 'failed'>('idle')
  return (
    <div className="relative">
      <pre className="overflow-auto rounded border border-slate-200 bg-white p-3 text-sm">
        <code data-testid="sql" className="hljs language-sql" dangerouslySetInnerHTML={{ __html: html }} />
      </pre>
      <button
        type="button"
        className="absolute top-1 right-1 rounded border border-slate-300 bg-white px-2 py-0.5 text-xs hover:bg-slate-100"
        onClick={() => {
          navigator.clipboard.writeText(text).then(
            () => setCopy('copied'),
            () => setCopy('failed'),
          )
        }}
      >
        {copy === 'copied' ? 'Copied' : copy === 'failed' ? 'Copy failed' : 'Copy'}
      </button>
    </div>
  )
}
