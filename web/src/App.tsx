import { useCallback, useEffect, useState } from 'react'
import { StatusBar } from './components/StatusBar'
import { useDatabases } from './hooks/useDatabases'
import { useModels } from './hooks/useModels'
import { useStatus } from './hooks/useStatus'
import { CompareView } from './views/CompareView'
import { MetricsView } from './views/MetricsView'
import { QueryView } from './views/QueryView'

const VIEWS = [
  { id: 'query', label: 'Query' },
  { id: 'compare', label: 'Compare models' },
  { id: 'metrics', label: 'Metrics' },
] as const
type ViewId = (typeof VIEWS)[number]['id']

function viewFromHash(): ViewId {
  const h = window.location.hash.replace(/^#\/?/, '')
  return VIEWS.find((v) => v.id === h)?.id ?? 'query'
}

export function App() {
  const status = useStatus()
  const dbs = useDatabases()
  const models = useModels()
  const [view, setView] = useState<ViewId>(viewFromHash)
  const { refresh } = status
  const { reload: reloadModels } = models
  const onServerStateChanged = useCallback(() => {
    refresh()
    reloadModels()
  }, [refresh, reloadModels])

  useEffect(() => {
    const onHash = () => setView(viewFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  return (
    <div className="min-h-screen">
      <header className="flex flex-wrap items-end gap-4 bg-slate-900 px-4 py-3 text-white">
        <div>
          <h1 className="text-lg font-semibold">Text-to-SQL demo</h1>
          <p className="text-xs text-slate-300">Qwen2.5-Coder-1.5B GGUF on CPU · Spider test databases · read-only execution</p>
        </div>
        <nav aria-label="Views" className="flex gap-1">
          {VIEWS.map((v) => (
            <a
              key={v.id}
              href={`#/${v.id}`}
              aria-current={view === v.id ? 'page' : undefined}
              className={`rounded px-3 py-1 text-sm ${view === v.id ? 'bg-white text-slate-900' : 'text-slate-200 hover:bg-slate-700'}`}
            >
              {v.label}
            </a>
          ))}
        </nav>
      </header>
      <StatusBar health={status.health} ready={status.ready} onRefresh={status.refresh} />
      <div className="mx-auto max-w-7xl p-4">
        {/* Views stay mounted so switching tabs keeps each view's question and answer. */}
        <div hidden={view !== 'query'}>
          <QueryView databases={dbs.state} reloadDatabases={dbs.reload} models={models.state} onServerStateChanged={onServerStateChanged} />
        </div>
        <div hidden={view !== 'compare'}>
          <CompareView databases={dbs.state} reloadDatabases={dbs.reload} models={models.state} onServerStateChanged={onServerStateChanged} />
        </div>
        <div hidden={view !== 'metrics'}>
          <MetricsView models={models.state} />
        </div>
      </div>
    </div>
  )
}
