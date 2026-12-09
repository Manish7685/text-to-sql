import { useState } from 'react'
import type { DatabaseList, ModelList } from '../api/types'
import { DatabasePicker } from '../components/DatabasePicker'
import { ExecutionPanel } from '../components/ExecutionPanel'
import { GenerationResult } from '../components/GenerationResult'
import { ModelSelector } from '../components/ModelSelector'
import { QuestionForm } from '../components/QuestionForm'
import { SchemaViewer } from '../components/SchemaViewer'
import type { AsyncState } from '../hooks/useAsync'
import { useExecution } from '../hooks/useExecution'
import { useGeneration } from '../hooks/useGeneration'
import { useSchema } from '../hooks/useSchema'
import { initialModel, isServable } from '../models'

interface Props {
  databases: AsyncState<DatabaseList>
  reloadDatabases: () => void
  models: AsyncState<ModelList>
  /** Called after every generation: it may have loaded or switched the model. */
  onServerStateChanged: () => void
}

export function QueryView({ databases, reloadDatabases, models, onServerStateChanged }: Props) {
  const [dbId, setDbId] = useState<string | null>(null)
  const [chosenModel, setChosenModel] = useState<string | null>(null)
  const [question, setQuestion] = useState('')
  const schema = useSchema(dbId)
  const gen = useGeneration()
  const exec = useExecution()

  const list = models.status === 'success' ? models.data : null
  const model = chosenModel ?? (list ? initialModel(list) : null)
  const busy = gen.state.status === 'loading' || exec.state.status === 'loading'
  const modelInfo = list?.models.find((m) => m.name === model)

  const blockedReason = !dbId
    ? 'Choose a database first.'
    : !isServable(list, model)
      ? 'Choose an available model first.'
      : null

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
      <aside className="space-y-3">
        <UsageHint />
        <DatabasePicker
          databases={databases}
          value={dbId}
          disabled={busy}
          onRetry={reloadDatabases}
          onChange={(next) => {
            // A new database invalidates the SQL generated for the old one.
            setDbId(next)
            gen.clear()
            exec.clear()
          }}
        />
        <SchemaViewer schema={schema} />
      </aside>
      <main className="space-y-3">
        <ModelSelector
          models={models}
          value={model}
          disabled={busy}
          onChange={(next) => {
            setChosenModel(next)
            gen.clear()
            exec.clear()
          }}
        />
        <QuestionForm
          value={question}
          onChange={setQuestion}
          disabled={busy}
          blockedReason={blockedReason}
          onSubmit={async (q) => {
            if (!dbId || !model || !isServable(list, model)) return
            exec.clear()
            await gen.generate({ dbId, model, question: q })
            onServerStateChanged()
          }}
        />
        <GenerationResult
          state={gen.state}
          willLoadModel={!!list && !!model && list.loaded_model !== model}
          errorCtx={modelInfo ? { minFreeGib: modelInfo.min_free_gib } : {}}
        />
        <ExecutionPanel
          generation={gen.state}
          execution={exec.state}
          onExecute={(run) => {
            // Defensive: the SQL may only run on the database it was generated for.
            if (run.dbId === dbId) void exec.execute(run)
          }}
        />
      </main>
    </div>
  )
}

/** Four-step usage hint (SQL-6 step 4c). Labels match the buttons they name. */
function UsageHint() {
  return (
    <section
      aria-label="How to use"
      className="rounded border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600"
    >
      <ol className="list-decimal space-y-0.5 pl-4">
        <li>Choose a database; its tables and columns appear below.</li>
        <li>Ask a question about that database in plain English.</li>
        <li>
          Press <strong>Generate SQL</strong>. The first question loads the model, so it takes longer.
        </li>
        <li>
          Check the SQL, then press <strong>Execute SQL</strong>. Queries run read-only: they cannot change
          the database.
        </li>
      </ol>
    </section>
  )
}
