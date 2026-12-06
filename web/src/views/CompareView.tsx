import { useState } from 'react'
import type { DatabaseList, ModelList } from '../api/types'
import { DatabasePicker } from '../components/DatabasePicker'
import { ExecutionPanel } from '../components/ExecutionPanel'
import { GenerationResult } from '../components/GenerationResult'
import { ModelSelector } from '../components/ModelSelector'
import { QuestionForm } from '../components/QuestionForm'
import type { AsyncState } from '../hooks/useAsync'
import { useExecution } from '../hooks/useExecution'
import { useGeneration } from '../hooks/useGeneration'
import { initialModel, isServable, modelLabel } from '../models'

interface Props {
  databases: AsyncState<DatabaseList>
  reloadDatabases: () => void
  models: AsyncState<ModelList>
  onServerStateChanged: () => void
}

function otherModel(list: ModelList, not: string | null): string | null {
  return list.models.find((m) => m.available && m.name !== not)?.name ?? null
}

/**
 * Side-by-side comparison of two models on one question. The server holds one model in memory
 * and runs one request at a time, so the two generations run strictly one after the other:
 * model B starts only after model A's request has finished (each switch reloads a model).
 */
export function CompareView({ databases, reloadDatabases, models, onServerStateChanged }: Props) {
  const [dbId, setDbId] = useState<string | null>(null)
  const [pickA, setPickA] = useState<string | null>(null)
  const [pickB, setPickB] = useState<string | null>(null)
  const [question, setQuestion] = useState('')
  const [phase, setPhase] = useState<'idle' | 'a' | 'b'>('idle')
  const genA = useGeneration()
  const genB = useGeneration()
  const execA = useExecution()
  const execB = useExecution()

  const list = models.status === 'success' ? models.data : null
  const modelA = pickA ?? (list ? initialModel(list) : null)
  const modelB = pickB ?? (list ? otherModel(list, modelA) : null)
  const busy = phase !== 'idle' || execA.state.status === 'loading' || execB.state.status === 'loading'

  const clearAll = () => {
    genA.clear()
    genB.clear()
    execA.clear()
    execB.clear()
  }

  const blockedReason = !dbId
    ? 'Choose a database first.'
    : !isServable(list, modelA) || !isServable(list, modelB)
      ? 'Choose two available models.'
      : modelA === modelB
        ? 'Choose two different models.'
        : null

  const info = (name: string | null) => list?.models.find((m) => m.name === name)

  const side = (
    key: 'A' | 'B',
    name: string | null,
    gen: ReturnType<typeof useGeneration>,
    exec: ReturnType<typeof useExecution>,
    waiting: boolean,
  ) => {
    const m = info(name)
    return (
      <section aria-label={`Model ${key}`} className="min-w-0 space-y-2 rounded border border-slate-200 bg-white p-3">
        <h2 className="text-sm font-semibold">
          Model {key}: {m ? `${modelLabel(m)} (${m.name})` : 'none'}
        </h2>
        {waiting && <p className="text-sm text-slate-500">Waiting for model A to finish…</p>}
        <GenerationResult
          state={gen.state}
          // B always loads: model A has just been loaded in its place.
          willLoadModel={key === 'B' || (!!list && !!name && list.loaded_model !== name)}
          errorCtx={m ? { minFreeGib: m.min_free_gib } : {}}
        />
        <ExecutionPanel
          generation={gen.state}
          execution={exec.state}
          disabled={busy}
          onExecute={(run) => {
            if (run.dbId === dbId) void exec.execute(run)
          }}
        />
      </section>
    )
  }

  return (
    <div className="space-y-4">
      <p className="rounded border border-sky-200 bg-sky-50 px-3 py-2 text-xs text-sky-900">
        The server keeps one model in memory and answers one request at a time, so model A runs first and model B only
        after it finishes. Switching models unloads one and loads the other, which adds tens of seconds per side (longer
        for F16, which also needs at least 4.5 GiB of free RAM).
      </p>
      <div className="grid gap-3 md:grid-cols-3">
        <DatabasePicker
          databases={databases}
          value={dbId}
          disabled={busy}
          onRetry={reloadDatabases}
          onChange={(next) => {
            setDbId(next)
            clearAll()
          }}
        />
        <ModelSelector
          label="Model A"
          models={models}
          value={modelA}
          disabled={busy}
          exclude={modelB ? [modelB] : []}
          onChange={(next) => {
            setPickA(next)
            clearAll()
          }}
        />
        <ModelSelector
          label="Model B"
          models={models}
          value={modelB}
          disabled={busy}
          exclude={modelA ? [modelA] : []}
          onChange={(next) => {
            setPickB(next)
            clearAll()
          }}
        />
      </div>
      <QuestionForm
        value={question}
        onChange={setQuestion}
        disabled={busy}
        blockedReason={blockedReason}
        submitLabel="Compare models"
        onSubmit={async (q) => {
          if (!dbId || !modelA || !modelB || modelA === modelB) return
          if (!isServable(list, modelA) || !isServable(list, modelB)) return
          clearAll()
          setPhase('a')
          await genA.generate({ dbId, model: modelA, question: q })
          setPhase('b')
          await genB.generate({ dbId, model: modelB, question: q })
          setPhase('idle')
          onServerStateChanged()
        }}
      />
      <div className="grid gap-3 md:grid-cols-2">
        {side('A', modelA, genA, execA, false)}
        {side('B', modelB, genB, execB, phase === 'a')}
      </div>
    </div>
  )
}
