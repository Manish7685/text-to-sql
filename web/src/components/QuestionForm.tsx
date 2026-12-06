import { useState } from 'react'
import { MAX_QUESTION_CHARS } from '../api/types'

interface Props {
  value: string
  onChange: (q: string) => void
  onSubmit: (q: string) => void
  disabled?: boolean
  /** Why Generate is unavailable (e.g. no database chosen); null when it can run. */
  blockedReason?: string | null
  submitLabel?: string
}

export function QuestionForm({ value, onChange, onSubmit, disabled = false, blockedReason = null, submitLabel = 'Generate SQL' }: Props) {
  const [blankError, setBlankError] = useState(false)
  return (
    <form
      className="space-y-1"
      onSubmit={(e) => {
        e.preventDefault()
        if (!value.trim()) {
          setBlankError(true)
          return
        }
        setBlankError(false)
        onSubmit(value.trim())
      }}
    >
      <label className="block text-sm font-medium">
        Question
        <textarea
          className="mt-1 block w-full rounded border border-slate-300 bg-white px-2 py-1.5 text-sm"
          rows={3}
          maxLength={MAX_QUESTION_CHARS}
          value={value}
          disabled={disabled}
          placeholder="e.g. How many singers do we have?"
          aria-invalid={blankError}
          onChange={(e) => {
            onChange(e.target.value)
            if (e.target.value.trim()) setBlankError(false)
          }}
        />
      </label>
      <div className="flex items-center justify-between gap-2 text-xs text-slate-500">
        <span aria-live="polite">
          {value.length.toLocaleString('en-US')} / {MAX_QUESTION_CHARS.toLocaleString('en-US')} characters
        </span>
        <button
          type="submit"
          disabled={disabled || blockedReason !== null}
          className="rounded bg-slate-900 px-3 py-1.5 text-sm font-medium text-white disabled:cursor-not-allowed disabled:bg-slate-400"
        >
          {submitLabel}
        </button>
      </div>
      {blankError && (
        <p role="alert" className="text-xs text-red-700">
          Enter a question first.
        </p>
      )}
      {blockedReason && !disabled && <p className="text-xs text-slate-500">{blockedReason}</p>}
    </form>
  )
}
