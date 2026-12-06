import { api } from '../api/client'
import { type ApiFailure, type MessageContext, userMessage } from '../api/errors'

export function ErrorMessage({ failure, ctx = {} }: { failure: ApiFailure; ctx?: MessageContext }) {
  const m = userMessage(failure, { baseUrl: api.baseUrl, timeoutMs: api.timeoutMs, ...ctx })
  return (
    <div role="alert" className="rounded-md border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-900">
      <p className="font-medium">{m.title}</p>
      {m.detail && <p className="mt-1 font-mono text-xs break-words">{m.detail}</p>}
      {failure.requestId && (
        <p className="mt-1 text-xs text-red-700" title={failure.requestId}>
          Request ID: {failure.requestId.slice(0, 8)}
        </p>
      )}
    </div>
  )
}
