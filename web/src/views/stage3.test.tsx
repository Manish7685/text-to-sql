import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { ModelList } from '../api/types'
import * as fx from '../test/fixtures'
import { QueryHarness } from '../test/harness'
import { mockApi } from '../test/mockApi'
import type { MockResponse } from '../test/mockApi'

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function setup(generate: MockResponse | (() => MockResponse) = { body: fx.generateOk }, models: ModelList = fx.models) {
  return mockApi({
    'GET /v1/databases': { body: fx.databases },
    'GET /v1/databases/*': { body: fx.schemaConcertSinger },
    'GET /v1/models': { body: models },
    'POST /v1/generate': generate,
  })
}

async function chooseDb(name = 'concert_singer') {
  await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Database' }), name)
}

async function ask(q = 'How many singers do we have?') {
  await userEvent.type(screen.getByRole('textbox', { name: 'Question' }), q)
  await userEvent.click(screen.getByRole('button', { name: 'Generate SQL' }))
}

describe('UsageHint', () => {
  it('explains the four steps with the real button names', async () => {
    setup()
    render(<QueryHarness />)
    const hint = await screen.findByRole('region', { name: 'How to use' })
    expect(within(hint).getAllByRole('listitem')).toHaveLength(4)
    expect(within(hint).getByText('Generate SQL')).toBeInTheDocument()
    expect(within(hint).getByText('Execute SQL')).toBeInTheDocument()
    expect(hint).toHaveTextContent('read-only')
    expect(screen.getByRole('button', { name: 'Generate SQL' })).toBeInTheDocument()
  })
})

describe('ModelSelector', () => {
  it('preselects the server default and explains that it must be loaded', async () => {
    setup()
    render(<QueryHarness />)
    const select = await screen.findByRole('combobox', { name: 'Model' })
    expect(select).toHaveValue('base_q8_0')
    expect(screen.getByTestId('load-note')).toHaveTextContent('This model is not loaded yet')
  })

  it('offers only listed models, labels partial/pilot runs honestly, and shows GRPO disabled', async () => {
    const models = { ...fx.models, models: fx.models.models.map((m) => (m.name === 'base_f16' ? { ...m, available: false } : m)) }
    setup(undefined, models)
    render(<QueryHarness />)
    const select = await screen.findByRole('combobox', { name: 'Model' })
    const options = within(select).getAllByRole('option')
    expect(options).toHaveLength(7) // 6 GGUFs + GRPO placeholder
    const grpo = within(select).getByRole('option', { name: 'GRPO: Trained, not served (GGUF not built)' })
    expect(grpo).toBeDisabled()
    expect(within(select).getByRole('option', { name: /base_f16.*not available/ })).toBeDisabled()
    expect(within(select).getByRole('option', { name: /sft_q4_k_m.*partial benchmark \(68\/1034\), no full-run metrics yet/ })).toBeEnabled()
    expect(within(select).getByRole('option', { name: /sft_q8_0.*pilot only \(50 q\): EX 72\.0%/ })).toBeEnabled()
    expect(within(select).getByRole('option', { name: /\(base_q8_0\), default: full benchmark \(1034 q\): EX 63\.1%/ })).toBeEnabled()
  })

  it('does not show the load note for the loaded model', async () => {
    setup(undefined, { ...fx.models, loaded_model: 'base_q8_0' })
    render(<QueryHarness />)
    await screen.findByRole('combobox', { name: 'Model' })
    expect(screen.queryByTestId('load-note')).not.toBeInTheDocument()
  })

  it('falls back to the first available model when the default is unavailable', async () => {
    const models = { ...fx.models, models: fx.models.models.map((m) => (m.name === 'base_q8_0' ? { ...m, available: false } : m)) }
    setup(undefined, models)
    render(<QueryHarness />)
    expect(await screen.findByRole('combobox', { name: 'Model' })).toHaveValue('base_q4_k_m')
  })
})

describe('QuestionForm', () => {
  it('counts characters and caps input at 1,000', async () => {
    setup()
    render(<QueryHarness />)
    const box = await screen.findByRole('textbox', { name: 'Question' })
    expect(box).toHaveAttribute('maxlength', '1000')
    await userEvent.type(box, 'abc')
    expect(screen.getByText('3 / 1,000 characters')).toBeInTheDocument()
  })

  it('needs a database before generating', async () => {
    setup()
    render(<QueryHarness />)
    await screen.findByRole('combobox', { name: 'Model' })
    expect(screen.getByRole('button', { name: 'Generate SQL' })).toBeDisabled()
    expect(screen.getByText('Choose a database first.')).toBeInTheDocument()
  })

  it('rejects a blank question without calling the API', async () => {
    const m = setup()
    render(<QueryHarness />)
    await chooseDb()
    await ask('   ')
    expect(screen.getByRole('alert')).toHaveTextContent('Enter a question first.')
    expect(m.calls.some((c) => c.method === 'POST')).toBe(false)
  })
})

describe('generation', () => {
  it('sends the selected db_id, model and question, then shows the exact SQL and server timing', async () => {
    const onChanged = vi.fn()
    const m = setup()
    render(<QueryHarness onChanged={onChanged} />)
    await chooseDb()
    await ask()
    expect(await screen.findByTestId('sql')).toBeInTheDocument()
    const post = m.calls.find((c) => c.method === 'POST')
    expect(post?.body).toEqual({ question: 'How many singers do we have?', db_id: 'concert_singer', model: 'base_q8_0' })
    expect(post?.body).not.toHaveProperty('schema_ddl')
    expect(screen.getByTestId('sql').textContent).toBe(fx.generateOk.sql)
    expect(screen.getByTestId('sql').querySelector('.hljs-keyword')).not.toBeNull() // highlighted
    const timing = screen.getByLabelText('Server timing')
    expect(timing).toHaveTextContent('Latency 5.20 s (measured on the server)')
    expect(timing).toHaveTextContent('model load (this request): 22.40 s')
    expect(timing).toHaveTextContent('time to first token: 3.90 s')
    expect(timing).toHaveTextContent('decode speed: 13.7 tok/s')
    expect(timing).toHaveTextContent('generated tokens: 11')
    expect(onChanged).toHaveBeenCalledTimes(1)
  })

  it('keeps SQL characters exactly as returned (no reformatting or HTML interpretation)', async () => {
    const sql = "SELECT name FROM singer WHERE name <> '<b>x</b>'  AND age>30"
    setup({ body: { ...fx.generateOk, sql } })
    render(<QueryHarness />)
    await chooseDb()
    await ask()
    expect((await screen.findByTestId('sql')).textContent).toBe(sql)
    expect(screen.getByTestId('sql').querySelector('b')).toBeNull()
  })

  it('copies the SQL to the clipboard', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    setup()
    render(<QueryHarness />)
    await chooseDb()
    await ask()
    await screen.findByTestId('sql')
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    fireEvent.click(screen.getByRole('button', { name: 'Copy' }))
    expect(await screen.findByRole('button', { name: 'Copied' })).toBeInTheDocument()
    expect(writeText).toHaveBeenCalledWith(fx.generateOk.sql)
  })

  it('reports a failed copy', async () => {
    setup()
    render(<QueryHarness />)
    await chooseDb()
    await ask()
    await screen.findByTestId('sql')
    Object.defineProperty(navigator, 'clipboard', { value: { writeText: vi.fn().mockRejectedValue(new Error('no')) }, configurable: true })
    fireEvent.click(screen.getByRole('button', { name: 'Copy' }))
    expect(await screen.findByRole('button', { name: 'Copy failed' })).toBeInTheDocument()
  })

  it('notes when the output had extra text around the SQL block', async () => {
    setup({ body: { ...fx.generateOk, format_ok: false } })
    render(<QueryHarness />)
    await chooseDb()
    await ask()
    expect(await screen.findByText(/extra text or more than one/)).toBeInTheDocument()
  })

  it('shows the raw output for no_sql (HTTP 200) and leaves out timings the server did not report', async () => {
    setup({ body: fx.generateNoSql })
    render(<QueryHarness />)
    await chooseDb()
    await ask()
    expect(await screen.findByText(/did not produce a SQL query/)).toBeInTheDocument()
    expect(screen.getByTestId('raw-output')).toHaveTextContent(fx.generateNoSql.raw_output)
    expect(screen.queryByTestId('sql')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Server timing')).not.toHaveTextContent('model load')
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('shows a "still working" note after about 5 s, with no invented progress', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const m = setup({ body: fx.generateOk, deferred: true })
    render(<QueryHarness />)
    await chooseDb()
    await ask()
    expect(screen.getByText('Loading the model and generating SQL…')).toBeInTheDocument()
    expect(screen.queryByTestId('progress-note')).not.toBeInTheDocument()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000)
    })
    const note = screen.getByTestId('progress-note')
    expect(note).toHaveTextContent('cannot be cancelled on the server')
    expect(note.textContent).not.toMatch(/\d+%/)
    expect(screen.getByRole('combobox', { name: 'Database' })).toBeDisabled()
    expect(screen.getByRole('combobox', { name: 'Model' })).toBeDisabled()
    await act(async () => m.release())
    expect(await screen.findByTestId('sql')).toBeInTheDocument()
  })

  it('clears the answer when the model or the database changes', async () => {
    setup()
    render(<QueryHarness />)
    await chooseDb()
    await ask()
    await screen.findByTestId('sql')
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Model' }), 'base_q4_k_m')
    expect(screen.queryByTestId('sql')).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Generate SQL' }))
    await screen.findByTestId('sql')
    await chooseDb('car_1')
    expect(screen.queryByTestId('sql')).not.toBeInTheDocument()
  })

  it.each([
    [503, 'busy', /busy with another request/],
    [503, 'model_unavailable', /GGUF file is not available/],
    [504, 'generation_timeout', /longer than the server's time limit/],
    [422, 'prompt_too_long', /too long for the model's context window/],
    [500, 'generation_failed', /failed to produce an answer/],
  ])('shows a specific message for HTTP %i %s', async (status, code, re) => {
    setup({ status, body: { error: { code, message: 'server text', request_id: '1234567890' } } })
    render(<QueryHarness />)
    await chooseDb()
    await ask()
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(re)
    expect(alert).toHaveTextContent('Request ID: 12345678')
  })

  it('names the free RAM the selected model needs on insufficient_memory', async () => {
    setup({ status: 503, body: { error: { code: 'insufficient_memory', message: 'x', request_id: null } } })
    render(<QueryHarness />)
    await chooseDb()
    await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Model' }), 'base_f16')
    await ask()
    expect(await screen.findByRole('alert')).toHaveTextContent('it needs at least 4.5 GiB free')
  })

  it('never sends the GRPO placeholder', async () => {
    const m = setup()
    render(<QueryHarness />)
    const select = await screen.findByRole('combobox', { name: 'Model' })
    fireEvent.change(select, { target: { value: '__grpo_not_served__' } })
    expect(select).toHaveValue('base_q8_0')
    await chooseDb()
    await ask()
    await screen.findByTestId('sql')
    expect(m.calls.find((c) => c.method === 'POST')?.body).toMatchObject({ model: 'base_q8_0' })
  })
})
