import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { GenerateResponse } from '../api/types'
import { useDatabases } from '../hooks/useDatabases'
import { useModels } from '../hooks/useModels'
import * as fx from '../test/fixtures'
import { mockApi } from '../test/mockApi'
import type { MockResponse } from '../test/mockApi'
import { CompareView } from './CompareView'

afterEach(() => vi.unstubAllGlobals())

function Harness({ onChanged = () => {} }: { onChanged?: () => void }) {
  const dbs = useDatabases()
  const models = useModels()
  return <CompareView databases={dbs.state} reloadDatabases={dbs.reload} models={models.state} onServerStateChanged={onChanged} />
}

const answer = (model: string, sql: string): GenerateResponse => ({ ...fx.generateOk, model, sql, request_id: `rid-${model}` })

function setup(generate: (body: { model: string }) => MockResponse, execute: MockResponse = { body: fx.executeCount }) {
  return mockApi({
    'GET /v1/databases': { body: fx.databases },
    'GET /v1/models': { body: fx.models },
    'POST /v1/generate': (init) => generate(JSON.parse(String(init.body)) as { model: string }),
    'POST /v1/execute': execute,
  })
}

async function compare() {
  await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Database' }), 'concert_singer')
  await userEvent.type(screen.getByRole('textbox', { name: 'Question' }), 'How many singers?')
  await userEvent.click(screen.getByRole('button', { name: 'Compare models' }))
}

describe('CompareView', () => {
  it('preselects two different available models and offers no GRPO inference', async () => {
    setup(() => ({ body: fx.generateOk }))
    render(<Harness />)
    const a = await screen.findByRole('combobox', { name: 'Model A' })
    const b = screen.getByRole('combobox', { name: 'Model B' })
    expect(a).toHaveValue('base_q8_0')
    expect(b).toHaveValue('base_q4_k_m')
    expect(within(a).getByRole('option', { name: /base_q4_k_m/ })).toBeDisabled() // taken by B
    expect(within(b).getByRole('option', { name: /GRPO: Trained, not served/ })).toBeDisabled()
  })

  it('runs model A, then model B only after A has finished, and shows both side by side', async () => {
    const order: string[] = []
    const m = setup((body) => {
      order.push(body.model)
      return { body: answer(body.model, `SELECT ${body.model}`), deferred: true }
    })
    const onChanged = vi.fn()
    render(<Harness onChanged={onChanged} />)
    await compare()
    expect(order).toEqual(['base_q8_0']) // B has not started
    expect(screen.getByText('Waiting for model A to finish…')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Compare models' })).toBeDisabled()
    await act(async () => m.release())
    await within(screen.getByRole('region', { name: 'Model A' })).findByTestId('sql')
    expect(order).toEqual(['base_q8_0', 'base_q4_k_m'])
    expect(screen.queryByText('Waiting for model A to finish…')).not.toBeInTheDocument()
    await act(async () => m.release())
    const sideB = screen.getByRole('region', { name: 'Model B' })
    expect((await within(sideB).findByTestId('sql')).textContent).toBe('SELECT base_q4_k_m')
    expect(within(screen.getByRole('region', { name: 'Model A' })).getByTestId('sql').textContent).toBe('SELECT base_q8_0')
    expect(onChanged).toHaveBeenCalledTimes(1)
  })

  it('gives each side its own Execute and result table, using that side’s SQL', async () => {
    const m = setup((body) => ({ body: answer(body.model, `SELECT '${body.model}'`) }))
    render(<Harness />)
    await compare()
    const sideB = screen.getByRole('region', { name: 'Model B' })
    await within(sideB).findByTestId('sql')
    await userEvent.click(within(sideB).getByRole('button', { name: 'Execute SQL' }))
    expect(await within(sideB).findByRole('table')).toBeInTheDocument()
    expect(within(screen.getByRole('region', { name: 'Model A' })).queryByRole('table')).not.toBeInTheDocument()
    expect(m.calls.find((c) => c.url.endsWith('/v1/execute'))?.body).toEqual({ sql: "SELECT 'base_q4_k_m'", db_id: 'concert_singer' })
  })

  it('shows insufficient-memory and busy errors on the side that failed, and still runs the other', async () => {
    setup((body) =>
      body.model === 'base_f16'
        ? { status: 503, body: { error: { code: 'insufficient_memory', message: 'x', request_id: 'r' } } }
        : { status: 503, body: { error: { code: 'busy', message: 'x', request_id: 'r' } } },
    )
    render(<Harness />)
    await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Model A' }), 'base_f16')
    await compare()
    const sideA = screen.getByRole('region', { name: 'Model A' })
    const sideB = screen.getByRole('region', { name: 'Model B' })
    expect(await within(sideA).findByRole('alert')).toHaveTextContent('it needs at least 4.5 GiB free')
    expect(await within(sideB).findByRole('alert')).toHaveTextContent('busy with another request')
  })

  it('needs a database and clears both answers when the database changes', async () => {
    setup((body) => ({ body: answer(body.model, 'SELECT 1') }))
    render(<Harness />)
    await screen.findByRole('combobox', { name: 'Model A' })
    expect(screen.getByRole('button', { name: 'Compare models' })).toBeDisabled()
    await compare()
    await within(screen.getByRole('region', { name: 'Model B' })).findByTestId('sql')
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Database' }), 'car_1')
    expect(screen.queryByTestId('sql')).not.toBeInTheDocument()
  })
})
