import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useDatabases } from '../hooks/useDatabases'
import { useSchema } from '../hooks/useSchema'
import { useStatus } from '../hooks/useStatus'
import * as fx from '../test/fixtures'
import { mockApi } from '../test/mockApi'
import { DatabasePicker } from './DatabasePicker'
import { SchemaViewer } from './SchemaViewer'
import { StatusBar } from './StatusBar'

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function StatusHarness() {
  const s = useStatus()
  return <StatusBar health={s.health} ready={s.ready} onRefresh={s.refresh} />
}

describe('StatusBar', () => {
  it('shows liveness and readiness separately, with the loaded model', async () => {
    mockApi({ 'GET /v1/health': { body: fx.health }, 'GET /v1/ready': { body: { ...fx.ready, loaded_model: 'base_q8_0' } } })
    render(<StatusHarness />)
    expect(await screen.findByText('up (v1)')).toBeInTheDocument()
    expect(await screen.findByText('ready')).toBeInTheDocument()
    expect(screen.getByText('base_q8_0')).toBeInTheDocument()
  })

  it('treats /ready 503 as "not ready" with the server reasons, not as an error', async () => {
    mockApi({ 'GET /v1/health': { body: fx.health }, 'GET /v1/ready': { status: 503, body: fx.readyNotReady } })
    render(<StatusHarness />)
    expect(await screen.findByText('not ready')).toBeInTheDocument()
    const reasons = screen.getByRole('list', { name: 'Readiness problems' })
    expect(within(reasons).getByText('default model base_q8_0 GGUF not available')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('shows busy and "no model loaded" states from /ready', async () => {
    mockApi({ 'GET /v1/health': { body: fx.health }, 'GET /v1/ready': { body: { ...fx.ready, busy: true } } })
    render(<StatusHarness />)
    expect(await screen.findByText(/busy: a request is using the model/)).toBeInTheDocument()
    expect(screen.getByText('none (loads on the first request)')).toBeInTheDocument()
  })

  it('shows "unreachable" and a specific message when the API is down', async () => {
    mockApi({ 'GET /v1/health': { networkError: true }, 'GET /v1/ready': { networkError: true } })
    render(<StatusHarness />)
    expect(await screen.findByText('unreachable')).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('Cannot reach the API at http://127.0.0.1:8000')
    expect(screen.getByText('unknown')).toBeInTheDocument()
  })

  it('refreshes on demand and every 30 s', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const m = mockApi({ 'GET /v1/health': { body: fx.health }, 'GET /v1/ready': { body: fx.ready } })
    render(<StatusHarness />)
    await screen.findByText('ready')
    const healthCalls = () => m.calls.filter((c) => c.url.endsWith('/v1/health')).length
    expect(healthCalls()).toBe(1)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000)
    })
    expect(healthCalls()).toBe(2)
    await userEvent.click(screen.getByRole('button', { name: 'Refresh status' }))
    expect(healthCalls()).toBe(3)
  })
})

function DbHarness() {
  const dbs = useDatabases()
  const [db, setDb] = useState<string | null>(null)
  const schema = useSchema(db)
  return (
    <>
      <DatabasePicker databases={dbs.state} value={db} onChange={setDb} onRetry={dbs.reload} />
      <SchemaViewer schema={schema} />
    </>
  )
}

describe('DatabasePicker and SchemaViewer', () => {
  it('lists the real databases and loads the selected schema', async () => {
    mockApi({ 'GET /v1/databases': { body: fx.databases }, 'GET /v1/databases/concert_singer/schema': { body: fx.schemaConcertSinger } })
    render(<DbHarness />)
    const select = await screen.findByRole('combobox', { name: 'Database' })
    expect(within(select).getAllByRole('option')).toHaveLength(21) // placeholder + 20
    expect(screen.getByText('Pick a database to see its tables.')).toBeInTheDocument()
    await userEvent.selectOptions(select, 'concert_singer')
    expect(await screen.findByRole('region', { name: 'Schema of concert_singer' })).toBeInTheDocument()
    expect(screen.getByText('4 tables in')).toBeInTheDocument()
    expect(screen.getAllByTitle('Primary key').length).toBeGreaterThan(0)
    const fks = screen.getByRole('list', { name: 'Foreign keys of singer_in_concert' })
    expect(within(fks).getByText('FK Singer_ID → singer.Singer_ID')).toBeInTheDocument()
    expect(within(fks).getByText('FK concert_ID → concert.concert_ID')).toBeInTheDocument()
  })

  it('shows the exact DDL behind a toggle', async () => {
    mockApi({ 'GET /v1/databases': { body: fx.databases }, 'GET /v1/databases/concert_singer/schema': { body: fx.schemaConcertSinger } })
    render(<DbHarness />)
    await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Database' }), 'concert_singer')
    const toggle = await screen.findByRole('button', { name: 'Show DDL' })
    expect(screen.queryByTestId('ddl')).not.toBeInTheDocument()
    await userEvent.click(toggle)
    expect(screen.getByTestId('ddl').textContent).toBe(fx.schemaConcertSinger.ddl)
    await userEvent.click(screen.getByRole('button', { name: 'Hide DDL' }))
    expect(screen.queryByTestId('ddl')).not.toBeInTheDocument()
  })

  it('caches schemas per database', async () => {
    const m = mockApi({
      'GET /v1/databases': { body: fx.databases },
      'GET /v1/databases/*': (_i, url) => ({ body: { ...fx.schemaConcertSinger, db_id: url.split('/').at(-2) } }),
    })
    render(<DbHarness />)
    const select = await screen.findByRole('combobox', { name: 'Database' })
    await userEvent.selectOptions(select, 'concert_singer')
    await screen.findByRole('region', { name: 'Schema of concert_singer' })
    await userEvent.selectOptions(select, 'car_1')
    await screen.findByRole('region', { name: 'Schema of car_1' })
    await userEvent.selectOptions(select, 'concert_singer')
    await screen.findByRole('region', { name: 'Schema of concert_singer' })
    expect(m.calls.filter((c) => c.url.includes('/schema'))).toHaveLength(2)
  })

  it('never lets a slow old schema response overwrite the newly selected one', async () => {
    const m = mockApi({
      'GET /v1/databases': { body: fx.databases },
      'GET /v1/databases/concert_singer/schema': { body: fx.schemaConcertSinger, deferred: true },
      'GET /v1/databases/car_1/schema': { body: { ...fx.schemaConcertSinger, db_id: 'car_1' } },
    })
    render(<DbHarness />)
    const select = await screen.findByRole('combobox', { name: 'Database' })
    await userEvent.selectOptions(select, 'concert_singer') // held back
    await userEvent.selectOptions(select, 'car_1')
    await screen.findByRole('region', { name: 'Schema of car_1' })
    await act(async () => m.release()) // the old concert_singer response arrives late
    expect(screen.getByRole('region', { name: 'Schema of car_1' })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Schema of concert_singer' })).not.toBeInTheDocument()
  })

  it('shows a specific error and a retry when the database list fails', async () => {
    const m = mockApi({ 'GET /v1/databases': { status: 500, body: { error: { code: 'internal_error', message: 'x', request_id: 'abcdef1234' } } } })
    render(<DbHarness />)
    expect(await screen.findByRole('alert')).toHaveTextContent('The server hit an unexpected error.')
    expect(screen.getByRole('alert')).toHaveTextContent('Request ID: abcdef12')
    m.set('GET /v1/databases', { body: fx.databases })
    await userEvent.click(screen.getByRole('button', { name: 'Retry loading databases' }))
    expect(await screen.findByRole('combobox', { name: 'Database' })).toBeInTheDocument()
  })

  it('shows a specific error when a schema cannot be loaded', async () => {
    mockApi({ 'GET /v1/databases': { body: fx.databases }, 'GET /v1/databases/*': { status: 404, body: fx.errUnknownDatabase } })
    render(<DbHarness />)
    await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Database' }), 'car_1')
    expect(await screen.findByRole('alert')).toHaveTextContent('The server does not have this database.')
  })
})
