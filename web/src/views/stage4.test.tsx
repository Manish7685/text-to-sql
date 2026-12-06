import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { ExecuteResponse } from '../api/types'
import { ExecutionPanel } from '../components/ExecutionPanel'
import * as fx from '../test/fixtures'
import { QueryHarness } from '../test/harness'
import { mockApi } from '../test/mockApi'
import type { MockResponse } from '../test/mockApi'

afterEach(() => vi.unstubAllGlobals())

function setup(execute: MockResponse = { body: fx.executeRows }, generate: MockResponse = { body: fx.generateOk }) {
  return mockApi({
    'GET /v1/databases': { body: fx.databases },
    'GET /v1/databases/*': { body: fx.schemaConcertSinger },
    'GET /v1/models': { body: fx.models },
    'POST /v1/generate': generate,
    'POST /v1/execute': execute,
  })
}

async function generate(db = 'concert_singer') {
  await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Database' }), db)
  await userEvent.type(screen.getByRole('textbox', { name: 'Question' }), 'How many singers?')
  await userEvent.click(screen.getByRole('button', { name: 'Generate SQL' }))
  await screen.findByTestId('sql')
}

describe('execution', () => {
  it('sends the exact generated SQL and the db_id it was generated for, then shows the real rows', async () => {
    const m = setup()
    render(<QueryHarness />)
    await generate()
    await userEvent.click(screen.getByRole('button', { name: 'Execute SQL' }))
    const table = await screen.findByRole('table')
    expect(m.calls.find((c) => c.url.endsWith('/v1/execute'))?.body).toEqual({ sql: fx.generateOk.sql, db_id: 'concert_singer' })
    expect(within(table).getAllByRole('columnheader').map((h) => h.textContent)).toEqual(['Name', 'Song_release_year'])
    expect(within(table).getAllByRole('row')).toHaveLength(7) // header + 6
    expect(within(table).getByText('Joe Sharp')).toBeInTheDocument()
    expect(screen.getByText(/6 rows · executed in 3 ms on the server/)).toBeInTheDocument()
    expect(screen.queryByText(/Result truncated/)).not.toBeInTheDocument()
  })

  it('shows NULL clearly and says "1 row" for a single row', async () => {
    const result: ExecuteResponse = { ...fx.executeCount, columns: ['a', 'b'], rows: [[null, 0]], row_count: 1 }
    setup({ body: result })
    render(<QueryHarness />)
    await generate()
    await userEvent.click(screen.getByRole('button', { name: 'Execute SQL' }))
    const table = await screen.findByRole('table')
    expect(within(table).getByText('NULL')).toHaveClass('italic')
    expect(within(table).getByText('0')).toBeInTheDocument()
    expect(screen.getByText(/^1 row ·/)).toBeInTheDocument()
  })

  it('shows a truncation notice at the 1,000-row cap', async () => {
    const rows = Array.from({ length: 1000 }, (_, i) => [i])
    setup({ body: { ...fx.executeCount, columns: ['id'], rows, row_count: 1000, truncated: true } })
    render(<QueryHarness />)
    await generate()
    await userEvent.click(screen.getByRole('button', { name: 'Execute SQL' }))
    expect(await screen.findByRole('note')).toHaveTextContent(
      'Result truncated: showing only the first 1,000 rows. The server stops at its row cap of 1,000 rows',
    )
  })

  it('says when a query returns no rows', async () => {
    setup({ body: { ...fx.executeCount, rows: [], row_count: 0 } })
    render(<QueryHarness />)
    await generate()
    await userEvent.click(screen.getByRole('button', { name: 'Execute SQL' }))
    expect(await screen.findByText('The query returned no rows.')).toBeInTheDocument()
  })

  it('offers no Execute button when the model returned no SQL', async () => {
    setup(undefined, { body: fx.generateNoSql })
    render(<QueryHarness />)
    await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Database' }), 'concert_singer')
    await userEvent.type(screen.getByRole('textbox', { name: 'Question' }), 'q')
    await userEvent.click(screen.getByRole('button', { name: 'Generate SQL' }))
    await screen.findByTestId('raw-output')
    expect(screen.queryByRole('button', { name: 'Execute SQL' })).not.toBeInTheDocument()
  })

  it('clears the SQL and the results when the database changes', async () => {
    setup()
    render(<QueryHarness />)
    await generate()
    await userEvent.click(screen.getByRole('button', { name: 'Execute SQL' }))
    await screen.findByRole('table')
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Database' }), 'car_1')
    expect(screen.queryByTestId('sql')).not.toBeInTheDocument()
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Execute SQL' })).not.toBeInTheDocument()
  })

  it('clears old results when a new question is generated', async () => {
    setup()
    render(<QueryHarness />)
    await generate()
    await userEvent.click(screen.getByRole('button', { name: 'Execute SQL' }))
    await screen.findByRole('table')
    await userEvent.click(screen.getByRole('button', { name: 'Generate SQL' }))
    await screen.findByTestId('sql')
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
  })

  it('locks the database and model pickers while a query runs', async () => {
    const m = setup({ body: fx.executeRows, deferred: true })
    render(<QueryHarness />)
    await generate()
    await userEvent.click(screen.getByRole('button', { name: 'Execute SQL' }))
    expect(screen.getByText('Running the query…')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Database' })).toBeDisabled()
    expect(screen.getByRole('combobox', { name: 'Model' })).toBeDisabled()
    await act(async () => m.release())
    await screen.findByRole('table')
    expect(screen.getByRole('combobox', { name: 'Database' })).toBeEnabled()
  })

  it('never shows a result next to SQL from a different generation', () => {
    const generation = { status: 'success' as const, data: { dbId: 'concert_singer', model: 'base_q8_0', question: 'q', response: fx.generateOk } }
    const stale = { status: 'success' as const, data: { generationId: 'another-request', result: fx.executeRows } }
    const { rerender } = render(<ExecutionPanel generation={generation} execution={stale} onExecute={() => {}} />)
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    const current = { status: 'success' as const, data: { generationId: fx.generateOk.request_id, result: fx.executeRows } }
    rerender(<ExecutionPanel generation={generation} execution={current} onExecute={() => {}} />)
    expect(screen.getByRole('table')).toBeInTheDocument()
  })

  it.each([
    [400, fx.errSqlRejected, /only a single read-only SELECT/, 'only SELECT queries are allowed, got Drop'],
    [400, fx.errSqlSyntax, /not valid SQLite/, 'parse error: Invalid expression'],
    [400, fx.errSqlExecution, /failed when it ran/, 'no such column: nope'],
    [400, { error: { code: 'sql_denied', message: 'not authorized', request_id: 'r' } }, /read-only guard/, 'not authorized'],
    [504, { error: { code: 'sql_timeout', message: 'query exceeded 5s', request_id: 'r' } }, /longer than the server's limit/, 'query exceeded 5s'],
    [500, { error: { code: 'database_unavailable', message: 'x', request_id: 'r' } }, /database file is not available/, null],
  ])('shows a specific message for execute HTTP %i', async (status, body, title, detail) => {
    setup({ status, body })
    render(<QueryHarness />)
    await generate()
    await userEvent.click(screen.getByRole('button', { name: 'Execute SQL' }))
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(title)
    if (detail) expect(alert).toHaveTextContent(detail)
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
  })
})
