import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { App } from './App'
import * as fx from './test/fixtures'
import { mockApi } from './test/mockApi'

afterEach(() => {
  vi.unstubAllGlobals()
  window.location.hash = ''
})

function setup() {
  return mockApi({
    'GET /v1/health': { body: fx.health },
    'GET /v1/ready': { body: fx.ready },
    'GET /v1/databases': { body: fx.databases },
    'GET /v1/databases/*': { body: fx.schemaConcertSinger },
    'GET /v1/models': { body: fx.models },
    'POST /v1/generate': { body: fx.generateOk },
  })
}

describe('App', () => {
  it('starts on the query view and switches views by hash, keeping state', async () => {
    setup()
    render(<App />)
    expect(await screen.findByText('up (v1)')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Query' })).toHaveAttribute('aria-current', 'page')
    await act(async () => {
      window.location.hash = '#/metrics'
      window.dispatchEvent(new HashChangeEvent('hashchange'))
    })
    expect(screen.getByRole('link', { name: 'Metrics' })).toHaveAttribute('aria-current', 'page')
    expect(screen.getByRole('table', { name: 'GGUF benchmark' })).toBeVisible()
    await act(async () => {
      window.location.hash = '#/nonsense'
      window.dispatchEvent(new HashChangeEvent('hashchange'))
    })
    expect(screen.getByRole('link', { name: 'Query' })).toHaveAttribute('aria-current', 'page')
  })

  it('refreshes status and models after a generation (the loaded model may change)', async () => {
    const m = setup()
    render(<App />)
    const [db] = await screen.findAllByRole('combobox', { name: 'Database' })
    if (!db) throw new Error('no picker')
    await userEvent.selectOptions(db, 'concert_singer')
    const [box] = screen.getAllByRole('textbox', { name: 'Question' })
    if (!box) throw new Error('no box')
    await userEvent.type(box, 'How many singers?')
    const before = m.calls.filter((c) => c.url.endsWith('/v1/models')).length
    await userEvent.click(screen.getByRole('button', { name: 'Generate SQL' }))
    await screen.findByTestId('sql')
    expect(m.calls.filter((c) => c.url.endsWith('/v1/models')).length).toBe(before + 1)
  })
})
