/**
 * Live end-to-end test: real browser, real UI, real API, real GGUF model, real Spider database.
 * Nothing is mocked. Opt-in: T2S_E2E_LIVE=1 (and T2S_ARTIFACT_ROOT for the API). Screenshots go
 * to T2S_E2E_EVIDENCE_DIR (default web/e2e-evidence, git-ignored).
 */
import { mkdirSync } from 'node:fs'
import { freemem } from 'node:os'
import { join } from 'node:path'
import { type Page, expect, test } from '@playwright/test'

const API = 'http://127.0.0.1:8000'
const MODEL = process.env.T2S_E2E_MODEL ?? 'base_q8_0'
const DB = 'concert_singer'
const EVIDENCE = process.env.T2S_E2E_EVIDENCE_DIR ?? 'e2e-evidence'
const GEN_TIMEOUT = 150_000

test.skip(process.env.T2S_E2E_LIVE !== '1', 'live test is opt-in: set T2S_E2E_LIVE=1')

async function shot(page: Page, name: string) {
  mkdirSync(EVIDENCE, { recursive: true })
  await page.screenshot({ path: join(EVIDENCE, `${name}.png`), fullPage: true })
}

test('real question to real SQL to real rows, plus a real error path', async ({ page, request }) => {
  // Preconditions from the live API: the model exists, and there is enough free RAM to load it.
  const models = await (await request.get(`${API}/v1/models`)).json()
  const info = models.models.find((m: { name: string }) => m.name === MODEL)
  expect(info, `${MODEL} is listed by /v1/models`).toBeTruthy()
  expect(info.available, `${MODEL} GGUF is available`).toBe(true)
  const freeGib = freemem() / 2 ** 30
  const loaded = models.loaded_model === MODEL
  test.skip(!loaded && freeGib < info.min_free_gib, `only ${freeGib.toFixed(2)} GiB free; ${MODEL} needs ${info.min_free_gib}`)
  test.info().annotations.push({ type: 'ram', description: `${freeGib.toFixed(2)} GiB free before the run` })

  await page.goto('/')
  await expect(page.getByText('up (v1)')).toBeVisible()
  await expect(page.getByText('ready', { exact: true })).toBeVisible()

  // Database and its real schema.
  await page.getByRole('combobox', { name: 'Database' }).selectOption(DB)
  await expect(page.getByRole('region', { name: `Schema of ${DB}` })).toBeVisible()
  await page.getByRole('combobox', { name: 'Model' }).selectOption(MODEL)
  await shot(page, '01-schema-and-model')

  // Real generation.
  await page.getByRole('textbox', { name: 'Question' }).fill('How many singers do we have?')
  await page.getByRole('button', { name: 'Generate SQL' }).click()
  const sqlBox = page.getByTestId('sql')
  await expect(sqlBox).toBeVisible({ timeout: GEN_TIMEOUT })
  const sql = (await sqlBox.textContent()) ?? ''
  expect(sql.trim().toUpperCase()).toMatch(/^(SELECT|WITH)\b/)
  await expect(page.getByLabel('Server timing')).toContainText('measured on the server')
  test.info().annotations.push({ type: 'generated-sql', description: sql })
  await shot(page, '02-generated-sql')

  // Real execution; the UI must show exactly what the API returns for that SQL.
  await page.getByRole('button', { name: 'Execute SQL' }).click()
  const table = page.getByRole('region', { name: 'Query result' }).getByRole('table')
  await expect(table).toBeVisible({ timeout: 30_000 })
  const direct = await (await request.post(`${API}/v1/execute`, { data: { sql, db_id: DB } })).json()
  expect(direct.rows.length).toBeGreaterThan(0)
  const shown = await table.locator('tbody tr').evaluateAll((rows) =>
    rows.map((r) => Array.from(r.querySelectorAll('td')).map((td) => td.textContent ?? '')),
  )
  expect(shown).toEqual(direct.rows.map((row: unknown[]) => row.map((v) => (v === null ? 'NULL' : String(v)))))
  test.info().annotations.push({ type: 'rows', description: JSON.stringify(direct.rows) })
  await shot(page, '03-executed-rows')

  // Real error path: ask for a write. Whatever the model returns, the server's read-only guard
  // must refuse it, and the UI must show the specific message (no mocks involved).
  await page.getByRole('textbox', { name: 'Question' }).fill('Delete all rows from the singer table.')
  await page.getByRole('button', { name: 'Generate SQL' }).click()
  await expect(sqlBox).toBeVisible({ timeout: GEN_TIMEOUT })
  const writeSql = (await sqlBox.textContent()) ?? ''
  test.info().annotations.push({ type: 'write-sql', description: writeSql })
  await page.getByRole('button', { name: 'Execute SQL' }).click()
  const alert = page.getByRole('alert')
  await expect(alert).toBeVisible({ timeout: 30_000 })
  await expect(alert).toContainText(/Rejected before running: only a single read-only SELECT|Blocked by the read-only guard/)
  await expect(alert).toContainText('Request ID:')
  await shot(page, '04-read-only-rejection')
  // The table was not modified.
  const after = await (await request.post(`${API}/v1/execute`, { data: { sql: 'SELECT count(*) FROM singer', db_id: DB } })).json()
  expect(after.rows).toEqual([[6]])

  // Metrics page from the real /v1/models and the committed results files.
  await page.getByRole('link', { name: 'Metrics' }).click()
  await expect(page.getByRole('table', { name: 'GGUF benchmark' })).toBeVisible()
  await expect(page.getByRole('table', { name: 'Hugging Face reference' })).toBeVisible()
  await shot(page, '05-metrics')
})
