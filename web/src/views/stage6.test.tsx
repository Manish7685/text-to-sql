import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ApiFailure } from '../api/errors'
import { type ComparisonFile, REFERENCE_FILES, mergeReference, systemLabel } from '../metrics/reference'
import * as fx from '../test/fixtures'
import { MetricsView } from './MetricsView'

const ok = { status: 'success' as const, data: fx.models }

function rowOf(table: HTMLElement, text: RegExp): HTMLElement {
  const row = within(table)
    .getAllByRole('row')
    .find((r) => text.test(r.textContent ?? ''))
  if (!row) throw new Error(`no row matching ${text}`)
  return row
}

function cells(row: HTMLElement): string[] {
  return within(row)
    .getAllByRole('cell')
    .map((c) => c.textContent ?? '')
}

describe('MetricsView: GGUF benchmark from /v1/models', () => {
  it('shows full runs with their real numbers', () => {
    render(<MetricsView models={ok} />)
    const t = screen.getByRole('table', { name: 'GGUF benchmark' })
    expect(cells(rowOf(t, /\(base_q8_0\)/))).toEqual([
      'Base Q8_0 (base_q8_0)',
      'Full benchmark',
      '1034 / 1034',
      '63.1%',
      '53.6–73.0%',
      '36.9%',
      '9.82 s',
      '2.18 GiB',
      '1.53 GiB',
      '64.0% / 36.0%',
    ])
  })

  it('labels the partial SFT run as in progress, with no accuracy and no zeros', () => {
    render(<MetricsView models={ok} />)
    const c = cells(rowOf(screen.getByRole('table', { name: 'GGUF benchmark' }), /\(sft_q4_k_m\)/))
    expect(c.slice(1, 8)).toEqual(['Partial (in progress)', '68 / 1034', '—', '—', '—', '—', '—'])
    expect(c[9]).toBe('70.0% / 74.0%')
    expect(c.join(' ')).not.toMatch(/\b0\.0%/)
  })

  it('labels pilot-only runs as pilot, not as benchmark results', () => {
    render(<MetricsView models={ok} />)
    const c = cells(rowOf(screen.getByRole('table', { name: 'GGUF benchmark' }), /\(sft_q8_0\)/))
    expect(c.slice(1, 4)).toEqual(['Pilot only', '—', '—'])
    expect(c[9]).toBe('72.0% / 72.0%')
    expect(screen.getAllByText(/Pilot only \(50 questions\); not a full benchmark result\./)).toHaveLength(2) // sft_q8_0, sft_f16
  })

  it('lists GRPO as trained, not served, with no GGUF numbers', () => {
    render(<MetricsView models={ok} />)
    const row = rowOf(screen.getByRole('table', { name: 'GGUF benchmark' }), /^GRPO/)
    expect(row).toHaveTextContent('Trained, not served (GGUF not built)')
    expect(row).toHaveTextContent('No GGUF benchmark')
  })

  it('shows loading and error states for /v1/models while the HF tables still render', () => {
    const { rerender } = render(<MetricsView models={{ status: 'loading' }} />)
    expect(screen.getByText('Loading benchmark results…')).toBeInTheDocument()
    rerender(<MetricsView models={{ status: 'error', error: new ApiFailure({ kind: 'network' }) }} />)
    expect(screen.getByRole('alert')).toHaveTextContent('Cannot reach the API')
    expect(screen.getByRole('table', { name: 'Hugging Face reference' })).toBeInTheDocument()
  })
})

describe('MetricsView: Hugging Face reference from results/', () => {
  it('shows each committed run once, including GRPO marked as not served', () => {
    render(<MetricsView models={ok} />)
    const t = screen.getByRole('table', { name: 'Hugging Face reference' })
    expect(within(t).getAllByRole('row')).toHaveLength(5) // header + 4 runs
    const grpo = cells(rowOf(t, /grpo_zero_shot/))
    expect(grpo.slice(0, 7)).toEqual(['GRPO, zero-shot (grpo_zero_shot-bd85d0ad82)', '1034', '74.6%', '66.5–83.4%', '69.3%', '99.9%', '7.1%'])
    expect(grpo[7]).toBe('90.7% (n=248)')
    expect(grpo.at(-1)).toBe('No: trained, not served (GGUF not built)')
    expect(cells(rowOf(t, /base_zero_shot/))[2]).toBe('63.5%')
    expect(cells(rowOf(t, /sft_zero_shot/))[2]).toBe('74.1%')
    expect(screen.getByText('results/sql3/comparison.json')).toBeInTheDocument()
  })

  it('shows the paired tests, including the non-significant GRPO vs SFT difference', () => {
    render(<MetricsView models={ok} />)
    const t = screen.getByRole('table', { name: 'Paired comparisons' })
    expect(within(t).getAllByRole('row')).toHaveLength(7) // header + 6 unique pairs
    expect(cells(rowOf(t, /^SFT \(QLoRA\), zero-shotGRPO/))).toEqual([
      'SFT (QLoRA), zero-shot',
      'GRPO, zero-shot',
      '+0.5 pts',
      '-0.2 to 1.2 pts',
      '0.542',
      'no',
    ])
    expect(cells(rowOf(t, /^Base, zero-shotSFT/))[4]).toBe('1.2e-13')
  })
})

describe('mergeReference', () => {
  it('merges the two committed files: SQL-3 runs appear in both with identical numbers', () => {
    const m = mergeReference(REFERENCE_FILES)
    expect(m.runs.map((r) => r.run)).toEqual([
      'base_zero_shot-0743a346eb',
      'base_few_shot-ee49648c0b',
      'sft_zero_shot-9b5596c524',
      'grpo_zero_shot-bd85d0ad82',
    ])
    expect(m.runs[0]?.sources).toEqual(['results/sql3/comparison.json', 'results/sql4/comparison.json'])
    expect(m.runs[3]?.sources).toEqual(['results/sql4/comparison.json'])
    expect(m.pairs).toHaveLength(6)
  })

  it('refuses conflicting numbers for the same run instead of picking one', () => {
    const base = REFERENCE_FILES['results/sql3/comparison.json'] as ComparisonFile
    const first = base.full_split[0]
    if (!first) throw new Error('fixture')
    const altered: ComparisonFile = { ...base, full_split: [{ ...first, ex_single_db: 0.9 }] }
    expect(() => mergeReference({ a: base, b: altered })).toThrow(/conflicting results/)
    const pair = base.full_split_paired[0]
    if (!pair) throw new Error('fixture')
    const alteredPair: ComparisonFile = { ...base, full_split: [], full_split_paired: [{ ...pair, mcnemar_p: 0.5 }] }
    expect(() => mergeReference({ a: base, b: alteredPair })).toThrow(/conflicting paired/)
  })

  it('refuses files that are not test-split results', () => {
    const base = REFERENCE_FILES['results/sql3/comparison.json'] as ComparisonFile
    expect(() => mergeReference({ x: { ...base, split: 'val' } })).toThrow(/expected the test split/)
  })

  it('shows unknown run ids as they are', () => {
    expect(systemLabel('mystery-123')).toBe('mystery-123')
  })
})
