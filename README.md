# Text-to-SQL with verifiable rewards

Fine-tuning a small code model (Qwen2.5-Coder-1.5B-Instruct) for Text-to-SQL on Spider with
QLoRA SFT and then GRPO using an execution-based reward (DPO on execution-ranked pairs if GRPO is
infeasible on a free T4, labelled as such), served as a quantized GGUF model behind a read-only
SQLite executor.

**Status: SQL-1 (design, scaffold, GRPO feasibility spike) done. SQL-2 (Spider data, evaluation
harness, baselines, error analysis) done, pending the end-of-milestone review. No fine-tuned model
yet: SFT starts at SQL-3.**

Design: [`docs/design/SQL-1_design.md`](docs/design/SQL-1_design.md) (§11 = SQL-2 in full).

## SQL-2 baselines (untrained models)

Spider dev is the test split. Scoring uses the official Spider evaluator (vendored), with
`value_placeholder` on.

- **EX** (`ex_single_db`) is execution match on the original Spider databases. It is **not** official
  Test Suite Accuracy.
- **EM** is official exact-set match.
- CIs are 95% bootstrap intervals clustered by database.

| System | Questions | EX (95% CI) | EM |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct, 0-shot | 1,034 (full dev) | 63.5 (54.9–72.6) | 36.2 |
| Qwen2.5-Coder-1.5B-Instruct, 3-shot | 1,034 (full dev) | 64.9 (57.0–73.4) | 50.9 |
| Qwen2.5-Coder-1.5B-Instruct, 0-shot | 200-question subset | 67.0 (55.5–79.3) | 42.0 |
| Qwen2.5-Coder-1.5B-Instruct, 3-shot | 200-question subset | 63.5 (51.2–77.0) | 52.5 |
| `qwen/qwen3.8-27b` via Groq (free), 3-shot | 200-question subset | 82.0 (75.7–89.1) | 68.0 |
| Gemini free tier, 3-shot, **mixed pool**¹ | 200-question subset | 82.5 (75.9–89.5) | 78.0 |

¹ Answered by `gemini-3.1-flash-lite` (178) and `gemini-3.5-flash-lite` (20). Two questions were
never attempted and are scored as wrong.

The free API models ran on a seeded, difficulty-stratified 200-question subset of Spider dev,
because of free-tier quotas. Subset numbers are not full-benchmark numbers.

**What the comparisons show:**
- 3-shot vs 0-shot on the full split: +1.4 EX, not significant (McNemar p = 0.34).
- Both API models vs either Qwen-1.5B run: +15 to +19 EX, significant after Holm correction.
- Groq vs the Gemini pool: +0.5, not significant.

**Error analysis.** Every failure gets one or more of 18 rule-based labels, and the rules were
checked by hand, including a blind round.
- **The 1.5B model's main weakness is schema linking.** About 30% of all test questions fail on
  wrong tables or columns. 95% of its execution errors are "no such column".
- **The API models never reference a non-existent column.** Their failures are mostly wrong
  literal values, column choice and set-operation logic.

Details:
- [`results/sql2/comparison.md`](results/sql2/comparison.md): every metric, per-difficulty EX and
  paired tests.
- [`results/sql2/error_analysis.md`](results/sql2/error_analysis.md): labels, definitions and examples.
- [`results/sql2/error_analysis_review.md`](results/sql2/error_analysis_review.md): how the labels
  were validated.
- [`docs/sql2_free_api_providers.md`](docs/sql2_free_api_providers.md): free-tier limits and terms.

Raw predictions are kept on Google Drive and are not committed.

## Quick start (local, CPU)

```bash
python -m uv sync --locked
python -m uv run pytest
```

Generation and training run in Google Colab: see [`notebooks/`](notebooks/). Scoring runs locally:
`python -m text2sql.eval evaluate | compare | errors` (commands in [`CLAUDE.md`](CLAUDE.md)).

The full README (19-point template), results and model card come at SQL-6.
