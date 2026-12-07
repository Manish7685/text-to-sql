# Text-to-SQL with verifiable rewards

Fine-tuning a small code model (Qwen2.5-Coder-1.5B-Instruct) for Text-to-SQL on Spider with
QLoRA SFT and then GRPO using an execution-based reward (DPO on execution-ranked pairs if GRPO is
infeasible on a free T4, labelled as such), served as a quantized GGUF model behind a read-only
SQLite executor.

**Status: SQL-1 (design, scaffold, GRPO feasibility spike) done. SQL-2 (Spider data, evaluation
harness, baselines, error analysis) done. SQL-3 (QLoRA SFT) done.
SQL-4 (GRPO, reward-hacking audit, schema-linking ablation) done, pending the end-of-milestone review.**

Design: [`docs/design/SQL-1_design.md`](docs/design/SQL-1_design.md) (§11 = SQL-2, §12 = SQL-3, §13 = SQL-4).

## SQL-4: GRPO with an execution reward, and the schema-linking ablation

GRPO (group size 4, KL to the SFT model, 300 steps on 416 train prompts where SFT's samples disagreed)
with a composite execution reward guarded against known hacks; 29 min on a free T4. Test, full split:

| System | EX (95% CI) | EM |
|---|---|---|
| Base, 0-shot | 63.5 (54.9–72.6) | 36.2 |
| SFT | 74.1 (65.9–83.2) | 68.8 |
| GRPO on SFT (checkpoint-200, chosen on val) | 74.6 (66.5–83.4) | 69.3 |

- **GRPO vs SFT: +0.5 points, paired 95% CI −0.2 to 1.2, not significant.** No improvement is claimed.
  Reading the 43 questions where they differ: GRPO fixed join keys and aggregates but learned to add
  unneeded joins and `EXCEPT` rewrites, which broke about as many.
- Reward-hacking audit: no blockable hack grew during training; 5 of 33 "different tables, same result"
  prompts were wrong SQL rewarded by luck, the known limit of an execution reward.
- Schema-linking ablation: an oracle column list adds +11.3 EX to base and about +5 to SFT/GRPO (upper
  bounds); three sample rows per table, usable in practice, add +2.1 (SFT) and +2.9 (GRPO).

Details: [`comparison.md`](results/sql4/comparison.md), [`ablation.md`](results/sql4/ablation.md),
[`hacking_audit.md`](results/sql4/hacking_audit.md), [`val_selection.md`](results/sql4/val_selection.md),
[`error_analysis.md`](results/sql4/error_analysis.md), design §13.6.

## SQL-3: QLoRA supervised fine-tuning

Qwen2.5-Coder-1.5B, 4-bit QLoRA (r=16) on 6,514 Spider train questions, 816 steps on a free Colab T4
(peak reserved memory 1.99 GiB). The checkpoint was chosen on held-out databases (val) by a rule
fixed before training, and test was run once. Spider dev, full split (n = 1,034), same metrics as below:

| System | EX (95% CI) | EM |
|---|---|---|
| Base, 0-shot | 63.5 (54.9–72.6) | 36.2 |
| Base, 3-shot | 64.9 (57.0–73.4) | 50.9 |
| **SFT (0-shot)** | **74.1** (65.9–83.2) | **68.8** |

- SFT vs base 0-shot: **+10.5** EX points (paired 95% CI 6.9 to 14.7), significant after Holm.
- Schema-linking failures fell from 312 to 191 questions; wrong-literal failures did not (75 → 85), and
  extra-hard questions barely changed (72 → 76 of 166).
- On the 200-question subset SFT scores 76.0, below Groq (82.0) and the mixed Gemini pool (82.5). Those
  gaps are not significant at n = 200, which does not show the systems are equal.
- One training seed. The interrupt-and-resume test passed (killed at step 350, resumed from 306).

Details: [`comparison.md`](results/sql3/comparison.md), [`val_selection.md`](results/sql3/val_selection.md),
[`error_analysis.md`](results/sql3/error_analysis.md), [`resume_check.json`](results/sql3/resume_check.json).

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

## Run the UI (SQL-5, local demo)

The React UI in [`web/`](web/) talks to the FastAPI service, which serves the SQL-5 GGUF models on
the CPU (one model in memory at a time) and runs SQL read-only on the Spider test databases.

```bash
# 1. API (needs the GGUF artifact root; a model loads on the first question)
T2S_ARTIFACT_ROOT=/path/to/text2sql-artifacts python -m uv run python -m text2sql.api --port 8000
# 2. UI (Node 24): http://localhost:5173
cd web && npm ci && npm run dev
```

The API only accepts browser requests from `http://localhost:5173` and `http://127.0.0.1:5173`, so
the dev server refuses to start on any other port. The Metrics page reads the GGUF benchmark from
the API and the Hugging Face reference results from `results/sql3` and `results/sql4` (bundled at
build time). Tests: `npm test`, `npm run coverage`, `npm run lint`, `npm run typecheck`; the live
end-to-end test against the real API and model is opt-in (`T2S_E2E_LIVE=1 npm run e2e:live`).

## Run with Docker (SQL-5, local demo)

[`compose.yaml`](compose.yaml) runs the same demo in two containers: the API (FastAPI + llama.cpp,
CPU only) and the UI (static files served by nginx). Both ports bind to `127.0.0.1` only.

**Prerequisites**
- Docker Desktop (WSL 2) on an x86-64 CPU with AVX2; about 5 GiB of free RAM before Docker starts
  (the WSL VM is capped at 4 GB here, and a model needs 2.5 GiB of it).
- The Spider data in `data/raw/spider_data` (`tables.json` is required at startup):
  1. Download the official Spider 1.0 zip from the Google Drive link on
     <https://yale-lily.github.io/spider> and save it as `data/raw/spider_data.zip` (206 MB; its
     SHA-256 is pinned as `zip_sha256` in `configs/data.yaml`). The `text2sql.data download` command
     does this step automatically but needs `gdown`, which only the Colab install has.
  2. `python -m uv run python -m text2sql.data extract --config configs/data.yaml --raw data/raw --work data/raw`
     checks the zip's hash and extracts it to `data/raw/spider_data`.
- The SQL-5 artifact root (GGUF files + `manifest.json`, the tokenizer, the benchmark runs), built
  with `python -m text2sql.bench build` (see [`CLAUDE.md`](CLAUDE.md)). The models are not
  published yet (SQL-6).

**Start, check, stop**
```bash
T2S_HOST_ARTIFACT_DIR=/path/to/text2sql-artifacts docker compose up -d --build
docker compose ps                              # both services "healthy"
curl http://127.0.0.1:8000/v1/ready            # 200 when the sft_q4_k_m GGUF is available
# UI: http://localhost:5173    API docs: http://localhost:8000/docs
docker compose down                            # removes the containers and network only
```
`T2S_HOST_SPIDER_DIR` and `T2S_COMPOSE_MODEL` (default `sft_q4_k_m`) are optional; see
[`.env.example`](.env.example). The images contain the application code, configuration, and required
runtime dependencies. Model files (GGUF, tokenizer, benchmark runs) and Spider data are mounted
read-only from the host at startup, never copied into an image. No `.env` value is passed to a
container.

**Endpoints:** `/v1/health` (liveness), `/v1/ready` (503 with reasons if the model file or databases
are missing), `/v1/databases`, `/v1/models` (benchmark results for the mounted runs), `/v1/generate`,
`/v1/execute`.

**Limitations**
- Local only: there is no public deployment (R56 fallback). It runs on the CPU with GGUF, with no
  GPU and no cloud cost (R57); one model is held in memory at a time.
- The first build compiles llama.cpp: 10+ minutes for the API image (measured here: 10.4 min, of
  which 4.7 min was the compile), plus about 3.5 min for the UI image. Later builds use the cache.
- F16 models cannot load under the 4 GB WSL cap (the API returns a clear error). Only the
  `sft_q4_k_m` benchmark runs are mounted, so the other models show no benchmark data.
- The first question loads the model through Windows file sharing (hash check + load), so it is
  slower than later ones. Model inference inside Docker has not been timed yet.

The full README (19-point template), results and model card come at SQL-6.
