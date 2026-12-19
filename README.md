# Text-To-SQL

**Small-model Text-to-SQL with verifiable rewards: QLoRA SFT, GRPO, GGUF serving on a laptop CPU.**

[![CI](https://github.com/Manish7685/Text-To-SQL/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Manish7685/Text-To-SQL/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Manish7685/Text-To-SQL)](https://github.com/Manish7685/Text-To-SQL/releases)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-spider--text--to--sql-yellow)](https://huggingface.co/Manish1806/spider-text-to-sql)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **Takeaway:** supervised fine-tuning did the heavy lifting (+10.5 execution accuracy on Spider);
> RL with an execution reward added nothing measurable on top, and 4-bit GGUF made CPU serving
> practical (5.3 s median, 2.1 GiB) at a cost of 1.9 points that is not significant.

> **Status (2026-12-15): complete, released as v1.0.0.** A 1.5B code model
> (Qwen2.5-Coder-1.5B-Instruct) fine-tuned on Spider with QLoRA SFT, then GRPO with an execution
> reward; evaluated on one harness with paired statistics; quantized to GGUF and served on CPU by a
> FastAPI backend with a read-only SQL executor, a React UI and Docker. **Local only: there is no
> hosted demo.** The released model (SFT adapter + GGUF Q4_K_M) is on Hugging Face as
> [`Manish1806/spider-text-to-sql`](https://huggingface.co/Manish1806/spider-text-to-sql).
>
> **Headline:** SFT lifts execution accuracy from 63.5 to 74.1 on the 1,034-question Spider dev set
> (+10.5 over the 0-shot base, significant). **GRPO adds only +0.5 (CI −0.2 to 1.2, not
> significant), so no GRPO improvement is claimed.** Q4_K_M serving answers in a median 5.3 s on a
> laptop CPU at 2.1 GiB, 1.9 EX below F16 (not significant). Details in [§11](#11-actual-results).
> Full write-up: [`docs/reports/SQL_technical_report.md`](docs/reports/SQL_technical_report.md).
> Design and decisions: [`docs/design/SQL-1_design.md`](docs/design/SQL-1_design.md).

## 1. Problem statement

Text-to-SQL turns an English question and a database schema into a query that returns the answer.
Small open models are cheap and run locally, but they often reference columns that do not exist or
join the wrong table, and a wrong query that runs returns plausible rows. Running model-written SQL
also needs a guarantee that it cannot change the database.

## 2. Research question

> How much do execution-based rewards (GRPO) improve a ≤3B model over SFT alone on cross-database
> Text-to-SQL, and what does it cost in latency, memory and reliability?

An improvement is claimed only where the paired 95% confidence interval excludes 0 (rule fixed
before the runs; design §12.5, §13.4).

## 3. Motivation

Execution-based rewards are attractive for SQL because a query's result can be checked automatically,
without a learned reward model. Whether that adds anything on top of supervised fine-tuning for a
small model, under a free GPU budget, is the question this project measures, together with what it
costs to serve the result on a laptop CPU.

## 4. Key contributions

- **One evaluation harness** for every system: the same prompt, greedy decoding, seed and splits;
  official Spider EX and EM; database-clustered bootstrap CIs, paired tests and Holm correction;
  an 18-label error taxonomy validated by hand (including a blind round).
- **QLoRA SFT** on a free Colab T4: **+10.5 EX** over the base model (significant).
- **GRPO with a composite execution reward** and hacking guards, run from the SFT checkpoint:
  +0.5 EX over SFT, **not significant**, with a reward-hacking audit over 2,400 rollouts.
- **A schema-linking ablation** (oracle tables, oracle columns, sample rows) showing linking is still
  the main bottleneck.
- **CPU serving cost:** six GGUF variants benchmarked on all 1,034 test questions, plus a KV-cache
  on/off measurement.
- **A served system:** FastAPI (read-only executor with an engine-level authorizer), React UI, Docker,
  and CI on every push.

## 5. Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline: Colab T4, checkpoints on Drive"]
        D["Spider (pinned zip)"] --> P["prompt builder<br/>schema serializer"]
        P --> B["baselines"]
        P --> S["SFT (QLoRA)"] --> G["GRPO"]
        B & S & G --> H["one eval harness<br/>EX, EM, errors"]
        S --> M["merge LoRA"] --> Q["GGUF F16 / Q8_0 / Q4_K_M"]
    end
    subgraph Online["Online: laptop or Docker, CPU"]
        UI["React UI"] --> API["FastAPI /v1"] --> LLM["llama-cpp-python"]
        API --> EX["read-only SQLite executor"]
    end
    Q --> LLM
```

One Python package, `text2sql` (`src/` layout), holds what both halves share: schema serializer,
prompt builder, SQL extraction, executor, metrics and reward. The Colab notebooks install it from a
built wheel, so training and evaluation use the same code. Every stage writes under its
configuration hash and skips itself when finished, so a completed run is never retrained.

| Folder | Contents |
|---|---|
| `src/text2sql/` | `data`, `eval` (harness, metrics, statistics, taxonomy), `generate`, `train` (SFT, GRPO, reward), `bench` (GGUF), `api`, `sql` (read-only executor), `spike` |
| `configs/` | one YAML per stage, validated by Pydantic |
| `notebooks/` | Colab notebooks for the spike, baselines, SFT and GRPO |
| `results/` | aggregate results and plots per milestone (`sql2` … `sql5`) |
| `web/` | React UI |
| `docker/`, `compose.yaml` | API and UI images, local stack |
| `docs/` | design document, technical report |

## 6. Technology stack

- **Model and training:** Qwen2.5-Coder-1.5B-Instruct, PyTorch, Transformers, PEFT (QLoRA), TRL and
  Unsloth (GRPO), bitsandbytes; Google Colab free T4.
- **Evaluation:** official Spider evaluator (vendored), sqlglot; bootstrap and McNemar statistics in plain Python (`eval/stats.py`).
- **Serving:** llama.cpp (GGUF conversion and quantization), llama-cpp-python, FastAPI, Pydantic,
  SQLite (read-only).
- **Frontend:** React, TypeScript, Vite, Tailwind, Vitest, Playwright.
- **Tooling:** uv (Python 3.12), ruff, mypy (strict), pytest, pre-commit, gitleaks, Docker Compose,
  GitHub Actions.

## 7. Installation

```bash
git clone https://github.com/Manish7685/Text-To-SQL.git && cd Text-To-SQL
python -m uv sync --locked                       # Python 3.12 environment
python -m uv run pytest                          # 412 tests
python -m uv sync --locked --group sql5-cpu      # adds llama-cpp-python for local serving
```

Windows note: `uv` is called as `python -m uv`. Every command for every stage is listed in
[`DEVELOPMENT.md`](DEVELOPMENT.md). **To run the released model from a clean clone**, follow
[`REPRODUCE.md`](REPRODUCE.md) (tested end to end on 2026-12-09).

## 8. Dataset instructions

Spider 1.0 (CC BY-SA 4.0) is downloaded by script, checked against a pinned SHA-256 and never
committed. `data/manifest.json` records every question ID per split and every database hash.

1. Download the official Spider 1.0 zip from the Google Drive link on
   <https://yale-lily.github.io/spider> and save it as `data/raw/spider_data.zip` (206 MB; its SHA-256
   is pinned as `zip_sha256` in `configs/data.yaml`). `python -m text2sql.data download` does this
   automatically but needs `gdown`, which only the Colab install has.
2. `python -m uv run python -m text2sql.data extract --config configs/data.yaml --raw data/raw --work data/raw`
   checks the hash and extracts to `data/raw/spider_data`.

| Split | Source | Questions | Databases |
|---|---|---:|---:|
| train | `train_spider`, minus the validation databases and 3 broken gold queries | 6,514 | 133 |
| val | 7 held-out train databases | 483 | 7 |
| test | Spider dev | 1,034 | 20 |

Whole databases are held out, so no schema crosses a split.

## 9. Training instructions

Training runs on a free Colab T4; checkpoints are saved to Google Drive and every stage resumes after
a disconnect.

1. Build the wheel locally (`python -m uv build`) and upload it with the configs and
   `data/manifest.json` to `MyDrive/text2sql/install/`.
2. **SFT:** [`notebooks/sql3_sft.ipynb`](notebooks/sql3_sft.ipynb) (`text2sql.train.sft prepare|train`,
   config `configs/sql3_sft.yaml`): 4-bit QLoRA, r 16, 2 epochs (816 steps), about 69 min.
3. **GRPO:** [`notebooks/sql4_grpo.ipynb`](notebooks/sql4_grpo.ipynb) (`text2sql.train.grpo
   merge|rollout|train`, config `configs/sql4_grpo.yaml`): 300 steps, group size 4, about 29 min.
4. **GGUF (laptop CPU):** `text2sql.bench build --step merge|convert|quantize`
   (config `configs/sql5_bench.yaml`).

The prepared stage of every run is identified by its configuration hash; the exact commands are in
[`DEVELOPMENT.md`](DEVELOPMENT.md), and each milestone's protocol, fixed before its runs, is in design §11–§14.

## 10. Evaluation methodology

- **EX** (`ex_single_db`): the official Spider execution match on each question's original database.
  It is not Test Suite accuracy and is an upper bound on it.
- **EM:** official exact-set match.
- Every rate divides by all questions; failed generations count as wrong.
- **Statistics:** 95% bootstrap CIs (10,000 resamples) clustered by database; paired cluster
  bootstrap CIs, exact McNemar tests and Holm correction for comparisons.
- **Checkpoint selection** on the validation databases by a rule fixed before training; the test
  split was run once per system.
- **Error analysis:** 18 rule-based, multi-label categories, checked by hand in four rounds, the last
  blind.

## 11. Actual results

All numbers are on the full test split (Spider dev, 1,034 questions) unless stated.

| System | EX (95% CI) | EM | Source |
|---|---|---:|---|
| Base, 0-shot | 63.5 (54.9–72.6) | 36.2 | [`results/sql2`](results/sql2/comparison.md) |
| Base, 3-shot | 64.9 (57.0–73.4) | 50.9 | [`results/sql2`](results/sql2/comparison.md) |
| **SFT** (checkpoint 816) | **74.1** (65.9–83.2) | 68.8 | [`results/sql3`](results/sql3/comparison.md) |
| GRPO on SFT (checkpoint 200) | 74.6 (66.5–83.4) | 69.3 | [`results/sql4`](results/sql4/comparison.md) |

- **SFT vs base 0-shot: +10.5 EX** (paired 95% CI 6.9 to 14.7), significant after Holm.
- **GRPO vs SFT: +0.5 EX** (CI −0.2 to 1.2, McNemar p = 0.54), **not significant**; no improvement is
  claimed. It fixed some join keys and aggregates but learned unneeded joins and `EXCEPT` rewrites.
- **Schema linking** is the main failure: 312 of 377 base failures, 191 of 268 SFT failures. An oracle
  column list adds +4.7 (SFT) and +5.0 (GRPO) EX (upper bounds); three sample rows per table add
  +2.1 and +2.9 ([`ablation.md`](results/sql4/ablation.md)).
- **Reward-hacking audit:** no blockable hack grew; 5 of 33 "different tables, same result" prompts
  were wrong SQL rewarded by luck ([`hacking_audit.md`](results/sql4/hacking_audit.md)).
- **External references** (200-question subset, 3-shot): Groq `qwen/qwen3.8-27b` 82.0, Gemini free
  tier (mixed models) 82.5, against SFT 76.0 on the same subset; not significant at n = 200.

**Serving on CPU** (laptop, Intel Core Ultra 5 125H, no GPU; [`results/sql5/benchmark.md`](results/sql5/benchmark.md)):

| Model | EX | Median latency | Peak memory |
|---|---:|---:|---:|
| SFT F16 | 74.0 | 9.96 s | 3.49 GiB |
| SFT Q8_0 | 73.9 | 8.84 s | 2.18 GiB |
| **SFT Q4_K_M** (default) | **72.0** | **5.30 s** | **2.14 GiB** |
| Base Q8_0 | 63.1 | 9.82 s | 2.18 GiB |

- No quantization step is significant after Holm (SFT Q4_K_M −1.9 EX vs F16).
- **KV cache:** turning it off makes generation a median **13.0× slower** with identical outputs (40
  questions, Colab CPU; [`KV_CACHE.md`](results/sql5/KV_CACHE.md), with its disclosures).

Raw predictions are kept on Google Drive, not committed; `results/` holds the aggregates and plots.

## 12. Frontend screenshots

The UI ([`web/`](web/)) has a query view (question, database and schema, generated SQL, read-only
result table), a model comparison view and a metrics page. Screenshots taken on 2026-12-09 against the
real API, the default `sft_q4_k_m` GGUF and the Spider `concert_singer` database. The question
"Which countries have more than one singer?" produced
`SELECT country FROM singer GROUP BY country HAVING count(*) > 1`, which returned France. Every page
fits its width with no horizontal page scroll; a long SQL line scrolls inside its own box.

**Query view, desktop (1400 px):** schema, generated SQL, server timing and the read-only result.

![Query view at desktop width](docs/screenshots/query-desktop.png)

**Metrics page, desktop (1400 px):** the GGUF benchmark read live from the API, the Hugging Face
reference results and the paired comparisons.

![Metrics page at desktop width](docs/screenshots/metrics-desktop.png)

All nine screenshots:

| Page | Desktop (1400 px) | Tablet (768 px) | Phone (390 px) |
|---|---|---|---|
| Query | [query-desktop](docs/screenshots/query-desktop.png) | [query-tablet](docs/screenshots/query-tablet.png) | [query-phone](docs/screenshots/query-phone.png) |
| Compare models | [compare-desktop](docs/screenshots/compare-desktop.png) | [compare-tablet](docs/screenshots/compare-tablet.png) | [compare-phone](docs/screenshots/compare-phone.png) |
| Metrics | [metrics-desktop](docs/screenshots/metrics-desktop.png) | [metrics-tablet](docs/screenshots/metrics-tablet.png) | [metrics-phone](docs/screenshots/metrics-phone.png) |

## 13. Demo

**No public demo.** Deployment is local only (roadmap R56 fallback): run it with the commands in §15.

## 14. API documentation

The OpenAPI 3.1 spec is published at [`docs/openapi.json`](docs/openapi.json), exported from the app
itself; a test fails if it drifts from the code (regenerate with
`T2S_WRITE_OPENAPI=1 python -m uv run pytest -k openapi`). While the API runs, FastAPI also serves
interactive docs at `http://localhost:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /v1/health` | Liveness |
| `GET /v1/ready` | 200 when the default model file and databases are present; 503 with reasons otherwise |
| `GET /v1/models` | Servable models, each with its GGUF hash and benchmark status |
| `GET /v1/databases` | Spider test databases |
| `GET /v1/databases/{db_id}/schema` | One database's schema |
| `POST /v1/generate` | Question + database (+ optional model) → SQL |
| `POST /v1/execute` | Runs SQL read-only (5 s timeout, 1,000-row cap); writes and multiple statements are rejected |

The default model is `sft_q4_k_m` (decision D1; override with `T2S_DEFAULT_MODEL`). One model is held
in memory at a time, behind a free-RAM check.

### `/v1/generate` contract (interface I1)

This is the interface other projects build on (the analytics copilot calls it through an MCP server).

- **Request:** `question` (required, at most 1,000 characters) and **exactly one** schema source:
  - `db_id`: one of the served Spider databases; the API builds its schema itself; or
  - `schema_ddl`: a schema supplied by the caller, at most 20,000 characters and 100 tables. It may
    contain only `CREATE TABLE` statements (no `CREATE TABLE … AS SELECT`); anything else is rejected
    with 422 `invalid_request`.
  - `model` (optional): one of `/v1/models`; the default model when omitted.
- **Schema format:** the prompt uses the schema text verbatim. For served databases it is one
  `CREATE TABLE` statement per table, built deterministically from Spider's `tables.json` (original
  names, column types, primary and foreign keys, in file order); `GET /v1/databases/{db_id}/schema`
  returns exactly that text as `ddl`. A `schema_ddl` in the same style matches what the model was
  trained on.
- **Response:** `request_id`, `model`, `status` (`ok`, or `no_sql` when no SQL can be extracted
  from the output), `sql` (or `null`), `format_ok`, `raw_output` and `timing` (prompt and generated
  tokens, stop reason, time to first token, latency, prompt and decode speed, and model load time when
  the request loaded the model).
- **Not run:** generation never executes SQL. `/v1/execute` runs SQL only on a served `db_id`, so a
  question about a caller's own schema returns SQL that the caller runs.

Errors use one shape, `{"error": {"code", "message", "request_id"}}`; validation errors never echo
the rejected input.

## 15. Deployment instructions

### Local (API + UI)

```bash
# 1. API (needs the GGUF artifact root; a model loads on the first question)
T2S_ARTIFACT_ROOT=/path/to/text2sql-artifacts python -m uv run python -m text2sql.api --port 8000
# 2. UI (Node 24): http://localhost:5173
cd web && npm ci && npm run dev
```

The API only accepts browser requests from `http://localhost:5173` and `http://127.0.0.1:5173`, so
the dev server refuses to start on any other port. UI tests: `npm test`, `npm run coverage`,
`npm run lint`, `npm run typecheck`; the live end-to-end test against the real API and model is
opt-in (`T2S_E2E_LIVE=1 npm run e2e:live`).

### Docker

[`compose.yaml`](compose.yaml) runs the API (FastAPI + llama.cpp, CPU only) and the UI (static files
served by nginx). Both ports bind to `127.0.0.1` only.

**Prerequisites**
- Docker Desktop (WSL 2) on an x86-64 CPU with AVX2; about 5 GiB of free RAM before Docker starts
  (the WSL VM is capped at 4 GB here, and a model needs 2.5 GiB of it).
- The Spider data in `data/raw/spider_data` (§8; `tables.json` is required at startup).
- The artifact root (GGUF files + `manifest.json`, the tokenizer, the benchmark runs), built with
  `python -m text2sql.bench build` (see [`DEVELOPMENT.md`](DEVELOPMENT.md)).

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

**Docker notes**
- The first build compiles llama.cpp: 10+ minutes for the API image (measured here: 10.4 min, of
  which 4.7 min was the compile), plus about 3.5 min for the UI image. Later builds use the cache.
- F16 models cannot load under the 4 GB WSL cap (the API returns a clear error). Only the
  `sft_q4_k_m` benchmark runs are mounted, so the other models show no benchmark data.
- The first question loads the model through Windows file sharing (hash check + load), so it is
  slower than later ones. Model inference inside Docker has not been timed.

## 16. Limitations

- **One training seed per method;** CIs cover question and database sampling, not training variance.
- **One GRPO configuration** with 416 prompts carrying any learning signal; it tests this budget, not
  GRPO in general.
- **EX is `ex_single_db`, not Test Suite accuracy;** it can accept SQL that is right by coincidence.
- **The ablation's table and column prompts are oracles** built from gold SQL, not systems.
- **External references** ran on a 200-question subset; the Gemini row mixes two models.
- **The KV-cache measurement** ran on a different machine (Colab CPU) with oversubscribed threads, and
  one session's logs are missing (disclosed in [`KV_CACHE.md`](results/sql5/KV_CACHE.md)).
- **Spider-style SQLite only;** other schemas, dialects and languages are untested. The executor, not
  the model, decides whether SQL is safe to run.
- **Local only:** no public deployment, CPU inference, one model in memory at a time.
- **Process:** solo work committed directly to `main` with CI on every push, no pull requests
  (documented deviation, D10). The frontend's tests run locally, not in CI.

## 17. Future improvements

- A learned schema linker, or retrieval of cell values for literals.
- Test Suite accuracy as the primary metric.
- Several training seeds per method.
- A larger GRPO budget with more learning signal per prompt.

## 18. References

- Yu, T., et al. (2018). Spider: A large-scale human-labeled dataset for complex and cross-domain
  semantic parsing and text-to-SQL task. EMNLP 2018. arXiv:1809.08887.
- Li, J., et al. (2023). Can LLM already serve as a database interface? A BIg Bench for large-scale
  database grounded text-to-SQLs. NeurIPS 2023. arXiv:2305.03111.
- Dettmers, T., et al. (2023). QLoRA: Efficient finetuning of quantized LLMs. NeurIPS 2023.
  arXiv:2305.14314.
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language
  models (introduces GRPO). arXiv:2402.03300.
- Rafailov, R., et al. (2023). Direct preference optimization: Your language model is secretly a
  reward model. NeurIPS 2023. arXiv:2305.18290.
- Hui, B., et al. (2024). Qwen2.5-Coder technical report. arXiv:2409.12186.

## License

Code: [MIT](LICENSE). Third-party components and data: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
The released model files are CC BY-SA 4.0; the base model stays Apache-2.0.
