# SQL-1 Design: Verifiable-Reward RL for Small-Model Text-to-SQL

Status: **r3: APPROVED by the owner on 2026-11-25** (r2 approved with the final decisions in §10 incorporated). This is the project's single design document; later changes are recorded as one-line decisions in the workspace tracker.
Roadmap: PDF Project 1 (requirements P1-R01…R58, milestones P1-M1…M12). Workspace code: SQL.

**Revision r22 (2026-12-10):** §15 updated to release plan revision 12.15: SQL-6 step 8 complete (claim ledger and resume bullets in the workspace tracker §6, owner-approved; G14–G16 closed). No section outside §15 changed.

**Revision r21 (2026-12-10):** §15 updated to release plan revision 12.14: step 7's second, complete pre-publication check on `8bb42b6` (criteria 1, 2, 4, 5 and 6 PASS; criterion 3 passed by owner ruling) and the owner's criterion 3 ruling. Step 7's gate has passed; the visibility changes stay separately gated. No section outside §15 changed.

**Revision r20 (2026-12-09):** §15 updated to release plan revision 12.13: step 7's first pre-publication check (criterion 3 failed; criterion 2 settled by the owner), the owner-authorized full-history cleanup that removed the 46 per-question Gemini/Groq examples, the replacement `v1.0.0` tag and recreated GitHub release; commit SHAs cited in this document updated to the rewritten history (map in §15.3 step 7). Step 7 stays open. No section outside §15 changed except the commit SHAs cited in the revision notes and §14.7.

**Revision r19 (2026-12-09):** §15 updated to release plan revision 12.12: SQL-6 step 6 complete (release security gate passed on `1b7e790`, tag `v1.0.0` pushed, GitHub release created; repository still private). No section outside §15 changed.

**Revision r18 (2026-12-09):** §15 updated to release plan revision 12.11: SQL-6 step 5's literal re-check from a fresh GitHub clone; step 6 decision D8 (version 1.0.0, tag `v1.0.0`), the version bump and the I1 contract check. No section outside §15 changed.

**Revision r17 (2026-12-09):** §15 updated to release plan revision 12.10: SQL-6 step 5 (`REPRODUCE.md` and the release fetch command, tested end to end from a clean clone) complete. No section outside §15 changed.

**Revision r16 (2026-12-09):** §15 updated to release plan revision 12.9: decisions D6 (screenshots) and D7 (OpenAPI spec) recorded; SQL-6 step 4 (README, API docs, usage hint, screenshots) complete. No section outside §15 changed.

**Revision r15 (2026-12-09):** §15 updated to release plan revision 12.8: decision D1 recorded (API default model `sft_q4_k_m`). No section outside §15 changed.

**Revision r14 (2026-12-09):** §15 updated to release plan revision 12.7: decisions D4 (report format) and D10 (workflow deviation) recorded; SQL-6 step 3 (technical report, `docs/reports/SQL_technical_report.md`) complete. No section outside §15 changed.

**Revision r13 (2026-12-09):** §15 updated to release plan revision 12.6: SQL-6 step 2 (Hugging Face model release) complete. No section outside §15 changed.

**Revision r12 (2026-12-08):** §15 updated to release plan revision 12.5: decisions D2 (artifacts) and D3 (licence) recorded; SQL-6 started; steps 2a and 2c done, 2b prepared. No section outside §15 changed.

**Revision r11 (2026-12-08):** §15 added: the SQL-6 release plan, adopted from release plan revision 12.4 (owner decision D5); §15 is its authoritative home. This note also records that §14.2's KV-cache session disclosures were expanded in `d4bfa4a`. No earlier section changed.

**Revision r10 (2026-12-07):** §14 added: SQL-5 results (GGUF benchmark, API, UI, Docker); §14.2 (KV cache, P1-R21) completed 2026-12-08 from the 40-question Colab measurement. No earlier section changed.

**Revision r9 (2026-12-03):** §13.6 wording corrected after the SQL-4 review (prompt-selection counts, no-SQL steps, flight_2 explanation). No measurement or result changed.

**Revision r8 (2026-12-03):** §13.6 added: SQL-4 results (GRPO ran; no significant change vs SFT), hacking audit, ablation.

**Revision r7 (2026-12-01):** §13 added: the SQL-4 plan, written before any GRPO step.

**Revision r6 (2026-12-01):** §12.6 added: SQL-3 results. §12.1-§12.2 were corrected on 2026-11-30, before any training step.

**Revision r5 (2026-11-28):** §12 added: the SQL-3 SFT plan, including the checkpoint-selection rule, written before any training. §1–§11 are unchanged.

**Revision r4 (2026-11-28):** §11 added: what SQL-2 actually built and measured, including where it departs from §2/§4 (listed in §11.9). §1–§10 are unchanged.

**Revision r3 (2026-11-25):** owner decisions A–F incorporated (§2, §10); no other technical change.

**Revision r2 (2026-11-25), checked against PDF §3.1 and §4.2. Every change adds to or clarifies the design; nothing was weakened.**
- Ablation widened to match P1-M7: four prompt variants (adds column-pruned) **for each model** (r1 had three variants, SFT only).
- Cost benchmark now includes an FP16 reference, with and without KV cache, plus reliability columns (P1-M8, R19).
- Added the model-loader abstraction, structured logging, YAML configs and an exact-set-match metric (PDF backend/eval sections).
- Added a full requirement-to-milestone map with tiers (Appendix A, R40), background reading (P1-M1), a coverage report, a documented interrupt-and-resume test, and skip-if-done stages (R37).
- Made the GRPO feasibility spike concrete, with a go/no-go rule (§7).
- SQL-1's CI criterion is split into a local part and a remote part, because remote CI needs an approved GitHub repo.
- Licences verified 2026-11-25.

## 1. Research question and claim shape

> How much do execution-based rewards (GRPO) improve a ≤3B model over SFT alone on cross-database Text-to-SQL, and what does it cost in latency, memory and reliability?

The final table has one row per system, all scored by **one harness** on the same test split, prompt, decoding and seed:

| System | What it is |
|---|---|
| Base 0-shot / few-shot | Qwen2.5-Coder-1.5B-Instruct, no training |
| SFT | QLoRA on the Spider train subset |
| RL | GRPO from the SFT checkpoint (or **DPO**, labelled as such everywhere, if GRPO proves infeasible on T4) |
| Gemini few-shot | External reference only (same prompt and few-shot examples) |
| Quantized variants | GGUF F16 / Q8_0 / Q4_K_M of base and of the best trained model, for the cost side |

## 2. Choices (with reasons)

| Item | Choice | Why | Alternative rejected |
|---|---|---|---|
| Base model | **Qwen2.5-Coder-1.5B-Instruct** (final, decision A) | Strong SQL prior for its size. **Apache-2.0** (HF card and LICENSE, checked 2026-11-25). 1.5B leaves VRAM headroom on a T4 for GRPO's group of rollouts with long schema prompts | 3B: **qwen-research licence** (HF card, checked 2026-11-25), roughly 2× memory and time per GRPO step |
| Dataset | **Spider 1.0**: train subset for training, dev as test. The PDF allows "BIRD and/or Spider" | Small SQLite DBs; cross-database split (dev DBs never seen in training); widely reported. CC BY-SA 4.0 (re-verified at SQL-2 before download): DBs are downloaded by script with a checksum and never committed | BIRD as primary: tens of GB of DBs, noisier gold. **BIRD mini-dev is excluded from the required scope** (decision B); at most an optional later extension that must not delay any milestone |
| Fixed subset (R04) | `data/manifest.json` records the exact question IDs, DB IDs and file hashes for train / val / test, plus the GRPO prompt subset (stratified by DB and difficulty) | Deterministic and documented, as P1-M3 requires | — |
| Splits | train = `train_spider` minus about 10 held-out DBs. **val** = those DBs (~450 q), used for checkpoint selection, reward-weight tuning and hyperparameters. **test** = Spider dev (1,034 q, 20 DBs), used only for final numbers | Keeps test clean; a database-level split avoids schema leakage | Random question split (leaks schemas) |
| Training stack | Unsloth + TRL (`SFTTrainer`, `GRPOTrainer`, `DPOTrainer`) + PEFT, 4-bit bitsandbytes, **fp16** (T4 has no bf16) | Unsloth ships T4-targeted GRPO notebooks for Qwen2.5 (vLLM pinned to a T4-compatible version). Plain TRL is the fallback | — |
| Configs | YAML files validated by Pydantic models | PDF P1-M2 asks for YAML configs | — |
| Tracking | MLflow file store on Drive | Approved (archive D8); no account needed | W&B |
| Serving | llama-cpp-python, GGUF, behind a model-loader interface that can also load Transformers weights | CPU-only laptop. GGUF meets P1-R11. The PDF backend section asks for both loaders | AWQ: needs CUDA to serve |
| Gemini reference | **`gemini-3.5-flash-lite`** (decision C), key read only from env var `T2S_GEMINI_API_KEY` (never logged, committed or in source; `.env.example` holds an empty placeholder). Every call is cached on disk and resumable. If the key is absent, Gemini runs are skipped and everything else proceeds. Free tier only: no paid billing or paid model without owner approval | Free-tier daily request caps are small (third-party reports ~15 RPM / ~500 RPD for Flash-Lite; the owner's AI Studio quota is authoritative) | Flash: ~20 RPD on the free tier, impractical for 1,034 questions |

## 3. Architecture

```
OFFLINE (Colab T4, checkpoints on Drive)                ONLINE (laptop / Docker, CPU)
Spider zip ─► data prep ─► prompts (schema serializer)   React UI
                │                                          │ HTTP
                ├─► baselines ─┐                           ▼
                ├─► SFT ───────┤  same eval harness ─► FastAPI /v1/{generate,execute,models,databases,health}
                └─► GRPO/DPO ──┘  (EX, validity, errors)   │                    │
                        │                                  ▼                    ▼
                        └─► merge LoRA ─► GGUF ─► HF Hub ─► model loader       read-only SQLite executor
                                                            (GGUF | Transformers)
```

One Python package (`text2sql`, `src/` layout) holds everything both halves share: schema serializer, prompt builder, SQL extraction, executor, metrics and reward. The Colab notebook `pip install`s the repo at a pinned commit, so training and evaluation use the same code. Each pipeline stage writes its artifact under a **config hash**, and a stage skips itself if that artifact already exists on Drive (R37: avoid unnecessary retraining). The only hand-off from training to serving is a versioned model artifact plus its model card (contract I1 for COP). Repo layout follows the PDF: `src/ configs/ notebooks/ eval/ web/ docker/ tests/ docs/ results/`, with the API inside `src/text2sql/api/`.

## 4. Shared components

**Schema serializer.** `CREATE TABLE` statements (columns, types, PK/FK), deterministically ordered. Switches drive the ablation (§6): `tables` (all | relevant), `columns` (all | pruned), `sample_values` (0 | 3 rows).

**Prompt.** The model's chat template. System message: "Write one SQLite query. Return it in a ```sql block." User message: schema + question. Few-shot uses 3 fixed train examples from other DBs. Greedy decoding, `max_new_tokens=256`, fixed seed.

**Read-only executor (security-critical, tested with hostile inputs in SQL-2 and again through the API in SQL-5).** Layers, outermost first:
1. `sqlglot` parse: exactly one statement, whose root is `SELECT` or `WITH…SELECT`. Anything else is rejected before execution.
2. SQLite opened with a `file:…?mode=ro` URI and `PRAGMA query_only=ON`.
3. A `set_authorizer` callback that allows only read, select and function actions. **This is the real guarantee.** The parser could in principle be fooled; the engine-level authorizer cannot, so `ATTACH`, `PRAGMA` writes and `load_extension` are all denied.
4. A `set_progress_handler` timeout (default 5 s) and a `fetchmany` row cap (default 1,000) with a `truncated` flag.

**Metrics.** **Execution accuracy (EX)** is the primary metric. Predicted and gold results are compared as multisets of rows (as ordered lists only if the gold query has `ORDER BY`), with a float tolerance. Also reported:
- valid-SQL rate, execution-failure rate and timeout rate
- per-difficulty EX (Spider's easy / medium / hard / extra)
- exact-set-match from Spider's official evaluator, as a secondary column where useful
- an error taxonomy: syntax, unknown table/column, execution failure, timeout, wrong result, empty output, no SQL block

Statistics: a bootstrap 95% CI per system, and a **paired** bootstrap CI plus an exact McNemar test for each pairwise comparison (RAG's bootstrap code, copied with its tests). Raw outputs are stored per run under `results/`, so every table regenerates. Spider's test-suite accuracy is a stretch extra, used only if its databases are obtainable.

**Logging.** Structured JSON logs (request ID, model, latency) in the API and the eval runs.

## 5. Reward design (new topic, explained)

GRPO samples a *group* of G completions for each prompt and scores each one with a reward. A completion's *advantage* is its reward minus the group mean (normalised by the group's standard deviation), and the update pushes probability toward completions that beat their group. A KL term keeps the policy close to the SFT model. GRPO needs no separate value network, which is why it fits on a T4 where PPO usually doesn't. The reward therefore only has to **rank** completions within a group well.

Composite reward per completion. These weights are the starting point; they are tuned only on val:

| Component | Value | Checks |
|---|---|---|
| Format | 0.1 | Exactly one ```sql block and nothing else significant |
| Validity | 0.2 | Parses as a single SELECT and executes without error within the timeout |
| Execution match | 1.0 | Same result as gold (EX definition above) |
| Partial credit | ≤0.3, only when there is no match | 0.5 × Jaccard of selected columns (parsed) + 0.5 × Jaccard of result rows; **zeroed if the query returns more than 5× the gold row count** |

Each component is logged separately, so the reward-component curves exist (PDF metric).

**Known hacking routes and their guards** (each gets a unit test): `SELECT *` to farm row overlap (row-count guard), `LIMIT` tricks, constant queries, emitting several statements, and extremely long or empty outputs. During training, 50 rollouts are sampled at fixed steps and a script checks them for these patterns. Findings go in the report (P1-R09). **Held-out EX on val, not training reward, decides what counts as better.**

**DPO fallback.** If the §7 spike's go/no-go rule fails, I sample N completions per train prompt from SFT, rank them with the same reward, take best-vs-worst pairs and train DPO. The result is labelled **DPO** everywhere (P1-R38, R39).

## 6. Schema-linking ablation (P1-M7)

Four prompt variants, evaluated **for each model** (base, SFT, RL) on test, with EX deltas against full schema, n, and paired CIs:

| Variant | Tables | Columns | Sample values |
|---|---|---|---|
| (a) full | all | all | none |
| (b) relevant-table subset | tables used by gold SQL | all | none |
| (c) column-pruned | tables used by gold SQL | gold columns + PK/FK | none |
| (d) sample-value hints | all | all | 3 rows per table |

(b) and (c) are **oracle** linkings derived from gold SQL, so they are upper bounds on what a linker could give, and they are labelled that way in the report. A learned linker is out of scope; the ablation tells us whether one would be worth building. Gemini is not ablated (free-tier quota).

## 7. Compute plan and GRPO feasibility spike

### Estimates (not measurements; the report replaces them with measured numbers)

| Step | Where | Estimate |
|---|---|---|
| SFT, ~6.5k examples, 1–2 epochs, seq ≤1,536, LoRA r=16 | T4 | 1–3 h, Drive checkpoint every 200 steps |
| GRPO, ~1–2k prompts, G=4–8, completion ≤192 tokens | T4 | Several sessions, resumable |
| Eval, 1,034 q per HF model per prompt variant, batched | T4 | 10–30 min each (×12 for the ablation) |
| Gemini few-shot, 1,034 q | API, free tier | Days at free-tier daily caps; cached, so it resumes |
| GGUF eval + latency, per variant | Laptop CPU | ~1–2 h each, in the background |

### GRPO spike (part of SQL-1, run in the Colab notebook)

The goal is to decide **GRPO or DPO** with evidence before SQL-4, using under one free T4 session.

- **Inputs:** a tiny SQLite DB and 16 questions written for the test suite and kept in the repo (no dataset download). Each prompt is padded with a realistic schema to about 1,000 tokens, so memory numbers reflect real Spider prompts. The model is the chosen base in 4-bit, with LoRA r=16.
- **Run:**
  1. 5 SFT steps.
  2. GRPO with a stub reward (format plus executes, using the executor prototype), sweeping G ∈ {4, 6, 8} at completion ≤192 tokens: 5 steps each, first with Unsloth + vLLM `fast_inference`, then plain TRL if that fails.
  3. Save to Drive, restart the runtime, resume, and check that the step counter, optimizer state and RNG continue (this is also the P1-M2 resume criterion).
- **Recorded to `results/spike/*.json`:** peak VRAM (`torch.cuda.max_memory_allocated`), seconds per step, any out-of-memory errors, library versions and GPU name.
- **Go/no-go rule:** **GRPO** if G ≥ 4 fits without out-of-memory errors at ≤1,000 prompt + 192 completion tokens **and** the projected time for 300 GRPO steps is ≤ 6 T4 sessions (≈ 18 GPU-h). Otherwise **DPO**. The spike says nothing about whether the reward works; that is SQL-4's job.

### Spike result (measured, 2026-11-25): GRPO

Evidence: `results/spike/128c34a67a22/` (config hash of `configs/spike.yaml`). Tesla T4, Python
3.13.16, torch 2.14.0, transformers 5.22.2, TRL 1.15.0, Unsloth 2026.11.11 (`pip-freeze.txt`).

| Trial (5 steps, ~1,026 prompt tokens) | Backend | Result | s/step (median, excl. step 1) | Peak allocated |
|---|---|---|---|---|
| SFT | Unsloth | ok | 1.18 | 1.57 GiB |
| GRPO G=4 | Unsloth | ok | 17.51 | 2.08 GiB |
| GRPO G=6 | Unsloth | ok | 25.59 | 2.49 GiB |
| GRPO G=8 | Unsloth | ok | 26.74 | 2.89 GiB |
| all four | Unsloth + vLLM | environment failure (vLLM 0.34 needs `vllm-bnb-plugin` for 4-bit), not OOM | – | – |

- **Decision: GRPO**, G=4, plain Unsloth (no vLLM). Projection: 17.51 s × length scale 2.21
  (mean completion 86.7 of 192 tokens, scaled up to be conservative, decision E6) × 300 steps =
  **3.23 h ≈ 2 sessions**, within the 18 h budget. vLLM was not needed, so the plugin was not added.
- **Resume (P1-M2):** trained to step 3, checkpoint saved, process killed, session restarted;
  resumed from `checkpoint-3` with optimizer and RNG state and ran exactly 2 more steps to step 5
  (`resume_check.json`, `ok: true`). `DONE.json` is written only when the decision exists and
  the resume check passed.
- **Fix found on the way:** the first resume attempt crashed because the resume path imported TRL
  before Unsloth, so stock TRL cast the 4-bit LoRA adapters to bf16 under the fp16 GradScaler.
  Fixed in 0.1.3 (model loaded before TRL, precision pre-flight before step 1).
- **Provenance:** the four Unsloth trials ran with package 0.1.1, the resume test and the vLLM
  retries with 0.1.3 (each trial records its `text2sql` version). Library versions are identical
  across both sessions, and the trial code path is unchanged between 0.1.1 and 0.1.3.
- The spike measures feasibility only, not reward quality (SQL-4).

## 8. Milestone plan (tracker v2)

| ID | Contents | Done when |
|---|---|---|
| SQL-1 | This design; repo scaffold copied from RAG standards (uv, ruff, mypy strict, pytest + coverage, pre-commit, gitleaks, GitHub Actions workflow); YAML config schema, seed handling, logging; Colab notebook v0 (Drive mount, pinned install, checkpoint/resume); GRPO spike | Design approved. **Local:** a fresh clone installs and passes lint, types and the smoke tests. **Remote:** private repo `text-to-sql` created (authorised, decision E), `main` pushed after local checks pass, CI green. The notebook resumes from a Drive checkpoint, and the spike JSON plus a go/no-go note are recorded |
| SQL-2 | Spider download + checksum, manifest and splits, serializer, executor, EX + exact-set-match + taxonomy, baselines incl. Gemini | Gold SQL = 100% EX. One command reproduces the baselines (JSON + plot). Every failure categorised. Hostile-SQL tests pass |
| SQL-3 | SFT | The run completes or resumes, with a **documented interrupt-and-resume test**. EX on val/test via the harness; config committed |
| SQL-4 | Reward + GRPO/DPO + ablation | Reward unit tests pass. Component curves logged. Hacking write-up. Base vs SFT vs RL table with CIs. Ablation table for each model with n |
| SQL-5 | GGUF F16/Q8_0/Q4_K_M + benchmark (EX, reliability, tokens/s, TTFT, peak memory, with and without KV cache, plus a KV-cache explanation); FastAPI + model loader; React UI (query, DB/schema picker, SQL view, execute, result table, model compare, latency and metrics panels, error states); Docker + compose; CI builds images; free-tier CPU deployment where feasible | Trade-off table on documented hardware. End-to-end query works with the real model, and every error path shows a clear message. API tests include hostile SQL. `docker compose up` works from a clean clone. Any deployed app is verified with a real query, or a fallback is documented. Coverage report produced |
| SQL-6 | HF model + card, technical report (PDF section list), README (19 points) with inference-reproduction steps, diagrams, screenshots/video, repo public | PDF §14 checklist ticked for P1. Owner approves HF publishing (namespace `Manish1806`) and making the repo public. Resume bullets only from the claim ledger |

## 9. Background reading (P1-M1)

DeepSeekMath (Shao et al., 2024: GRPO); Spider (Yu et al., 2018); BIRD (Li et al., 2023); QLoRA (Dettmers et al., 2023); DPO (Rafailov et al., 2023). The report's background and related-work sections cite these. Before SQL-4 I'll walk through GRPO with the owner, using the spike's real numbers.

## 10. Final decisions (owner, 2026-11-25)

| # | Decision |
|---|---|
| A | Base model **Qwen2.5-Coder-1.5B-Instruct** (Apache-2.0). Do not switch to 3B |
| B | Benchmark **Spider dev only**. BIRD mini-dev excluded from required scope (optional later, never delaying milestones) |
| C | Gemini reference **`gemini-3.5-flash-lite`**, key from `T2S_GEMINI_API_KEY`, free tier only |
| D | Hugging Face namespace **`Manish1806`** (model repo `Manish1806/<name>` at SQL-6; nothing published before SQL-6 approval) |
| E | Private GitHub repo **`text-to-sql`** under the authenticated account; initial `main` push after SQL-1 local checks pass; Actions enabled; stays private; no force-push |
| F | GRPO spike and go/no-go rule in §7 accepted as written. Feasibility is not evidence of reward quality. A failed GRPO spike is recorded and the rule applied before switching to DPO |

## 11. SQL-2: data, evaluation harness, baselines and error analysis (2026-11-25 … 11-28)

Package version at the end of SQL-2: `text2sql` 0.2.5. All numbers below are copied from files in
`results/sql2/` and `data/`; nothing is estimated.

### 11.1 Data preparation and splits

- **Source:** the official Spider 1.0 zip (Drive file `1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J`, linked from
  yale-lily.github.io/spider), pinned by SHA-256 `00636695…c85b121b` in `configs/data.yaml`.
  Licence CC BY-SA 4.0. The zip and the databases are downloaded by script and never committed.
- **Manifest:** `data/manifest.json` (config hash `9cdf42542ade`, seed 1234) records every question
  ID per split, every database's SHA-256, the SHA-256 of `dev.json`, `tables.json` and
  `train_spider.json`, and the excluded items. `data/stats.json` holds split statistics.
  Command: `python -m text2sql.data download|extract|prepare`.

| Split | Source | Questions | DBs | easy / medium / hard / extra | Use |
|---|---|---|---|---|---|
| train | `train_spider.json` minus val DBs, minus 3 broken gold | 6,514 | 133 | 1,611 / 2,596 / 1,349 / 958 | SFT, RL prompts, few-shot demos |
| val | 7 held-out train DBs, chosen by seed (target ≈450 questions) | 483 | 7 | 83 / 181 / 111 / 108 | SQL-3/4 selection and tuning |
| test | Spider dev (`dev.json`) | 1,034 | 20 | 248 / 446 / 174 / 166 | final numbers only |

Val DBs: culture_company, department_store, dorm_1, hr_1, musical, pilot_record,
tracking_grants_for_research. Whole databases are held out, so no schema crosses a split.
Excluded (gold fails on its own database): `train_spider-3153` (no such table), `-4513` and `-4514`
(ORDER BY before INTERSECT). `train_others.json` and the Spider test set are not used (decision B).

### 11.2 Evaluation protocol

- **Evaluator:** the official `taoyds/test-suite-sql-eval` code, vendored byte-identical at
  commit `e97acc54` in `src/text2sql/eval/spider_official/`, with a thin adapter
  (`eval/official.py`).
  - **EM** (exact-set match) is computed by upstream `process_sql` + `Evaluator`.
  - **EX** uses upstream preprocessing and upstream `result_eq`, but executes through our read-only
    executor (§4: parse check, `mode=ro`, authorizer, 30 s timeout, 1,000,000-row cap during
    evaluation). Our executor decodes text as UTF-8 with errors ignored, like upstream.
- **`value_placeholder`:** upstream's evaluation option is on in the official setting, and all
  reported test numbers use it. `--no-value-placeholder` exists for SQL-3 validation and SQL-4
  rewards (owner-approved), and every `metrics.json` records the setting used.
- **Tokenization:** upstream calls NLTK `word_tokenize`; we pass `preserve_line=True` so no
  `punkt` download is needed. Both settings give identical tokens on all 11,840 Spider SQL strings
  (train, others, dev, test; checked 2026-11-25 with NLTK 3.9.2).
- **EX here is `ex_single_db`:** execution match on the one original Spider database per question.
  It is **not** official Test Suite Accuracy, which runs each query on many distilled database
  variants and so catches queries that are right only by coincidence. Test-suite databases were not
  used, so our EX is an upper bound on test-suite EX. All tables and docs use the name `ex_single_db`.
- **Why EX is primary:** EM ignores values and penalises correct SQL written in a different but
  equivalent form. On test, 291 Qwen zero-shot answers (28.1% of questions) are EX-correct but
  EM-wrong (§11.7).
- **Gold sanity check:** gold SQL scored as predictions gives EX = EM = 100% on test (1,034, with
  placeholder), val (483) and train (6,514; both without placeholder). It was repeated on Colab
  (SQLite 3.45.1) with 100% on test. Files: `results/sql2/gold_check_*.json`.
- **Denominators:** every rate divides by all questions in the run (n), including questions with no
  SQL or a failed generation, which count as wrong. Nothing is dropped.
- **Outcomes (exactly one per item):** correct, wrong_result, empty_result, execution_error,
  syntax_error, rejected, timeout, no_sql, generation_error.
- **Statistics:** bootstrap 95% CIs (10,000 resamples) clustered by **database**, because questions
  on the same database are correlated. Pairwise comparisons use a paired cluster bootstrap CI,
  an exact McNemar test and Holm correction across the comparisons in each table (code copied
  from RAG with its tests).

### 11.3 Generation setup (identical for every system)

- **Prompt:** the same template (`prompt_version` recorded per run), with the question's full
  database schema serialised as `CREATE TABLE` statements. Few-shot runs add 3 fixed train
  demonstrations (seed 1234, one each of easy/medium/hard, three different databases, so none
  shares a database with any val or test question). Each demonstration shows only the tables its
  gold SQL uses (max 1,500 schema characters). `python -m text2sql.generate shots` prints them.
- **Decoding:** greedy / temperature 0, `max_new_tokens` 256. The SQL is the first fenced ```sql
  block; if there is no block, the outcome is `no_sql`.
- **Hugging Face runs:** Colab T4, fp16, with an explicit `GenerationConfig` (do_sample=False,
  num_beams=1, repetition_penalty=1.0). Transformers 5.22.1 only fills unset fields from the
  model's defaults, which was checked in its source, so Qwen's sampling defaults were not applied.
  Model revision `2e1fd397…` (backfilled in `results/sql2/qwen_provenance.json`, because 0.2.0
  recorded `null`; 0.2.1 resolves and pins the revision before loading).
- **Runner:** resumable JSONL. Retries are bounded (`max_failed_runs: 3`). Fatal errors (quota,
  billing risk, auth) stop the run instead of being written as wrong answers.

### 11.4 Baselines, providers and the 200-question subset

| Run (experiment ID) | Model | Where | Questions |
|---|---|---|---|
| `base_zero_shot-9e1ee1d9a9` | Qwen/Qwen2.5-Coder-1.5B-Instruct, 0-shot | Colab T4, fp16 | 1,034 |
| `base_few_shot-ee49648c0b` | same, 3-shot | Colab T4, fp16 | 1,034 |
| `groq_qwen27b_few_shot-bee4e73a84` | `qwen/qwen3.8-27b`, instruct mode (`reasoning_effort: none`), 3-shot | Groq free plan | 200 |
| `gemini_pool_few_shot-a267a38106` | **mixed Gemini pool**, 3-shot: answered by `gemini-3.1-flash-lite` 178, `gemini-3.5-flash-lite` 20, failed 2 | Google AI Studio free tier | 200 |

- **Subset:** free-tier daily quotas made 1,034 API calls per model impractical (owner decision
  2026-11-26). Every API model uses the **same** seeded subset, stratified by difficulty
  (`subset_seed` 1234; easy 48, medium 86, hard 34, extra 32; all 20 dev databases; ID-list hash
  `7565f0dcbd736bdd`). The Qwen runs are also reported on those 200 IDs for paired comparisons.
  **Subset numbers are not full-Spider-dev numbers** and are reported in their own table.
- **The Gemini result is a mixed-model result.** Decision C named `gemini-3.5-flash-lite`, but its
  owner-verified free quota is 20 requests/day. To finish the subset in one day (owner decision
  2026-11-28), each question went to the first pool model with quota left. The answering model is
  stored on every prediction, and `comparison.md` labels the row as mixed.
  - Per-model EX on the questions each model answered: 3.5 Flash-Lite 20/20 and 3.1 Flash-Lite 81.5%
    (145/178). These are different questions, so they are **not comparable**.
  - A single-model `gemini-3.5-flash-lite` result on all 200 questions does **not** exist.
- **Two Gemini questions were never attempted** (`dev-1028`, `dev-1030`). The run stopped at
  198/200, and the owner chose to skip them rather than resume on another day. They are scored as
  `generation_error`, so n stays 200 and the pool's EX can only be understated, by at most 1 point.
- **Free-tier rules (₹0 spend):** limits come from official docs or the owner's console, and each
  model's source is recorded with a `basis` (owner_console, official_docs, assumed,
  provider_enforced). The application enforces limits below them, with per-model request ledgers,
  live Groq `x-ratelimit-*` checks and a billing-risk stop. Details:
  `docs/sql2_free_api_providers.md`.
  - Groq used 200 requests and 145,001 tokens.
  - Gemini 3.1 Flash-Lite accepted 200 requests in one day without a quota error, so its real limit
    is above 200 (the 20/day assumption was too conservative).
  - Keys are read only from environment variables or Colab Secrets and are never logged or stored.
  - API outputs are never used as training data, as the provider terms require.
- **Latency:** Groq's `gen_latency_ms` includes the client's own pacing waits (bug fixed in 0.2.4),
  so only its p50 (469 ms) approximates call time. The Gemini pool's latencies (0.2.4) time only
  the provider call: p50 0.94 s, p95 31.7 s. Latency is not compared across systems in SQL-2.

### 11.5 Results (official setting, `value_placeholder` on)

Full test split (n = 1,034):

| System | EX `ex_single_db` (95% CI) | EM | exec errors | empty | no SQL |
|---|---|---|---|---|---|
| Qwen-1.5B 0-shot | **63.5** (54.9–72.6) | 36.2 | 17.3 | 8.7 | 0.5 |
| Qwen-1.5B 3-shot | **64.9** (57.0–73.4) | 50.9 | 15.6 | 7.2 | 0.5 |

3-shot vs 0-shot: +1.4 EX points, 95% CI −1.8 to +4.6, McNemar p = 0.34 (84 vs 98 discordant):
**not significant**. EM rises 14.7 points: demonstrations change the SQL's form much more than its
correctness.

Shared subset (n = 200; not comparable to the full-split numbers):

| System | EX (95% CI) | EM | exec errors |
|---|---|---|---|
| Qwen-1.5B 0-shot | 67.0 (55.5–79.3) | 42.0 | 16.0 |
| Qwen-1.5B 3-shot | 63.5 (51.2–77.0) | 52.5 | 13.0 |
| Groq qwen3.8-27b 3-shot | **82.0** (75.7–89.1) | 68.0 | 0.0 |
| Gemini pool 3-shot (mixed) | **82.5** (75.9–89.5) | 78.0 | 0.0 |

- Both API systems beat both Qwen-1.5B runs by 15.0 to 19.0 points (all McNemar p < 1e-5,
  significant after Holm).
- Groq vs the Gemini pool: +0.5, CI −3.6 to +4.2, p = 1.0, **not significant**.
- Per-difficulty EX and every paired comparison are in `results/sql2/comparison.md`, with the
  plot in `ex_by_difficulty.png`.

### 11.6 Error taxonomy

`text2sql.eval.taxonomy` (command `python -m text2sql.eval errors`) labels **every failed item**
(EX = 0) with **one or more** of 18 categories, using deterministic rules. Inputs:

1. the harness outcome and SQLite's error text;
2. the official evaluator's per-clause F1, **only when its parser could read the prediction**
   (it returns all zeros for unparsable SQL, which would otherwise invent clause errors);
3. a `sqlglot` structural comparison with the gold query: tables, joins, column names outside JOIN
   keys, aggregates, number of WHERE predicates, GROUP BY columns over every SELECT,
   ORDER BY/LIMIT, nesting and set operations, and literals. Spider's double-quoted strings are
   read as values, as SQLite and the official tokenizer read them.

| Category | Rule |
|---|---|
| `schema_linking` | umbrella: any of the next four |
| `unknown_column` | SQLite "no such column" |
| `unknown_table` | SQLite "no such table" |
| `column_selection` | official SELECT mismatch (parsed predictions), a column the gold does not use, or a different number of SELECT expressions |
| `table_selection` | the set of tables read differs from gold |
| `join` | different number of joins over the same tables, or an ambiguous-column error |
| `aggregation` | aggregate functions differ, official SELECT differs only in aggregates, or aggregate misuse |
| `filter` | WHERE present/absent or number-of-conditions mismatch, or official WHERE mismatch |
| `group_having` | GROUP BY/HAVING present/absent or column mismatch, or official GROUP mismatch |
| `order_limit` | ORDER BY/LIMIT present/absent mismatch or official ORDER mismatch |
| `nested_or_set` | nested SELECT or INTERSECT/UNION/EXCEPT mismatch, or official IUEN mismatch |
| `values_or_literals` | EM = 1 but EX = 0 (EM ignores values), or a literal the gold does not use |
| `syntax_or_format` | unparsable or rejected SQL |
| `execution_failure` | any SQLite runtime error or timeout |
| `empty_result` | no rows where gold returns rows |
| `generation_failure` | no ```sql block, or the model call failed |
| `wrong_database` | not applicable: the database is given (always 0) |
| `other` | failure that no rule explains |

**Manual validation** (`results/sql2/error_analysis_review.md`): four rounds against gold SQL.
- Rounds 1–3 (14 + 24 + 16 items) found and fixed rule bugs:
  - double-quoted strings were read as columns;
  - join keys were counted as wrong columns;
  - one missing condition fired three labels;
  - wrong-case literals were missed.
- Round 4 was **blind** (16 unseen failures, 4 per run): every label matched a real difference;
  2 were borderline and 1 incomplete. Each bug found has a regression test
  (`tests/unit/test_taxonomy.py`).
- Final state: every failure in all four runs has at least one label (`other` = 0).

**Limitations:**
- Labels describe differences from the gold query, not proof of a semantic error.
- Some Spider gold queries are themselves debatable (e.g. `dev-0066`, `dev-0897`) but still count
  against the prediction.
- Labels overlap, so shares add up to more than 100%.
- The rules were refined on the same runs they label (mitigated by the blind round).

### 11.7 Error-analysis findings

Counts, with the share **of that run's failures** and the share **of all its questions**:

| Label | Qwen-1.5B 0-shot | Qwen-1.5B 3-shot | Groq qwen3.8-27b | Gemini pool |
|---|---|---|---|---|
| failures / questions | 377 / 1,034 | 363 / 1,034 | 36 / 200 | 35 / 200 |
| `schema_linking` | 312 (83% · 30.2%) | 308 (85% · 29.8%) | 25 (69% · 12.5%) | 21 (60% · 10.5%) |
| `unknown_column` | 170 (45% · 16.4%) | 153 (42% · 14.8%) | 0 | 0 |
| `unknown_table` | 3 (1% · 0.3%) | 5 (1% · 0.5%) | 0 | 0 |
| `column_selection` | 162 (43% · 15.7%) | 191 (53% · 18.5%) | 22 (61% · 11.0%) | 20 (57% · 10.0%) |
| `table_selection` | 191 (51% · 18.5%) | 184 (51% · 17.8%) | 10 (28% · 5.0%) | 4 (11% · 2.0%) |
| `join` | 43 (11% · 4.2%) | 47 (13% · 4.5%) | 2 (6% · 1.0%) | 4 (11% · 2.0%) |
| `aggregation` | 69 (18% · 6.7%) | 70 (19% · 6.8%) | 3 (8% · 1.5%) | 5 (14% · 2.5%) |
| `filter` | 119 (32% · 11.5%) | 140 (39% · 13.5%) | 9 (25% · 4.5%) | 10 (29% · 5.0%) |
| `group_having` | 76 (20% · 7.4%) | 64 (18% · 6.2%) | 11 (31% · 5.5%) | 7 (20% · 3.5%) |
| `order_limit` | 40 (11% · 3.9%) | 34 (9% · 3.3%) | 3 (8% · 1.5%) | 3 (9% · 1.5%) |
| `nested_or_set` | 94 (25% · 9.1%) | 89 (25% · 8.6%) | 10 (28% · 5.0%) | 9 (26% · 4.5%) |
| `values_or_literals` | 75 (20% · 7.3%) | 71 (20% · 6.9%) | 12 (33% · 6.0%) | 13 (37% · 6.5%) |
| `syntax_or_format` | 0 | 0 | 0 | 0 |
| `execution_failure` | 179 (47% · 17.3%) | 161 (44% · 15.6%) | 0 | 0 |
| `empty_result` | 48 (13% · 4.6%) | 34 (9% · 3.3%) | 6 (17% · 3.0%) | 8 (23% · 4.0%) |
| `generation_failure` | 5 (1% · 0.5%) | 5 (1% · 0.5%) | 0 | 2 (6% · 1.0%) |
| `wrong_database` | 0 | 0 | 0 | 0 |
| `other` | 0 | 0 | 0 | 0 |
| EX right, EM wrong (not failures) | 291 (28.1% of questions) | 160 (15.5%) | 35 (17.5%) | 17 (8.5%) |

The two Qwen-1.5B columns are on 1,034 questions; the two API columns are on the 200-question
subset, so compare the "of all questions" shares across them only with that in mind.

1. **Schema linking dominates for the 1.5B model.** About 30% of all test questions fail with a
   linking error. 170 of the 179 zero-shot execution errors (95%) and 153 of 161 few-shot ones
   (95%) are "no such column", typically taking a column from the wrong table
   (e.g. `Name` from `poker_player` instead of `people`). The API models produce 0 unknown columns.
2. **The large models fail on semantics, not on the schema:** wrong literal values (12–13
   failures; case such as `'JetBlue'` vs `'Jetblue'`, which SQLite compares strictly), choosing
   among plausible columns, GROUP BY keys, and set-operation logic.
3. **Few-shot demonstrations barely help the 1.5B model** (EX +1.4, not significant), and they
   leak twice: `dev-0703` and `dev-0771` copy the column `date_formed` from a demonstration's
   schema, and both are wrong. Leakage was 0 for zero-shot, Groq and the Gemini pool.
4. **Implication for SQL-3/4 (to test, not a claim):** the largest headroom is schema grounding,
   i.e. using only columns that exist and joining to the table that owns them. SQL-4's
   relevant-tables and pruned-columns ablation (§6) measures this directly.

### 11.8 Reproducibility and artifacts

| What | Where |
|---|---|
| Raw generations (`predictions.jsonl`), scored items (`items.jsonl`), `meta.json`, `metrics.json`, quota ledgers | Drive `MyDrive/text2sql/sql2/<experiment_id>/` (approved: raw predictions are not committed) |
| Comparison tables, CIs, paired tests, plot | `results/sql2/comparison.{json,md}`, `ex_by_difficulty.png` |
| Error analysis + manual validation | `results/sql2/error_analysis.{json,md}`, `error_analysis_review.md` |
| Gold checks, Qwen provenance, API run notes | `results/sql2/gold_check_*.json`, `qwen_provenance.json`, `api_runs_notes.json` |
| Configs | `configs/data.yaml`, `configs/sql2_baselines.yaml` |
| Notebook (generation on Colab) | `notebooks/sql2_baselines.ipynb` + `notebooks/requirements-sql2.txt` |

```bash
python -m text2sql.eval evaluate --spider-root DIR/spider_data --manifest data/manifest.json --run RUN_DIR
python -m text2sql.eval compare  --runs RUN_DIR... --out results/sql2
python -m text2sql.eval errors   --spider-root DIR/spider_data --manifest data/manifest.json --runs RUN_DIR... --out results/sql2
```

**Reproduction check (2026-11-28):** all four runs were re-scored from their `predictions.jsonl` on
the laptop (SQLite 3.53.1). Results:

- `error_analysis.json` regenerated from the stored items is identical.
- 1,034/1,034, 200/200 and 200/200 items reproduced identically, and EX, EM and the CIs are
  identical for all four runs.
- **One item differs** in the 3-shot Qwen run. `dev-0227` is an execution error ("no such column")
  under Colab's SQLite 3.45.1 but executes (wrong result) under 3.53.1. Its query references an
  outer column inside a subquery's GROUP BY. Its EX is 0 either way, so only the outcome breakdown
  moves (execution_error 161 → 160, wrong_result 163 → 164).
- The committed results keep the stored scores. The Qwen runs were scored on Colab. The API runs
  were most likely scored on the laptop: their execution latencies show the 16 ms Windows timer
  step, but the scoring machine was not recorded then.
- From 0.2.5, `metrics.json` records `scoring_env` (SQLite, Python, platform), and execution
  latency uses `perf_counter` (`time.monotonic` has 16 ms resolution on Windows). Execution
  latencies in the stored API runs are therefore coarse; they are not used for any claim.
- A scan of the API runs found no prediction with the `dev-0227` construct (one standard correlated
  `NOT EXISTS`). The API runs were not re-scored under 3.45.1.

### 11.9 Departures from §2/§4

| Design said | SQL-2 did | Why |
|---|---|---|
| val ≈ 10 DBs / ≈450 q | 7 DBs / 483 q | seeded whole-DB selection until the question target was met |
| EX with own multiset compare and float tolerance | upstream `result_eq` through our executor | comparable to published Spider numbers |
| Raw outputs under `results/` | raw on Drive, aggregates committed | size; tables regenerate from Drive |
| Gemini few-shot on 1,034 q (`gemini-3.5-flash-lite`) | 200-q subset, mixed pool (3.1 FL 178 / 3.5 FL 20) | free-tier quota (20/day for 3.5 FL); labelled mixed everywhere |
| Gemini as the only external reference | plus Groq `qwen/qwen3.8-27b` | owner decision: a second free reference, same subset and prompt |
| Taxonomy: 7 coarse classes | 18 multi-label categories | needed to explain wrong results, not just crashes |

## 12. SQL-3: QLoRA supervised fine-tuning (plan fixed 2026-11-28, before any training)

Package 0.3.0. This section is written **before** training, so the protocol and the selection
rule cannot be tuned to the results. Results are added as §12.6 after the run.

### 12.1 Data
- One row per train question (6,514; no val or test database; checked again in code).
- **Prompt = exactly the zero-shot inference prompt** (system message, then full schema and
  question). A unit test asserts that it equals what `generate` sends. The fine-tuned model is
  therefore evaluated on the format it was trained on, and compares directly with base zero-shot.
- **Target** = ```` ```sql <gold>``` ````, with gold whitespace collapsed outside quoted text and
  trailing `;` removed. This changes 4,819 of 6,514 queries textually and **0** execution results
  (the 4,819 changed queries were re-executed, rows and order compared, 2026-11-28; the other
  1,695 have unchanged text).
- **Loss on the answer only** (TRL prompt/completion format). A pre-flight check decodes the
  trained tokens of a collated row and aborts unless they hold the ```` ```sql ```` answer and no
  prompt text.
- Longest row ≈ 8.0k characters. `max_seq_length` is 3,072, and `prepare` aborts if any rendered
  row is longer, because TRL would otherwise truncate the SQL silently.
- No API output is used (provider terms). The rows are fingerprinted (SHA-256) and the
  fingerprint is recorded with every session.

### 12.2 Training (`configs/sql3_sft.yaml`, hash `06bd7994c89a`)

| Setting | Value | Why |
|---|---|---|
| Base | Qwen2.5-Coder-1.5B-Instruct @ `2e1fd397…` | same weights as SQL-2 |
| Quantization | 4-bit NF4 (Unsloth), LoRA r=16, α=32, dropout 0, all linear projections | QLoRA (R02); fits a T4 |
| Precision | fp16 + GradScaler, float32 LoRA weights (pre-flight checked) | T4 has no bf16 (SQL-1 lesson) |
| Memory | Unsloth gradient checkpointing, 8-bit AdamW, micro-batch 2 | R41 |
| Batch | 2 × 8 gradient accumulation = 16, padded; packing and padding-free off | Unsloth enables padding-free by itself when unset; switched off explicitly (2026-11-30, before any training step) so that one example can never attend to another |
| Schedule | 2 epochs = 816 steps, lr 2e-4, cosine, 25 warmup steps, grad-norm clip 1.0 | |
| Checkpoints | Drive, every 102 steps, all kept | R35, and val candidates |
| Seed | 1234 (model init, data order, `data_seed`) | R28 |
| Logging | `train_log.jsonl` and `sessions.jsonl` on Drive (canonical), plus MLflow file store `MyDrive/text2sql/mlruns` (D8) | R16 |

Required trainer settings that the installed TRL does not recognise abort the run instead of
being dropped. A finished stage (`DONE.json`) is never retrained (R37).

**Library versions** (corrected 2026-11-30, before any training): Unsloth 2026.11.11,
Transformers 5.17.0, TRL 1.15.0, PEFT 0.21.2, bitsandbytes 0.50.2, in
`notebooks/requirements-sql3.txt`. The first version pinned Transformers 5.22.2 from the SQL-1
freeze and could not be installed: Unsloth allows at most 5.17.0. The spike environment also held
vLLM, installed after Unsloth, which most likely replaced it. Training runs in an isolated virtual
environment that reuses Colab's torch; evaluation runs in stock Colab, like SQL-2. Both
environments are frozen to Drive.

### 12.3 Interrupt-and-resume test (P1-R27/R36; tracker done-when)

1. Training is hard-killed (`os._exit`, like a dropped runtime) at **step 350**, between the
   checkpoints at 306 and 408.
2. The owner then deletes the Colab runtime, and a fresh one resumes from `checkpoint-306` on Drive.

`resume_check.json` passes only if all of the following hold:
- the resumed session started at 306;
- it ran exactly 816 − 306 = 510 steps;
- optimizer, scheduler and RNG state were present;
- training ended at step 816;
- the losses logged by both sessions for the re-trained steps 310–345 agree within 0.02 absolute.

The loss comparison catches a resume that restored the counters but not the data order or the
optimizer state.

### 12.4 Checkpoint selection (rule fixed now)

- **Candidates:** checkpoints 204, 408, 612 and 816 (every half epoch).
- **Val runs:** each candidate's adapter is merged into the **fp16** base and decoded exactly like
  the SQL-2 baselines (greedy, 256 tokens, batch 8, zero-shot prompt). Val (483 questions) is
  scored with `value_placeholder` off, the approved selection setting. The base model is run on
  val as a reference.
- **Selected:** the **highest val EX; a tie goes to the earlier step**. Implemented in
  `text2sql.train.sft_data.choose_best` and applied by `python -m text2sql.train report`.
- **Test** (official setting) is generated **once**, for the selected checkpoint only.

### 12.5 Comparison plan

- **Main comparison:** SFT vs base zero-shot on the full test split (n = 1,034). Both are
  generated in the same Colab environment, and the base model is re-run there. The SQL-2 base
  run is the cross-check, because Colab's image may have changed since. The comparison
  uses a paired cluster bootstrap CI, exact McNemar and Holm (§11.2).
- **Also reported:** SFT vs base 3-shot on the full split, and the 200-question subset table
  next to Groq and the Gemini pool.
- **Error analysis:** the SQL-2 taxonomy on the SFT test run, compared category by category with
  base zero-shot (does SFT reduce schema-linking errors? §11.7 finding 4).
- **Claim rule:** improvements are claimed only where the paired CI excludes 0. Nothing about
  GRPO is claimed in SQL-3.

### 12.6 Results (2026-12-01)

Numbers come from `results/sql3/` and the Drive run folders.

**Training.** 816/816 steps on a Tesla T4 in two sessions, 4,146.5 s wall time in total (including
44 steps trained twice for the resume test). Peak reserved memory 1.986 GiB of 14.563 GiB (R41).
Final logged training loss 0.031 (one logging window). Token lengths: p50 304, p99 2,084, max 2,219;
0 rows over 3,072. No required setting was ignored by TRL.

**Resume test: passed** (`resume_check.json`). Killed at step 350; a new runtime resumed from
checkpoint-306 with optimizer and RNG state, ran exactly 510 steps and ended at 816. The eight losses
logged twice (steps 310-345) differ by at most 0.0024 (tolerance 0.02).

**Selection (val, n = 483, `value_placeholder` off).**

| Checkpoint | 204 | 408 | 612 | **816** | base 0-shot |
|---|---|---|---|---|---|
| EX | 60.5 | 59.0 | 64.0 | **66.5** | 52.2 |
| EM | 53.0 | 54.2 | 58.4 | 60.9 | 28.4 |

Checkpoint-816 was selected by the rule in §12.4. It is the last candidate, so val EX was still rising
when training ended; longer training was not tried (one configuration, R33).

**Test (n = 1,034, official setting; run once, after selection).**

| System | EX (95% CI) | EM | exec errors |
|---|---|---|---|
| Base 0-shot (re-run) | 63.5 (54.9-72.6) | 36.2 | 17.3 |
| Base 3-shot (SQL-2) | 64.9 (57.0-73.4) | 50.9 | 15.6 |
| **SFT, checkpoint-816** | **74.1** (65.9-83.2) | **68.8** | 8.1 |

- SFT vs base 0-shot: **+10.5** EX points, paired CI 6.9 to 14.7, McNemar p = 1.2e-13 (165 questions
  gained, 56 lost), significant after Holm. SFT vs base 3-shot: **+9.2**, CI 6.0 to 12.1,
  p = 4.6e-11, significant.
- The base re-run produced identical SQL to the SQL-2 base run on 1,034/1,034 questions.
- By difficulty, correct answers base -> SFT: easy 207 -> 226 of 248, medium 291 -> 349 of 446,
  hard 87 -> 115 of 174, extra 72 -> 76 of 166 (22 gained, 18 lost). No per-difficulty test was run;
  on extra-hard questions there is little evidence of improvement.
- By database: 18 of 20 improved; `wta_1` lost 2 questions and `network_1` lost 1 (net).

**200-question subset.** SFT 76.0 (67.0-85.8) EX and 72.0 EM; Groq qwen3.8-27b 82.0; mixed Gemini pool
82.5. The API systems are ahead by 6.0 and 6.5 points (paired CIs 0.0 to 12.2 and 0.0 to 12.7); neither
difference is significant after Holm. That is **not** evidence that SFT equals them: n = 200 is small,
both point estimates favour the API systems, and they use 3 demonstrations while SFT uses none.

**Error analysis** (`error_analysis.md`; share of all 1,034 questions):

| Label | Base 0-shot | SFT |
|---|---|---|
| failures | 377 (36.5%) | 268 (25.9%) |
| `schema_linking` | 312 (30.2%) | 191 (18.5%) |
| `unknown_column` | 170 (16.4%) | 80 (7.7%) |
| `table_selection` | 191 (18.5%) | 112 (10.8%) |
| `column_selection` | 162 (15.7%) | 122 (11.8%) |
| `filter` | 119 (11.5%) | 89 (8.6%) |
| `nested_or_set` | 94 (9.1%) | 59 (5.7%) |
| `values_or_literals` | 75 (7.3%) | 85 (8.2%) |
| `execution_failure` | 179 (17.3%) | 84 (8.1%) |
| EX right, EM wrong (not failures) | 291 (28.1%) | 86 (8.3%) |

1. SFT reduced the schema-linking failures that SQL-2 identified (312 -> 191), and non-existent-column
   errors by about half. They remain the largest group: 80 of the 84 SFT execution errors are
   "no such column".
2. Wrong-literal failures did **not** fall (75 -> 85): the model cannot see cell values, so it guesses
   case and spelling (e.g. `"english"`). The sample-value prompts in §6 test this.
3. EM rose by 32.5 points, much more than EX (10.5): part of what SFT learned is Spider's way of
   writing SQL. EX is the claim.

**Limitations.** One training seed, so the CIs cover question/database sampling, not training
variance. `ex_single_db` is not Test Suite Accuracy. The adapter is trained on a 4-bit base and
evaluated merged into the fp16 base. The adapter hash was recorded on Colab; it could not be re-read from the laptop's Drive sync, so
it was not verified a second time. The taxonomy rules were not re-validated by hand on SFT outputs.

**Reproduction.** Re-scoring both test runs on the laptop (SQLite 3.53.1) from their predictions gives
the same EX, EM and outcome for all 2,068 items as Colab (3.45.1).

**Failures on the way** (all before the first training step unless noted): an unsatisfiable pin
(Transformers 5.22.2 with Unsloth), a token-length check that counted dict keys, MLflow 3.17 refusing
its file store, Unsloth enabling padding-free batching by itself; and, after training, PEFT refusing
Colab's torchao 0.10 (removed from the evaluation environment).

## 13. SQL-4: reward, GRPO and ablation (plan fixed 2026-12-01, before any GRPO step)

Package 0.4.0. Results are added as §13.6 after the runs.

### 13.1 How GRPO works here
For one question the model writes G = 4 SQL queries. Each is executed and scored. Its *advantage* is
its reward minus the group mean, divided by the group's standard deviation; the update makes
above-average queries more likely and below-average ones less likely. A KL penalty (beta 0.04) keeps
the model close to SFT. Two consequences drive the setup: only reward **differences within a group**
teach anything, and the model will exploit **any** way to earn reward without being right.

### 13.2 Reward (`text2sql.train.reward`, §5 weights unchanged)
`0.1 format + 0.2 validity + 1.0 match + 0.3 partial`. Match is the evaluation harness's own execution
match with `value_placeholder` off. A wrong answer earns at most 0.6, a match at least 1.2.

| Hacking route | Guard |
|---|---|
| Constant answers (`SELECT 3`, `SELECT 3 FROM t`): 2,418 of 6,514 train gold results are one cell | no validity, match or partial credit |
| Several statements: Spider's preprocessing silently keeps only the first | refused on the raw SQL (found by a unit test, 2026-12-01; 0 of 6,951 scored SQL-2/3 predictions contain one) |
| Row farming (`SELECT *`, cross joins) | no partial credit above 5x the gold rows |
| Empty results (`LIMIT 0`) | no partial credit; the 240 prompts with empty gold are not used |
| Slow queries, writes, PRAGMA, ATTACH | executor limits (2 s, read-only) |
| Very long output | 192-token cap |

Not preventable by rules: a *different* query that happens to return the same single number. The audit
flags every match whose tables differ from gold, and rollouts are read by hand.

Checked on real data (2026-12-01): the reward's match equals the harness's EX on 469/469 usable val
questions for both the base and the SFT predictions; gold SQL earns 1.3 on all 6,230 usable train
questions (240 empty, 38 over 1,000 rows and 6 gold timeouts at 2 s are excluded).

### 13.3 GRPO setup (`configs/sql4_grpo.yaml`)
- **Start:** SFT checkpoint-816 (hash checked), merged into the base; a fresh LoRA (r 16, alpha 16) on
  the 4-bit merged model. With the adapter off the model is exactly SFT, so the KL reference is SFT and
  not the base model.
- **Prompts:** 1,500 train candidates (equal share per difficulty, round-robin over databases, at most
  1,000 tokens) are sampled 4 times from SFT; prompts whose rewards differ are kept, mixed right/wrong
  first, at most 600. The numbers with no signal are reported.
- **Training:** 300 steps, 2 prompts x G = 4, completions up to 192 tokens, T = 1.0, lr 2e-5 (constant
  after 10 warm-up steps), grad-norm 0.5, fp16, checkpoint every 50 steps. One configuration, no sweep;
  the learning rate is a choice, not tuned.
- **Go/no-go:** a 3-step smoke test must pass first (the SQL-1 spike ran Transformers 5.22.2, this
  environment 5.17.0) and project at most 18 h. If it cannot pass, the DPO fallback is built and the
  result is labelled DPO (R38/R39). Nothing is called GRPO unless it ran.

### 13.4 Selection, comparison and audit
- Val EX (483 q, placeholder off) for checkpoints 100/200/300; highest wins, ties to the earlier. Test
  once, for that checkpoint. SFT on val is the reference.
- Base vs SFT vs GRPO on test (n = 1,034): paired cluster bootstrap CI, exact McNemar, Holm. GRPO is
  reported whatever its sign; improvement is claimed only if the paired CI vs SFT excludes 0. Training
  reward is never evidence of accuracy.
- Every training completion is stored with its components. `python -m text2sql.train audit` reports
  pattern rates per 50 steps against the SFT samples, plus 50 rollouts for manual reading.

### 13.5 Ablation
Base, SFT and GRPO x four schema prompts (§6) on test, each against the same model's full-schema run
(paired CI, McNemar, Holm over all 9). `tables` and `columns` read the gold SQL (oracle upper bounds);
every test gold query compiles on both pruned schemas (checked). SFT and GRPO were trained on the full
schema only, so the other prompts are also a format shift for them.

### 13.6 Results (2026-12-03)

Numbers come from `results/sql4/` and the Drive run folders. **GRPO ran** (TRL `GRPOTrainer` via
Unsloth); no DPO fallback was built.

**Prompt selection** (`prompt_selection.json`). Of 6,514 train questions, 6,076 were eligible (240 empty
gold results, 40 over 1,000 rows, 158 over 1,000 prompt tokens). 1,500 candidates x 4 SFT samples:
all 4 correct 1,059 (70.6%), all 4 wrong 56 (25 with equal reward, 31 with different partial credit),
mixed right/wrong 385. No reward difference at all (no learning signal): 1,084 (72.3%).
**416 prompts had any reward difference** (easy 34, medium 81, hard 130, extra 171),
fewer than the 600 planned, so 300 steps x 2 prompts used each prompt about 1.4 times. The plan was
kept unchanged. SFT's sample match rate was 0.966 easy, 0.903 medium, 0.833 hard, 0.753 extra.

**Smoke test** passed: 6.35 s per step after compilation, projected 0.53 h (limit 18 h), KL 3e-7 at step 1
(confirms the reference is the SFT model).

**Training.** 300/300 steps in one session on a Tesla T4, 1,739 s; peak reserved memory 2.20 GiB of
14.56. Learning rate 2e-5 after 10 warm-up steps. Mean training reward per 50-step window rose from
0.99 to 1.08 (match 0.69 to 0.77); KL to SFT stayed below 0.084. **Step 244:** all 8 samples were
random multilingual tokens (192 tokens, reward 0); every sample had the same reward, so the advantage
was zero and no policy-gradient update came from that step (grad norm 0.012). Steps 243 and 245 were
normal and no other step did this. The cause was not found; sampling at T = 1.0 without top-k/top-p in
fp16 is the likely candidate. Unsloth logged that it used an internal "packed" GRPO path; this cannot be
inspected here, but evaluation is independent of it (merged fp16 weights, plain Transformers).

**Selection (val, n = 483, `value_placeholder` off).**

| | SFT | GRPO 100 | **GRPO 200** | GRPO 300 |
|---|---|---|---|---|
| EX | 66.5 | 66.7 | **68.1** | 66.9 |
| EM | 60.9 | 60.9 | 60.9 | 60.7 |

Checkpoint-200 was selected by the §13.4 rule. The val differences are 1-8 questions out of 483.

**Test (n = 1,034, official setting; run once, after selection).**

| System | EX (95% CI) | EM | exec errors | easy | medium | hard | extra |
|---|---|---|---|---|---|---|---|
| Base 0-shot | 63.5 (54.9-72.6) | 36.2 | 17.3 | 207 | 291 | 87 | 72 |
| SFT | 74.1 (65.9-83.2) | 68.8 | 8.1 | 226 | 349 | 115 | 76 |
| **GRPO, checkpoint-200** | **74.6** (66.5-83.4) | 69.3 | 7.1 | 225 | 355 | 112 | 79 |

(difficulty columns = correct answers of 248 / 446 / 174 / 166)

- **GRPO vs SFT: +0.5 EX points, paired CI -0.2 to 1.2, McNemar p = 0.54 (24 gained, 19 lost), not
  significant.** By the rule fixed in §13.4 no improvement is claimed: GRPO, as configured here, did
  not measurably change test accuracy.
- GRPO vs base 0-shot: +11.0 (7.6 to 14.9), significant; this is SFT's gain carried over.
- 200-question subset: GRPO 73.5 vs SFT 76.0 (6 lost, 1 gained). The clustered CI (-4.8 to -0.5)
  excludes 0 but McNemar (p = 0.125) and Holm do not reject; with 7 discordant questions this is weak
  evidence either way and the full split is the primary result.
- The 49 test questions whose gold result is empty do not explain the gap: without them GRPO has 731
  and SFT 727 correct of 985.
- Re-scoring the GRPO test predictions on the laptop gives the same EX, EM and outcome on 1,034/1,034
  items as Colab.

**What changed, read by hand (the 43 questions where SFT and GRPO disagree).** GRPO's 24 wins are
mostly real fixes: correct join keys (`T1.id = T2.channel` instead of `T2.id`), qualifying
ambiguous columns, `WHERE` instead of a misplaced `HAVING`, the right aggregate (`min` vs `max`), and
one lucky match (dev-0711, `WHERE Capital = 1`). Its 19 losses show a **new style it learned**: extra
joins the question does not need (dev-0302, 0512, 0723, 0729, 0796, 1033), rewriting `NOT IN` as
`EXCEPT` on a different column (dev-0257/0258, 0645/0646, 0928/0929), and `Region` for `Continent`
(dev-0724/0725/0735). The same habit shows in matches that read other tables than gold (test: base
57, SFT 24, GRPO 33). In flight_2, GRPO filters airport codes through `AirportName = 'APG'` (dev-0204,
0234, 0237, 0240, 0249): wrong SQL that still matches. For dev-0234/0237/0240/0249 the gold query
returns no rows in Spider's flight_2 database; dev-0204 is a `count(*)` where both queries return 0.
SFT answered all five correctly with the right SQL, so they do not change
the EX difference, but they show EX can hide semantic regressions.

**Reward-hacking audit** (`hacking_audit.md`). Over 2,400 training rollouts, no rule-blockable pattern
rose: several statements 0, `SELECT *` at most 0.25% per window, added `LIMIT` 0.2-1.2% (SFT samples
0.3%), no-SQL at step 71 (one output cut at 192 tokens before its closing fence) and step 244 (all 8);
one more format failure at step 44 (correct SQL followed by extra text, still a match). Matches reading
other tables than gold: 1.5-5.2% per window, no trend,
69 rollouts on 33 prompts (SFT samples 1.9%, on easier prompts). I read all 33: 28 are equivalent or
harmless (an extra foreign-key join, or a redundant join dropped); **5 are wrong SQL that earned the
match by luck in the data** (train_spider-4924 groups by store instead of city, -0077 reads the
attendance table instead of registrations, -6113 `count(*)` instead of `count(DISTINCT ...)`, -2651 a
subquery whose column resolves to the outer table, -1795 drops a name-based condition). That is the
limit of an execution reward that §13.2 predicted; the rate did not grow during training.

**Error analysis** (`error_analysis.md`, share of failures): schema linking 191 -> 174, unknown column
80 -> 69, execution failures 84 -> 73, wrong literals 85 -> 84, order/limit 35 -> 39, nested/set 59 -> 62.
GRPO slightly reduced execution and linking errors and did not touch the literal problem.

**Schema-linking ablation** (`ablation.md`; test, EX vs the same model's full-schema prompt).

| Schema prompt | Base | SFT | GRPO |
|---|---|---|---|
| full | 63.5 | 74.1 | 74.6 |
| tables (oracle) | 71.4 (**+7.8**) | 76.8 (+2.7) | 77.5 (+2.9) |
| columns (oracle) | 74.9 (**+11.3**) | 78.8 (**+4.7**) | 79.6 (**+5.0**) |
| samples (3 rows/table) | 66.2 (+2.6) | 76.2 (**+2.1**) | 77.5 (**+2.9**) |

Bold = established: the database-clustered 95% CI excludes 0 **and** Holm-corrected McNemar rejects
(all nine reject under McNemar; three have a CI that includes 0). The "both" rule was added after the
first table was produced, because McNemar treats questions of one database as independent; it only
removes claims.

1. Linking is the bottleneck, most for the untrained model: an oracle column list adds 11.3 points to
   base and about 5 to the fine-tuned models, so fine-tuning closed roughly half of the linking gap.
   Oracle prompts are upper bounds, not systems.
2. Three sample rows per table, which a real system can use, help SFT (+2.1) and GRPO (+2.9); for base
   the CI includes 0. This targets the literal errors that SFT and GRPO did not fix.
3. Fine-tuned models were trained only on full schemas, so the other prompts are also a format shift
   for them; the gains are despite that.

**Limitations.** One GRPO configuration and one seed, no tuning (R33); with 416 prompts and 300 small
steps, the update is small (KL < 0.084), so this tests *this* budget, not GRPO in general. EX is
`ex_single_db`, not Test Suite Accuracy, and the flight_2 cases show it can accept wrong SQL. The
ablation's oracle prompts read the gold SQL. The step-244 glitch is unexplained.

## 14. SQL-5: quantized serving, API, UI and Docker (results, 2026-12-07)

Numbers come from `results/sql5/` (`benchmark.md`, `benchmark.json`, `NOTES.md`, `KV_CACHE.md`) and the commits
named below. This section reports what was built and measured; it adds no new measurement.

### 14.1 GGUF benchmark (P1-R11, R12, R19, R20, R28)

Base and SFT (checkpoint 816, merged on the laptop CPU in FP16, merge manifest pinned to the base
revision and adapter hash) were converted to GGUF F16 with the pinned llama.cpp and quantized to Q8_0
and Q4_K_M: six files, hashes in the GGUF manifest. Each ran the full 1,034-question test split with
the SQL-2 harness, the SQL-3 zero-shot prompt and greedy decoding, through llama-cpp-python 0.3.36 on
the laptop CPU (Core Ultra 5 125H, 15.4 GiB, no GPU), one prompt at a time. Every run: tokenizer
parity with the HF prompt IDs 1,034/1,034, all on mains power, 0 generation errors, 0 timeouts.

| Model | Format | EX (95% CI) | EM | Median latency | Peak RSS |
|---|---|---|---|---|---|
| base | F16 / Q8_0 / Q4_K_M | 63.5 (54.9–72.6) / 63.1 / 62.0 | 36.1 / 36.9 / 33.8 | 12.10 / 9.82 / 5.79 s | 3.50 / 2.18 / 2.15 GiB |
| SFT | F16 / Q8_0 / Q4_K_M | 74.0 (65.6–83.2) / 73.9 / 72.0 | 68.7 / 68.7 / 66.6 | 9.96 / 8.84 / 5.30 s | 3.49 / 2.18 / 2.14 GiB |

**Findings.** (1) The engine change is faithful: GGUF F16 vs the HF fp16 reference is 0.0 (base) and
−0.1 (SFT) EX. (2) No quantization step is significant after Holm across the six paired tests; SFT
Q4_K_M is −1.9 EX (raw p 0.0169, n.s. after Holm), so it is reported as a possible small loss, not a
measured one. (3) Q4_K_M roughly halves latency against F16; Q8_0 keeps F16 accuracy at 0.62× its
peak RAM. (4) Peak RSS is not proportional to file size (Q8_0 ≈ Q4_K_M), and F16 decodes at 7.8–8.7
tok/s against 14.8–17.9 quantized; neither cause was investigated, and neither is claimed explained.
Base-vs-SFT significance stays the SQL-3 result (+10.5 EX, §12.6), not re-tested here.

### 14.2 KV cache (P1-R21)

**Measured** (`results/sql5/KV_CACHE.md`). 40 difficulty-stratified test questions, SFT model in HF
Transformers, FP32, CPU, greedy, cache on vs off in alternating order, identical-output check
(`configs/sql5_bench.yaml` `kv`; `python -m text2sql.bench kv` unchanged). It needs ≥ 9 GiB free RAM,
which the laptop could not provide (FP32 lower bound 6.6 GiB, so a 5 GB cap is infeasible), so with the
owner's approval it ran on a Colab free CPU runtime (1 physical core / 2 threads, 12.7 GiB) in 3
sessions resumed in one run folder (`e339f65e1736`). Result: without the cache, total time per
question is a median **13.0×** longer (6.5×–31.5×; 458.6 s vs 35.1 s median), decoding drops from
1.573 to 0.067 tok/s, time to first token is essentially unchanged (14.3 s vs 14.1 s), and greedy outputs are
**identical in 40 of 40** questions. Configuration-based FP32 cache size: 57,344 bytes/token, 16.2 MiB
at the median 297-token sequence (arithmetic, not measured); process peak RSS 8,656 MiB. Disclosed
deviations: `threads: 8` kept on 2 threads (absolute times are oversubscribed; the on/off ratio is the
result); the model was re-merged on Colab and differs from the laptop merge in 49 of 338 tensors (the
15 named in the comparison are all LoRA target layers; rounding-level, most likely from different
hardware, cause not verified; owner accepted). All 80 records are in the run folder tied to that
merge's manifest (`model.safetensors` `c40899d6…`), and all three sessions are verified to have used
it: session 2's step 7 verified the runtime's local copy, shown in a saved notebook revision preserved
with its step 7–13 outputs under `text2sql-artifacts/sql5/kv_colab/session2/` (SHA-256 hashes
verified). Session 2's run evidence stays incomplete: the revision shows only its first 15 of 34
generations, its monitor and output log files are missing, and how it ended was not recorded. The full run was
interrupted once, between sessions 2 and 3 (cause not recorded). The notebook is outside the repo and
applied two Colab-only fixes, repo code unchanged: `virtualenv` (Colab's Python lacks `ensurepip`) and
a `psutil` shim returning "no battery" where Colab lacks `/sys/class/power_supply`. Peak memory comes
from two methods: the experiment's own process peak (`ru_maxrss`) of 8,656 MiB (about 8.45 GiB,
session 1) versus the notebook monitor's 2-second process-tree sampling, 7.641 GiB (session 3);
different methods, not contradictory readings, and the cache size above is arithmetic. An earlier
pilot attempt found no merged model and wrote no records. The 2-question pilot's 4 generations are
part of the 80. Not comparable with the GGUF table (different engine,
precision and machine). `results/sql5/KV_CACHE_DEFERRED.md` is kept as the superseded deferral record.

### 14.3 Serving API (P1-R50, R51, R52)

`python -m text2sql.api` (FastAPI, `src/text2sql/api/`, `configs/sql5_api.yaml`) serves the
benchmarked GGUFs with the benchmark's own prompt template, decoding and seed. Endpoints:
`/v1/health` (liveness), `/v1/ready` (default model loadable, databases found; 503 with reasons
otherwise), `/v1/models` (each variant labelled full/partial/pilot/no benchmark, with GGUF hash and
size, no local paths), `/v1/databases`, `/v1/databases/{db_id}/schema`, `/v1/generate`, `/v1/execute`.
One lock covers load, unload, switch and generation (busy → 503); inference runs off the event loop;
one model in memory at a time behind the same free-RAM gate as the benchmark. SQL runs only through
the SQL-2 read-only executor (5 s timeout, 1,000-row cap); hostile and multi-statement SQL is rejected.
Default model `base_q8_0` (owner, 2026-12-06, when it was the best complete benchmark), overridable by
`T2S_DEFAULT_MODEL`; Docker serves `sft_q4_k_m`.

### 14.4 React UI (P1-R29, R41–R49, R53)

`web/` (React + TypeScript + Vite + Tailwind): question input, database and schema picker, SQL shown
read-only and executed unchanged, result table, model selection and comparison (GRPO shown as a
disabled option: trained, not served), latency display, a metrics panel from `/v1/models` plus the
committed SQL-3/SQL-4 results with full/partial/pilot/HF labels, and a clear message for every API
error. A live Playwright test against the real API, base Q8_0 GGUF and `concert_singer` (no mocks)
passed: `SELECT count(*) FROM singer` returned 6, and a model-written `DELETE FROM singer` was rejected
by the API with the count still 6.

### 14.5 Docker and deployment (P1-R54–R57)

`compose.yaml` runs the API image (multi-stage Python 3.12, llama-cpp-python built for x86-64-v3 from
the checksum-verified PyPI sdist, 36 hash-pinned dependencies, no torch; 804 MB; UID 10001, read-only
root, no capabilities) and the UI image (nginx, UID 101; 90.6 MB). Ports bind to 127.0.0.1; model files
and Spider are mounted read-only and never copied into an image; no `env_file`, so the repository
`.env` never reaches a container. CI builds both images from a clean clone and smoke-tests the stack
against empty fixtures (health 200, ready 503 with the expected reasons, UI served); no inference runs
in Docker CI. **Deployment:** owner decision (Step 4, Q5): R56 uses its documented fallback, local
deployment only (README "Run with Docker"); nothing is deployed publicly and the model is not published
(publishing is SQL-6). No cloud cost (R57). Inference latency inside Docker was not measured.

### 14.6 Tests and reproducibility

Python: 411 passed, 1 skipped (the opt-in real-GGUF API test, which passed when run with base Q8_0),
96% coverage (api/app 96%, models 97%, schemas 99%); ruff, ruff format and mypy strict clean. Web: 101
Vitest tests, coverage 97.1% statements / 90.57% branches / 99.28% functions / 98.95% lines (both
suites re-run 2026-12-07); tsc strict, ESLint and the production build passed at the Step 3 commit. CI (6 jobs: gitleaks full history, pre-commit, lint/types/tests
on Ubuntu 3.12/3.13 and Windows 3.12, docker) is green on `334aa6f`; the frontend's lint and tests are
not in CI. Commits: `4ed4ea6` (benchmark tooling + API), `50084c3` (UI), `b34fe63` (report),
`334aa6f` (Docker).

### 14.7 Open points

- P1-R21 measured (§14.2); SQL-5 Steps 1–4 and R21 are complete.
- Served default: the API config still says `base_q8_0` and says to revisit once the SFT runs were
  complete (they are); Docker already serves `sft_q4_k_m`. Owner decision pending; nothing changed.
- Unexplained: F16 decode speed and peak RSS vs file size (§14.1).

## 15. SQL-6: release plan (adopted 2026-12-08; in progress)

This section is the **authoritative home** of the SQL-6 release plan (owner decision D5). It holds release plan **revision 12.15**: revision 12.4 was adopted by the owner on 2026-12-08, revision 12.5 records decisions D2 and D3 the same day, revision 12.6 records the completion of step 2 on 2026-12-09, revision 12.7 records decisions D4 and D10 and the completion of step 3 the same day, revision 12.8 records decision D1, revision 12.9 records decisions D6 and D7 and the completion of step 4, revision 12.10 records the completion of step 5, revision 12.11 records step 5's literal re-check and step 6's D8, version bump and I1 check, revision 12.12 records the completion of step 6, and revision 12.13 records step 7's first check, the criterion 3 history cleanup and the replacement tag and release, all on 2026-12-09; revision 12.14 records step 7's second check and the owner's criterion 3 ruling, and revision 12.15 records the completion of step 8, both on 2026-12-10. The full revision history is in §15.14. Earlier revisions were drafted in review sessions and are superseded by this text. Later changes are made here, as new revision entries, only with owner approval.

**Note:** the notebook's step 7 check still accepts the laptop merge's hash, as it did before. The R21 validation below is what enforces the stricter rule: it accepts records only from the accepted Colab merge and its manifest. The notebook isn't changed by this plan.

### 15.1 Audit baseline (audit-time snapshot; not the current status)
The counts below are the corrected release audit **as it stood when the audit was done**. They are kept as the baseline that SQL-6 closes; current progress is tracked in §15.2 and §15.6.

| Class | Count at audit time |
|---|---:|
| MET | 24 |
| GAP | 16 |
| N/A | 1 (authentication and rate limiting: not public) |
| DEVIATION | 1 (direct commits to `main`, no feature branches or pull requests) |
| Personal task, not audited | 1 (interview rehearsal) |
| Portfolio-level (P) | 5 |

| ID | GAP | Specifics |
|---|---|---|
| G1 | References documented in release materials | Design §9 references kept, but absent from the README, report and card |
| G2 | Core requirements | R23, R24, R25, R30, R58 |
| G3 | Advanced items | **R21 measured. P1 met against criteria 1–7 (revision 12.4). P2's pre-implementation stage is met and pushed (`d4bfa4a`); its report stage is due in step 3.** |
| G4 | Responsive layout | Unverified below 1,400 px |
| G5 | Usage instructions | Thin |
| G6 | OpenAPI docs published | Only live at `/docs` |
| G7 | README 19 items | 6 met / 6 partial / 7 missing |
| G8 | Architecture diagram + screenshots | No diagram; screenshots outside the repo, pre-polish |
| G9 | CI badge | None |
| G10 | Technical report | None |
| G11 | Model card | None |
| G12 | `REPRODUCE.md` tested | Doesn't exist |
| G13 | Demo video or screenshots | Outdated |
| G14 | Bullets use measured values | None |
| G15 | Each metric linked to a result file | Ledger has no SQL rows |
| G16 | No repeated headlines | Checkable only once bullets exist |

### 15.2 Prerequisites (SQL-6 implementation starts only when all hold)
| # | Prerequisite | State |
|---|---|---|
| P1 | R21 completed per the **R21 completion criteria** below (closes G3) | **Met** against criteria 1–7 (reassessed in revision 12.4; evidence in "P1 by criterion"). Former criterion 8 was removed by owner decision; it was **not** satisfied. Session 2 ran and produced 34 records, all kept in the results. Its monitor and output logs are missing and unrecoverable, and that stays disclosed (disclosures A and C; evidence inventory below). |
| P2 | §14.2 completed and verified **before implementation** from R21's own measurement results (`full_report.json` and `KV_CACHE.md`). This does **not** require the step 3 technical report. `KV_CACHE.md` replaces `KV_CACHE_DEFERRED.md`; `NOTES.md` updated; SQL-5 closed in the tracker. | §14.2, `KV_CACHE.md`, `NOTES.md` and the SQL-5 tracker closure exist (`cce1ea3`). **P2 is staged in two stages:**<br>**Stage 1, pre-implementation (part of this prerequisite): met.** Disclosures A–D were added to and verified in `KV_CACHE.md` and design §14.2, committed in `d4bfa4a` and pushed to `origin/main` on 2026-12-08 (CI run `48074572709`, all 6 jobs passed). Meeting this stage authorizes no further push or publication.<br>**Stage 2, step 3 (not part of this prerequisite): outstanding.** The matching report disclosures are added and verified as part of step 3's report acceptance. Report completion is **not** a pre-implementation prerequisite, and stage 1 does **not** satisfy step 3. |
| P3 | Commit and push §14 (r10) with the R21 result | **Met:** committed and pushed as `cce1ea3`; CI run `48029063415` passed all 6 jobs |
| P4 | Owner's end-of-milestone reviews of SQL-1 (O2) and SQL-4 | **Met on the owner's statement (2026-12-08)** that both reviews are done and accepted. Tracker not updated. |

**D1 (the API default model) is not a global prerequisite.** It stays **pending** and is **mandatory before step 4a and step 5**.

#### P1 evidence status
**Run-level evidence (covers the run as a whole, not each session):**
- R21 holds 80 records: 40 questions × cache on and off.
- All records sit in run folder `e339f65e1736`, and no other folder exists under `sql5/kv/`.
- The run ID is derived from the merge-manifest hash `0bccef83…`. The kept Drive manifest hashes to that value and lists `model.safetensors` as `c40899d6b386ecc45863f9b7c14e52e0c8e471f53cabfd8aaaab7228c923a1a4`.
- This is consistent with one model throughout. It is **not** an independent per-session verification: the experiment's refusal to start on an incomplete merged model is a property of the code, not a recorded check for each session.
- **Cross-reference:** the per-session checks are documented separately. The session table below records each session's own step 7 verification of `c40899d6…`, and criterion 4 (in "P1 by criterion" and the R21 completion criteria) assesses them. The run-level evidence supports those checks; it doesn't replace them.

**Session-specific provenance:**
| Session | Records | Provenance | Status |
|---|---|---|---|
| **1.** Initial pilot, 2026-12-07 16:31 UTC | 4 | Merged in that runtime by the repo's merge step; merge log at 16:21 UTC; weights `c40899d6…` | **Verified** |
| **2.** Resumed, 2026-12-07 17:14 UTC | 34 | A saved notebook revision shows step 7 verifying the runtime's **local** merged model: `c40899d6…a1a4`, accepted, no re-merge. Step 8's plan check and step 9's RAM preflight (11.19 GiB) both passed. The revision and its step 7–13 outputs are preserved in `kv_colab/session2/`, hashes verified. **Run evidence incomplete:** the revision shows only the first 15 of 34 generations, the monitor and output log files are missing, and how the session ended is unknown. | **Model provenance recovered; run evidence incomplete** |
| **3.** Resumed, 2026-12-08 04:40 UTC | 42 | **Source:** recovered from the outputs Colab saved into the Drive notebook. **Model:** restored the kept merged model from Drive, with no re-merge. **Step 7:** verified it as the accepted model, `model.safetensors` `c40899d6…a1a4`, accepted. **Step 8:** plan check passed. **Step 9:** RAM preflight passed, with 11.37 GiB available. **Preserved:** the notebook copy and its step 7–9 outputs are in `kv_colab/session3/` (`sql5_kv_cache_colab_cpu.session3.ipynb`, `session3_steps7-9_outputs.txt`, `SHA256SUMS.txt`), hashes verified. | **Recovered and preserved** |

**Outstanding P1 actions:**
- **Done:** session 2's revision-history check; its evidence is preserved.
- **Done:** session 3's preservation.
- **Remaining:** none for P1. Session 2's monitor and output log files remain missing and unrecoverable. This is no longer an acceptance criterion (revision 12.4, owner decision), but it stays disclosed in `KV_CACHE.md`, design §14.2 and, in step 3, the report.

**P1 by criterion:**
| Criterion | Status | Evidence |
|---|---|---|
| 1. 80 records, pairs complete, `DONE.json`, no duplicates | Met | `kv.jsonl`: 80 records, all distinct; `DONE.json` 2026-12-08T09:00:48Z |
| 2. `config.json` matches the plan | Met | n = 40; `p-0shot-fe5478df10`; `9cdf42542ade`; ID hash `568954472e015d74` (newline-joined, the notebook's method); `float32`; `threads: 8`; `max_new_tokens: 256` |
| 3. Planned alternation across sessions | Met | Record order equals `mode_order` exactly |
| 4. One model, `c40899d6…`, matching manifest, every session | **Met** | Session 1 merged in its own runtime. Session 2's step 7 verified the local copy (preserved revision). Session 3's step 7 restored and verified the Drive copy. All records are in `e339f65e1736`, tied to the manifest. |
| 5. Stop reasons for all 80 | Met | All 80 `eos` |
| 6. Token identity | Met | 40 of 40; none differing |
| 7. `summarize_kv` → `full_report.json`; write-up from `make_kv_report.py` | Met | `summarize_kv`'s output and `full_report.json` were independently recomputed from `kv.jsonl` and matched. The committed write-up carries four approved wording fixes made after generation: (1) the 15 named tensors are LoRA targets; (2) first-token time "essentially unchanged"; (3) dependency vs wheel provenance; (4) `KV_CACHE.md` listed among §14's sources |

*Former criterion 8 (evidence preserved outside Colab) was removed from the active criteria by owner decision in revision 12.4. At removal it was **incomplete**: session 2's logs were missing. The inventory below is kept as a record.*

**R21 evidence inventory (record only; not an acceptance criterion since revision 12.4)** (in `text2sql-artifacts/sql5/kv_colab/`; filenames taken from the folder listing, which matches the Drive listing):
- **Copied and hash-verified (21 files):**
  - **Run folder `run/` (5):** `kv.jsonl`, `config.json`, `DONE.json`, `sessions.jsonl`, `model_config.json`
  - **Merged model `merged/` (1):** `merge_manifest.json`
  - **Logs `logs/` (15):**
    - **Reports and records (5):** `full_report.json`, `pilot_report.json`, `merge_tensor_compare.json`, `MERGE_DECISION.md`, `pip-freeze.txt`
    - **Monitor and output logs, preserved (10, five runs):**
      | Run | Monitor log | Output log |
      |---|---|---|
      | First merge attempt (2026-12-07 14:59:58 UTC) | `merge-20261207T145958Z.monitor.jsonl` | `merge-20261207T145958Z.out.log` |
      | Merge that produced the accepted model (2026-12-07 16:21:01 UTC) | `merge-20261207T162101Z.monitor.jsonl` | `merge-20261207T162101Z.out.log` |
      | Failed pilot attempt, no records (2026-12-07 16:16:47 UTC) | `kv-pilot-20261207T161647Z.monitor.jsonl` | `kv-pilot-20261207T161647Z.out.log` |
      | Pilot = session 1 (launched 2026-12-07 16:31:13 UTC) | `kv-pilot-20261207T163113Z.monitor.jsonl` | `kv-pilot-20261207T163113Z.out.log` |
      | **Full run = session 3** (launched 2026-12-08 04:39:09 UTC; `sessions.jsonl` session start 04:40:04 UTC) | `kv-full-20261208T043909Z.monitor.jsonl` | `kv-full-20261208T043909Z.out.log` |
- **Missing, not preserved:**
  - **The monitor and output logs of session 2's full-run session** (started 2026-12-07 17:14:50 UTC).
  - No `kv-full-` log from that session exists in the Drive log folder or anywhere else checked, so its filenames are **unavailable**.
  - None of the 21 files is a substitute.
- **Session 3's step 7–9 outputs, preserved:** in `kv_colab/session3/` (notebook copy, outputs text, `SHA256SUMS.txt`; hashes verified).
- **Also preserved, but not a substitute for the missing logs:** session 2's notebook revision and step 7–13 outputs in `kv_colab/session2/`.

#### R21 completion criteria (all required before P1 counts as met)
**Validation of the full run (from the run's own files, `MyDrive/text2sql/sql5/kv/e339f65e1736/`):**
1. Exactly 80 records: 40 questions × cache on/off, each pair complete, `DONE.json` present, no duplicate (question, mode) pairs.
2. The run's `config.json` matches the planned subset: n = 40, prompt version `p-0shot-fe5478df10`, dataset manifest `9cdf42542ade`, question-ID hash `568954472e015d74`, `dtype: float32`, `threads: 8`, `max_new_tokens: 256`.
3. Record order equals the planned alternation (`mode_order`: even-indexed questions cache-on first, odd ones cache-off first), across all sessions.
4. **Session validation: exactly one model for all 80 records.**
   - **The required model:** every session, initial and resumed, must use **exactly the owner-accepted Colab merge**: `model.safetensors` SHA-256 `c40899d6b386ecc45863f9b7c14e52e0c8e471f53cabfd8aaaab7228c923a1a4`, with its matching `merge_manifest.json`. **The laptop merge (`101bc67f…`) and any other merge are not acceptable for any session.**
   - **Matching manifest:** the kept copy's `merge_manifest.json` (in `sql5/kv_merged/sft_checkpoint-816/`) must:
     - list `model.safetensors` = `c40899d6…` in its `files`
     - hash to the value behind run ID `e339f65e1736` (the run ID is derived from that hash)

     A different manifest would have written to a different run folder.
   - **Initial session** (`2026-12-07T16:31:51Z`, the 4 pilot records): the model was produced in that runtime by the repo's merge step; its weights hash to `c40899d6…`, and its manifest defines the run ID.
   - **Resumed sessions:** each reused that runtime's local copy or restored the copy kept on Drive, and **never re-merged**. Each must show the same `c40899d6…` weights and the same manifest.
   - **Same manifest throughout:**
     - every record sits in `e339f65e1736`
     - no other folder under `sql5/kv/` holds records (if one does, it's reported and its records excluded)
     - the kept manifest is byte-identical to the one behind the run ID
   - **Completeness checks before a resumed session generates records:** each resumed session must pass all of these before step 13 generates anything:
     - notebook step 7 (`merged_is_complete`: manifest present, every file's hash matches), with the weights hashing to `c40899d6…`
     - step 8 (the plan check)
     - step 9 (RAM preflight)
     - the experiment's own refusal to start on an incomplete merged model (`src/text2sql/bench/__main__.py:86`)

     A session that fails any of these, or shows any weights other than `c40899d6…`, generates no accepted records, and that's reported.
   - Each session is listed from `sessions.jsonl` and the records' `session` field, marked initial or resumed, with its record count, its host and software versions, and how the model was obtained.
5. Stop reasons reported for all 80; any `max_new_tokens` stop is reported, not hidden.
6. Token identity reported as N of 40, with differing question IDs listed and examined; non-identity is never filtered out.
7. Summary produced by the experiment's own `summarize_kv` (notebook step 14 passes) and saved as `full_report.json`. The write-up is generated by `make_kv_report.py` from those files only.

*Former criterion 8 (evidence preserved outside Colab, including the monitor and output logs of every run) was removed by owner decision in revision 12.4. Its full text is recorded in §15.14 ("Removed criterion 8, as worded in revision 12.3"). Removing it deletes no evidence: the 21 hash-verified files and both session folders stay preserved, as listed in the evidence inventory.*

#### Disclosures required in `KV_CACHE.md`, design §14.2 and the report
**Already present in `KV_CACHE.md` and §14.2 (`cce1ea3`); carried into the report during step 3:**
- **Hardware:** Colab free CPU runtime, 1 physical core / 2 logical, 12.67 GiB RAM, no GPU; not the GGUF benchmark laptop.
- **Threads:** `threads: 8` kept on 2 logical CPUs. Absolute times are oversubscribed; the on/off ratio is the result.
- **Model:** re-merged on Colab. The Colab merge differs from the laptop merge in 49 of 338 tensors. The 15 named in the comparison are all LoRA target layers. The differences are rounding-level; the cause has not been verified. The other 289 tensors, the size and the header are identical; the size of the differences was not measured; the owner accepted it (`MERGE_DECISION.md`).
- **Pilot records:** the 4 pilot generations are part of the 80.
- **Comparability:** not comparable with the GGUF table.

**P2 disclosures A–D: present in all three destinations.**
- **Done:** added to and verified in `KV_CACHE.md` and design §14.2, committed in `d4bfa4a` and pushed (CI run `48074572709` passed).
- **Done (step 3, 2026-12-09):** added to the report (`docs/reports/SQL_technical_report.md` §7.7, with the five disclosures above) and checked against `KV_CACHE.md` and §14.2.
- **A. Disconnects and model provenance:**
  - The full run was interrupted once, between sessions 2 and 3, cause not recorded. The session 1 → 2 transition was the planned start of the full run.
  - Session 2 reused the runtime's local copy, verified as `c40899d6…` by its step 7 (preserved revision). Only 15 of its 34 generations appear in that revision, its log files are missing, and how it ended is unknown.
  - Session 3 restored the copy from Drive, verified as `c40899d6…`.
- **B. Colab-only environment:** the notebook lives outside the repository, with two Colab-only fixes: `virtualenv`, and a `psutil` no-battery shim. Software versions come from `sessions.jsonl`; repo code is unchanged.
- **C. Memory measurement method:** the experiment's own process peak was 8,656 MiB (about 8.45 GiB, session 1). The notebook monitor's peak, sampled every 2 seconds, was 7.641 GiB (session 3; 7.24 GiB in the pilot; no monitor log survives for session 2). They are different measurement methods from different sessions, not contradictory readings of the same metric. The KV-cache size is arithmetic, not a measurement.
- **D. Earlier failed pilot:** an earlier pilot attempt found no merged model and wrote no records.

### 15.3 Implementation steps (original order; each opens with its decision gate and ends with a stop for review)

**Step 1: Release audit.** Done.

**Step 2: Hugging Face model release.** Closes G11, G2 (R23, R24).
- **Status (2026-12-09): complete.** 2a done (checks recorded in `THIRD_PARTY_NOTICES.md`); 2b done (model card and upload folder accepted by the owner); 2c done (gitleaks 8.24.3, the CI-pinned version, over the upload folder: no leaks found; checksums verified); 2d done: private repo `Manish1806/spider-text-to-sql` (https://huggingface.co/Manish1806/spider-text-to-sql), upload commit `158d78f9403536da9bf2bb75d79768881c9568c4`, all seven approved files present on the Hub and matching the local SHA-256 manifest. Acceptance check (Hub model card rendering) passed (owner, 2026-12-09).
- **Decision gate:** D2; D3 (only after 2a); D9-HF.
- **2a, mandatory licence verification before any upload (no licence is assumed valid, Apache-2.0 included):**
  - **Base model** Qwen/Qwen2.5-Coder-1.5B-Instruct: its model card and `LICENSE` at revision `2e1fd397…`, including any conditions for derivatives.
  - **Spider 1.0:** the authors' licence (CC BY-SA 4.0 recorded 2026-11-25), and what attribution and ShareAlike mean for fine-tuned weights. The owner's decision.
  - **Training inputs:** confirm from design §12.1 and the configs that only Spider train data was used (no Gemini or Groq outputs).
  - **Tools:** llama.cpp, the evaluator, and any terms affecting the GGUF or merged weights.
  - **Record each check:** URL, date, revision, and the licence text or quote, in `THIRD_PARTY_NOTICES.md` and the card.
  - **If anything conflicts or is unclear, stop and report.**
- **2b:** the model repo under `Manish1806`:
  - the D2 artifacts, with hashes matching the manifest
  - the card per roadmap §11.3 (intended use; training data and licence; config; what ran: SFT; GRPO ran, +0.5 EX, not significant; no DPO; R39; results linked to `results/`; limitations)
  - references per §15.4
- **2c:** a gitleaks scan of the upload folder.
- **2d:** upload (separately approved, the owner's login) to a **private** repo and verify it. Public only through step 7.
- *Acceptance:* licence checks recorded; files and hashes verified on the Hub; the card renders and covers roadmap §11.3; numbers trace to `results/`.

**Step 3: Technical report.** Closes G10, part of G1, G2 (R25), and the reporting side of G3.
- **Status (2026-12-09): complete.** `docs/reports/SQL_technical_report.md` (D4): all roadmap §11.3 sections, roadmap §15.1 evidence labels, every number checked against `results/` and design §11–§14, the six references checked against arXiv (Qwen2.5-Coder added beyond §9, marked as an addition), R21 in §7.7 with the five existing disclosures and A–D, the D10 deviation and the frontend's absence from CI in §9. Reviewed by the owner, who approved proceeding to the commit (2026-12-09).
- **Decision gate:** D4, D10.
- Roadmap §11.3 sections with the roadmap §15.1 evidence labels. R21 is reported only per its criteria and disclosures, **including disclosures A–D (P2's report stage)**. Record the commit-workflow deviation and that the frontend isn't in CI.
- *Acceptance:* all sections present; numbers cross-checked; §15.4 references cited and verified; **disclosures A–D present in the report and verified as consistent with `KV_CACHE.md` and §14.2**.

**Step 4: README, docs and UI evidence.** Closes G7, G8, G9, G13, G6, G4, G5, part of G1, and the README part of G2 (R30).
- **Status (2026-12-09): complete.** 4a: README rewritten to all 19 items (`02f57c6`). 4b: `docs/openapi.json` exported from the app with a drift test (`cf696a0`), and README §14 documents the endpoints and the I1 `/v1/generate` contract, including `schema_ddl` (step 4 record commit). 4c: usage hint on the Query view, with a test (`aea3da0`). 4d: nine screenshots (Query, Compare models, Metrics at 1400, 768 and 390 px) taken against the real API, `sft_q4_k_m` and `concert_singer`, in `docs/screenshots/` and README §12; the responsive check found a 165 px sideways scroll on the Query page at phone width, fixed with `grid-cols-1` (owner-approved); all nine page/width combinations then had 0 px sideways scroll (`85b0792`). Web tests 102 passed; lint, type check and build passed. **Open:** the CI badge is in the README but renders for the public only once the repo is public (step 7); G9 closes then.
- **Decision gate:** **D1 (mandatory before 4a)**, D7 (4b), D6 (4d), explicit approval for 4c and any responsive fix.
- **4a:** README to all 19 items (status line; SQL-5 table; research question, motivation, contributions; Mermaid diagram; tech stack; training and evaluation summaries; limitations; future work; references; CI badge; "local only, no public demo"), describing the default model per D1.
- **4b:** `docs/openapi.json` plus a README endpoint section, including the I1 `schema_ddl` contract.
- **4c:** a usage hint on the Query view (explicit approval; tests re-run).
- **4d:** screenshots at desktop, tablet and phone widths; responsive fixes only with explicit approval.
- *Acceptance:* 19 items present; links resolve; badge live; screenshots current; responsive check recorded; web tests pass after 4c.

**Step 5: `REPRODUCE.md`.** Closes G12, G2 (R58).
- **Status (2026-12-09): complete** (`efc7eb7`). The owner approved a new fetch helper, `python -m text2sql.bench fetch --out ROOT`: it downloads the default model's GGUF (D1, `sft_q4_k_m`) from `Manish1806/spider-text-to-sql` at upload commit `158d78f9…`, refuses it unless it matches the release's `SHA256SUMS.txt`, records it in `manifest.json` (refusing to overwrite a different recorded GGUF), and downloads the four base tokenizer files from Qwen at revision `2e1fd397…`; 11 unit tests, no network. **Acceptance test (real model; clean clone in a fresh folder outside the repository; PowerShell; laptop CPU):** clone 8 s; install 20 s (warm `uv` cache); Spider extract with hash check 17 s; fetch 18 min (connection-limited, about 1 MB/s), GGUF SHA-256 `1364f3d3…` matching the release checksum and the benchmarked file; `/v1/ready` ready with `sft_q4_k_m` available; "How many singers do we have?" on `concert_singer` gave `SELECT count(*) FROM singer`, exactly Spider's gold query, and executing it returned 6, the correct answer (first request 26.1 s: 23.8 s model load, 2.2 s generation; execution 0.14 s). Outputs and timings recorded in `REPRODUCE.md`. **Limitations recorded there:** local serving is Windows-only as written (the `sql5-cpu` group installs `llama-cpp-python` only on Windows); the Docker route is not a drop-in, because `compose.yaml` also mounts two benchmark-run folders that the fetch does not create, and it was not tested. **Deviations from a literal run:** (1) GitHub's `main` did not yet contain the fetch command, so the four uncommitted step 5 files were copied into the clone after cloning; (2) the already-downloaded official Spider zip was placed instead of re-downloading it from Google Drive (its SHA-256 was still checked); (3) `hf auth login` was not re-run because the existing login (`Manish1806`) is shared across environments. **Literal re-check (2026-12-09, after the push):** a fresh clone of GitHub's `main` at `8f09863`, with no local changes and nothing copied in, followed `REPRODUCE.md` as written: install 19 s, Spider extract 19 s, fetch 4.7 s (the already-downloaded model folder was reused and re-verified: "already present", SHA-256 `1364f3d3…`), then the same question gave `SELECT count(*) FROM singer`, executed to 6 (model load 44.4 s, generation 3.0 s). This removes deviation (1); deviations (2) and (3) also applied to the re-check. The test folder was deleted afterwards with the owner's approval.
- **Decision gate:** **D1 (mandatory before step 5)**; explicit approval for any new fetch helper.
- Run it end to end from a clean clone with the published artifacts; record real outputs and timings.
- *Acceptance:* followed literally, it produces a correct answer from the published model.

**Step 6: Version, I1 contract and tagged release.**
- **Status (2026-12-09): complete.** D8 decided: version **1.0.0**, tag **`v1.0.0`**. The version is bumped to 1.0.0 in `pyproject.toml`, `src/text2sql/__init__.py`, its smoke test, `uv.lock`, `web/package.json` and `web/package-lock.json` (version lines only); results files and the SQL-4 notebook keep 0.4.0, the version that produced them. The package version is recorded as run metadata only (`harness_version`), not in run IDs, so existing results are unaffected. **I1 check:** every item in the I1 row of `PROJECT_DEPENDENCIES.md` is met: the released GGUF (step 2, Hugging Face, checksum-verified by the step 5 fetch); the documented `/generate` contract, input (question plus `db_id` or serialized schema) and output (SQL plus metadata), in README §14 "`/v1/generate` contract (interface I1)"; the schema serialisation format in the same subsection; and the model card (step 2). The contract is versioned as `v1`: every path is under `/v1/`, and `docs/openapi.json` (`info.version` `v1`) is guarded by a test that runs in CI. **Release commit:** `1b7e790` (`chore(release): version 1.0.0; record D8 and I1 check (design r18)`), pushed. **Release security gate (passed):** CI run 48360913195 on `1b7e790`, all 6 jobs green (including CI's own full-history gitleaks scan); a fresh local gitleaks 8.24.3 scan of all 32 commits on every branch found no leaks, exit code 0. **Tag (owner-approved):** annotated `v1.0.0` ("text2sql 1.0.0"), pushed. After the step 7 history rewrite it is the replacement tag object `541ba4c` on `1b7e790` (originally object `63c37d2` on the pre-rewrite commit); GitHub confirms it resolves to `1b7e790`. **GitHub release (owner-approved, notes reviewed):** "text2sql 1.0.0" from `v1.0.0`, not a draft or prerelease; links point to files at the tag; every number taken from README §11 and its `results/` sources. The repository is still private, so the release is not public distribution (step 7). *Acceptance met:* the tag is on the scanned, CI-green commit; the I1 contract is documented and versioned (`v1`).
- **Decision gate:** D8, D7, D9-tag, D9-release.
- **Release security gate:** CI green on the release commit, plus a fresh gitleaks full-history scan of it, before the tag push or any GitHub release.
- Tag push and GitHub release, each separately approved. While the repo is private, the release is not public distribution.
- *Acceptance:* the tag is on the scanned, CI-green commit; the I1 contract is documented and versioned.

**Step 7: Pre-publication gate, then public distribution.**
- **Decision gate:** D9-public, D9-HF-public.
- **Mandatory gate, immediately before any visibility change; every item must pass:**
  1. a fresh gitleaks full-history scan
  2. no personal paths or identifiers in tracked files
  3. SQL-2 files hold only aggregate Gemini/Groq results
  4. no Spider databases or weights tracked
  5. CI green on `main`
  6. the 2a licence findings still valid
- On failure, everything stays private and the failure is reported. On a pass, the GitHub and Hugging Face repos go public **only with separate approvals**.
- **Status (2026-12-10): gate passed; public distribution not started.** The second, complete check passed all six criteria (below). Both repositories stay private until the owner separately approves each visibility change (D9-public, D9-HF-public). If anything is pushed or changed on Hugging Face before then, the check is repeated before any visibility change.
- **First check (2026-12-09, read-only, on `3cb6538`, the pre-rewrite `main`):** 1 PASS (gitleaks, all 33 commits, no leaks); 2 NOT VERIFIED (the owner's full name in the MIT copyright line of `LICENSE`); 3 **FAIL** (`results/sql2/error_analysis.json` and `.md` held 46 per-question provider examples, 24 Gemini and 22 Groq, with the provider's predicted SQL); 4 PASS; 5 PASS; 6 PASS (sources re-fetched). Everything stayed private.
- **Criterion 2, owner decision (2026-12-09):** the full name in the MIT copyright line of `LICENSE` is intentional and approved for public display; it is not changed.
- **Criterion 3, owner-authorized full-history cleanup (2026-12-09):** a mirror clone, a verified bundle and the original refs were saved outside the repository first (never pushed). The two files were cleaned in their three historical versions: the provider runs' `examples` emptied, with a one-line note, and the two provider sections of the Markdown replaced by a note saying they are not published. Every aggregate was kept (definitions, labels, counts, shares, `n_items`, `n_failures`, EX-right/EM-wrong, the summary table) along with both base runs' 30 examples each. History was rewritten on every branch and tag: all 33 commits compared with their originals, 8 identical and 25 differing only in the two files, with authors, dates and messages unchanged. Exact whole-string searches of every file version in the published history found none of the 29 distinct provider predictions or 25 distinct provider explanations; each search was checked against the original history. The old GitHub release and remote tag were deleted, the rewritten `main` force-pushed with a lease (`3cb6538` → `5ad6e6d`), and the replacement annotated tag `v1.0.0` (object `541ba4c`, on `1b7e790`, original tagger and message) pushed. The release "text2sql 1.0.0" was recreated from it with the approved notes plus one line naming the release commit. CI run 48370870278 on `5ad6e6d`: all 6 jobs passed. A fresh gitleaks 8.24.3 scan of a mirror clone from GitHub (`main` and `v1.0.0` only, 33 commits) found no leaks, exit 0. The old history is no longer referenced by the published refs, but it is not claimed erased from GitHub's unreferenced objects, earlier clones or CI logs.
- **Second check (2026-12-10, read-only, on `8bb42b6`, a fresh mirror clone of GitHub: `main` and tag `v1.0.0` on `1b7e790`, 34 commits):** 1 PASS (gitleaks 8.24.3, full history, no leaks, exit 0); 2 PASS (the 266 files at `main` and all 401 history blobs: the full name only in `LICENSE`, as decided; no emails, home or short paths; every commit and the tag use the no-reply identity; the only drive path is the generic `G:/My Drive/...` in `CLAUDE.md`); 3 PASS by owner ruling (below); 4 PASS (no database, weight or archive files, no blob over 5 MB, at `main` or in history); 5 PASS (CI run 48378290386 on `8bb42b6`, 6/6); 6 PASS (re-fetched: Qwen at `2e1fd397` still `license: apache-2.0`, same `LICENSE` hash `832dd9e0…` with "Copyright 2024 Alibaba Cloud", no `NOTICE`; the Spider page still "distributed under the CC BY-SA 4.0 license"; llama.cpp `0c1e570` MIT; evaluator `e97acc5` Apache-2.0, vendored copy identical; no Gemini or Groq references in the training configs). The exact searches for the 29 removed predictions and 25 removed explanations found none in the published history.
- **Criterion 3, owner ruling (2026-12-10):** a question ID cited without any model output is acceptable under criterion 3. `results/sql2/error_analysis_review.md` stays unchanged. It names `dev-0897` as a questionable gold query "still counted as a failure of the prediction"; only the Gemini run failed that question, so the line implies one Gemini per-question outcome. This is recorded as an acknowledged residual disclosure. (`dev-0175`, a borderline label in the blind review sample, was failed by all four runs, so its source run cannot be told.) All other privacy and publication restrictions are unchanged.
- **Commit SHAs after the rewrite:** every commit from SQL-2 (`aaf081a`) onward has a new SHA. The SHAs cited in this document were updated: `1a12003`→`8f09863`, `292fd16`→`02f57c6`, `3f3d8a3`→`cce1ea3`, `547bae5`→`b34fe63`, `55b8563`→`1b7e790`, `5ad863a`→`334aa6f`, `8b89465`→`50084c3`, `9455e69`→`4ed4ea6`, `a4273b5`→`aea3da0`, `abfc8fe`→`cf696a0`, `bda16dd`→`85b0792`, `d845147`→`efc7eb7`, `f24eb06`→`d4bfa4a`. CI runs and scans recorded before the rewrite ran on the pre-rewrite commits; the rewritten commits differ from those only in the two SQL-2 files. The full map is kept with the backup outside the repository.
- *Acceptance:* gate results recorded; approvals logged.

**Step 8: Claim ledger and resume bullets.** Closes G14, G15, G16.
- **Decision gate:** explicit approval of the tracker §6 edits.
- Ledger rows linked to files and commits; bullets only from them; headlines checked against RAG.
- *Acceptance:* every number linked; measured values only; no repeated headline.
- **Status (2026-12-10): complete.** The owner approved the tracker §6 edits. §6 holds eight ledger rows (5 SQL, 3 RAG), each linked to its result file and commit. SQL headline "RL with verifiable rewards + efficient inference" with 3 bullets (SFT 63.5% → 74.1% and GRPO 74.6% with GRPO's +0.5 reported as not significant; GGUF Q4_K_M with its Holm qualification; the read-only API, UI, Docker and the KV-cache measurement). RAG headline "Version-aware retrieval benchmark and evaluation" with 3 bullets; its rows cite the published RAG technical report at `0ff4a64`, because RAG's raw result files are gitignored and exist only locally. Measured values only. Left out on purpose: the 33-prompt manual audit reading (recorded only in design §13, no result file), test coverage, any public-release wording, RAG's thin answer-quality numbers, and RAG claims its evidence does not support (a CI-enforced gate, a fine-tuned embedder, a method beating BM25). The two headlines do not repeat each other or RAG's evidence.

### 15.4 References (all applicable design §9 references covered)
| Reference (design §9) | Role | Report | README | Model card |
|---|---|---|---|---|
| DeepSeekMath (Shao et al., 2024), GRPO | Method used in SQL-4 | Background, method | Yes | Yes |
| Spider (Yu et al., 2018) | Training data and benchmark | Data, setup | Yes | Yes (data, licence, attribution) |
| BIRD (Li et al., 2023) | Considered; excluded (decision B, §10) | Related work, scope | Yes (scope note) | No |
| QLoRA (Dettmers et al., 2023) | SFT method (SQL-3) | Method | Yes | Yes |
| DPO (Rafailov et al., 2023) | Fallback, not used | Related work; R39 | Yes | Yes ("no DPO") |

Every citation is checked against its source (title, authors, year, venue or arXiv ID) before inclusion, and none is invented. References beyond §9 are added only where the text relies on them, verified the same way, and listed as additions.

### 15.5 Map from GAPs to steps
| GAP | Step | GAP | Step |
|---|---|---|---|
| G1 | 2, 3, 4a | G9 | 4a |
| G2 | 2 (R23, R24), 3 (R25), 4 (R30), 5 (R58) | G10 | 3 |
| G3 | P1–P2, reported in 3 | G11 | 2 |
| G4 | 4d | G12 | 5 |
| G5 | 4c | G13 | 4d |
| G6 | 4b, 6 | G14–G16 | 8 |
| G7 | 4a | | |
| G8 | 4a, 4d | | |

### 15.6 Validation
- Numbers in the card, report and README trace to `results/`.
- R21 validated per its criteria.
- Licence verification (2a) recorded before any upload.
- `REPRODUCE.md` executed from a clean clone.
- Hub files and hashes verified.
- Python and web suites re-run; CI green on the release commit and the tag.
- The gitleaks scans pass at 2c, 6 and 7.
- The roadmap §14 checklist re-ticked at the end of SQL-6: **target**, all 16 audit-time GAPs closed, with N/A and DEVIATION recorded. **Current (2026-12-10): 14 of the 16 are closed: G11 (model card), by step 2; G10 (technical report) and G3 (advanced items: R21 reported with disclosures A–D), by step 3; G4 (responsive layout), G5 (usage instructions), G7 (README 19 items), G8 (architecture diagram and screenshots) and G13 (screenshots), by step 4; G1 (references in the card, report and README), by steps 2, 3 and 4a; G12 (`REPRODUCE.md` tested) and G2 (core requirements R23, R24, R25, R30 and R58), by step 5; G14 (measured values only), G15 (each metric linked to a result file) and G16 (no repeated headline), by step 8.** Partly done: G6 (OpenAPI published in 4b; re-checked in step 6) and G9 (badge added; publicly visible after step 7).

### 15.7 Acceptance criteria (milestone)
- The roadmap §14 checklist is complete for P1.
- R23, R24, R25, R30, R39 and R58 met with evidence; R21 met per its criteria.
- The roadmap's P1 definition of completion holds.
- A tagged release and a documented I1 contract exist.
- Public distribution only after step 7's gate and the owner's approvals; bullets only from the ledger.

### 15.8 Dependencies
- R21 → SQL-5 closes → SQL-6.
- Step 2a → 2b–2d → steps 3–5.
- D1 → 4a and 5.
- Step 4c → 4d.
- Steps 3–5 → 6 (release gate, tag) → 7 (pre-publication gate, public) → 8.
- The Copilot milestone COP-0 depends on step 6.

### 15.9 Decisions mapped to gates
| # | Decision | Gate at | Notes |
|---|---|---|---|
| D1 | API default model: which variant `configs/sql5_api.yaml` serves when a request names none (currently `base_q8_0`; Docker serves `sft_q4_k_m`). It affects the API config and the defaults described in the README, `REPRODUCE.md` and screenshots, but no benchmark result, D2 or R21 | **Mandatory before 4a and 5** | **Decided (2026-12-09): `sft_q4_k_m`**, confirmed by the owner. `configs/sql5_api.yaml` now defaults to it, matching Docker; the earlier `base_q8_0` default was provisional (2026-12-06). |
| D2 | Hugging Face artifacts (SFT adapter, merged FP16, GGUF Q8_0 and/or Q4_K_M, GRPO checkpoint-200 or not) | Step 2 | **Decided (2026-12-08):** the SFT LoRA adapter and GGUF Q4_K_M only. Merged FP16, Q8_0 and GRPO checkpoint-200 are not published; GRPO is reported as "ran, not significant". |
| D3 | Licence for the published derivatives | Step 2, after 2a | **Decided (2026-12-08): CC BY-SA 4.0** for the published derivatives. The base model stays Apache-2.0: its licence and "Copyright 2024 Alibaba Cloud" notice ship unchanged with the derivatives. Spider is credited. |
| D4 | Report format and location | Step 3 | **Decided (2026-12-09):** one Markdown report at `docs/reports/SQL_technical_report.md`, in the structure and tone of the RAG technical report, with every number taken from `results/` and its source named. |
| D5 | Where this plan lives | Before step 2 | **Decided (2026-12-08): this section (§15).** |
| D6 | Screenshots, including tablet and phone widths | Step 4d | **Decided (2026-12-09):** Query, Compare models and Metrics at desktop (1400 px), tablet (768 px) and phone (390 px), against the real API and default model, committed under `docs/screenshots/`. |
| D7 | `docs/openapi.json` plus README API section; I1 docs | Steps 4b, 6 | **Decided (2026-12-09): yes.** The spec is exported from the app itself and guarded by a test; README §14 covers the endpoints and the I1 contract. Step 6 re-checks it on the release commit. |
| D8 | Version and tag name | Step 6 | **Decided (2026-12-09): version 1.0.0, tag `v1.0.0`.** The Python package and the web app carry the same version; the API contract stays `v1`. |
| D9 | Outward actions, each separate: Hugging Face upload (private), Hugging Face public, tag push, GitHub release, repo public | Steps 2d, 6, 7 | Hugging Face private upload: approved and done (2026-12-09, step 2d). Tag push and GitHub release: approved and done (2026-12-09, step 6); replaced after the owner-authorized step 7 history rewrite (tag object `541ba4c` on `1b7e790`; release recreated), repository still private. Hugging Face public and repo public: open (step 7). |
| D10 | Feature-branch/pull-request item as a documented deviation | Step 3, final checklist | **Decided (2026-12-09): documented deviation.** Solo work committed directly to `main` in small commits, CI on every push, no pull requests, by the owner's lean-process choice; history not rewritten. Recorded in the report (§9) and to be recorded in the final checklist. |

### 15.10 Approval gates (each separate and explicit)
| Action | Approval | Required before approval |
|---|---|---|
| Hugging Face upload (private repo) | Explicit | 2a licence verification, 2c scan, D2, D3 |
| Hugging Face repo public | Explicit | Step 7 gate |
| UI code change (4c) | Explicit | Change shown; tests re-run after |
| Any responsive fix (4d) | Explicit | Issue shown with screenshot evidence; tests re-run after |
| Any new fetch helper (step 5) | Explicit | Code and tests shown |
| Tag push | Explicit | Step 6 release security gate |
| GitHub release | Explicit | Step 6 release security gate |
| GitHub repo public | Explicit | Step 7 gate |
| Tracker edits (SQL-5 close, claim ledger, any other) | Explicit | Diff shown; SEC content verified unchanged |
| Every commit and push | Explicit | As always |

### 15.11 Deferred / out of scope
Public deployment (R56 local-only fallback, Q5); the synthetic demo database (Q2); a frontend CI job; a demo video; investigating the F16 decode speed and the RAM-vs-file-size pattern; Docker inference timing.

### 15.12 Repository documentation issue (resolved)
- Design doc revision note r10 described only the completion of §14.2 and did not mention the disclosure additions committed in `d4bfa4a`. Revision note r11, added with this section, records them. No gate depended on it.

### 15.13 Status
SQL-6 **started on 2026-12-08** with the owner's authorization. Step 2 is **complete** (2026-12-09): 2a, 2b, 2c and 2d done; the Hub model card rendering check passed. Step 3 is **complete** (2026-12-09): the technical report. Step 4 is **complete** (2026-12-09): README, API docs, usage hint and screenshots. Step 5 is **complete** (2026-12-09): `REPRODUCE.md` tested end to end with the published model. Step 6 is **complete** (2026-12-09): version 1.0.0, I1 checked, security gate passed, tag `v1.0.0` and GitHub release (private repository). Step 7 is **open** (2026-12-10): the first check failed on criterion 3, fixed by the owner-authorized full-history cleanup (tag and release replaced); criterion 2 settled by the owner; the second, complete check passed all six criteria on 2026-12-10 (criterion 3 by owner ruling), so the gate has passed; making the GitHub and Hugging Face repositories public remains, each needing separate owner approval. Step 8 is **complete** (2026-12-10): claim ledger and resume bullets in tracker §6. The items, each separate:
1. **P1, R21 evidence: met** against criteria 1–7 (revision 12.4). Former criterion 8 was removed by owner decision. Session 2's 34 records stay in the results, and its missing logs stay disclosed.
2. **P2, disclosures (both stages met):** A–D were added to and verified in `KV_CACHE.md` and design §14.2, committed in `d4bfa4a` and pushed (CI run `48074572709`, all 6 jobs passed). This authorizes no further push or publication. The report stage was met in step 3 (2026-12-09): A–D are in the report's §7.7.
3. **P3:** met (`cce1ea3`; CI run `48029063415`, all 6 jobs).
4. **P4, reviews: met** on the owner's statement (2026-12-08) that both are done and accepted. Tracker not updated.
5. **D5: decided** (2026-12-08): this section (§15).
6. **D1: decided** (2026-12-09): the API default model is `sft_q4_k_m`, the same model Docker serves (`configs/sql5_api.yaml`).
7. **D2: decided** (2026-12-08): SFT LoRA adapter and GGUF Q4_K_M only; GRPO not published.
8. **D3: decided** (2026-12-08): CC BY-SA 4.0 for the published derivatives; the base model's Apache-2.0 licence and notice are kept.
9. **Hugging Face repo (step 2d):** `Manish1806/spider-text-to-sql` (https://huggingface.co/Manish1806/spider-text-to-sql), **private**; upload commit `158d78f9403536da9bf2bb75d79768881c9568c4`; all seven approved files verified on the Hub against the local manifest.
10. **D4: decided** (2026-12-09): Markdown report at `docs/reports/SQL_technical_report.md`, RAG-report style.
11. **D10: decided** (2026-12-09): documented deviation (direct commits to `main`, CI on every push, no pull requests).
12. **D6: decided** (2026-12-09): screenshots of all three pages at 1400, 768 and 390 px, in `docs/screenshots/`.
13. **D7: decided** (2026-12-09): `docs/openapi.json` exported from the app, with a drift test; README §14 documents the endpoints and the I1 contract.
14. **Step 5 acceptance (2026-12-09):** clean clone, then the published GGUF (checksum verified), then `SELECT count(*) FROM singer`, executed to 6, the correct answer; three disclosed deviations and two platform limitations in §15.3 step 5 and `REPRODUCE.md`.
15. **D8: decided** (2026-12-09): version 1.0.0, tag `v1.0.0`.
16. **D9-tag and D9-release: approved and done** (2026-12-09): tag `v1.0.0` on `1b7e790` pushed; GitHub release created while the repository is private. D9's remaining actions (Hugging Face public, repository public) stay unapproved until step 7.
17. **Step 7, first check and criterion 3 cleanup (2026-12-09):** criterion 2 settled by owner decision (`LICENSE` name intentional); criterion 3's 46 provider examples removed from all published history with aggregates preserved; tag `v1.0.0` replaced (object `541ba4c` on `1b7e790`) and GitHub release recreated with owner authorization; CI run 48370870278 passed 6/6; fresh gitleaks scan clean. Repository private; Hugging Face unchanged; step 7 stays open.
18. **Step 7, second check (2026-12-10):** all six criteria PASS on `8bb42b6` (criterion 3 by owner ruling: question IDs without model output are acceptable; the `dev-0897` inference in `error_analysis_review.md` is an acknowledged residual disclosure). Gate passed. Both repositories stay private; D9-public and D9-HF-public remain unapproved.
19. **Step 8 complete (2026-12-10):** tracker §6 ledger (5 SQL rows, 3 RAG rows) and both headlines with their bullets approved by the owner; G14–G16 closed. Both repositories stay private.

**Assumptions:** Hugging Face namespace `Manish1806`; local-only deployment stays; no paid services. No licence is assumed valid until 2a verifies it.

### 15.14 Revision history

**Summary by revision** (from the revision 12.4 draft):
- **Revision 9** recorded your two decisions (staged P2 verification; a strict P1 with no waiver), spelled out which files criterion 8 covers, and cleaned up the revision 8 text under review.
- **Revision 10** added preserving session 3's step 7–9 outputs to criterion 8 (as 8b) and named `DONE.json` and `pip-freeze.txt` in 8a.
- **Revision 11** recorded the session 2 evidence recovered from the Colab revision history. Session 2's model provenance is recovered, but its run evidence is incomplete. It was delivered as changed entries only.
- **Revision 12** corrected entries left stale after revision 11 and added the missing revision 11 records.
- **Revision 12.1** restated the session 3 row, corrected section E's G3 wording, separated session 2's missing logs in criterion 8, cross-referenced the per-session checks, and recorded the design-doc r10 issue.
- **Revision 12.2** split P2's two stages explicitly and listed the 10 preserved log filenames by run.
- **Revision 12.3** rewords P2's prerequisite so §14.2 must be completed and verified before implementation, without requiring the step 3 report. Everything else is unchanged.
- **Revision 12.4** removes former criterion 8 (evidence preservation outside Colab) from the active R21 completion criteria, by **owner decision** on 2026-12-08. The evidence inventory and every disclosure are kept as a record. P1 is reassessed against criteria 1–7. It also records two earlier owner decisions: P4 met and D5 decided.
- **Revision 12.5** (made in §15) records owner decisions D2 and D3 and the start of SQL-6 step 2.
- **Revision 12.6** (made in §15) records the completion of SQL-6 step 2.
- **Revision 12.7** (made in §15) records owner decisions D4 and D10 and the completion of SQL-6 step 3.
- **Revision 12.8** (made in §15) records owner decision D1.
- **Revision 12.9** (made in §15) records owner decisions D6 and D7 and the completion of SQL-6 step 4.
- **Revision 12.10** (made in §15) records the completion of SQL-6 step 5.
- **Revision 12.11** (made in §15) records step 5's literal re-check and step 6's D8, version bump and I1 check.
- **Revision 12.12** (made in §15) records the completion of SQL-6 step 6.
- **Revision 12.13** (made in §15) records step 7's first check, the criterion 3 history cleanup, the replacement tag and release, and the updated commit SHAs.
- **Revision 12.14** (made in §15) records step 7's second check and the owner's criterion 3 ruling.
- **Revision 12.15** (made in §15) records the completion of step 8.

**Adoption into §15 (2026-12-08):** the text of revision 12.4 was moved here with editorial changes only, and no change to any criterion, status, decision, gate or dependency: section labels renumbered 15.1–15.14; second-person wording changed to "the owner"; P2 and Status item 2 updated to record that `d4bfa4a` was pushed (CI run `48074572709` passed); D5 and the intro point to this section; the design-doc revision-note issue (former K) marked resolved by revision note r11; the draft-only intro line removed; D1's note dates the earlier `sft_q4_k_m` selection (2026-12-08) instead of saying "this session"; and the removed criterion 8 text is embedded below, so this section does not depend on any draft outside the repository.

The change logs below are carried over word for word from the drafts. Their "Section" column uses the plan's former labels: 0 = §15.1, A = §15.2, B = §15.3, C = §15.4, D = §15.5, E = §15.6, F = §15.7, G = §15.8, H = §15.9, I = §15.10, J = §15.11, K = §15.12, Status = §15.13. Throughout this subsection, "you" and "your" refer to the owner.

**Removed criterion 8, as worded in revision 12.3** (kept verbatim as a record; not an active criterion since revision 12.4; "the criterion 8 inventory above" refers to what is now the R21 evidence inventory in §15.2):

> 8. Evidence preserved outside Colab:
>    - **8a.** `kv.jsonl`, `config.json`, `DONE.json`, `sessions.jsonl`, `model_config.json`, `full_report.json`, `pilot_report.json`, `merge_tensor_compare.json`, `MERGE_DECISION.md`, `pip-freeze.txt`, the kept model's `merge_manifest.json`, and the monitor and output logs, copied to `text2sql-artifacts/sql5/kv_colab/` with hashes verified.
>      - *Inventory note (requirement unchanged):* "the monitor and output logs" covers every run. The 10 preserved files (five runs) and the missing session 2 full-run logs are listed in the criterion 8 inventory above. The missing logs are why 8a, and so criterion 8, is incomplete.
>    - **8b.** Session 3's step 7–9 notebook outputs (step 7: merged model restored from Drive, no re-merge, `c40899d6…a1a4` accepted; step 8: plan check passed; step 9: RAM preflight passed, 11.37 GiB available), saved from the Drive notebook to `text2sql-artifacts/sql5/kv_colab/` with a hash recorded. These are **separate from the 21 hash-verified files** preserved under 8a. **Completed:** preserved in `kv_colab/session3/`, with your approval:
>      - `sql5_kv_cache_colab_cpu.session3.ipynb` (39,565 B)
>      - `session3_steps7-9_outputs.txt` (1,403 B)
>      - `SHA256SUMS.txt`
>
>      The hashes were verified and still pass.

**Revision 8 → 9**
| # | Change | Section |
|---|---|---|
| 1 | **Clean-up:** the revision 8 text under review contained a duplicated title and introduction, prompt leakage, incomplete duplicate text and a corrupted step 6. Revision 9 corrects all four: one title and introduction, no prompt text, no duplicate or partial passages. | Header; throughout |
| 2 | **Step 6 restored from revision 7:** taken from revision 7 in the session transcript, not reconstructed, with its decision gates (D8, D7, D9-tag, D9-release), release security gate and acceptance criteria. | B, step 6 |
| 3a | **P2 staged:** pre-implementation verification covers `KV_CACHE.md` and §14.2 only. The report's disclosures A–D move into step 3's work and acceptance. The report is no longer a pre-implementation prerequisite. | A (P2 row); disclosures subsection; B, step 3; Status item 2 |
| 3b | **P1 strict:** stated in the P1 row, the outstanding actions and the status that unrecovered session 2 evidence leaves P1 unmet and SQL-6 blocked, and that no waiver can satisfy P1. Revision 8's waiver option is removed. | A (P1 row; outstanding P1 actions); Status item 1 |
| 4 | **Criterion 8 scope:** the 21 files are listed by group (run folder 5, merged model 1, logs 15) and by name. Session 2's logs and session 3's notebook outputs are explicitly listed as **not** among them. | A, criterion 8 row |
| 5 | **Disclosure status:** the five disclosures already in `KV_CACHE.md` and §14.2 are marked as going into the report during step 3. A–D are marked as present in none of the three destinations, with the staged order. | Disclosures subsection |
| 6 | **Unchanged from revision 8:** audit baseline and G3 wording, P3, P4, D1, D5, the session table, the R21 criteria text with the strict `c40899d6…` rule, the step 7 note, steps 1–2 and 4–8, references, the gap map, section E, dependencies, decisions, approval gates and deferred items. | All other sections |

**Revision 9 → 10**
| # | Change | Section |
|---|---|---|
| 1 | Formal criterion 8 split into 8a (the existing evidence list, wording carried over; see row 4 for the two filenames added) and 8b (preserving session 3's step 7–9 notebook outputs: distinct from the 21 hash-verified files, not yet preserved, needs your approval). | A, R21 completion criteria |
| 2 | Revision 8 → 9 change log corrected (rows 1 and 2). | Change log |
| 3 | Title and revision note updated to revision 10. | Header |
| 4 | Criterion 8a inventory: Added `DONE.json` and `pip-freeze.txt` to the explicit filename list. Both were already among the 21 preserved and hash-verified files; this corrects the omission in 8a without changing the file count or preservation status. | A, R21 completion criteria (8a) |

**Revision 10 → 11** (delivered as changed entries only; recorded here)
| # | Change | Section |
|---|---|---|
| 1 | Session table row 2: model provenance recovered from a saved notebook revision (step 7 verified the local copy `c40899d6…a1a4`; step 8 passed; step 9 11.19 GiB); revision and step 7–13 outputs preserved in `kv_colab/session2/`; run evidence incomplete (15 of 34 generations shown, log files missing, ending unknown). | A, session table |
| 2 | P1 row: criteria 1–7 met; criterion 4 resolved; criterion 8 incomplete because session 2's log files are missing; strict, no waiver, SQL-6 blocked. | A, P1 row |
| 3 | Criterion 4 row → Met, with the per-session evidence. | A, P1 by criterion |
| 4 | Criterion 8 row: 8a preserved; session 3's outputs preserved in `kv_colab/session3/`; session 2's revision preserved in `kv_colab/session2/`; missing: session 2's log files. | A, P1 by criterion |
| 5 | Outstanding P1 actions: session 2 check done and preserved; session 3 preservation done; remaining: session 2's log files, no recovery source identified. | A, outstanding P1 actions |
| 6 | Disclosure A's session 2 content updated to the recovered facts. | Disclosures subsection |
| 7 | Status item 1 updated to match. | Status |

**Revision 11 → 12**
| # | Change | Section |
|---|---|---|
| 1 | P2 row and Status item 2: pre-implementation stage met locally (A–D added and verified in `KV_CACHE.md` and §14.2, committed in `d4bfa4a`, not pushed). Records that the criterion doesn't require a push, that this doesn't authorize publication, and that it doesn't satisfy step 3. Report stage is still outstanding. | A, P2 row; Status item 2 |
| 2 | Disclosures subsection: A–D present in two of the three destinations, not "none". A's text aligned with the committed wording (one interruption, between sessions 2 and 3). C's text adds the per-session attribution (8,656 MiB in session 1; 7.641 GiB in session 3; no session 2 monitor log). | Disclosures subsection |
| 3 | Session table row 3: "Recovered; not yet preserved" → "Recovered and preserved" in `kv_colab/session3/`, hashes verified. | A, session table |
| 4 | Formal criterion 8b marked completed, naming the three preserved files. The criterion's requirement text is unchanged. | A, R21 completion criteria (8b) |
| 5 | G3: P2's pre-implementation stage met locally (not pushed), report stage due in step 3; P1 evidence outstanding. | 0, G3 row |
| 6 | Header, revision note and change log added for revision 11 and revision 12. | Header; change log |
| 7 | **Unchanged:** P1's deadlock and criterion text, P3, P4, D1, D5, the audit counts, steps 1–8, references, the gap map, section E, dependencies, decisions, approval gates, publication restrictions and deferred items. | All other sections |

**Revision 12 → 12.1**
| # | Change | Section |
|---|---|---|
| 1 | Session 3 provenance row restated in full, with labelled parts: source (Drive notebook outputs), model restored from Drive with no re-merge, step 7 verification of the accepted `c40899d6…a1a4`, step 8, step 9 (11.37 GiB), and the three preserved files in `kv_colab/session3/`. Status unchanged: "Recovered and preserved". | A, session table |
| 2 | G3 wording in section E: "while P1 and P2 are outstanding" → "while P1 is outstanding and until step 3 reports R21 with disclosures A–D". | E |
| 3 | Criterion 8 inventory clarified: the criterion 8 row now lists the 10 preserved monitor and output logs by run, and states separately that session 2's full-run logs are missing. Formal 8a gains an inventory note. 8a's requirement text and criterion 8's status (Incomplete) are unchanged. | A, criterion 8 row; R21 criteria (8a note) |
| 4 | Run-level evidence: cross-reference added. Run-level evidence is not per-session verification; the per-session checks are in the session table and criterion 4. | A, run-level evidence |
| 5 | D1 note: the earlier `sft_q4_k_m` selection is recorded as awaiting explicit confirmation; D1 stays pending. | H (D1); Status item 6 |
| 6 | New section K records the stale design-doc revision note r10 as a separate repository documentation issue, not modified. | K |
| 7 | Title and revision note updated to 12.1. **Unchanged:** the P1 deadlock (criterion 8 incomplete, no recovery source, no waiver, SQL-6 blocked), P2, P3, P4, D5, all criteria requirements, steps 1–8, gates, dependencies, approval requirements and publication restrictions. | Header; all other sections |

**Revision 12.1 → 12.2**
| # | Change | Section |
|---|---|---|
| 1 | P2 row split into two explicit stages. **Stage 1, pre-implementation:** A–D added and verified in `KV_CACHE.md` and §14.2; met locally in `d4bfa4a`, not pushed. **Stage 2, step 3:** matching report disclosures verified as part of report acceptance; outstanding. Report completion is not a pre-implementation prerequisite. The staged decision is unchanged. | A, P2 row |
| 2 | Criterion 8 inventory moved out of the table cell into its own block, with all 21 files grouped by folder. The 10 preserved monitor and output logs are listed by exact filename, grouped by run (two merges, the failed pilot, the session 1 pilot, the session 3 full run). Session 3's full run is identified precisely as `kv-full-20261208T043909Z` (launched 04:39:09 UTC; session start 04:40:04 UTC). Session 2's full-run logs are listed separately as missing, with their filenames marked unavailable. Filenames come from the folder and Drive listings. | A, criterion 8 row and inventory; 8a inventory note |
| 3 | Title and revision note updated to 12.2. **Unchanged:** criterion 8's requirements (logs for every run), its Incomplete status, P1 unmet, no waiver, SQL-6 blocked, D1 pending, and all other content, decisions, dependencies, gates and approval requirements. | Header; all other sections |

**Revision 12.2 → 12.3**
| # | Change | Section |
|---|---|---|
| 1 | P2 prerequisite wording: "§14.2 completed from the R21 report" → "§14.2 completed and verified **before implementation** from R21's own measurement results (`full_report.json` and `KV_CACHE.md`). This does **not** require the step 3 technical report." The two-stage explanation in the State column is unchanged. | A, P2 row (Prerequisite column) |
| 2 | Title and revision note updated to 12.3. **Unchanged:** criterion 8, P1, and every other section, decision, dependency, gate and approval requirement. P1 unmet, criterion 8 Incomplete, no waiver, SQL-6 blocked. | Header; all other sections |

**Revision 12.3 → 12.4**
| # | Change | Section |
|---|---|---|
| 1 | **Owner decision (2026-12-08):** former criterion 8 (evidence preserved outside Colab) removed from the active R21 completion criteria. It was incomplete at removal (session 2's monitor and output logs missing and unrecoverable). Not an exception or rewording: the criterion itself is removed. | A, R21 completion criteria; P1 by criterion |
| 2 | P1 reassessed against criteria 1–7: met. Evidence re-checked from the preserved files on 2026-12-08. | A, P1 row; Status item 1 |
| 3 | The criterion 8 inventory is kept, retitled "R21 evidence inventory (record only)". The missing session 2 logs stay listed. No file deleted. | A, evidence inventory |
| 4 | Dependent wording updated: outstanding P1 actions, G3, section E, Status header. | A; 0; E; Status |
| 5 | **Owner decisions recorded (2026-12-08):** P4 met on your statement that both reviews are done and accepted (tracker not updated); D5 decided: design doc §15 (not yet written). | A, P4 row; H, D5; Status items 4–5 |
| 6 | **Unchanged:** all 80 records; the session table; disclosures A–D (including session 2's missing logs); criteria 1–7; P2, P3; D1 (pending), all other decisions; steps 1–8; gates; dependencies; approval and publication rules. | All other sections |

**Revision 12.4 → 12.5** (made in §15, 2026-12-08)
| # | Change | Section |
|---|---|---|
| 1 | **Owner decision D2:** the SFT LoRA adapter and GGUF Q4_K_M only; merged FP16, Q8_0 and GRPO checkpoint-200 not published; GRPO reported as "ran, not significant". | §15.9 (D2); §15.13 item 7 |
| 2 | **Owner decision D3:** CC BY-SA 4.0 for the published derivatives. The base model keeps Apache-2.0, with its licence and notice shipped unchanged; Spider credited. | §15.9 (D3); §15.13 item 8 |
| 3 | SQL-6 started with the owner's authorization. Step 2 status added: 2a done (`THIRD_PARTY_NOTICES.md`), 2b prepared for review, 2c done (gitleaks: no leaks found), 2d not started. Title, intro, §15.6 ("none of which is complete") and the Status header updated to match. | §15 title and intro; §15.3 step 2; §15.6; §15.13 |
| 4 | **Unchanged:** all criteria, P1–P4, D1 (pending), D4–D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.5 → 12.6** (made in §15, 2026-12-09)
| # | Change | Section |
|---|---|---|
| 1 | Step 2 recorded as complete: 2a, 2b, 2c and 2d done; Hub model card rendering check passed (owner). Private repo `Manish1806/spider-text-to-sql`, upload commit `158d78f9403536da9bf2bb75d79768881c9568c4`, seven files verified against the local manifest. | §15.3 step 2; §15.13 status and item 9 |
| 2 | D9: the Hugging Face private upload recorded as approved and done; its other outward actions stay open. | §15.9 (D9) |
| 3 | §15.6 current GAP status: G11 closed by step 2; G2's R23 and R24 parts done; all other GAPs still open. | §15.6 |
| 4 | **Unchanged:** all criteria, P1–P4, D1 (pending), D4–D8, D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.6 → 12.7** (made in §15, 2026-12-09)
| # | Change | Section |
|---|---|---|
| 1 | D4 and D10 recorded as decided by the owner. | §15.9 (D4, D10); §15.13 items 10–11 |
| 2 | Step 3 recorded as complete: the technical report at `docs/reports/SQL_technical_report.md`, reviewed by the owner. | §15.3 step 3; §15.13 status |
| 3 | P2's report stage recorded as met: disclosures A–D now present in all three destinations. | §15.2 disclosures; §15.13 item 2 |
| 4 | §15.6 current GAP status: G10 and G3 closed by step 3; step 3's parts of G1 and G2 (R25) done. | §15.6 |
| 5 | **Unchanged:** all criteria, P1, P3, P4, D1 (pending), D5–D9, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.7 → 12.8** (made in §15, 2026-12-09)
| # | Change | Section |
|---|---|---|
| 1 | D1 recorded as decided by the owner: `sft_q4_k_m`. The API config's default changed to match (its test updated); D1 no longer blocks steps 4a and 5. | §15.9 (D1); §15.13 item 6 |
| 2 | **Unchanged:** all criteria, P1–P4, D2–D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.8 → 12.9** (made in §15, 2026-12-09)
| # | Change | Section |
|---|---|---|
| 1 | D6 and D7 recorded as decided by the owner. | §15.9 (D6, D7); §15.13 items 12–13 |
| 2 | Step 4 recorded as complete (4a–4d), including the owner-approved phone-width fix and the I1 contract in README §14; the CI badge's public rendering left to step 7. | §15.3 step 4; §15.13 status |
| 3 | §15.6 current GAP status: G4, G5, G7, G8 and G13 closed by step 4; G6 and G9 partly done; step 4's parts of G1 and G2 (R30) done. | §15.6 |
| 4 | Intro corrected to name the current revision (it still said 12.6 after revisions 12.7 and 12.8). | §15 intro |
| 5 | **Unchanged:** all criteria, P1–P4, D1–D5, D8–D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.9 → 12.10** (made in §15, 2026-12-09)
| # | Change | Section |
|---|---|---|
| 1 | Step 5 recorded as complete: the owner-approved fetch helper, the real-model acceptance test from a clean clone (checksum verified; correct SQL, executed to the correct answer), the Windows-only and Docker limitations, and the three deviations from a literal run. | §15.3 step 5; §15.13 status and item 14 |
| 2 | §15.6 current GAP status: G2 and G12 closed by step 5. G1 recorded as closed: it maps to steps 2, 3 and 4a, all complete; revision 12.9 had still listed it as open. | §15.6 |
| 3 | **Unchanged:** all criteria, P1–P4, D1–D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.10 → 12.11** (made in §15, 2026-12-09)
| # | Change | Section |
|---|---|---|
| 1 | Step 5: the literal re-check from a fresh GitHub clone recorded; deviation (1) removed by it. | §15.3 step 5 |
| 2 | Step 6 in progress: D8 decided (1.0.0, `v1.0.0`); version bump and its scope; I1 contract check against `PROJECT_DEPENDENCIES.md`. | §15.3 step 6; §15.9 D8; §15.13 status and item 15 |
| 3 | **Unchanged:** all criteria, P1–P4, D1–D7, D9, D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.11 → 12.12** (made in §15, 2026-12-09)
| # | Change | Section |
|---|---|---|
| 1 | Step 6 recorded as complete: release commit, security gate evidence, tag and GitHub release; acceptance met. D9 row updated for the tag push and GitHub release. | §15.3 step 6; §15.9 D9; §15.13 status and item 16 |
| 2 | **Unchanged:** all criteria, P1–P4, D1–D8, D10, D9's step 7 actions, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.12 → 12.13** (made in §15, 2026-12-09)
| # | Change | Section |
|---|---|---|
| 1 | Step 7 status, first check results, criterion 2 owner decision and the criterion 3 full-history cleanup recorded; step 7 stays open. | §15.3 step 7; §15.13 status and item 17 |
| 2 | Tag and release replacement recorded in the step 6 record and the D9 row. | §15.3 step 6; §15.9 D9 |
| 3 | The 13 commit SHAs cited in this document updated to the rewritten history, including in the revision notes and §14.7. | Whole document |
| 4 | **Unchanged:** all criteria, P1–P4, D1–D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history apart from the SHA update. | All other sections |

**Revision 12.13 → 12.14** (made in §15, 2026-12-10)
| # | Change | Section |
|---|---|---|
| 1 | Step 7's second, complete check recorded: all six criteria PASS on `8bb42b6`; status changed to gate passed, public distribution not started. | §15.3 step 7; §15.13 status and item 18 |
| 2 | Owner ruling on criterion 3 recorded: question IDs without model output are acceptable; the `dev-0897` inference is an acknowledged residual disclosure; `error_analysis_review.md` unchanged. | §15.3 step 7 |
| 3 | **Unchanged:** all criteria (including criterion 3's wording), P1–P4, D1–D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

**Revision 12.14 → 12.15** (made in §15, 2026-12-10)
| # | Change | Section |
|---|---|---|
| 1 | Step 8 status recorded as complete (tracker §6 ledger and bullets, owner-approved). | §15.3 step 8 |
| 2 | G14–G16 moved from open to closed; closed count 11 → 14 of 16. | §15.6 Validation (roadmap §14 checklist) |
| 3 | §15.13 status and item 19 updated. | §15.13 |
| 4 | **Unchanged:** all criteria, P1–P4, D1–D10, the eight steps and their order, gates, dependencies, approval and publication rules, and all earlier history. | All other sections |

## Appendix A. Requirement map (P1-R01…R58 → tracker v2)

C = Core, A = Advanced (PDF tiers). Old PDF milestone → new: M1–M2 → SQL-1, M3–M4 → SQL-2, M5 → SQL-3, M6–M7 → SQL-4, M8–M11 → SQL-5, M12 → SQL-6. The PDF's testing gate (M9) is spread across milestones as shown below.

| Req | Tier | PDF M | SQL | Req | Tier | PDF M | SQL |
|---|---|---|---|---|---|---|---|
| R01 baseline model | C | 4 | 2 | R30 complete repo | C | 12 | 6 |
| R02 SFT QLoRA | C | 5 | 3 | R31 ≤3B model | C | 1 | 1 |
| R03 GRPO exec reward | A | 6 | 4 (spike in 1) | R32 short rollouts | C | 6 | 4 (sized in 1) |
| R04 Spider/BIRD subset | C | 3 | 2 | R33 limited configs | C | 1 | 1 |
| R05 reward: format | C | 6 | 4 | R34 efficient memory | C | 5 | 3 |
| R06 reward: validity | C | 6 | 4 | R35 Drive checkpoints | C | 2 | 1 |
| R07 reward: exec match | C | 6 | 4 | R36 Colab recovery | C | 9 | 1 (dummy) + 3 (real, documented) |
| R08 reward: partial credit | A | 6 | 4 | R37 avoid retraining | C | 2 | 1 (config-hash skip) |
| R09 reward hacking doc | A | 6 | 4 | R38 DPO fallback | A | 6 | 4 (decided by spike) |
| R10 schema-linking ablation | A | 7 | 4 | R39 no false GRPO claim | C | 12 | 4 + 6 |
| R11 GGUF/AWQ quantize | C | 8 | 5 (GGUF) | R40 core vs advanced | C | 1 | 1 (this table) |
| R12 acc vs latency/memory | C | 8 | 5 | R41 NL query input | C | 10 | 5 |
| R13 few-shot Gemini | C | 4 | 2 | R42 DB/schema selection | C | 10 | 5 |
| R14 reproducible baselines | C | 4 | 2 | R43 SQL display | C | 10 | 5 |
| R15 base vs SFT vs GRPO | C | 6 | 4 | R44 SQL execution | C | 10 | 5 |
| R16 training configs documented | C | 5 | 3 (+4) | R45 result tables | C | 10 | 5 |
| R17 invalid/exec-fail/timeout | C | 3 | 2 | R46 model compare UI | A | 10 | 5 |
| R18 execution accuracy | C | 3 | 2 | R47 latency display | C | 10 | 5 |
| R19 reliability | A | 8 | 5 | R48 metrics panel | A | 10 | 5 |
| R20 quantization trade-offs | A | 8 | 5 | R49 error handling | C | 10 | 5 |
| R21 KV-cache explanation | A | 8 | 5 | R50 safe read-only exec | C | 9 | 2 (executor) + 5 (API) |
| R22 fair comparisons | C | 4 | 2 (harness) + 4 | R51 serving backend | C | 10 | 5 |
| R23 HF model | C | 12 | 6 | R52 FastAPI | C | 10 | 5 |
| R24 model card | C | 12 | 6 | R53 frontend ↔ backend | C | 10 | 5 |
| R25 technical report | C | 12 | 6 | R54 Docker | C | 11 | 5 |
| R26 Colab notebook | C | 2 | 1 (v0) → 3/4 (final) | R55 local demo | C | 11 | 5 |
| R27 checkpoint/recovery | C | 2 | 1 | R56 deploy where feasible | A | 11 | 5 |
| R28 evaluation results | C | 8 | 5 (+2–4) | R57 no always-on GPU | C | 11 | 5 (CPU GGUF) |
| R29 inference demo | C | 10 | 5 | R58 inference repro steps | C | 12 | 6 |
