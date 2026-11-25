# SQL-1 Design: Verifiable-Reward RL for Small-Model Text-to-SQL

Status: **r3: APPROVED by the owner on 2026-11-25** (r2 approved with the final decisions in §10 incorporated). This is the project's single design document; later changes are recorded as one-line decisions in the workspace tracker.
Roadmap: PDF Project 1 (requirements P1-R01…R58, milestones P1-M1…M12). Workspace code: SQL.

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
