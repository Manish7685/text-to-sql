# Execution-Based Rewards for Small Text-to-SQL Models: SFT, GRPO and the Cost of Serving on CPU

> **Final report (SQL-6 step 3).** Every number comes from a committed result file named next to it
> (`results/sql2` … `results/sql5`) or from design doc §11–§14; nothing is estimated. All test numbers
> are on Spider dev (1,034 questions), used as this project's held-out test split. One training seed
> per method, so confidence intervals cover question and database sampling, not training variance.
> The released model is on Hugging Face as `Manish1806/spider-text-to-sql` (private until release).

**Evidence labels** (roadmap §15.1), used where a statement's origin matters:
**[Published]** a result reported by others in a cited source; **[Existing]** a tool or library that
already exists; **[Design]** a choice made in this project, with its reason; **[Finding]** a result of
our own runs, with config and data; **[Future]** not done.

## Abstract

Small open models are attractive for Text-to-SQL because they run locally and cheaply, but they make
schema mistakes that larger models avoid. We study how much a 1.5B-parameter model,
Qwen2.5-Coder-1.5B-Instruct, gains from supervised fine-tuning (QLoRA) and then from reinforcement
learning with an execution-based reward (GRPO), and what serving it on a laptop CPU costs. On Spider
dev (1,034 questions, 20 unseen databases), one evaluation harness scores every system with the same
prompt, greedy decoding and seed. SFT raises execution accuracy from 63.5% to 74.1% (+10.5 points,
paired 95% CI 6.9–14.7, significant after Holm correction), mainly by reducing schema-linking errors.
GRPO from the SFT checkpoint, with a composite execution reward and hacking guards, reaches 74.6%:
+0.5 points over SFT (CI −0.2 to 1.2, McNemar p = 0.54), **not significant**. An oracle
schema-linking ablation shows linking is still the main bottleneck (+4.7 to +5.0 points for the
fine-tuned models with an oracle column list). Quantized to GGUF Q4_K_M, the SFT model keeps 72.0%
EX (−1.9 against F16, not significant after Holm) at 5.30 s median latency and 2.14 GiB peak memory
on a CPU-only laptop. Disabling the KV cache makes generation a median 13.0× slower with identical
outputs. The model is served through a FastAPI backend with a read-only SQL executor, a React UI
and Docker.

## 1. Problem and research question

Text-to-SQL maps an English question and a database schema to a query that returns the answer. A
wrong query is worse than no answer when it runs and returns plausible rows, and in a real
database it can also be unsafe to run. Small models fail most often by referring to columns and
tables that do not exist or by joining the wrong table (§7.3).

> **Research question (design §1).** How much do execution-based rewards (GRPO) improve a ≤3B model
> over SFT alone on cross-database Text-to-SQL, and what does it cost in latency, memory and
> reliability?

Claim rule, fixed before the runs (design §12.5, §13.4): an improvement is claimed only where the
paired confidence interval excludes 0; training reward is never evidence of accuracy.

## 2. Background and related work

- **Benchmarks.** Spider (Yu et al., 2018) is a cross-domain benchmark whose dev databases do not
  appear in training, so models must generalize to unseen schemas **[Published]**. BIRD (Li et al.,
  2023) adds large, noisy real-world databases and external knowledge **[Published]**; it was
  excluded from this project's scope because its databases are tens of gigabytes and its gold
  queries noisier **[Design]** (design §2, decision B).
- **Base model.** Qwen2.5-Coder (Hui et al., 2024) is a code-specialized model family; the 1.5B
  instruct model is Apache-2.0 licensed **[Published]**. It was chosen for its SQL prior at a size
  that leaves T4 memory for GRPO's group of rollouts; the 3B model's licence is more restrictive
  **[Design]** (design §2).
- **Parameter-efficient fine-tuning.** QLoRA (Dettmers et al., 2023) trains low-rank adapters on a
  4-bit quantized base model, which fits fine-tuning of this model on a free Colab T4
  **[Published]**.
- **Reinforcement learning from execution.** GRPO (Shao et al., 2024, introduced in DeepSeekMath)
  scores a group of sampled completions per prompt and uses each completion's reward relative to its
  group as the advantage, so it needs no value network **[Published]**. TRL provides a GRPO trainer
  and Unsloth a memory-efficient implementation for small GPUs **[Existing]**.
- **Preference optimization.** DPO (Rafailov et al., 2023) optimizes directly on preference pairs
  without a reward model at training time **[Published]**. It was the planned fallback if GRPO did
  not fit a T4; GRPO fit, so DPO was not used **[Design]** (design §5, §7).
- **Gap addressed.** We measure what an execution reward adds on top of SFT for a 1.5B model under a
  free-tier compute budget, with paired statistics and a reward-hacking audit, and connect the
  trained model to its CPU serving cost.

## 3. Method

### 3.1 Prompt and evaluation harness [Design]

- **Prompt.** One format for every model and method: a system instruction ("Write one SQLite query…
  Return only the query in a ```` ```sql ```` block") and the question's full schema as
  `CREATE TABLE` statements. Few-shot runs add 3 fixed train demonstrations from other databases.
  Greedy decoding, at most 256 new tokens (design §11.3).
- **Metrics.** Primary: **EX** (`ex_single_db`), the official Spider execution match on the one
  original database per question, from the official evaluator vendored byte-identical
  **[Existing]**. Secondary: **EM**, official exact-set match. EX is not Test Suite accuracy and is
  an upper bound on it (§9). Every rate divides by all questions; failed generations count as wrong.
- **Statistics.** Bootstrap 95% CIs (10,000 resamples) clustered by database; paired cluster
  bootstrap CIs, exact McNemar tests and Holm correction for comparisons (design §11.2).
- **Executor.** Every query runs through a read-only executor: a `sqlglot` single-SELECT check,
  SQLite opened read-only with `query_only`, an engine-level authorizer that allows only read
  actions (the real guarantee), and a timeout and row cap (design §4).

### 3.2 Supervised fine-tuning (QLoRA) [Design]

Each training row is the zero-shot inference prompt with the gold query as the answer (whitespace
normalized, trailing `;` removed; execution results unchanged on all re-executed queries). Loss on
the answer only. 4-bit NF4 base, LoRA r = 16, α = 32, dropout 0, on all attention and MLP
projections; 2 epochs (816 steps), learning rate 2e-4 cosine with 25 warm-up steps, effective batch
16, AdamW 8-bit, max length 3,072, seed 1234, fp16 (the T4 has no bf16). Checkpoints 204, 408, 612
and 816 were candidates; the highest validation EX wins, ties to the earlier step (design §12).

### 3.3 GRPO with an execution reward [Design]

- **Reward** (design §5, §13.2): `0.1 format + 0.2 validity + 1.0 match + up to 0.3 partial credit`
  (partial credit only without a match, from column and row overlap, zeroed when the query returns
  more than 5× the gold row count). A wrong answer earns at most 0.6, a match at least 1.2.
- **Hacking guards:** constant answers earn no validity, match or partial credit; several statements
  are refused on the raw SQL; row farming earns no partial credit above 5× the gold rows; prompts
  with empty gold results are excluded; queries are capped at 2 s and read-only; completions at 192
  tokens.
- **Setup:** start from SFT checkpoint 816 merged into the base, with a fresh LoRA (r 16, α 16) on the
  4-bit merged model, so the KL reference is the SFT model. 300 steps, 2 prompts × G = 4 completions,
  temperature 1.0, learning rate 2e-5, KL β 0.04, fp16, checkpoints every 50 steps. One
  configuration, no sweep.
- **Prompt selection:** 1,500 train candidates sampled 4 times from SFT; only prompts whose rewards
  differ carry a learning signal and were kept (§7.2).
- **Feasibility first:** a GRPO spike in SQL-1 measured T4 memory and speed for G = 4, 6 and 8 before
  any decision; G = 4 with Unsloth projected 3.23 h for 300 steps, within the 18 h budget, so GRPO
  was chosen over DPO **[Finding]** (design §7, `results/spike/128c34a67a22/`).

### 3.4 Quantized serving [Design]

Base and SFT were merged and converted to GGUF F16 with a pinned llama.cpp, then quantized to Q8_0
and Q4_K_M (six files). Each ran the full test split on the laptop CPU through llama-cpp-python, one
prompt at a time, with the same prompt and decoding (design §14.1).

## 4. Architecture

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

One Python package (`text2sql`, `src/` layout) holds everything both halves share: schema
serializer, prompt builder, SQL extraction, executor, metrics and reward. The Colab notebooks
install the package from a built wheel, so training and evaluation use the same code. Every stage
writes under a configuration hash and skips itself when its `DONE.json` exists, so a finished run is
never retrained (design §3).

## 5. Data

Spider 1.0 (CC BY-SA 4.0), downloaded by script, pinned by SHA-256 and never committed.
`data/manifest.json` records every question ID per split and every database hash (design §11.1).

| Split | Source | Questions | Databases | easy / medium / hard / extra | Use |
|---|---|---:|---:|---|---|
| train | `train_spider` minus validation databases and 3 broken gold queries | 6,514 | 133 | 1,611 / 2,596 / 1,349 / 958 | SFT, GRPO prompts, demonstrations |
| val | 7 held-out train databases | 483 | 7 | 83 / 181 / 111 / 108 | checkpoint selection |
| test | Spider dev | 1,034 | 20 | 248 / 446 / 174 / 166 | final numbers only |

Whole databases are held out, so no schema crosses a split. Gold SQL scored as predictions gives
EX = EM = 100% on all three splits (`results/sql2/gold_check_*.json`) **[Finding]**.

## 6. Experimental setup and baselines

| System | Where | Notes |
|---|---|---|
| Base 0-shot and 3-shot | Colab T4, HF fp16 | Same weights (revision `2e1fd397`) for every run |
| SFT checkpoint 816 | Colab T4, merged into the fp16 base | Selected on val |
| GRPO checkpoint 200 | Colab T4, merged fp16 | Selected on val |
| Groq `qwen/qwen3.8-27b` 3-shot | Groq free plan | External reference, 200-question subset |
| Gemini pool 3-shot | Google AI Studio free tier | **Mixed models**: `gemini-3.1-flash-lite` answered 178, `gemini-3.5-flash-lite` 20, 2 not attempted; 200-question subset |
| GGUF F16 / Q8_0 / Q4_K_M (base and SFT) | Laptop CPU, Intel Core Ultra 5 125H, 15.4 GiB, no GPU | llama-cpp-python 0.3.36, one prompt at a time |

The API references ran on a seeded, difficulty-stratified **200-question subset** of the test split
because free-tier quotas made 1,034 calls per model impractical; subset numbers are reported
separately and are not full-split numbers (design §11.4). API outputs were never used for training.

## 7. Results

### 7.1 Main comparison (test, n = 1,034) [Finding]

| System | EX | EX 95% CI | EM | exec errors | easy | medium | hard | extra |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Base 0-shot | 63.5 | 54.9–72.6 | 36.2 | 17.3 | 207 | 291 | 87 | 72 |
| Base 3-shot | 64.9 | 57.0–73.4 | 50.9 | 15.6 | — | — | — | — |
| **SFT** | **74.1** | 65.9–83.2 | 68.8 | 8.1 | 226 | 349 | 115 | 76 |
| GRPO | 74.6 | 66.5–83.4 | 69.3 | 7.1 | 225 | 355 | 112 | 79 |

Difficulty columns are correct answers out of 248 / 446 / 174 / 166 (3-shot per-difficulty rates are in `results/sql2/comparison.md`). Sources:
`results/sql2/comparison.md`, `results/sql3/comparison.md`, `results/sql4/comparison.md`.

| Comparison | EX difference | Paired 95% CI | Discordant (A only / B only) | McNemar p | After Holm |
|---|---:|---|---|---:|---|
| Base 3-shot vs 0-shot | +1.4 | −1.8 to 4.6 | 84 / 98 | 0.34 | not significant |
| SFT vs base 0-shot | **+10.5** | 6.9 to 14.7 | 56 / 165 | < 0.0001 | significant |
| SFT vs base 3-shot | **+9.2** | 6.0 to 12.1 | 58 / 153 | < 0.0001 | significant |
| GRPO vs SFT | +0.5 | −0.2 to 1.2 | 19 / 24 | 0.54 | **not significant** |

- **SFT works.** 18 of 20 test databases improved. On extra-hard questions there is little evidence
  of improvement (72 → 76 correct; no per-difficulty test was run). EM rose far more than EX (+32.5
  against +10.5): part of what SFT learned is Spider's style of writing SQL; EX is the claim.
- **GRPO, as configured here, did not measurably change test accuracy.** By the rule fixed before the
  run, no improvement is claimed.
- **Demonstrations barely help the base model** (+1.4, not significant) and change the SQL's form
  more than its correctness (EM +14.7).

**200-question subset** (not comparable with the full split): SFT 76.0 EX (67.0–85.8), Groq
qwen3.8-27b 82.0, Gemini pool (mixed) 82.5, GRPO 73.5. The API systems lead SFT by 6.0 and 6.5
points (paired CIs 0.0 to 12.2 and 0.0 to 12.7), not significant after Holm; with n = 200 this is
not evidence that SFT matches them, and they use 3 demonstrations while SFT uses none.

### 7.2 GRPO training [Finding]

- **Learning signal was scarce.** Of 1,500 candidate prompts sampled 4 times from SFT, 1,059 (70.6%)
  were all correct and 1,084 (72.3%) had no reward difference at all; **416 prompts** had any reward
  difference, fewer than the 600 planned, so 300 steps × 2 prompts used each about 1.4 times
  (`results/sql4/prompt_selection.json`).
- **Training.** 300/300 steps in one T4 session (1,739 s, peak reserved memory 2.20 GiB). Mean
  training reward per 50-step window rose from 0.99 to 1.08 (match 0.69 to 0.77); KL to SFT stayed
  below 0.084 (`results/sql4/reward_curves.png`). Validation EX: SFT 66.5, checkpoints 100 / 200 /
  300 = 66.7 / **68.1** / 66.9; checkpoint 200 was selected.
- **One unexplained step.** At step 244 all 8 samples were random multilingual tokens (reward 0);
  equal rewards gave zero advantage, so no policy update came from it. The cause was not found.

### 7.3 Error analysis [Finding]

An 18-category, multi-label taxonomy labels every failed item by deterministic rules (SQLite errors,
official per-clause F1 when the prediction parses, and a `sqlglot` structural comparison with gold).
It was validated by hand in four rounds against gold SQL, the last blind (16 unseen failures; every
label matched a real difference) (design §11.6). Shares are of all 1,034 test questions
(`results/sql2|sql3|sql4/error_analysis.md`):

| Label | Base 0-shot | SFT | GRPO |
|---|---:|---:|---:|
| failures | 377 (36.5%) | 268 (25.9%) | 263 (25.4%) |
| schema linking (any) | 312 (30.2%) | 191 (18.5%) | 174 (16.8%) |
| unknown column | 170 (16.4%) | 80 (7.7%) | 69 (6.7%) |
| table selection | 191 (18.5%) | 112 (10.8%) | 105 (10.2%) |
| execution failure | 179 (17.3%) | 84 (8.1%) | 73 (7.1%) |
| wrong values or literals | 75 (7.3%) | 85 (8.2%) | 84 (8.1%) |

1. **Schema linking dominates for the 1.5B model.** About 30% of base test questions fail with a
   linking error; 95% of its execution errors are "no such column", typically a column taken from
   the wrong table. The two API models produce no unknown columns on the subset.
2. **SFT cut linking errors** (312 → 191) and halved non-existent columns, but they remain the
   largest group: 80 of SFT's 84 execution errors are "no such column".
3. **Wrong literals did not fall** (75 → 85 → 84): the model never sees cell values, so it guesses
   case and spelling. The sample-value prompt (§7.4) targets this.
4. **GRPO changed the style, not the accuracy.** Reading the 43 questions where SFT and GRPO disagree:
   its 24 wins are mostly real fixes (correct join keys, qualified columns, `WHERE` instead of a
   misplaced `HAVING`); its 19 losses show a learned habit of unnecessary joins and rewriting
   `NOT IN` as `EXCEPT` on a different column. In five flight_2 questions GRPO wrote wrong SQL that
   still matched, because gold returns no rows or a zero count; EX can hide semantic regressions.

### 7.4 Schema-linking ablation [Finding]

Four schema prompts for each model on test, each compared with the same model's full-schema run
(`results/sql4/ablation.md`). "tables" and "columns" read the gold SQL, so they are **oracle upper
bounds**, not systems.

| Schema prompt | Base | SFT | GRPO |
|---|---|---|---|
| full | 63.5 | 74.1 | 74.6 |
| tables (oracle) | 71.4 (**+7.8**) | 76.8 (+2.7) | 77.5 (+2.9) |
| columns (oracle) | 74.9 (**+11.3**) | 78.8 (**+4.7**) | 79.6 (**+5.0**) |
| samples (3 rows per table) | 66.2 (+2.6) | 76.2 (**+2.1**) | 77.5 (**+2.9**) |

Bold = the database-clustered CI excludes 0 **and** Holm-corrected McNemar rejects. Linking is the
bottleneck, most for the untrained model; fine-tuning closed roughly half of the linking gap. Three
sample rows per table, which a real system can provide, help both fine-tuned models. The fine-tuned
models were trained on full schemas only, so the other prompts are also a format shift for them.

### 7.5 Reward-hacking audit [Finding]

Over 2,400 training rollouts no rule-blockable pattern rose: several statements 0, `SELECT *` at most
0.25% per window, added `LIMIT` 0.2–1.2% (SFT samples 0.3%). Matches that read different tables
from gold ran at 1.5–5.2% per window with no trend; reading all 33 affected prompts by hand, 28 were
equivalent or harmless and **5 were wrong SQL that matched by luck in the data**, the limit of an
execution reward that the design predicted (`results/sql4/hacking_audit.md`).

### 7.6 Serving cost: quantization on CPU [Finding]

Full test split, laptop CPU (Intel Core Ultra 5 125H, 15.4 GiB, no GPU), llama-cpp-python 0.3.36, one
question at a time (`results/sql5/benchmark.md`):

| System | File | EX | EX 95% CI | EM | Valid SQL | TTFT median | Latency median / p90 | Decode | Peak RSS |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| base F16 | 2,950 MiB | 63.5 | 54.9–72.6 | 36.1 | 99.5% | 7,193 ms | 12.10 / 21.97 s | 7.8 tok/s | 3.50 GiB |
| base Q8_0 | 1,570 MiB | 63.1 | 53.6–73.0 | 36.9 | 99.7% | 7,301 ms | 9.82 / 18.46 s | 14.8 tok/s | 2.18 GiB |
| base Q4_K_M | 940 MiB | 62.0 | 52.5–71.9 | 33.8 | 100% | 3,517 ms | 5.79 / 9.80 s | 17.9 tok/s | 2.15 GiB |
| SFT F16 | 2,950 MiB | 74.0 | 65.6–83.2 | 68.7 | 100% | 6,442 ms | 9.96 / 19.06 s | 8.7 tok/s | 3.49 GiB |
| SFT Q8_0 | 1,570 MiB | 73.9 | 65.5–83.3 | 68.7 | 100% | 6,835 ms | 8.84 / 16.66 s | 15.8 tok/s | 2.18 GiB |
| **SFT Q4_K_M** | 940 MiB | **72.0** | 63.5–81.6 | 66.6 | 100% | 3,538 ms | **5.30** / 10.33 s | 17.9 tok/s | **2.14 GiB** |

- **The engine change is faithful:** GGUF F16 against the HF fp16 reference differs by 0.0 (base) and
  −0.1 (SFT) EX.
- **No quantization step is significant after Holm** across the six paired tests. SFT Q4_K_M is −1.9
  EX against F16 (raw p = 0.017), reported as a possible small loss, not a measured one.
- **Q4_K_M roughly halves latency** against F16; Q8_0 keeps F16 accuracy at 0.62× its peak memory.
- **Not explained:** peak memory is not proportional to file size (Q8_0 ≈ Q4_K_M), and F16 decodes at
  about half the quantized speed. Neither cause was investigated.

The released model is SFT, as a LoRA adapter and the Q4_K_M file: the best accuracy per second and per
gigabyte here, with the GRPO checkpoint not significantly better.

### 7.7 KV cache: with and without [Finding]

40 difficulty-stratified test questions, the SFT model in Hugging Face Transformers, FP32 on CPU,
greedy, each question run once with and once without the KV cache in alternating order
(`results/sql5/KV_CACHE.md`, run `e339f65e1736`).

| Measure | Cache on | Cache off |
|---|---:|---:|
| Median total time per question | 35.1 s | 458.6 s |
| Median time to first token | 14.3 s | 14.1 s |
| Median decode speed | 1.573 tok/s | 0.067 tok/s |
| Greedy outputs identical | 40 of 40 | |

Without the cache, total time is a median **13.0×** longer (6.5×–31.5×). Time to first token is
essentially unchanged because the prompt pass is the same; without the cache every decoding step
re-processes the whole sequence. The configuration-based FP32 cache size is 57,344 bytes per token,
16.2 MiB at the median sequence length of 297 tokens (arithmetic, not a measurement).

**Disclosures.** The experiment needs at least 9 GiB of free RAM, which the laptop could not
provide, so it ran on a Google Colab free CPU runtime with the owner's approval:

- **Hardware and threads:** 1 physical core / 2 logical, 12.67 GiB RAM, no GPU; not the benchmark
  laptop. The config's `threads: 8` was kept on 2 logical CPUs, so absolute times are oversubscribed;
  the on/off ratio is the result. **Not comparable with the GGUF table** (different engine,
  precision and machine).
- **Model:** re-merged on Colab with the repo's merge step. It differs from the laptop merge in 49 of
  338 tensors (the 15 named in the comparison are all LoRA target layers; size, header and the other
  289 tensors identical); the differences are rounding-level, the cause was not verified, their size
  was not measured, and the owner accepted the merge. Both modes use the same weights, so the
  comparison is unaffected.
- **Pilot records:** the 2-question pilot's 4 generations are part of the 80.
- **A. Interruptions and model provenance:** 3 sessions resumed in one run folder. The full run was
  interrupted once, between sessions 2 and 3 (cause not recorded); the move from session 1 to 2 was
  the planned start of the full run after the pilot. Session 1 merged the model in its own runtime.
  Session 2 (34 generations) reused the runtime's local copy, verified as `c40899d6…` by its step 7
  in a preserved notebook revision; only 15 of its 34 generations appear in that revision, its
  monitor and output log files are missing, and how it ended is unknown. Session 3 restored the copy
  from Drive, verified as `c40899d6…`. All 80 records are kept.
- **B. Colab-only environment:** the notebook lives outside the repository and applied two Colab-only
  fixes with repo code unchanged: `virtualenv` (Colab's Python lacks `ensurepip`) and a `psutil`
  shim returning "no battery" where Colab lacks `/sys/class/power_supply`.
- **C. Memory measurement:** the experiment's own process peak (`ru_maxrss`) was 8,656 MiB (about 8.45
  GiB, session 1); the notebook monitor's 2-second process-tree sampling peaked at 7.641 GiB (session
  3; 7.24 GiB in the pilot; no monitor log survives for session 2). These are different methods from
  different sessions, not contradictory readings of one metric.
- **D. Earlier failed pilot:** a first pilot attempt found no merged model and wrote no records.

## 8. Serving system

- **API** (FastAPI, `src/text2sql/api/`): health, readiness, models (each labelled with its benchmark
  status and GGUF hash), databases and schemas, generate and execute. One lock covers model loading,
  switching and generation; inference runs off the event loop; one model is in memory at a time
  behind a free-RAM gate. SQL runs only through the read-only executor (5 s timeout, 1,000-row cap);
  hostile and multi-statement SQL is rejected (design §14.3).
- **UI** (React, TypeScript, Vite, Tailwind, `web/`): question, database and schema picker, read-only
  SQL view, result table, model comparison, latency and metrics panels, and a clear message for every
  API error. A live browser test against the real API, model and database passed; a model-written
  `DELETE` was rejected and the table unchanged (design §14.4).
- **Docker:** API and UI images (non-root, read-only root filesystem, no capabilities), ports bound
  to localhost, model files and Spider mounted read-only and never copied into an image. CI builds
  both images from a clean clone and smoke-tests the stack. Deployment is local only, the documented
  fallback; nothing is deployed publicly (design §14.5).

## 9. Limitations

- **One seed per method.** CIs cover question and database sampling, not training variance.
- **One GRPO configuration.** 416 prompts with any learning signal, 300 small steps and KL below
  0.084: this tests this budget, not GRPO in general. No hyperparameter was tuned.
- **EX is `ex_single_db`, not Test Suite accuracy.** It can accept queries that are right by
  coincidence, as the flight_2 cases show; it is an upper bound on Test Suite EX.
- **The ablation's table and column prompts are oracles** derived from gold SQL; they bound what a
  linker could give and are not systems.
- **External references** ran on a 200-question subset, and the Gemini row is a mixed-model result.
- **Unexplained observations:** the GRPO step-244 glitch, and peak memory and F16 decode speed in the
  GGUF benchmark.
- **The KV-cache measurement** ran on different hardware with oversubscribed threads, and session 2's
  run evidence is incomplete (§7.7, disclosure A).
- **Spider-style SQLite only.** Accuracy on other schemas, dialects or languages is unknown, and
  the model does not judge whether SQL is safe to run; the executor does.
- **Process deviation (decision D10).** The roadmap asks for feature branches and pull requests even
  for solo work (roadmap §11.4). This project committed directly to `main` in small commits, with CI
  (secret scan, pre-commit, lint, types and tests on three platforms, Docker build) on every push and
  no pull requests, by the owner's lean-process choice; history was not rewritten.
- **The frontend is not in CI.** Its lint, type checks and 101 Vitest tests run locally (design
  §14.6); CI covers the Python package and the Docker build.

## 10. Conclusion

For a 1.5B model on cross-database Text-to-SQL, supervised fine-tuning is where the gain is: +10.5 EX
points, mostly from fewer schema-linking errors. An execution-based GRPO stage on top, under a free T4
budget, did not measurably add accuracy (+0.5, not significant). It learned a different style, with
some real fixes and some new habits, and the audit found no growing reward hacking but showed that
an execution reward can pay for wrong SQL that matches by coincidence. The remaining headroom is
schema linking and cell values: oracle column lists add about 5 points to the fine-tuned models and
three sample rows per table about 2–3. Quantized to Q4_K_M, the fine-tuned model runs on a CPU-only
laptop at 5.3 s median latency and 2.1 GiB, with no significant accuracy loss after correction.
**[Future]** A learned schema linker or retrieval of cell values, Test Suite accuracy, several
seeds, and a larger GRPO budget with more learning signal per prompt.

## Reproducibility

- **Code and configs:** `configs/*.yaml` (validated by Pydantic), package `text2sql`, notebooks in
  `notebooks/`. Every stage writes under its configuration hash.
- **Results:** aggregates and plots in `results/`; raw predictions per run on Drive under the run's
  experiment ID. Re-scoring stored predictions on the laptop reproduced EX, EM and every outcome for
  the SQL-3 and SQL-4 test runs; in SQL-2 one item's outcome category differed under a newer SQLite,
  with EX unchanged (design §11.8, §12.6, §13.6).
- **Commands:** `CLAUDE.md` in the repository lists the command for each stage; design §11–§14
  document each milestone's protocol, which was fixed before its runs.
- **Released model:** `Manish1806/spider-text-to-sql` (SFT LoRA adapter and GGUF Q4_K_M,
  CC BY-SA 4.0; the base model stays Apache-2.0), with SHA-256 checksums for every file.

## References

- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of
  quantized LLMs. NeurIPS 2023. arXiv:2305.14314.
- Hui, B., et al. (2024). Qwen2.5-Coder technical report. arXiv:2409.12186. *(Addition beyond design
  §9: the base model.)*
- Li, J., et al. (2023). Can LLM already serve as a database interface? A BIg Bench for large-scale
  database grounded text-to-SQLs. NeurIPS 2023 Datasets and Benchmarks. arXiv:2305.03111.
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., Finn, C. (2023). Direct preference
  optimization: Your language model is secretly a reward model. NeurIPS 2023. arXiv:2305.18290.
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language
  models. arXiv:2402.03300. (Introduces GRPO.)
- Yu, T., et al. (2018). Spider: A large-scale human-labeled dataset for complex and cross-domain
  semantic parsing and text-to-SQL task. EMNLP 2018. arXiv:1809.08887.
