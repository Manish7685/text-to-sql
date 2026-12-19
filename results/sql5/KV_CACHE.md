# KV Cache — With and Without (P1-R21)

**Status:** **Measured** on Colab CPU (40 questions, both modes).

## What was measured

The SFT model (SQL-3 checkpoint 816 merged into Qwen2.5-Coder-1.5B-Instruct) in Hugging Face Transformers, **FP32 on CPU**, greedy decoding, on the 40 difficulty-stratified test questions fixed in the SQL-5 design. Each question runs once with the KV cache and once without, in alternating order (even questions cache-on first, odd questions cache-off first). The repo's `python -m text2sql.bench kv` ran unchanged; records were written after every generation.

## Hardware and deviations from the laptop setup (disclosed)

- **Machine:** Google Colab free CPU runtime — 1 physical core / 2 logical, 12.67 GiB RAM, no GPU used. The laptop could not run it: the FP32 experiment needs ≥ 9 GiB free RAM.
- **Threads:** the experiment config's `threads: 8` was kept unchanged on 2 logical CPUs, so absolute times are oversubscribed and slower than a tuned setup. The cache-on/off **ratio** within the same run is the result; absolute times are not comparable with the GGUF table.
- **Merged model:** re-merged on Colab with the repo's merge step from the pinned base and the verified adapter. It differs from the laptop's merge in 49 of 338 tensors (the 15 named in the comparison are all LoRA target layers; size, header and the other 289 tensors identical). The differences are rounding-level, most likely from merging on different hardware; the cause was not verified. Owner accepted it. Both modes use the same weights, so the comparison is unaffected.
- **Software:** Python 3.13.18, torch 2.11.0+cpu, transformers 5.22.1, peft 0.21.2, text2sql 0.4.0 (dependencies hash-pinned in `uv.lock`; the `text2sql` wheel verified independently by its SHA-256).
- **Sessions:** 3 (2026-12-07T16:31:51+00:00, 2026-12-07T17:14:50+00:00, 2026-12-08T04:40:04+00:00); a stopped or disconnected session resumes from the last saved generation.
  - Session 1 (pilot, 4 generations): the model was merged in that runtime with the repo's merge step; the session ended normally.
  - Session 2 (resumed, 34 generations): a saved revision of the notebook shows its step 7 verifying the runtime's local merged model (`model.safetensors` `c40899d6…`, accepted) before any generation; that revision and its step 7–13 outputs are preserved under `text2sql-artifacts/sql5/kv_colab/session2/`, with SHA-256 hashes verified. Its run evidence is incomplete: the revision was saved mid-session and shows only the first 15 of its 34 generations, its monitor and output log files are missing, and how it ended (disconnect or manual stop) was not recorded.
  - Session 3 (resumed, 42 generations): restored the kept merged model from Drive without re-merging (`model.safetensors` `c40899d6…`, accepted), passed the plan check and the RAM preflight, and ended normally with the run complete.
  - Interruptions: the full run was interrupted once, between sessions 2 and 3 (cause not recorded). The move from session 1 to session 2 was the planned start of the full run after the pilot.
- **Notebook and Colab-only fixes:** a saved copy of the Colab notebook, with its stored outputs, is in [`notebooks/sql5_kv_cache_colab_cpu.ipynb`](../../notebooks/sql5_kv_cache_colab_cpu.ipynb) (added 2026-12-19; another copy is kept with the run's evidence on Drive). It applied two Colab-only environment fixes and left the repo code unchanged: (1) Colab's Python has no `ensurepip`, so `python -m venv` creates an environment without pip; the notebook used `virtualenv` instead. (2) Colab has no `/sys/class/power_supply`, and psutil 7.1.3 then raises `FileNotFoundError` instead of returning None from `sensors_battery()`; a shim loaded only inside the notebook's environment returns None in that case, as on any machine without a battery, so the records' `ac_power` field is empty.
- **Memory measurement:** two different methods give two peaks. The experiment records its own process peak (`ru_maxrss`, the kernel's high-water mark for the process): 8,656 MiB (about 8.45 GiB), reached in session 1. The notebook's monitor sampled the RSS of the experiment's process tree every 2 seconds: peak 7.641 GiB in session 3 (7.24 GiB in the pilot; no monitor log survives for session 2). Sampling can miss short peaks, and the two figures come from different sessions, so they are not contradictory readings of one metric. The KV-cache sizes below are arithmetic from the model configuration, not measurements.
- **Earlier failed pilot:** a first pilot attempt (2026-12-07T16:16:47Z) stopped after 2 seconds because no merged model existed yet ("merged SFT model missing or incomplete") and wrote no records. The model was then merged and the pilot rerun as session 1.
- **Pilot included in the full run:** the 2-question pilot (4 generations) ran with the same configuration in the same run folder, and the full run resumed after it, so the pilot's generations are the first 4 of the 80 below. The first session listed is the pilot's, and the peak-memory figure covers the pilot too.

## Full run (40 questions)

| Measure | Cache on | Cache off |
|---|---:|---:|
| Generations | 40 | 40 |
| Median total time | 35.1 s | 458.6 s |
| Median time to first token | 14.3 s | 14.1 s |
| Median decode speed | 1.573 tok/s | 0.067 tok/s |
| Mean generated tokens | 31.8 | 31.8 |

- Slowdown without the cache (per question, total time): median **13.02×** (min 6.49×, max 31.53×) over 40 question pairs.
- Greedy outputs identical in both modes: **40 of 40**.
- Configuration-based FP32 cache size: 57,344 bytes/token, 16.2 MiB at the median sequence length of 297.0 tokens (arithmetic, not a memory measurement).
- Process peak RSS (whole process: FP32 weights + activations + cache): 8,656 MiB.

## Pilot (2 questions; indicative only; its 4 generations are part of the full run)

| Measure | Cache on | Cache off |
|---|---:|---:|
| Generations | 2 | 2 |
| Median total time | 20.3 s | 180.4 s |
| Median time to first token | 12.5 s | 13.0 s |
| Median decode speed | 1.582 tok/s | 0.075 tok/s |
| Mean generated tokens | 13.5 | 13.5 |

- Slowdown without the cache (per question, total time): median **8.79×** (min 7.52×, max 10.05×) over 2 question pairs.
- Greedy outputs identical in both modes: **2 of 2**.
- Configuration-based FP32 cache size: 57,344 bytes/token, 14.0 MiB at the median sequence length of 256.5 tokens (arithmetic, not a memory measurement).
- Process peak RSS (whole process: FP32 weights + activations + cache): 8,656 MiB.

## Interpretation

Time to first token is essentially unchanged between modes (14.3 s vs 14.1 s in the full run): it is the prompt pass, which the cache does not change. The difference is in decoding: with the cache each new token costs one token's forward pass; without it every step re-processes the whole sequence, so cost grows with sequence length. Greedy outputs are expected to be identical because the cache changes the computation, not the model; the identity check above tests that.

## Relationship to the GGUF results

The six GGUF variants (`benchmark.md`) were measured separately with llama.cpp (KV cache on by default) on the laptop. This experiment uses a different engine, precision and machine, so its numbers must not be compared with the GGUF table; only its with/without ratio and identity result answer P1-R21.

**Traceability:** P1-R21 — measured (this file).
