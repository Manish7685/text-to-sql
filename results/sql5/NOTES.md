# SQL-5 benchmark — interpretation notes

These notes interpret the tables in `benchmark.md` / `benchmark.json` (six GGUF variants, llama.cpp on the laptop CPU, 1,034 Spider test questions). They add no new measurements.

## 1. Peak RAM vs GGUF file size

GGUF file size and measured peak process RSS are different quantities. The measured peak RSS was:

| Variant | GGUF file (MiB) | Peak RSS (GiB) |
|---|---:|---:|
| Base F16 | 2950 | 3.50 |
| Base Q8_0 | 1570 | 2.18 |
| Base Q4_K_M | 940 | 2.15 |
| SFT F16 | 2950 | 3.49 |
| SFT Q8_0 | 1570 | 2.18 |
| SFT Q4_K_M | 940 | 2.14 |

Peak RSS was not proportional to file size in these measurements: the Q4_K_M files are much smaller than the Q8_0 files, but their measured peak RSS is nearly the same. Q4_K_M is therefore not claimed to give a meaningful measured RAM reduction over Q8_0; its smaller file is not evidence of lower runtime memory use. The cause of these figures has not been investigated.

## 2. Base vs SFT significance evidence

SQL-5's paired tests cover only the engine change (Hugging Face fp16 vs GGUF F16) and quantization (F16 vs Q8_0, F16 vs Q4_K_M). The base-vs-SFT differences in `benchmark.md` are descriptive; SQL-5 did not rerun a base-vs-SFT significance test.

The significance evidence comes from SQL-3, `results/sql3/comparison.md` (same 1,034 test questions, Hugging Face fp16, zero-shot): SFT vs base **+10.5 percentage points EX**, 95% CI 6.9–14.7, McNemar p < 0.0001, significant after Holm correction.

## 3. F16 decoding speed

F16 decoded more slowly than the quantized variants in these runs (median decode speed, all runs on mains power):

- Base F16: 7.8 tokens/s
- SFT F16: 8.7 tokens/s
- Quantized variants: 14.8–17.9 tokens/s

The cause of this difference has not been established.

## 4. Q4_K_M paired significance

SFT F16 vs SFT Q4_K_M: EX difference −1.9 points, raw McNemar p = 0.0169, **not statistically significant after Holm correction** across the six paired comparisons. The raw p-value alone is not reported as a significant result. No F16 vs Q8_0 or F16 vs Q4_K_M comparison is significant after Holm correction.

## 5. Scope and limitations

- These notes interpret the completed SQL-5 GGUF benchmark only.
- The KV-cache experiment (P1-R21) was measured separately on a Colab CPU runtime; see `KV_CACHE.md` (`KV_CACHE_DEFERRED.md` is the superseded record of the earlier deferral).
- The KV-cache results and size estimates (Hugging Face FP32, Colab CPU) must not be mixed with the GGUF llama.cpp measurements here.
- Hugging Face reference rows ran on a Colab T4 in batches; their speed is not comparable and they are not GGUF results.
