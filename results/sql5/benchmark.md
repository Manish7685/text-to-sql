# SQL-5 GGUF benchmark (test split, n = 1034)

Hardware: Intel(R) Core(TM) Ultra 5 125H, 14 cores / 18 threads, 15.43 GiB RAM, no GPU; Windows-11-10.0.26200-SP0; llama-cpp-python 0.3.36.

EX = official single-database execution match; rates over all questions; latency = wall time per question on the laptop CPU, one prompt at a time.
Rates in %.

| System | File MiB | EX | EX 95% CI | EM | valid SQL | exec error | timeout | no SQL | gen error | TTFT median ms | latency median s | latency p90 s | decode tok/s | prompt tok/s | peak RSS GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base GGUF F16 | 2950 | 63.5 | 54.9-72.6 | 36.1 | 99.5 | 17.4 | 0.0 | 0.5 | 0.0 | 7193 | 12.10 | 21.97 | 7.8 | 34.1 | 3.50 |
| base GGUF Q8_0 | 1570 | 63.1 | 53.6-73.0 | 36.9 | 99.7 | 18.1 | 0.0 | 0.3 | 0.0 | 7301 | 9.82 | 18.46 | 14.8 | 33.0 | 2.18 |
| base GGUF Q4_K_M | 940 | 62.0 | 52.5-71.9 | 33.8 | 100.0 | 18.2 | 0.0 | 0.0 | 0.0 | 3517 | 5.79 | 9.80 | 17.9 | 69.7 | 2.15 |
| sft GGUF F16 | 2950 | 74.0 | 65.6-83.2 | 68.7 | 100.0 | 8.0 | 0.0 | 0.0 | 0.0 | 6442 | 9.96 | 19.06 | 8.7 | 38.3 | 3.49 |
| sft GGUF Q8_0 | 1570 | 73.9 | 65.5-83.3 | 68.7 | 100.0 | 8.1 | 0.0 | 0.0 | 0.0 | 6835 | 8.84 | 16.66 | 15.8 | 35.7 | 2.18 |
| sft GGUF Q4_K_M | 940 | 72.0 | 63.5-81.6 | 66.6 | 100.0 | 9.0 | 0.0 | 0.0 | 0.0 | 3538 | 5.30 | 10.33 | 17.9 | 69.5 | 2.14 |
| base HF fp16 (Colab T4) | - | 63.5 | 54.9-72.6 | 36.2 | 99.5 | 17.3 | 0.0 | 0.5 | 0.0 | - | - | - | - | - | - |
| sft HF fp16 (Colab T4) | - | 74.1 | 65.9-83.2 | 68.8 | 100.0 | 8.1 | 0.0 | 0.0 | 0.0 | - | - | - | - | - | - |

HF fp16 references ran on a Colab T4 in batches of 8: speed not comparable.

## Paired comparisons (EX, same questions)

| Kind | A | B | EX(B) - EX(A) | 95% CI | only A | only B | McNemar p | Holm | identical output | identical SQL |
|---|---|---|---|---|---|---|---|---|---|---|
| engine | base HF fp16 (Colab T4) | base GGUF F16 | 0.0 | 0.0 to 0.0 | 0 | 0 | 1.0000 | n.s. | 1022/1034 | 1020/1034 |
| quantization | base GGUF F16 | base GGUF Q8_0 | -0.5 | -1.5 to 0.9 | 13 | 8 | 0.3833 | n.s. | 951/1034 | 958/1034 |
| quantization | base GGUF F16 | base GGUF Q4_K_M | -1.5 | -3.3 to 0.6 | 51 | 35 | 0.1052 | n.s. | 604/1034 | 650/1034 |
| engine | sft HF fp16 (Colab T4) | sft GGUF F16 | -0.1 | -0.3 to 0.0 | 1 | 0 | 1.0000 | n.s. | 1028/1034 | 1028/1034 |
| quantization | sft GGUF F16 | sft GGUF Q8_0 | -0.1 | -0.4 to 0.2 | 3 | 2 | 1.0000 | n.s. | 976/1034 | 976/1034 |
| quantization | sft GGUF F16 | sft GGUF Q4_K_M | -1.9 | -3.8 to 0.0 | 42 | 22 | 0.0169 | n.s. | 705/1034 | 705/1034 |

## Run checks

- base GGUF F16: 1034 timed; stops {'eos': 1030, 'max_new_tokens': 4}; GGUF tokenizer matched the HF prompt IDs on 1034/1034; other special tokens generated 0; sessions 1; on mains power throughout: True; generation 3.85 h.
- base GGUF Q8_0: 1034 timed; stops {'eos': 1031, 'max_new_tokens': 3}; GGUF tokenizer matched the HF prompt IDs on 1034/1034; other special tokens generated 0; sessions 1; on mains power throughout: True; generation 3.188 h.
- base GGUF Q4_K_M: 1034 timed; stops {'eos': 1034}; GGUF tokenizer matched the HF prompt IDs on 1034/1034; other special tokens generated 0; sessions 3; on mains power throughout: True; generation 1.776 h.
- sft GGUF F16: 1034 timed; stops {'eos': 1034}; GGUF tokenizer matched the HF prompt IDs on 1034/1034; other special tokens generated 0; sessions 1; on mains power throughout: True; generation 3.262 h.
- sft GGUF Q8_0: 1034 timed; stops {'eos': 1034}; GGUF tokenizer matched the HF prompt IDs on 1034/1034; other special tokens generated 0; sessions 1; on mains power throughout: True; generation 2.881 h.
- sft GGUF Q4_K_M: 1034 timed; stops {'eos': 1034}; GGUF tokenizer matched the HF prompt IDs on 1034/1034; other special tokens generated 0; sessions 2; on mains power throughout: True; generation 1.749 h.
