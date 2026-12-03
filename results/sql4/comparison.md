# SQL-4 base / SFT / GRPO comparison (test split)

ex_single_db = official single-database execution match on the original Spider databases (not Test Suite Accuracy); em = official exact-set match.
Evaluator `value_placeholder`: True.
All rates in %.

## Full split

| Run | Model | n | EX | EX 95% CI | EM | valid | exec ok | empty | no SQL | gen fail | EX easy | EX medium | EX hard | EX extra |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_zero_shot-0743a346eb | Qwen/Qwen2.5-Coder-1.5B-Instruct | 1034 | 63.5 | 54.9-72.6 | 36.2 | 99.5 | 82.2 | 8.7 | 0.5 | 0.0 | 83.5 | 65.2 | 50.0 | 43.4 |
| base_few_shot-ee49648c0b | Qwen/Qwen2.5-Coder-1.5B-Instruct | 1034 | 64.9 | 57.0-73.4 | 50.9 | 99.5 | 84.0 | 7.2 | 0.5 | 0.0 | 83.1 | 68.8 | 55.2 | 37.4 |
| sft_zero_shot-9b5596c524 | Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA checkpoint-816 | 1034 | 74.1 | 65.9-83.2 | 68.8 | 100.0 | 91.9 | 7.6 | 0.0 | 0.0 | 91.1 | 78.2 | 66.1 | 45.8 |
| grpo_zero_shot-bd85d0ad82 | Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA SFT checkpoint-816 + GRPO checkpoint-200 | 1034 | 74.6 | 66.5-83.4 | 69.3 | 99.9 | 92.8 | 7.9 | 0.0 | 0.0 | 90.7 | 79.6 | 64.4 | 47.6 |

### Paired comparisons on the full split (EX)

| A | B | EX(B) - EX(A) | 95% CI | only A | only B | McNemar p | Holm |
|---|---|---|---|---|---|---|---|
| base_zero_shot-0743a346eb | base_few_shot-ee49648c0b | 1.4 | -1.8 to 4.6 | 84 | 98 | 0.3353 | n.s. |
| base_zero_shot-0743a346eb | sft_zero_shot-9b5596c524 | 10.5 | 6.9 to 14.7 | 56 | 165 | 0.0000 | significant |
| base_zero_shot-0743a346eb | grpo_zero_shot-bd85d0ad82 | 11.0 | 7.6 to 14.9 | 50 | 164 | 0.0000 | significant |
| base_few_shot-ee49648c0b | sft_zero_shot-9b5596c524 | 9.2 | 6.0 to 12.1 | 58 | 153 | 0.0000 | significant |
| base_few_shot-ee49648c0b | grpo_zero_shot-bd85d0ad82 | 9.7 | 6.8 to 12.4 | 62 | 162 | 0.0000 | significant |
| sft_zero_shot-9b5596c524 | grpo_zero_shot-bd85d0ad82 | 0.5 | -0.2 to 1.2 | 19 | 24 | 0.5424 | n.s. |

## Shared subset: seeded difficulty-stratified subset of 200 questions (NOT the full Spider dev benchmark)

| Run | Model | n | EX | EX 95% CI | EM | valid | exec ok | empty | no SQL | gen fail | EX easy | EX medium | EX hard | EX extra |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_zero_shot-0743a346eb | Qwen/Qwen2.5-Coder-1.5B-Instruct | 200 | 67.0 | 55.5-79.3 | 42.0 | 100.0 | 84.0 | 7.0 | 0.0 | 0.0 | 75.0 | 76.7 | 58.8 | 37.5 |
| base_few_shot-ee49648c0b | Qwen/Qwen2.5-Coder-1.5B-Instruct | 200 | 63.5 | 51.2-77.0 | 52.5 | 100.0 | 87.0 | 8.5 | 0.0 | 0.0 | 70.8 | 72.1 | 58.8 | 34.4 |
| sft_zero_shot-9b5596c524 | Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA checkpoint-816 | 200 | 76.0 | 67.0-85.8 | 72.0 | 100.0 | 95.5 | 7.5 | 0.0 | 0.0 | 89.6 | 81.4 | 73.5 | 43.8 |
| grpo_zero_shot-bd85d0ad82 | Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA SFT checkpoint-816 + GRPO checkpoint-200 | 200 | 73.5 | 65.2-83.1 | 68.5 | 100.0 | 94.5 | 9.0 | 0.0 | 0.0 | 87.5 | 80.2 | 70.6 | 37.5 |
| groq_qwen27b_few_shot-bee4e73a84 | qwen/qwen3.8-27b | 200 | 82.0 | 75.7-89.1 | 68.0 | 100.0 | 100.0 | 6.5 | 0.0 | 0.0 | 87.5 | 83.7 | 91.2 | 59.4 |
| gemini_pool_few_shot-a267a38106 | gemini_pool[gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash] | 200 | 82.5 | 75.9-89.5 | 78.0 | 99.0 | 99.0 | 7.5 | 0.0 | 1.0 | 85.4 | 86.1 | 88.2 | 62.5 |

**gemini_pool_few_shot-a267a38106 is a MIXED-MODEL pool** (answered by gemini-3.1-flash-lite: 178, gemini-3.5-flash-lite: 20).

### Paired comparisons on the subset (EX)

| A | B | EX(B) - EX(A) | 95% CI | only A | only B | McNemar p | Holm |
|---|---|---|---|---|---|---|---|
| base_zero_shot-0743a346eb | base_few_shot-ee49648c0b | -3.5 | -6.9 to 0.0 | 17 | 10 | 0.2478 | n.s. |
| base_zero_shot-0743a346eb | sft_zero_shot-9b5596c524 | 9.0 | 4.1 to 13.9 | 6 | 24 | 0.0014 | significant |
| base_zero_shot-0743a346eb | grpo_zero_shot-bd85d0ad82 | 6.5 | 1.4 to 11.8 | 9 | 22 | 0.0294 | n.s. |
| base_zero_shot-0743a346eb | groq_qwen27b_few_shot-bee4e73a84 | 15.0 | 7.1 to 23.8 | 7 | 37 | 0.0000 | significant |
| base_zero_shot-0743a346eb | gemini_pool_few_shot-a267a38106 | 15.5 | 6.8 to 24.5 | 8 | 39 | 0.0000 | significant |
| base_few_shot-ee49648c0b | sft_zero_shot-9b5596c524 | 12.5 | 6.2 to 18.4 | 7 | 32 | 0.0001 | significant |
| base_few_shot-ee49648c0b | grpo_zero_shot-bd85d0ad82 | 10.0 | 3.1 to 16.4 | 9 | 29 | 0.0017 | significant |
| base_few_shot-ee49648c0b | groq_qwen27b_few_shot-bee4e73a84 | 18.5 | 9.9 to 27.7 | 2 | 39 | 0.0000 | significant |
| base_few_shot-ee49648c0b | gemini_pool_few_shot-a267a38106 | 19.0 | 10.6 to 27.9 | 6 | 44 | 0.0000 | significant |
| sft_zero_shot-9b5596c524 | grpo_zero_shot-bd85d0ad82 | -2.5 | -4.8 to -0.5 | 6 | 1 | 0.1250 | n.s. |
| sft_zero_shot-9b5596c524 | groq_qwen27b_few_shot-bee4e73a84 | 6.0 | 0.0 to 12.2 | 11 | 23 | 0.0576 | n.s. |
| sft_zero_shot-9b5596c524 | gemini_pool_few_shot-a267a38106 | 6.5 | 0.0 to 12.7 | 10 | 23 | 0.0351 | n.s. |
| grpo_zero_shot-bd85d0ad82 | groq_qwen27b_few_shot-bee4e73a84 | 8.5 | 2.3 to 14.3 | 10 | 27 | 0.0076 | n.s. |
| grpo_zero_shot-bd85d0ad82 | gemini_pool_few_shot-a267a38106 | 9.0 | 2.2 to 15.0 | 9 | 27 | 0.0039 | significant |
| groq_qwen27b_few_shot-bee4e73a84 | gemini_pool_few_shot-a267a38106 | 0.5 | -3.6 to 4.2 | 11 | 12 | 1.0000 | n.s. |
