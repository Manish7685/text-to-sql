# Schema-linking ablation (test split)

`tables` and `columns` are ORACLE linkings built from the gold SQL: upper bounds, not usable systems. `samples` (3 rows per table) uses only database content available at inference. A difference counts as established only when BOTH the database-clustered 95% CI excludes 0 and Holm-corrected McNemar rejects: McNemar treats questions as independent, while questions of one database are correlated, which the clustered CI accounts for.
Evaluator `value_placeholder`: True. All rates in %.

| Model | Schema prompt | n | EX | EM | exec errors | EX vs full | 95% CI | only full | only variant | McNemar p | Holm | CI excludes 0 | established |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-Coder-1.5B-Instruct | full | 1034 | 63.5 | 36.2 | 17.3 | - | - | - | - | - | - | - | - |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | tables | 1034 | 71.4 | 42.8 | 9.0 | +7.8 | 5.2 to 10.2 | 39 | 120 | 8.66e-11 | significant | yes | yes |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | columns | 1034 | 74.9 | 45.7 | 6.6 | +11.3 | 6.9 to 15.5 | 46 | 163 | 1.54e-16 | significant | yes | yes |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | samples | 1034 | 66.2 | 40.2 | 14.9 | +2.6 | -0.5 to 5.7 | 41 | 68 | 0.0124 | significant | no | no |
| Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA checkpoint-816 | full | 1034 | 74.1 | 68.8 | 8.1 | - | - | - | - | - | - | - | - |
| Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA checkpoint-816 | tables | 1034 | 76.8 | 73.6 | 6.8 | +2.7 | -1.2 to 5.8 | 34 | 62 | 0.00557 | significant | no | no |
| Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA checkpoint-816 | columns | 1034 | 78.8 | 76.3 | 6.1 | +4.7 | 0.5 to 8.3 | 41 | 90 | 2.23e-05 | significant | yes | yes |
| Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA checkpoint-816 | samples | 1034 | 76.2 | 67.5 | 7.4 | +2.1 | 0.1 to 4.6 | 27 | 49 | 0.0154 | significant | yes | yes |
| Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA SFT checkpoint-816 + GRPO checkpoint-200 | full | 1034 | 74.6 | 69.3 | 7.1 | - | - | - | - | - | - | - | - |
| Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA SFT checkpoint-816 + GRPO checkpoint-200 | tables | 1034 | 77.5 | 74.6 | 6.9 | +2.9 | -0.9 to 6.1 | 38 | 68 | 0.00462 | significant | no | no |
| Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA SFT checkpoint-816 + GRPO checkpoint-200 | columns | 1034 | 79.6 | 78.2 | 5.1 | +5.0 | 1.5 to 8.1 | 42 | 94 | 9.67e-06 | significant | yes | yes |
| Qwen/Qwen2.5-Coder-1.5B-Instruct + LoRA SFT checkpoint-816 + GRPO checkpoint-200 | samples | 1034 | 77.5 | 69.3 | 6.2 | +2.9 | 1.0 to 5.0 | 27 | 57 | 0.0014 | significant | yes | yes |
