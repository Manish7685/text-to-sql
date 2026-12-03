# SQL-4 GRPO checkpoint selection (val split)

Rule: highest val ex_single_db (value_placeholder off); ties -> earlier step. Selected: **checkpoint-200**.

| Checkpoint | n | EX | EX 95% CI | EM |
|---|---|---|---|---|
| checkpoint-100 | 483 | 66.7 | 56.7-79.4 | 60.9 |
| checkpoint-200 (selected) | 483 | 68.1 | 58.4-81.2 | 60.9 |
| checkpoint-300 | 483 | 66.9 | 56.7-80.0 | 60.7 |
| SFT (reference) | 483 | 66.5 | 57.0-78.7 | 60.9 |

Val is used only for this choice; the test split is evaluated once, on the selected
checkpoint. Scores use `value_placeholder` off (the approved selection setting), so they
are not comparable with the official-setting test numbers.
