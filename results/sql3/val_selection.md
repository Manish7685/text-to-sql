# SQL-3 checkpoint selection (val split)

Rule: highest val ex_single_db (value_placeholder off); ties -> earlier step. Selected: **checkpoint-816**.

| Checkpoint | n | EX | EX 95% CI | EM |
|---|---|---|---|---|
| checkpoint-204 | 483 | 60.5 | 51.4-72.6 | 53.0 |
| checkpoint-408 | 483 | 59.0 | 50.2-72.0 | 54.2 |
| checkpoint-612 | 483 | 64.0 | 54.6-76.3 | 58.4 |
| checkpoint-816 (selected) | 483 | 66.5 | 57.0-78.7 | 60.9 |
| base model, zero-shot (reference) | 483 | 52.2 | 44.1-61.7 | 28.4 |

Val is used only for this choice; the test split is evaluated once, on the selected
checkpoint. Scores use `value_placeholder` off (the approved selection setting), so they
are not comparable with the official-setting test numbers.
