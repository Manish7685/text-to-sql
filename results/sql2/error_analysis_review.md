# SQL-2 error analysis: how the taxonomy was validated

The labels in `error_analysis.md` / `error_analysis.json` come from deterministic rules
(`text2sql.eval.taxonomy`). They were checked by hand against gold SQL in four rounds
(2026-11-28); each round fixed the rule problems it found, and the final round was blind.

| Round | Sample | Finding | Fix |
|---|---|---|---|
| 1 | 14 seeded few-shot failures | every label described a real difference; 1 missing label (a dropped WHERE condition in a prediction the official parser cannot read) | WHERE condition count added |
| 2 | the 24 zero-shot failures labelled `other` | they had real causes the coarse checks missed: wrong-case literals (`'Haiti'` vs `'haiti'`), a wrong WHERE column, extra SELECT columns, a different GROUP BY column | literal, column-set, SELECT-width and GROUP BY comparisons added |
| 3 | 8 seeded zero-shot + 8 few-shot failures | Spider gold writes strings in double quotes (`= "English"`); sqlglot read them as columns, creating false `column_selection` / `values_or_literals`. Join-key columns were counted as wrong columns. A missing condition fired three labels | double quotes treated as strings (as SQLite and the official evaluator do); join keys excluded; `column_selection` / `values_or_literals` now need a column / literal the gold does not use |
| 4 (blind) | 16 unseen failures, 4 per run | all labels correspond to real differences; 2 borderline (`dev-0346`: a column used only in the gold's join key; `dev-0175`: GROUP BY compared only at the top level), 1 incomplete (`dev-0635`: a negation slip labelled only `nested_or_set`) | GROUP BY now compared across all SELECT branches |

Result: every failure in all four runs has at least one rule-based label (`other` = 0).

## Known limitations

- Labels describe *differences from the gold query*, not proofs of a semantic error: a
  prediction can differ structurally and still be a reasonable reading of the question.
- Some Spider gold queries are themselves questionable (e.g. `dev-0066` returns an `age` column the
  question does not ask for; `dev-0897` excludes only one direction of friendship). Those cases
  are still counted as failures of the prediction, as every Spider evaluation does.
- Labels overlap by design (multi-label); shares of failures add up to more than 100%.
- `wrong_database` is structurally 0 in this protocol (the database is part of the input).

## Few-shot demonstration leakage

Predictions that use an identifier which exists only in the demonstrations' schemas, not in the
question's database: Qwen-1.5B few-shot **2 / 1,034** (`dev-0703`, `dev-0771`, both copying
`date_formed` from the first demonstration, both wrong); zero-shot, Groq and the Gemini pool **0**.
