# CLAUDE.md (text-to-sql)

Project SQL of the portfolio (roadmap PDF P1). Design: `docs/design/SQL-1_design.md` (the only
design doc). Status lives in the workspace `EXECUTION_TRACKER.md`, one level up (untracked).

## Commands (Windows: `uv` is not on PATH, use `python -m uv`)

| Task | Command |
|---|---|
| Setup | `python -m uv sync --locked` |
| Lint / format | `python -m uv run ruff check .` · `python -m uv run ruff format .` |
| Types | `python -m uv run mypy` |
| All tests + coverage | `python -m uv run pytest --cov` |
| One test | `python -m uv run pytest tests/unit/test_executor.py::test_row_cap_truncates` |
| Smoke only | `python -m uv run pytest -m smoke` |
| Pre-commit | `python -m uv run pre-commit run --all-files` |
| Colab wheel | `python -m uv build` → upload `dist/*.whl` + `configs/spike.yaml` to `MyDrive/text2sql/install/` |
| Spike (Colab) | `notebooks/sql1_setup_and_spike.ipynb` (`python -m text2sql.spike.runner all|resume1|resume2|decide`) |
| Spider data | `python -m text2sql.data download|extract|prepare --config configs/data.yaml --raw data/raw --work DIR --out DIR` |
| Gold check | `python -m text2sql.eval gold-check --spider-root DIR/spider_data --manifest data/manifest.json --split test` |
| Generate (Colab) | `python -m text2sql.generate limits|shots|preflight|run --config configs/sql2_baselines.yaml --spider-root ... --manifest data/manifest.json --baseline NAME --out DRIVE` |
| Score / compare | `python -m text2sql.eval evaluate --spider-root ... --manifest ... --run RUN_DIR` · `python -m text2sql.eval compare --runs RUN_DIR... --out results/sql2` |
| Error analysis | `python -m text2sql.eval errors --spider-root ... --manifest data/manifest.json --runs RUN_DIR... --out results/sql2` (needs scored runs) |
| SQL-2 notebook | `notebooks/sql2_baselines.ipynb` (upload wheel + `configs/*.yaml` + `data/manifest.json` + `notebooks/requirements-sql2.txt` to `MyDrive/text2sql/install/`) |
| SFT (Colab) | `notebooks/sql3_sft.ipynb`: `python -m text2sql.train.sft prepare|train --config configs/sql3_sft.yaml --root DRIVE [--interrupt-at-step 350]` (upload wheel 0.3.x + `configs/sql3_*.yaml` + `data.yaml` + `manifest.json` + `notebooks/requirements-sql3.txt` to `MyDrive/text2sql/install/`) |
| SFT eval (Colab) | `python -m text2sql.generate run --config configs/sql3_eval.yaml ... --baseline sft_zero_shot --split val|test --adapter sql3/<hash>/checkpoints/checkpoint-N` |
| SFT selection | `python -m text2sql.train report --stage DRIVE/sql3/<hash> --val-runs RUN... --base-val RUN --out results/sql3` |
| GRPO (Colab) | `notebooks/sql4_grpo.ipynb`: `python -m text2sql.train.grpo merge\|rollout\|smoke\|train --config configs/sql4_grpo.yaml --root DRIVE --work DIR --spider-root ... --manifest ...` |
| GRPO report / audit | `python -m text2sql.train report --stage DRIVE/sql4/<hash> --val-runs RUN... --base-val SFT_RUN --out results/sql4` · `python -m text2sql.train audit --stage ... --spider-root ... --manifest ... --out results/sql4` |
| Ablation | `python -m text2sql.eval ablation --runs RUN... --out results/sql4` |
| API / UI | added at SQL-5 |

## Rules specific to this repo

- The laptop has no CUDA: GPU code (`src/text2sql/spike/runner.py`, later training) runs only in
  Colab, excluded from coverage; its evidence is result JSON committed under `results/`.
- Every stage writes to `<root>/<stage>/<config_hash>/` and skips itself when `DONE.json` exists.
- `text2sql.sql.executor` is security-critical: any change needs the hostile-input tests to pass.
- Never log or commit `T2S_GEMINI_API_KEY`; `Settings.gemini_api_key` is a `SecretStr`.
- Free APIs only, zero spend: limits verified from official docs/consoles live in
  `configs/sql2_baselines.yaml` and `docs/sql2_free_api_providers.md`; never raise an
  application limit above them, never use API outputs as training data.
- `src/text2sql/eval/spider_official/` is vendored upstream code: keep it byte-identical.
- Commits use the repo-local no-reply identity, no co-author trailers. Ask before pushing.
