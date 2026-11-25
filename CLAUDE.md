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
| Eval / API / UI | added at SQL-2 / SQL-5 |

## Rules specific to this repo

- The laptop has no CUDA: GPU code (`src/text2sql/spike/runner.py`, later training) runs only in
  Colab, excluded from coverage; its evidence is result JSON committed under `results/`.
- Every stage writes to `<root>/<stage>/<config_hash>/` and skips itself when `DONE.json` exists.
- `text2sql.sql.executor` is security-critical: any change needs the hostile-input tests to pass.
- Never log or commit `T2S_GEMINI_API_KEY`; `Settings.gemini_api_key` is a `SecretStr`.
- Commits use the repo-local no-reply identity, no co-author trailers. Ask before pushing.
