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
| Olist adaptation (SQL-7, Colab) | `notebooks/sql7_olist.ipynb`: `python -m text2sql.train.olist prepare --config configs/sql7_olist.yaml --root DRIVE --data DIR` · `merge\|train --work DIR` · `select` (data: `train.jsonl`/`val.jsonl` from analytics-copilot `copilot_eval synth-split`, pinned by SHA-256 in the config; upload wheel + `sql7_olist.yaml` + `requirements-sql3.txt` + `sql7_data/` to `MyDrive/text2sql/install/`) |
| SQL-5 setup (laptop CPU) | `python -m uv sync --locked --group sql5-cpu` (plain `uv sync` removes this group). Converter env: `python -m uv venv ROOT/sql5/envs/convert --python 3.12` then `python -m uv pip install --python ROOT/sql5/envs/convert/Scripts/python.exe --require-hashes -r tools/requirements-sql5-convert.txt` |
| SQL-5 RAM / power check | `python -m uv run python -m text2sql.bench ram` (run before every memory-heavy step) |
| SQL-5 GGUF build | `python -m uv run python -m text2sql.bench build --config configs/sql5_bench.yaml --out ROOT --step merge` · `--step convert --source base\|sft` · `--step quantize --source base\|sft --quant q8_0\|q4_k_m` (ROOT = artifact root outside the repo; merge needs 8 GB free) |
| SQL-5 GGUF benchmark | `python -m uv run python -m text2sql.generate run --config configs/sql5_gguf.yaml --spider-root ... --manifest data/manifest.json --baseline sft_q4_k_m --out ROOT [--subset-size 50]`, then `python -m text2sql.eval evaluate ... --run ROOT/sql5/<id>` |
| SQL-6 fetch release | `python -m uv run python -m text2sql.bench fetch --out ROOT` (default model's GGUF from `Manish1806/spider-text-to-sql` at its pinned commit, checked against the release `SHA256SUMS.txt` and recorded in `manifest.json`, plus the base tokenizer files; walkthrough in `REPRODUCE.md`) |
| SQL-5 Drive backup check | `python -m uv run python -m text2sql.bench verify --manifest ROOT/sql5/gguf/manifest.json --dir "G:/My Drive/text2sql/sql5"` |
| SQL-5 KV-cache experiment | `python -m uv run python -m text2sql.bench kv --config configs/sql5_bench.yaml --gen-config configs/sql5_gguf.yaml --spider-root ... --manifest data/manifest.json --out ROOT [--limit N]` (needs 9 GB free) |
| SQL-5 report | `python -m uv run python -m text2sql.bench report --runs ROOT/sql5/<id>... --reference base=DRIVE/sql3/base_zero_shot-0743a346eb --reference sft=DRIVE/sql3/sft_zero_shot-9b5596c524 --kv ROOT/sql5/kv/<hash> --out results/sql5` |
| API (SQL-5 step 2) | `T2S_ARTIFACT_ROOT=ROOT python -m uv run python -m text2sql.api [--port 8000]` (OpenAPI at `/docs`; config `configs/sql5_api.yaml`). Real-model test (opt-in, check RAM first): `T2S_RUN_GGUF_TEST=1 T2S_ARTIFACT_ROOT=ROOT python -m uv run pytest tests/unit/test_api.py::test_real_gguf_end_to_end -s` |
| UI (SQL-5 step 3, `web/`) | Setup `cd web && npm ci` · dev server `npm run dev` (port 5173, strict: the API's CORS allows only 5173) · tests `npm test` · one test `npx vitest run src/views/stage4.test.tsx -t "truncation"` · coverage `npm run coverage` · lint `npm run lint` · types `npm run typecheck` · build `npm run build` · live test (opt-in, real API + GGUF, check RAM first) `T2S_E2E_LIVE=1 T2S_ARTIFACT_ROOT=ROOT npm run e2e:live` (screenshots to `T2S_E2E_EVIDENCE_DIR`, default `web/e2e-evidence/`). The Metrics page imports `results/sql3` and `results/sql4` at build time, so a Docker build of the UI needs `results/` in its context |
| Docker (SQL-5 step 4) | `T2S_HOST_ARTIFACT_DIR=ROOT docker compose up -d --build` · `docker compose ps` · `docker compose down` (never `-v`) · needs ~5 GB free RAM before Docker starts; mounts are read-only, ports bind to 127.0.0.1 (see `compose.yaml`, `.env.example`) |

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
