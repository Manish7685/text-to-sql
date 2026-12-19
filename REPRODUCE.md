# Reproduce: from a clean clone to a correct answer from the published model

This walks from an empty folder to the released model answering a Spider question through the API,
on a laptop CPU. It uses only published artifacts: the code in this repository, the model on Hugging
Face and the official Spider zip. Nothing is retrained.

**Tested** on 2026-12-09 on Windows 11 (Intel Core Ultra 5 125H, 15.4 GiB RAM, no GPU) in
PowerShell; the outputs and timings below are from that run. **Windows only as written:** the
local serving group installs `llama-cpp-python` on Windows only (see the Docker note at the end).

To reproduce the trained results themselves (training on Colab, evaluation, benchmark), see
[`DEVELOPMENT.md`](DEVELOPMENT.md) and design §11–§14; this file covers inference.

## 0. Prerequisites

- Python launcher with `uv` (`python -m pip install uv`), Git, about 4 GB of disk.
- **About 3 GB of free RAM** while the model runs; the API refuses to load it below 2.5 GiB free.
- A Hugging Face account with access to `Manish1806/spider-text-to-sql`. The repository is
  **private until the SQL-6 release**; after that, no login is needed.

## 1. Clone and install

```powershell
git clone https://github.com/Manish7685/Text-To-SQL.git
cd text-to-sql
python -m uv sync --locked --group sql5-cpu
```

`sql5-cpu` adds `llama-cpp-python`, `transformers` (tokenizer) and `huggingface_hub` to the base
install. Test run: clone 8 s, install 20 s (with a warm `uv` cache; a first install downloads more).

## 2. Spider data

Download the official Spider 1.0 zip from the Google Drive link on
<https://yale-lily.github.io/spider> and save it as `data\raw\spider_data.zip` (206 MB). Then check
its hash and extract it:

```powershell
python -m uv run python -m text2sql.data extract --config configs/data.yaml --raw data/raw --work data/raw
```

The command refuses the zip unless its SHA-256 matches `zip_sha256` in `configs/data.yaml`.
Test run: 17 s.

## 3. Fetch the published model

```powershell
python -m uv run hf auth login        # only while the model repository is private
python -m uv run python -m text2sql.bench fetch --out ..\t2s-artifacts
```

This downloads the default model's GGUF (`sft_q4_k_m`, 0.92 GiB) from the release's pinned upload
commit, refuses it unless it matches the release's `SHA256SUMS.txt`, records it in
`..\t2s-artifacts\sql5\gguf\manifest.json`, and downloads the base model's four tokenizer files (no
weights) from `Qwen/Qwen2.5-Coder-1.5B-Instruct` at the revision used for training. Running it again
skips verified files. Test run: 18 min, limited by the connection (about 1 MB/s); it printed:

```json
{
  "gguf": "sql5/gguf/sft-q4_k_m.gguf",
  "sha256": "1364f3d37347c3a91602d530ac0191ba53e373839fa9a4d2fa76553c9a704f63",
  "status": "downloaded and recorded",
  "release": "Manish1806/spider-text-to-sql@158d78f9403536da9bf2bb75d79768881c9568c4",
  "tokenizer": "sql5/hf/Qwen2.5-Coder-1.5B-Instruct (Qwen/Qwen2.5-Coder-1.5B-Instruct@2e1fd397ee46e1388853d2af2c993145b0f1098a)"
}
```

## 4. Start the API

```powershell
$env:T2S_ARTIFACT_ROOT = "..\t2s-artifacts"
python -m uv run python -m text2sql.api --port 8000
```

Leave it running and use a second PowerShell window, in the same folder, for the next step.

## 5. Ask a question

```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/ready
$q = @{ question = "How many singers do we have?"; db_id = "concert_singer" } | ConvertTo-Json
$r = Invoke-RestMethod http://127.0.0.1:8000/v1/generate -Method Post -ContentType application/json -Body $q
$r.sql
$e = @{ sql = $r.sql; db_id = "concert_singer" } | ConvertTo-Json
(Invoke-RestMethod http://127.0.0.1:8000/v1/execute -Method Post -ContentType application/json -Body $e).rows
```

**Expected** (recorded in the test run):

- `/v1/ready`: `ready : True`, `default_model : sft_q4_k_m`, `default_model_available : True`,
  `databases : 20`.
- `$r.sql`: `SELECT count(*) FROM singer`. This is exactly Spider's gold query for this question.
- the rows: `6`, the correct answer.
- Timing in the test run: the first request took 26.1 s in total, of which 23.8 s loaded the model
  (`$r.timing.load_ms`) and 2.2 s generated the SQL (`$r.timing.latency_ms`); executing the SQL took
  0.14 s. A second question on the loaded model took 3.0 s.

The first question loads the model, so it takes longer than later ones. Stop the API with Ctrl+C.

## Optional: the UI

With the API running: `cd web`, `npm ci`, `npm run dev`, then open <http://localhost:5173>
(Node 24). See README §15.

## Docker

The Docker stack in README §15 is **not** a drop-in for this file yet: `compose.yaml` also mounts
the two `sft_q4_k_m` benchmark-run folders (for the Metrics page), which the fetch in step 3 does not
create, so Compose refuses to start with only the fetched files. It needs the full SQL-5 artifact
root. This route was not part of the test above.
