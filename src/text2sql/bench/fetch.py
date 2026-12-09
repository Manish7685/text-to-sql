"""Fetch the published model into an artifact root so the API can serve it (SQL-6 step 5).

    python -m text2sql.bench fetch --out ROOT [--repo Manish1806/spider-text-to-sql]

Puts three things where ``configs/sql5_gguf.yaml`` expects them for the default model
(``sft_q4_k_m``, owner decision D1):

1. the GGUF from the release repository, at its pinned upload commit, checked against the
   release's own ``SHA256SUMS.txt`` before anything is recorded;
2. the base model's tokenizer files only (no weights) from Qwen at the revision used for training
   and evaluation (the GGUF carries the weights; the tokenizer supplies the chat template);
3. a ``manifest.json`` entry with the GGUF's SHA-256, which the API's loader checks before loading.

Nothing is recorded if a hash does not match. A second call skips files that are already in place
and verified. Downloads use the caller's own Hugging Face login while the release is private.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from text2sql.bench import gguf
from text2sql.config import LlamaCppEngine
from text2sql.generate.llamacpp import sha256_file

RELEASE_REPO = "Manish1806/spider-text-to-sql"
# Upload commit of the SQL-6 step 2 release (design §15.3): the files the results describe.
RELEASE_REVISION = "158d78f9403536da9bf2bb75d79768881c9568c4"
RELEASE_SUMS = "SHA256SUMS.txt"
RELEASE_GGUF_DIR = "gguf"
BASE_REPO = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# (repo_id, filename, revision, local_dir) -> path of the downloaded file
Downloader = Callable[[str, str, str, Path], Path]


def hf_download(repo_id: str, filename: str, revision: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, filename, revision=revision, local_dir=local_dir))


def parse_sums(text: str) -> dict[str, str]:
    """``<sha256>  <path>`` lines (``sha256sum`` format) -> {path: sha256}."""
    sums: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, _, name = line.strip().partition(" ")
        name = name.strip().lstrip("*")
        if len(digest) != 64 or not name:
            raise ValueError(f"{RELEASE_SUMS}: malformed line {line!r}")
        sums[name] = digest.lower()
    return sums


def fetch_release(
    root: Path,
    engine: LlamaCppEngine,
    *,
    repo: str = RELEASE_REPO,
    revision: str = RELEASE_REVISION,
    download: Downloader = hf_download,
) -> dict[str, str]:
    """Download, verify and record the release GGUF and the base tokenizer under ``root``."""
    if engine.revision is None:
        raise ValueError(f"{engine.gguf}: no pinned base-model revision for the tokenizer")
    target = root / engine.gguf
    staging = root / "sql5" / "downloads" / repo.replace("/", "__")
    sums = parse_sums(download(repo, RELEASE_SUMS, revision, staging).read_text(encoding="utf-8"))
    repo_file = f"{RELEASE_GGUF_DIR}/{target.name}"
    if repo_file not in sums:
        raise ValueError(f"{repo}@{revision}: {RELEASE_SUMS} has no entry for {repo_file}")
    expected = sums[repo_file]

    gguf_status = "already present"
    recorded = gguf.read_manifest(target.parent)["files"].get(target.name, {}).get("sha256")
    if recorded is not None and recorded != expected:
        raise ValueError(f"{target}: a different GGUF is already recorded ({recorded})")
    if not gguf.is_recorded(target.parent, target):
        if not (target.is_file() and sha256_file(target) == expected):
            downloaded = download(repo, repo_file, revision, staging)
            gguf.check_hash(downloaded, expected, f"{repo_file} from {repo}@{revision}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(downloaded), str(target))
        entry = {"source": "huggingface", "repo": repo, "revision": revision,
                 "repo_file": repo_file}  # fmt: skip
        gguf.record_gguf(target.parent, target, entry)
        gguf_status = "downloaded and recorded"

    tok_dir = root / engine.tokenizer
    for name in gguf.TOKENIZER_FILES:
        if not (tok_dir / name).is_file():
            download(BASE_REPO, name, engine.revision, tok_dir)
    missing = [n for n in gguf.TOKENIZER_FILES if not (tok_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(f"tokenizer files missing after download: {missing}")
    return {
        "gguf": engine.gguf,
        "sha256": expected,
        "status": gguf_status,
        "release": f"{repo}@{revision}",
        "tokenizer": f"{engine.tokenizer} ({BASE_REPO}@{engine.revision})",
    }
