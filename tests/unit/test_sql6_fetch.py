"""SQL-6 step 5: fetching the published model into an artifact root (no network: fake downloads)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from text2sql.bench import __main__ as bench_cli
from text2sql.bench import fetch, gguf
from text2sql.config import LlamaCppEngine

GGUF_BYTES = b"GGUF-fake-model"
REV = "2e1fd397ee46e1388853d2af2c993145b0f1098a"


def _engine() -> LlamaCppEngine:
    return LlamaCppEngine(
        kind="llamacpp",
        revision=REV,
        source="sft",
        quant="q4_k_m",
        gguf="sql5/gguf/sft-q4_k_m.gguf",
        tokenizer="sql5/hf/tok",
    )


class FakeHub:
    """Serves files like ``hf_hub_download(..., local_dir=...)`` and records every call."""

    def __init__(self, gguf_bytes: bytes = GGUF_BYTES, sums: str | None = None) -> None:
        digest = hashlib.sha256(GGUF_BYTES).hexdigest()
        self.files = {
            (fetch.RELEASE_REPO, "SHA256SUMS.txt"): (
                sums
                if sums is not None
                else f"{'0' * 64}  README.md\n{digest}  gguf/sft-q4_k_m.gguf\n"
            ).encode(),
            (fetch.RELEASE_REPO, "gguf/sft-q4_k_m.gguf"): gguf_bytes,
            **{(fetch.BASE_REPO, n): b"{}" for n in gguf.TOKENIZER_FILES},
        }
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, repo: str, name: str, revision: str, local_dir: Path) -> Path:
        self.calls.append((repo, name, revision))
        out = local_dir / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.files[(repo, name)])
        return out


def test_fetch_downloads_verifies_and_records(tmp_path: Path) -> None:
    hub = FakeHub()
    result = fetch.fetch_release(tmp_path, _engine(), download=hub)
    target = tmp_path / "sql5/gguf/sft-q4_k_m.gguf"
    assert target.read_bytes() == GGUF_BYTES
    manifest = json.loads((target.parent / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["files"]["sft-q4_k_m.gguf"]
    assert entry["sha256"] == hashlib.sha256(GGUF_BYTES).hexdigest() == result["sha256"]
    assert entry["repo"] == fetch.RELEASE_REPO and entry["revision"] == fetch.RELEASE_REVISION
    assert all((tmp_path / "sql5/hf/tok" / n).is_file() for n in gguf.TOKENIZER_FILES)
    # Release files come from the pinned upload commit, tokenizer files from the training revision.
    assert {r for repo, _, r in hub.calls if repo == fetch.RELEASE_REPO} == {fetch.RELEASE_REVISION}
    assert {r for repo, _, r in hub.calls if repo == fetch.BASE_REPO} == {REV}
    assert result["status"] == "downloaded and recorded"


def test_second_fetch_skips_verified_files(tmp_path: Path) -> None:
    fetch.fetch_release(tmp_path, _engine(), download=FakeHub())
    hub = FakeHub()
    result = fetch.fetch_release(tmp_path, _engine(), download=hub)
    assert hub.calls == [(fetch.RELEASE_REPO, "SHA256SUMS.txt", fetch.RELEASE_REVISION)]
    assert result["status"] == "already present"


def test_hash_mismatch_records_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        fetch.fetch_release(tmp_path, _engine(), download=FakeHub(gguf_bytes=b"tampered"))
    gguf_dir = tmp_path / "sql5/gguf"
    assert not (gguf_dir / "sft-q4_k_m.gguf").exists()
    assert not (gguf_dir / "manifest.json").exists()


def test_release_without_the_gguf_entry_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"no entry for gguf/sft-q4_k_m\.gguf"):
        fetch.fetch_release(tmp_path, _engine(), download=FakeHub(sums=f"{'a' * 64}  README.md\n"))


def test_a_different_recorded_gguf_is_not_overwritten(tmp_path: Path) -> None:
    gguf_dir = tmp_path / "sql5/gguf"
    gguf_dir.mkdir(parents=True)
    (gguf_dir / "sft-q4_k_m.gguf").write_bytes(b"another model")
    gguf.record_gguf(gguf_dir, gguf_dir / "sft-q4_k_m.gguf", {"source": "local"})
    with pytest.raises(ValueError, match="different GGUF is already recorded"):
        fetch.fetch_release(tmp_path, _engine(), download=FakeHub())
    assert (gguf_dir / "sft-q4_k_m.gguf").read_bytes() == b"another model"


def test_unpinned_tokenizer_revision_is_refused(tmp_path: Path) -> None:
    engine = _engine().model_copy(update={"revision": None})
    with pytest.raises(ValueError, match="no pinned base-model revision"):
        fetch.fetch_release(tmp_path, engine, download=FakeHub())


@pytest.mark.parametrize("line", ["abc  file", "a" * 64, "not a checksum line at all"])
def test_malformed_checksum_lines_are_refused(line: str) -> None:
    with pytest.raises(ValueError, match="malformed"):
        fetch.parse_sums(line)


def test_parse_sums_accepts_binary_marker() -> None:
    assert fetch.parse_sums(f"{'B' * 64} *gguf/x.gguf\n\n") == {"gguf/x.gguf": "b" * 64}


def test_cli_fetches_the_api_default_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def fake_fetch(root: Path, engine: LlamaCppEngine, *, repo: str) -> dict[str, str]:
        seen.update(root=root, engine=engine, repo=repo)
        return {"status": "ok"}

    monkeypatch.setattr(fetch, "fetch_release", fake_fetch)
    bench_cli.main(["fetch", "--out", str(tmp_path)])
    # The real configs: D1's default model and its GGUF and tokenizer paths.
    assert seen["engine"].gguf == "sql5/gguf/sft-q4_k_m.gguf"
    assert seen["engine"].tokenizer == "sql5/hf/Qwen2.5-Coder-1.5B-Instruct"
    assert seen["engine"].revision == REV and seen["repo"] == fetch.RELEASE_REPO
    with pytest.raises(SystemExit):
        bench_cli.main(["fetch"])
