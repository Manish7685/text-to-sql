"""``python -m text2sql.data`` - download, verify and prepare Spider (SQL-2).

    python -m text2sql.data download --config configs/data.yaml --raw DIR
    python -m text2sql.data extract  --config configs/data.yaml --raw DIR --work DIR
    python -m text2sql.data prepare  --config configs/data.yaml --raw DIR --work DIR --out DIR

``download`` fetches the official zip once (needs ``gdown``, Colab only) and verifies its pinned
SHA-256; an existing verified zip is reused. ``extract`` only verifies and extracts the zip
(needed in every new Colab session: local disk is wiped while the Drive stage stays done).
``prepare`` extracts it to ``--work`` (fast local
disk), checks the layout and every gold query, then writes ``manifest.json`` and ``stats.json``
under ``--out/data/<config_hash>/``. A finished stage (``DONE.json``) is skipped.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from text2sql.artifacts import StageDir, write_json_atomic
from text2sql.config import DataConfig, config_hash, load_config
from text2sql.data.spider import (
    TABLES_FILE,
    build_manifest,
    db_path,
    extract_spider,
    load_tables,
    sha256_file,
    split_examples,
    verify_zip,
)
from text2sql.data.stats import dataset_stats
from text2sql.eval.harness import DIFFICULTIES
from text2sql.eval.official import SpiderEvaluator


def download(cfg: DataConfig, raw: Path) -> Path:
    target = raw / cfg.zip_name
    if target.is_file() and sha256_file(target) == cfg.zip_sha256:
        print(f"verified existing {target}", flush=True)
        return target
    import gdown  # Colab-only dependency (notebooks/requirements-colab.txt)

    raw.mkdir(parents=True, exist_ok=True)
    gdown.download(id=cfg.drive_file_id, output=str(target), quiet=False)
    verify_zip(target, cfg.zip_sha256)
    print(f"downloaded and verified {target}", flush=True)
    return target


def prepare(cfg: DataConfig, raw: Path, work: Path, out: Path) -> Path:
    stage = StageDir(out, "data", cfg)
    if stage.is_complete():
        print(f"skip (done): {stage.path}", flush=True)
        return stage.path
    zip_path = raw / cfg.zip_name
    verify_zip(zip_path, cfg.zip_sha256)
    root = extract_spider(zip_path, work)
    manifest = build_manifest(root, cfg, config_hash(cfg))
    tables = load_tables(root)
    examples = {s: split_examples(root, manifest, s) for s in ("train", "val", "test")}
    stats = dataset_stats(manifest, dict(examples), tables)
    evaluator = SpiderEvaluator(root / TABLES_FILE)  # official hardness levels
    for split, exs in examples.items():
        levels = Counter(evaluator.difficulty(e.query, db_path(root, e.db_id)) for e in exs)
        stats["splits"][split]["difficulty"] = {d: levels.get(d, 0) for d in DIFFICULTIES}
    path = stage.ensure()
    write_json_atomic(path / "manifest.json", manifest.model_dump(mode="json"))
    write_json_atomic(path / "stats.json", stats)
    summary = {s: manifest.splits[s].n_questions for s in ("train", "val", "test")}
    stage.mark_complete({"questions": summary, "excluded": len(manifest.excluded)})
    print(json.dumps({"stage": str(path), "questions": summary}, indent=2), flush=True)
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.data")
    p.add_argument("command", choices=["download", "extract", "prepare"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True, help="folder holding the official zip")
    p.add_argument("--work", type=Path, help="extraction folder (local disk)")
    p.add_argument("--out", type=Path, help="artifact root (Drive)")
    a = p.parse_args(argv)
    cfg = load_config(a.config, DataConfig)
    if a.command == "download":
        download(cfg, a.raw)
        return
    if a.command == "extract":
        if a.work is None:
            p.error("extract needs --work")
        verify_zip(a.raw / cfg.zip_name, cfg.zip_sha256)
        print(extract_spider(a.raw / cfg.zip_name, a.work), flush=True)
        return
    if a.work is None or a.out is None:
        p.error("prepare needs --work and --out")
    prepare(cfg, a.raw, a.work, a.out)


if __name__ == "__main__":
    main()
