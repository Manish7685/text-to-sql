"""Spider data pipeline on a miniature Spider: verify, extract, load, gold check, manifest, CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mini_spider import DEV, TRAIN, build_spider, zip_spider

from text2sql.config import DataConfig, config_hash
from text2sql.data import __main__ as data_cli
from text2sql.data.spider import (
    build_manifest,
    choose_val_databases,
    db_path,
    extract_spider,
    gold_failures,
    load_examples,
    load_tables,
    sha256_file,
    split_examples,
    validate_layout,
    verify_against_manifest,
    verify_zip,
)


def _cfg(zip_path: Path, **kw: object) -> DataConfig:
    return DataConfig.model_validate(
        {"zip_sha256": sha256_file(zip_path), "val_target_questions": 2, **kw}
    )


# ----------------------------------------------------------------------------- zip + extraction
def test_verify_zip_checks_presence_and_pinned_hash(mini_zip: Path, tmp_path: Path) -> None:
    verify_zip(mini_zip, sha256_file(mini_zip))
    with pytest.raises(ValueError, match="sha256"):
        verify_zip(mini_zip, "0" * 64)
    with pytest.raises(FileNotFoundError):
        verify_zip(tmp_path / "absent.zip", "0" * 64)


def test_extract_skips_junk_and_path_traversal(mini_zip: Path, tmp_path: Path) -> None:
    work = tmp_path / "work"
    root = extract_spider(mini_zip, work)
    assert root == work / "spider_data" and validate_layout(root) == []
    assert not (work / "__MACOSX").exists() and not (root / ".DS_Store").exists()
    assert not (work / "evil.txt").exists() and not (tmp_path / "evil.txt").exists()


def test_extract_is_idempotent(mini_zip: Path, tmp_path: Path) -> None:
    root = extract_spider(mini_zip, tmp_path / "work")
    stamp = (root / "dev.json").stat().st_mtime_ns
    assert extract_spider(mini_zip, tmp_path / "work") == root
    assert (root / "dev.json").stat().st_mtime_ns == stamp  # not extracted again


def test_extract_fails_loudly_on_incomplete_zip(tmp_path: Path) -> None:
    data = build_spider(tmp_path / "src")
    (data / "tables.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        extract_spider(zip_spider(data, tmp_path / "bad.zip"), tmp_path / "work")


# ----------------------------------------------------------------------------- loading
def test_examples_have_stable_traceable_ids(mini_spider: Path) -> None:
    dev = load_examples(mini_spider, "dev.json")
    assert [e.id for e in dev] == ["dev-0000", "dev-0001"]
    assert dev[1].query == DEV[1]["query"] and dev[0].db_id == "school"


def test_tables_and_database_mapping(mini_spider: Path) -> None:
    tables = load_tables(mini_spider)
    assert set(tables) == {"shop", "zoo", "school"}
    assert tables["school"].primary_keys == ((1, 2),)  # composite key kept
    for db in tables:
        assert db_path(mini_spider, db).is_file()


def test_validate_layout_reports_missing_pieces(mini_spider: Path, tmp_path: Path) -> None:
    assert validate_layout(tmp_path / "nowhere") != []
    db_path(mini_spider, "zoo").unlink()
    assert validate_layout(mini_spider) == ["missing database file for zoo"]
    assert "missing tables.json" in validate_layout(
        _without(build_spider(tmp_path / "b"), "tables.json")
    )


def _without(root: Path, name: str) -> Path:
    (root / name).unlink()
    return root


def test_gold_failures_lists_unexecutable_gold(mini_spider: Path) -> None:
    failures = gold_failures(mini_spider, load_examples(mini_spider, "train_spider.json"), 5.0)
    assert [f.id for f in failures] == ["train_spider-0002"]
    assert "no such table" in failures[0].reason


# ----------------------------------------------------------------------------- splits
def test_val_databases_deterministic_and_near_target(mini_spider: Path) -> None:
    train = load_examples(mini_spider, "train_spider.json")
    a = choose_val_databases(train, 2, seed=1)
    assert a == choose_val_databases(train, 2, seed=1)
    assert len(a) == 1 and a[0] in {"shop", "zoo"}


def test_manifest_splits_are_disjoint_and_traceable(mini_zip: Path, tmp_path: Path) -> None:
    root = extract_spider(mini_zip, tmp_path / "work")
    cfg = _cfg(mini_zip)
    m = build_manifest(root, cfg, config_hash(cfg))
    train, val, test = (set(m.splits[s].db_ids) for s in ("train", "val", "test"))
    assert not (train & val) and not (train & test) and not (val & test)
    assert m.splits["test"].ids == ["dev-0000", "dev-0001"]  # test kept whole
    assert [x.id for x in m.excluded] == ["train_spider-0002"]
    all_ids = [i for s in m.splits.values() for i in s.ids]
    assert len(all_ids) == len(set(all_ids)) == len(TRAIN) - 1 + len(DEV)
    assert set(m.database_sha256) == {"shop", "zoo", "school"}
    assert m.zip_sha256 == cfg.zip_sha256 and m.licence == "CC BY-SA 4.0"
    ex = split_examples(root, m, "test")
    assert [e.id for e in ex] == m.splits["test"].ids


def test_manifest_detects_a_modified_copy(mini_zip: Path, tmp_path: Path) -> None:
    root = extract_spider(mini_zip, tmp_path / "work")
    cfg = _cfg(mini_zip)
    m = build_manifest(root, cfg, config_hash(cfg))
    assert verify_against_manifest(root, m) == []
    with db_path(root, "zoo").open("ab") as f:
        f.write(b"\0")
    assert verify_against_manifest(root, m) == ["database zoo differs from the manifest"]


def test_manifest_rejects_leakage_and_broken_test_gold(tmp_path: Path) -> None:
    cfg_dev_on_train_db = build_spider(tmp_path / "a", dev=[TRAIN[0]])  # dev uses train's db
    with pytest.raises(ValueError, match="share databases"):
        build_manifest(cfg_dev_on_train_db, _cfg_any(), "h")
    broken_dev = build_spider(tmp_path / "b", dev=[{**DEV[0], "query": "SELECT x FROM nope"}])
    with pytest.raises(ValueError, match="test gold SQL must all execute"):
        build_manifest(broken_dev, _cfg_any(), "h")
    with pytest.raises(ValueError, match="empty split"):
        build_manifest(build_spider(tmp_path / "c"), _cfg_any(val_target_questions=100), "h")


def _cfg_any(**kw: object) -> DataConfig:
    return DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2, **kw})


# ----------------------------------------------------------------------------- CLI
def test_prepare_writes_artifacts_and_skips_when_done(
    mini_zip: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _cfg(mini_zip)
    out = tmp_path / "drive"
    path = data_cli.prepare(cfg, mini_zip.parent, tmp_path / "work", out)
    assert path == out / "data" / config_hash(cfg)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    stats = json.loads((path / "stats.json").read_text(encoding="utf-8"))
    assert manifest["splits"]["test"]["n_questions"] == 2
    assert stats["splits"]["test"]["n_questions"] == 2 and (path / "DONE.json").is_file()
    first = (path / "manifest.json").read_bytes()
    data_cli.prepare(cfg, mini_zip.parent, tmp_path / "work", out)
    assert "skip (done)" in capsys.readouterr().out
    assert (path / "manifest.json").read_bytes() == first


def test_prepare_is_deterministic_across_output_dirs(mini_zip: Path, tmp_path: Path) -> None:
    cfg = _cfg(mini_zip)
    a = data_cli.prepare(cfg, mini_zip.parent, tmp_path / "w1", tmp_path / "o1")
    b = data_cli.prepare(cfg, mini_zip.parent, tmp_path / "w2", tmp_path / "o2")
    for name in ("manifest.json", "stats.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_download_reuses_a_verified_zip_without_network(mini_zip: Path) -> None:
    # gdown is not installed locally: returning without importing it proves no download ran.
    assert data_cli.download(_cfg(mini_zip), mini_zip.parent) == mini_zip


def test_main_parses_commands(mini_zip: Path, tmp_path: Path) -> None:
    cfg_file = tmp_path / "data.yaml"
    cfg_file.write_text(f"zip_sha256: {sha256_file(mini_zip)}\nval_target_questions: 2\n", "utf-8")
    common = ["--config", str(cfg_file), "--raw", str(mini_zip.parent)]
    data_cli.main(["download", *common])
    data_cli.main(["prepare", *common, "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")])
    assert any((tmp_path / "o" / "data").glob("*/DONE.json"))
    with pytest.raises(SystemExit):
        data_cli.main(["prepare", *common])  # --work/--out required


def test_layout_and_manifest_integrity_failures(mini_zip: Path, tmp_path: Path) -> None:
    root = extract_spider(mini_zip, tmp_path / "work")
    assert validate_layout(root, ["shop", "ghost"]) == [
        "missing database file for ghost",
        "ghost missing from tables.json",
    ]
    cfg = _cfg(mini_zip)
    m = build_manifest(root, cfg, config_hash(cfg))
    (root / "dev.json").write_text("[]", encoding="utf-8")
    assert verify_against_manifest(root, m) == ["dev.json differs from the manifest"]
    broken = build_spider(tmp_path / "broken")
    db_path(broken, "shop").unlink()
    with pytest.raises(ValueError, match="layout invalid"):
        build_manifest(broken, cfg, "h")


def test_extract_command_is_idempotent(mini_zip: Path, tmp_path: Path) -> None:
    cfg_file = tmp_path / "data.yaml"
    cfg_file.write_text(f"zip_sha256: {sha256_file(mini_zip)}\nval_target_questions: 2\n", "utf-8")
    common = ["--config", str(cfg_file), "--raw", str(mini_zip.parent)]
    data_cli.main(["extract", *common, "--work", str(tmp_path / "w")])
    data_cli.main(["extract", *common, "--work", str(tmp_path / "w")])
    assert validate_layout(tmp_path / "w" / "spider_data") == []
    with pytest.raises(SystemExit):
        data_cli.main(["extract", *common])  # --work required
