"""Spider 1.0: verified extraction, loading, gold-SQL check and the split manifest (P1-R04, M3).

Layout of the official zip (``spider_data/``)::

    train_spider.json  train_others.json  dev.json  test.json  tables.json  test_tables.json
    database/<db_id>/<db_id>.sqlite      test_database/...      README.txt  *_gold.sql

Nothing in the original files is changed. Example IDs are ``<file stem>-<index>`` (for example
``dev-0042`` is ``dev.json[42]``), so every record traces back to the official file.

Splits (design §2): **test** = all of ``dev.json``; **val** = every question of a set of
``train_spider`` databases drawn with a fixed seed until about ``val_target_questions`` questions;
**train** = the remaining ``train_spider`` questions. Splitting by database keeps schemas from
leaking between splits. Train examples whose gold SQL does not execute are excluded and listed
with the reason; they are never edited.
"""

from __future__ import annotations

import hashlib
import json
import random
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from text2sql.config import DataConfig
from text2sql.sql.executor import execute_read_only

SPIDER_DIR = "spider_data"
TABLES_FILE = "tables.json"
REQUIRED_FILES = ("train_spider.json", "dev.json", TABLES_FILE, "README.txt")
Split = Literal["train", "val", "test"]


class SpiderExample(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    db_id: str
    question: str
    query: str = Field(description="gold SQL, exactly as in the official file")


class TableSchema(BaseModel):
    """One entry of ``tables.json`` (only the fields the project uses)."""

    model_config = ConfigDict(frozen=True)

    db_id: str
    table_names_original: tuple[str, ...]
    column_names_original: tuple[tuple[int, str], ...]
    column_types: tuple[str, ...]
    primary_keys: tuple[int | tuple[int, ...], ...]
    foreign_keys: tuple[tuple[int, int], ...]


class Excluded(BaseModel):
    id: str
    db_id: str
    reason: str


class SplitInfo(BaseModel):
    ids: list[str]
    db_ids: list[str]
    n_questions: int
    n_databases: int


class Manifest(BaseModel):
    """Exact question IDs, databases and file hashes for every split (design §2, R04)."""

    dataset: str
    source_page: str
    drive_file_id: str
    licence: str
    zip_sha256: str
    config_hash: str
    seed: int
    file_sha256: dict[str, str]
    database_sha256: dict[str, str]
    splits: dict[Split, SplitInfo]
    excluded: list[Excluded]


# ----------------------------------------------------------------------------- files
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_zip(zip_path: Path, expected_sha256: str) -> None:
    """Raise if the zip is missing or is not the pinned official file."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"{zip_path} not found: download it first (see configs/data.yaml)")
    actual = sha256_file(zip_path)
    if actual != expected_sha256:
        raise ValueError(f"{zip_path.name}: sha256 {actual} != pinned {expected_sha256}")


def _safe_member(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return (
        bool(parts)
        and parts[0] == SPIDER_DIR
        and ".." not in parts
        and not PurePosixPath(name).is_absolute()
        and "__MACOSX" not in parts
        and parts[-1] != ".DS_Store"
    )


def extract_spider(zip_path: Path, dest: Path) -> Path:
    """Extract ``spider_data/`` into ``dest`` (skipping macOS junk; no path traversal).

    Idempotent: if ``dest/spider_data`` already validates, nothing is extracted again.
    """
    root = dest / SPIDER_DIR
    if root.is_dir() and not validate_layout(root):
        return root
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            if _safe_member(member.filename):
                z.extract(member, dest)
    problems = validate_layout(root)
    if problems:
        raise ValueError("extracted Spider is incomplete: " + "; ".join(problems[:5]))
    return root


def db_path(root: Path, db_id: str) -> Path:
    return root / "database" / db_id / f"{db_id}.sqlite"


# ----------------------------------------------------------------------------- loading
def load_examples(root: Path, filename: str) -> list[SpiderExample]:
    stem = Path(filename).stem
    raw = json.loads((root / filename).read_text(encoding="utf-8"))
    width = max(4, len(str(len(raw) - 1)))
    return [
        SpiderExample(
            id=f"{stem}-{i:0{width}d}", db_id=e["db_id"], question=e["question"], query=e["query"]
        )
        for i, e in enumerate(raw)
    ]


def load_tables(root: Path) -> dict[str, TableSchema]:
    raw = json.loads((root / TABLES_FILE).read_text(encoding="utf-8"))
    tables: dict[str, TableSchema] = {}
    for entry in raw:
        schema = TableSchema.model_validate(entry)
        tables[schema.db_id] = schema
    return tables


def validate_layout(root: Path, db_ids: Iterable[str] | None = None) -> list[str]:
    """Problems with an extracted Spider directory (empty list = usable)."""
    if not root.is_dir():
        return [f"{root} does not exist"]
    problems = [f"missing {f}" for f in REQUIRED_FILES if not (root / f).is_file()]
    if problems:
        return problems
    if db_ids is None:
        db_ids = {
            e.db_id for f in ("train_spider.json", "dev.json") for e in load_examples(root, f)
        }
    tables = load_tables(root)
    for db in sorted(set(db_ids)):
        if not db_path(root, db).is_file():
            problems.append(f"missing database file for {db}")
        if db not in tables:
            problems.append(f"{db} missing from {TABLES_FILE}")
    return problems


# ----------------------------------------------------------------------------- gold check
def gold_failures(
    root: Path, examples: Iterable[SpiderExample], timeout_s: float
) -> list[Excluded]:
    """Examples whose gold SQL does not execute under the project's read-only executor."""
    out: list[Excluded] = []
    for e in examples:
        r = execute_read_only(db_path(root, e.db_id), e.query, timeout_s=timeout_s, row_cap=10**6)
        if not r.ok:
            out.append(Excluded(id=e.id, db_id=e.db_id, reason=f"{r.error_kind}: {r.error}"))
    return out


# ----------------------------------------------------------------------------- splits
def choose_val_databases(
    train_examples: list[SpiderExample], target_questions: int, seed: int
) -> list[str]:
    """Draw whole databases (fixed seed) until about ``target_questions`` questions are held out.

    A database is added only if it brings the total closer to the target, so the size stays near
    the target even though databases have 7 to 170 questions each.
    """
    counts: dict[str, int] = {}
    for e in train_examples:
        counts[e.db_id] = counts.get(e.db_id, 0) + 1
    order = sorted(counts)
    random.Random(seed).shuffle(order)  # noqa: S311 - reproducible split, not cryptography
    chosen: list[str] = []
    total = 0
    for db in order:
        if total >= target_questions:
            break
        if abs(total + counts[db] - target_questions) <= abs(total - target_questions):
            chosen.append(db)
            total += counts[db]
    return sorted(chosen)


def _split_info(examples: list[SpiderExample]) -> SplitInfo:
    dbs = sorted({e.db_id for e in examples})
    return SplitInfo(
        ids=[e.id for e in examples],
        db_ids=dbs,
        n_questions=len(examples),
        n_databases=len(dbs),
    )


def build_manifest(root: Path, cfg: DataConfig, cfg_hash: str) -> Manifest:
    train_all = [e for f in cfg.train_files for e in load_examples(root, f)]
    test = load_examples(root, cfg.test_file)
    problems = validate_layout(root, {e.db_id for e in train_all + test})
    if problems:
        raise ValueError("Spider layout invalid: " + "; ".join(problems[:5]))
    overlap = {e.db_id for e in train_all} & {e.db_id for e in test}
    if overlap:
        raise ValueError(f"train and test share databases: {sorted(overlap)}")

    excluded = gold_failures(root, train_all + test, cfg.gold_timeout_s)
    if any(x.id.startswith(Path(cfg.test_file).stem + "-") for x in excluded):
        bad = [x for x in excluded if x.id.startswith(Path(cfg.test_file).stem + "-")]
        raise ValueError(f"test gold SQL must all execute; failing: {bad[:3]}")
    dropped = {x.id for x in excluded}

    val_dbs = set(choose_val_databases(train_all, cfg.val_target_questions, cfg.seed))
    kept = [e for e in train_all if e.id not in dropped]
    splits: dict[Split, SplitInfo] = {
        "train": _split_info([e for e in kept if e.db_id not in val_dbs]),
        "val": _split_info([e for e in kept if e.db_id in val_dbs]),
        "test": _split_info(test),
    }
    empty = [name for name, info in splits.items() if info.n_questions == 0]
    if empty:
        raise ValueError(f"empty split(s) {empty}: adjust val_target_questions")
    used_dbs = sorted({db for s in splits.values() for db in s.db_ids})
    files = [*cfg.train_files, cfg.test_file, TABLES_FILE]
    return Manifest(
        dataset=cfg.dataset,
        source_page=cfg.source_page,
        drive_file_id=cfg.drive_file_id,
        licence=cfg.licence,
        zip_sha256=cfg.zip_sha256,
        config_hash=cfg_hash,
        seed=cfg.seed,
        file_sha256={f: sha256_file(root / f) for f in files},
        database_sha256={db: sha256_file(db_path(root, db)) for db in used_dbs},
        splits=splits,
        excluded=excluded,
    )


def split_examples(root: Path, manifest: Manifest, split: Split) -> list[SpiderExample]:
    """The examples of one split, in manifest order, read from the official files."""
    by_id: dict[str, SpiderExample] = {}
    for f in {*manifest.file_sha256} - {TABLES_FILE}:
        for e in load_examples(root, f):
            by_id[e.id] = e
    return [by_id[i] for i in manifest.splits[split].ids]


def verify_against_manifest(root: Path, manifest: Manifest) -> list[str]:
    """Hash every file the manifest pins; differences mean a different dataset copy."""
    problems = []
    for f, expected in manifest.file_sha256.items():
        if not (root / f).is_file() or sha256_file(root / f) != expected:
            problems.append(f"{f} differs from the manifest")
    for db, expected in manifest.database_sha256.items():
        p = db_path(root, db)
        if not p.is_file() or sha256_file(p) != expected:
            problems.append(f"database {db} differs from the manifest")
    return problems
