"""Load the spike's toy database, questions and distractor tables from package data."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from importlib import resources
from pathlib import Path


@dataclass(frozen=True)
class ToyQuestion:
    question: str
    sql: str


def _read(name: str) -> str:
    return resources.files("text2sql.spike").joinpath("data", name).read_text(encoding="utf-8")


def schema_script() -> str:
    return _read("toy_schema.sql")


def schema_ddl() -> str:
    """Only the CREATE TABLE statements (what the model sees), without comments or data."""
    statements = [s.strip() for s in schema_script().split(";")]
    creates = []
    for stmt in statements:
        lines = [ln for ln in stmt.splitlines() if not ln.strip().startswith("--")]
        body = "\n".join(lines).strip()
        if body.upper().startswith("CREATE TABLE"):
            creates.append(body + ";")
    return "\n".join(creates)


def distractor_tables() -> list[str]:
    return [
        ln.strip()
        for ln in _read("distractor_tables.sql").splitlines()
        if ln.strip().upper().startswith("CREATE TABLE")
    ]


def questions() -> list[ToyQuestion]:
    return [ToyQuestion(**q) for q in json.loads(_read("questions.json"))]


def build_toy_db(path: Path) -> Path:
    """Create (or recreate) the toy SQLite database at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(schema_script())
        conn.commit()
    finally:
        conn.close()
    return path
