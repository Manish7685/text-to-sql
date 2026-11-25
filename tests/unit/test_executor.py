"""Read-only executor: normal queries, limits, and hostile inputs (P1-R17, R50)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from text2sql.spike.toy import build_toy_db
from text2sql.sql.executor import check_statement, connect_read_only, execute_read_only


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return build_toy_db(tmp_path / "toy.sqlite")


def _book_count(db: Path) -> int:
    conn = sqlite3.connect(db)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM books").fetchone()[0])
    finally:
        conn.close()


def test_select_returns_rows_and_columns(db: Path) -> None:
    r = execute_read_only(db, "SELECT title, price FROM books WHERE price > 20 ORDER BY price")
    assert r.ok and r.error_kind is None
    assert r.columns == ("title", "price")
    assert r.rows == (("The Long Census", 22.0), ("Small Engines", 27.5), ("Quiet Atoms", 30.0))


def test_cte_union_and_recursive_queries_allowed(db: Path) -> None:
    assert execute_read_only(db, "WITH t AS (SELECT 1 AS x) SELECT x FROM t").ok
    assert execute_read_only(db, "SELECT city FROM stores UNION SELECT city FROM customers").ok
    rec = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<5) SELECT i FROM n"
    assert execute_read_only(db, rec).rows == ((1,), (2,), (3,), (4,), (5,))


def test_row_cap_truncates(db: Path) -> None:
    r = execute_read_only(db, "SELECT * FROM books", row_cap=2)
    assert r.ok and r.truncated and len(r.rows) == 2


def test_timeout_aborts_runaway_query(db: Path) -> None:
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n"
    r = execute_read_only(db, endless, timeout_s=0.3)
    assert not r.ok and r.error_kind == "timeout"
    assert r.elapsed_ms < 5_000


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM books",
        "DROP TABLE books",
        "UPDATE books SET price = 0",
        "INSERT INTO books VALUES (99, 'x', 1, 1, 2000, 1.0)",
        "CREATE TABLE evil (x)",
        "ALTER TABLE books ADD COLUMN y",
        "ATTACH DATABASE 'other.db' AS other",
        "PRAGMA writable_schema = ON",
        "VACUUM",
        "SELECT 1; DELETE FROM books",
        "SELECT 1; SELECT 2",
        "REPLACE INTO books VALUES (1, 'x', 1, 1, 2000, 1.0)",
    ],
)
def test_hostile_statements_rejected_and_db_unchanged(db: Path, sql: str) -> None:
    before = _book_count(db)
    r = execute_read_only(db, sql)
    assert not r.ok
    assert r.error_kind in {"rejected", "syntax", "denied"}
    assert _book_count(db) == before


def test_parse_errors_are_syntax(db: Path) -> None:
    r = execute_read_only(db, "SELEC title FROM books")
    assert not r.ok and r.error_kind in {"syntax", "rejected"}


def test_unknown_column_is_execution_error(db: Path) -> None:
    r = execute_read_only(db, "SELECT no_such_column FROM books")
    assert not r.ok and r.error_kind == "execution"


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM books",
        "ATTACH DATABASE ':memory:' AS m",
        "PRAGMA query_only = OFF",
        "SELECT load_extension('x')",
    ],
)
def test_authorizer_blocks_even_without_parser(db: Path, sql: str) -> None:
    """Layer 3 alone: bypass the sqlglot check and call SQLite directly."""
    conn = connect_read_only(db)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(sql)
    finally:
        conn.close()
    assert _book_count(db) == 6


def test_check_statement() -> None:
    assert check_statement("SELECT 1") is None
    assert check_statement("select * from t where a = 'x;y'") is None
    assert check_statement("DELETE FROM t") is not None
    assert check_statement("") is not None


def test_missing_database_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        execute_read_only(tmp_path / "nope.sqlite", "SELECT 1")
