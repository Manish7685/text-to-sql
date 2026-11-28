"""Read-only executor: normal queries, limits, and hostile inputs (P1-R17, R50)."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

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


def test_connect_read_only_still_raises_for_missing_database(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        connect_read_only(tmp_path / "nope.sqlite")
    assert not (tmp_path / "nope.sqlite").exists()


# ----------------------------------------------------------------------------- SQL-2 hardening
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("name", ["nope.sqlite", "sub/dir/nope.sqlite"])
def test_missing_database_is_a_structured_result_and_never_created(
    tmp_path: Path, name: str
) -> None:
    path = tmp_path / name
    r = execute_read_only(path, "SELECT 1")
    assert not r.ok and r.error_kind == "missing_db" and "nope.sqlite" in (r.error or "")
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []  # no file and no parent directories created


def test_directory_path_is_missing_db(tmp_path: Path) -> None:
    r = execute_read_only(tmp_path, "SELECT 1")
    assert not r.ok and r.error_kind == "missing_db"


def test_sqlite_mode_ro_alone_never_creates_a_file(tmp_path: Path) -> None:
    """Second line of defence if the file vanished between the is_file check and the open."""
    path = tmp_path / "vanished.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True).execute("SELECT 1")
    assert not path.exists()


def test_rejected_sql_on_missing_database_is_still_rejected(tmp_path: Path) -> None:
    """Layer 1 runs before the database is touched, so hostile SQL never opens anything."""
    r = execute_read_only(tmp_path / "nope.sqlite", "DROP TABLE books")
    assert r.error_kind == "rejected"


def test_corrupt_database_file_is_an_execution_error_and_unchanged(tmp_path: Path) -> None:
    bad = tmp_path / "bad.sqlite"
    bad.write_bytes(b"this is not a sqlite database" * 10)
    before = _sha256(bad)
    # Query the schema: on some SQLite versions "SELECT 1" never reads the file at all.
    r = execute_read_only(bad, "SELECT name FROM sqlite_master")
    assert not r.ok and r.error_kind == "execution" and "not a database" in (r.error or "")
    assert _sha256(bad) == before


def test_invalid_utf8_text_is_decoded_not_an_error(tmp_path: Path) -> None:
    """Spider's wta_1 stores non-UTF-8 bytes; the official evaluator drops them (errors=ignore)."""
    path = tmp_path / "latin.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE p (name TEXT)")
    conn.execute("INSERT INTO p VALUES (CAST(X'416C62617272ED6E' AS TEXT))")  # 'Albarr\xedn'
    conn.commit()
    conn.close()
    r = execute_read_only(path, "SELECT name FROM p ORDER BY name")
    assert r.ok and r.rows == (("Albarrn",),)


def test_empty_result_is_ok_with_columns(db: Path) -> None:
    r = execute_read_only(db, "SELECT title, price FROM books WHERE price < 0")
    assert r.ok and r.rows == () and r.columns == ("title", "price") and not r.truncated


def test_multi_row_results_keep_order_and_duplicates(db: Path) -> None:
    r = execute_read_only(db, "SELECT city FROM stores UNION ALL SELECT city FROM stores")
    single = execute_read_only(db, "SELECT city FROM stores")
    assert r.ok and single.ok and len(single.rows) > 1
    assert r.rows == single.rows + single.rows  # duplicates kept, SQLite's order kept
    assert execute_read_only(db, "SELECT city FROM stores").rows == single.rows  # deterministic


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; DROP TABLE books",
        "SELECT 1 /* comment */; DROP TABLE books",
        "SELECT 1 -- comment\n; DELETE FROM books",
        "SELECT 1;\nUPDATE books SET price = 0",
        "SELECT 1; -- comment\nDROP TABLE books",
        "SELECT 1; /* c */ DELETE FROM books",
        "; ;",
        "WITH x AS (SELECT 1) DELETE FROM books",
        "INSERT INTO books SELECT * FROM books",
        "CREATE TEMP TABLE t AS SELECT * FROM books",
        "PRAGMA table_info(books)",
        "DETACH DATABASE main",
        "",
        "   ",
        "-- only a comment",
    ],
)
def test_more_hostile_and_multi_statement_inputs_rejected(db: Path, sql: str) -> None:
    r = execute_read_only(db, sql)
    assert not r.ok and r.error_kind in {"rejected", "syntax", "denied"}


@pytest.mark.parametrize("sql", ["SELECT load_extension('x')", "SELECT fts3_tokenizer('simple')"])
def test_authorizer_denies_select_that_passes_the_parser(db: Path, sql: str) -> None:
    """End to end through layer 3: sqlglot accepts these SELECTs, the authorizer blocks them."""
    assert check_statement(sql) is None
    r = execute_read_only(db, sql)
    assert not r.ok and r.error_kind == "denied"


def test_trailing_semicolon_and_comment_are_one_statement(db: Path) -> None:
    for sql in [
        "SELECT COUNT(*) FROM books;",
        "SELECT COUNT(*) FROM books; -- done",
        "SELECT COUNT(*) FROM books; /* done */",
        "SELECT COUNT(*) FROM books -- done",
    ]:
        r = execute_read_only(db, sql)
        assert r.ok and r.rows == ((6,),), sql
    assert execute_read_only(db, "SELECT ';DROP TABLE books' AS s").ok  # inside a literal


HOSTILE = [
    "DELETE FROM books",
    "DROP TABLE books",
    "UPDATE books SET price = 0",
    "INSERT INTO books VALUES (99, 'x', 1, 1, 2000, 1.0)",
    "CREATE TABLE evil (x)",
    "ATTACH DATABASE 'other.db' AS other",
    "PRAGMA writable_schema = ON",
    "VACUUM",
    "REINDEX",
    "ANALYZE",
    "SELECT 1; DELETE FROM books",
]


def test_database_file_is_byte_identical_after_every_query(db: Path) -> None:
    """Integrity: hostile queries, normal queries and timeouts leave the file untouched."""
    before = _sha256(db)
    mtime = db.stat().st_mtime_ns
    for sql in HOSTILE:
        execute_read_only(db, sql)
    execute_read_only(db, "SELECT * FROM books ORDER BY price")
    execute_read_only(db, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) "
                      "SELECT count(*) FROM n", timeout_s=0.2)  # fmt: skip
    assert _sha256(db) == before and db.stat().st_mtime_ns == mtime
    assert not list(db.parent.glob("*-journal")) and not list(db.parent.glob("*-wal"))
    assert sorted(p.name for p in db.parent.iterdir()) == ["toy.sqlite"]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT title FROM books",  # ok
        "SELECT no_such_column FROM books",  # execution error
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n",
    ],
)
def test_connection_closed_on_every_path(
    db: Path, sql: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[_TrackedConnection] = []
    real_connect = sqlite3.connect

    def tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, factory=_TrackedConnection, **kwargs)
        assert isinstance(conn, _TrackedConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracking_connect)
    execute_read_only(db, sql, timeout_s=0.2)
    assert len(opened) == 1 and opened[0].closed


def test_connection_closed_when_setup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "bad.sqlite"
    bad.write_bytes(b"not a database" * 50)
    opened: list[_TrackedConnection] = []
    real_connect = sqlite3.connect

    def tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, factory=_TrackedConnection, **kwargs)
        assert isinstance(conn, _TrackedConnection)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracking_connect)
    assert execute_read_only(bad, "SELECT name FROM sqlite_master").error_kind == "execution"
    assert len(opened) == 1 and opened[0].closed


def test_connection_closed_when_setup_fails_after_open(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If PRAGMA/authorizer set-up raises after the open, the connection must still close."""
    opened: list[_TrackedConnection] = []
    real_connect = sqlite3.connect

    class _FailingSetup(_TrackedConnection):
        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            if sql.startswith("PRAGMA query_only"):
                raise sqlite3.DatabaseError("simulated set-up failure")
            return super().execute(sql, *args)

    def tracking_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, factory=_FailingSetup, **kwargs)
        assert isinstance(conn, _FailingSetup)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracking_connect)
    r = execute_read_only(db, "SELECT 1")
    assert r.error_kind == "execution" and "simulated" in (r.error or "")
    assert len(opened) == 1 and opened[0].closed


class _TrackedConnection(sqlite3.Connection):
    closed = False

    def close(self) -> None:
        self.closed = True
        super().close()
