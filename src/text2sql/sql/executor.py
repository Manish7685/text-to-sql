"""Read-only SQLite executor (design §4; P1-R17, R50).

Four layers, outermost first:

1. ``sqlglot`` parse: exactly one statement and it must be a query (SELECT / WITH … SELECT /
   UNION …). Rejected before SQLite sees it.
2. The database is opened with ``mode=ro`` and ``PRAGMA query_only=ON``.
3. An authorizer callback allows only read-type actions. SQLite consults it for every
   operation of every statement *while compiling it*, so this holds even if layer 1 were fooled.
   This is the actual guarantee; layers 1, 2 and 4 are defence in depth and resource limits.
4. A progress-handler deadline (timeout) and a row cap.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Literal

import sqlglot
from pydantic import BaseModel, ConfigDict
from sqlglot import exp
from sqlglot.errors import ParseError

ErrorKind = Literal["rejected", "syntax", "denied", "timeout", "execution"]

_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,  # WITH RECURSIVE
    }
)
# Functions that must never run even though SQLITE_FUNCTION is otherwise allowed.
_DENIED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"})
# How many SQLite virtual-machine instructions run between deadline checks.
_PROGRESS_EVERY = 1_000


class ExecutionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: bool
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    truncated: bool = False
    error_kind: ErrorKind | None = None
    error: str | None = None
    elapsed_ms: float = 0.0


def check_statement(sql: str) -> str | None:
    """Return a rejection reason, or None if ``sql`` is a single read-only query."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except ParseError as e:
        return f"parse error: {str(e).splitlines()[0]}"
    if len(statements) != 1:
        return f"expected exactly one statement, got {len(statements)}"
    if not isinstance(statements[0], exp.Query):
        return f"only SELECT queries are allowed, got {type(statements[0]).__name__}"
    return None


def _authorizer(action: int, arg1: str | None, arg2: str | None, *_: object) -> int:
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_read_only(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(_authorizer)
    return conn


def execute_read_only(
    db_path: Path, sql: str, *, timeout_s: float = 5.0, row_cap: int = 1_000
) -> ExecutionResult:
    """Run ``sql`` against ``db_path`` under all four layers; never raises for bad SQL."""
    start = time.monotonic()

    def done(**kw: Any) -> ExecutionResult:
        return ExecutionResult(elapsed_ms=(time.monotonic() - start) * 1000, **kw)

    reason = check_statement(sql)
    if reason is not None:
        kind: ErrorKind = "syntax" if reason.startswith("parse error") else "rejected"
        return done(ok=False, error_kind=kind, error=reason)

    conn = connect_read_only(db_path)
    deadline = start + timeout_s
    timed_out = False

    def progress() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1  # non-zero aborts the statement
        return 0

    conn.set_progress_handler(progress, _PROGRESS_EVERY)
    try:
        cur = conn.execute(sql)
        columns = tuple(d[0] for d in cur.description or ())
        fetched = cur.fetchmany(row_cap + 1)
        truncated = len(fetched) > row_cap
        rows = tuple(tuple(r) for r in fetched[:row_cap])
        return done(ok=True, columns=columns, rows=rows, truncated=truncated)
    except sqlite3.DatabaseError as e:
        msg = str(e)
        if timed_out:
            return done(ok=False, error_kind="timeout", error=f"exceeded {timeout_s}s")
        if "not authorized" in msg or "prohibited" in msg:
            return done(ok=False, error_kind="denied", error=msg)
        return done(ok=False, error_kind="execution", error=msg)
    finally:
        conn.close()
