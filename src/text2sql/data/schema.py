"""Deterministic ``CREATE TABLE`` schema text for prompts (design §4, full-schema variant).

Built from ``tables.json`` (original table and column names, Spider's column types, primary and
foreign keys) rather than from each database's own DDL, whose style varies from file to file.
Tables and columns keep the order of ``tables.json``, so the same database always produces the
same text. The SQL-4 ablation variants are built on top in :mod:`text2sql.data.variants`.
"""

from __future__ import annotations

import functools
import re
import sqlite3
from collections.abc import Collection, Iterable

from text2sql.data.spider import TableSchema

# Spider's coarse column types, rendered as SQL type names. "others" has no meaningful type.
_TYPES = {"text": "TEXT", "number": "NUMBER", "time": "TIME", "boolean": "BOOLEAN", "others": ""}
_PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@functools.lru_cache(maxsize=4096)
def _sqlite_accepts_bare(name: str) -> bool:
    """True if SQLite itself accepts ``name`` unquoted as a column name.

    Asking SQLite is exact: ``From`` must be quoted, while ``Date`` or ``text`` need not be.
    Quoting more than necessary would be harmful, because Spider's official exact-match parser
    reads double-quoted text as a string value, so a model copying the quotes would be penalised.
    """
    if not _PLAIN.match(name):
        return False
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(f"CREATE TABLE t ({name} INTEGER)")
        cols = [row[1] for row in conn.execute("PRAGMA table_info(t)")]
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    return cols == [name]


def quote_identifier(name: str) -> str:
    """Leave names SQLite accepts bare; double-quote the rest (keywords, spaces, punctuation)."""
    if _sqlite_accepts_bare(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _pk_columns(schema: TableSchema) -> set[int]:
    cols: set[int] = set()
    for pk in schema.primary_keys:
        cols.update(pk if isinstance(pk, tuple) else (pk,))
    return cols


def serialize_schema(
    schema: TableSchema,
    tables: Iterable[int] | None = None,
    *,
    columns: Collection[int] | None = None,
    fk_tables: Iterable[int] | None = None,
) -> str:
    """``CREATE TABLE`` statements for ``schema`` (all tables, or the given table indices).

    Foreign keys are emitted only when the referenced table is also included (``fk_tables``
    overrides which tables count as included), so a subset of tables never points at a table the
    model cannot see. ``columns`` keeps only those column indices (SQL-4 column pruning).
    """
    keep = sorted(set(range(len(schema.table_names_original))) if tables is None else set(tables))
    cols = schema.column_names_original
    pk_cols = _pk_columns(schema)
    visible = set(keep if fk_tables is None else fk_tables)
    shown = range(len(cols)) if columns is None else columns
    statements = []
    for t in keep:
        table = schema.table_names_original[t]
        lines = []
        own = [i for i, (owner, _) in enumerate(cols) if owner == t and i in shown]
        for i in own:
            col_type = _TYPES.get(schema.column_types[i], schema.column_types[i].upper())
            lines.append(f"  {quote_identifier(cols[i][1])}{' ' + col_type if col_type else ''}")
        pks = [quote_identifier(cols[i][1]) for i in own if i in pk_cols]
        if pks:
            lines.append(f"  PRIMARY KEY ({', '.join(pks)})")
        for src, ref in schema.foreign_keys:
            if src in own and ref in shown and cols[ref][0] in visible:
                ref_table = quote_identifier(schema.table_names_original[cols[ref][0]])
                lines.append(
                    f"  FOREIGN KEY ({quote_identifier(cols[src][1])}) "
                    f"REFERENCES {ref_table}({quote_identifier(cols[ref][1])})"
                )
        statements.append(
            f"CREATE TABLE {quote_identifier(table)} (\n" + ",\n".join(lines) + "\n);"
        )
    return "\n\n".join(statements)
