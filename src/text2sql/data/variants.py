"""Schema-prompt variants for the SQL-4 schema-linking ablation (design §6; P1-R10).

* ``full``    - every table and column (the prompt used everywhere else, unchanged).
* ``tables``  - only the tables the gold query reads, all their columns.
* ``columns`` - those tables with only the columns the gold query uses, plus primary/foreign keys.
* ``samples`` - the full schema plus the first 3 rows of every table.

``tables`` and ``columns`` are **oracle** linkings: they read the gold SQL, so their scores are
upper bounds on what a schema linker could give, never the result of a usable system. ``samples``
uses only database content that is available at inference time.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import sqlglot
from sqlglot import exp

from text2sql.data.schema import quote_identifier, serialize_schema
from text2sql.data.spider import TableSchema
from text2sql.eval.taxonomy import as_strings
from text2sql.sql.executor import execute_read_only

SchemaVariant = Literal["full", "tables", "columns", "samples"]
SAMPLE_ROWS = 3
MAX_CELL_CHARS = 40
_DOUBLE_QUOTED = re.compile(r'"([^"]*)"')


def gold_tables(sql: str, schema: TableSchema) -> list[int]:
    tree = sqlglot.parse_one(as_strings(sql), read="sqlite")
    names = {t.name.lower() for t in tree.find_all(exp.Table)}
    return [i for i, n in enumerate(schema.table_names_original) if n.lower() in names]


def gold_columns(sql: str, schema: TableSchema, tables: list[int]) -> set[int]:
    """Column indices kept by ``columns``: names the query uses in the kept tables, plus keys.

    Matching is by name over the kept tables (a small superset when two tables share a column
    name), so a needed column is never dropped. A double-quoted token also counts as a possible
    column name. ``SELECT *`` (not ``count(*)``) keeps every column.
    """
    tree = sqlglot.parse_one(as_strings(sql), read="sqlite")
    cols = schema.column_names_original
    in_tables = {i for i, (t, _) in enumerate(cols) if t in tables}
    if any(not isinstance(s.parent, exp.Count) for s in tree.find_all(exp.Star)):
        return in_tables
    names = {c.name.lower() for c in tree.find_all(exp.Column)}
    names |= {m.lower() for m in _DOUBLE_QUOTED.findall(sql)}
    keep = {i for i in in_tables if cols[i][1].lower() in names}
    for pk in schema.primary_keys:
        keep |= {i for i in (pk if isinstance(pk, tuple) else (pk,)) if i in in_tables}
    for src, ref in schema.foreign_keys:
        if src in in_tables and ref in in_tables:
            keep |= {src, ref}
    for t in tables:  # e.g. count(*) on a table without keys: a table needs at least one column
        own = [i for i in sorted(in_tables) if cols[i][0] == t]
        if own and not keep.intersection(own):
            keep.add(own[0])
    return keep


def _cell(value: object) -> str:
    text = "NULL" if value is None else str(value).replace("\n", " ").replace("*/", "* /")
    return text if len(text) <= MAX_CELL_CHARS else text[: MAX_CELL_CHARS - 3] + "..."


def sample_block(schema: TableSchema, table: int, db: Path) -> str:
    """The first rows of one table as a SQL comment (read-only, through the executor)."""
    name = schema.table_names_original[table]
    # Columns by name, so the header always labels the right values (the database's own column
    # order may differ from tables.json).
    names = [quote_identifier(n) for t, n in schema.column_names_original if t == table]
    query = f"SELECT {', '.join(names)} FROM {quote_identifier(name)}"  # noqa: S608 - schema names
    r = execute_read_only(db, query, row_cap=SAMPLE_ROWS)
    if not r.ok or not r.rows:
        return ""
    header = " | ".join(n for t, n in schema.column_names_original if t == table)
    lines = [" | ".join(_cell(v) for v in row) for row in r.rows[:SAMPLE_ROWS]]
    return "/* example rows:\n" + "\n".join([header, *lines]) + "\n*/"


def variant_ddl(variant: SchemaVariant, schema: TableSchema, gold_sql: str, db: Path) -> str:
    """Schema text of one prompt variant for one question."""
    if variant == "full":
        return serialize_schema(schema)
    if variant == "samples":
        blocks = []
        for t in range(len(schema.table_names_original)):
            ddl = serialize_schema(schema, [t], fk_tables=range(len(schema.table_names_original)))
            sample = sample_block(schema, t, db)
            blocks.append(f"{ddl}\n{sample}" if sample else ddl)
        return "\n\n".join(blocks)
    tables = gold_tables(gold_sql, schema)
    if not tables:
        raise ValueError("no schema table found in the gold query")
    if variant == "tables":
        return serialize_schema(schema, tables)
    return serialize_schema(schema, tables, columns=gold_columns(gold_sql, schema, tables))
