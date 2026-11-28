"""Dataset statistics per split: sizes, lengths, SQL constructs and schema shape (SQL-2).

SQL constructs are detected from the sqlglot parse tree, not by keyword search, so a word like
"order" inside a string literal is not counted. Spider's official difficulty levels (easy /
medium / hard / extra) come from the official evaluator and are added by the harness step.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence
from typing import Any

import sqlglot
from sqlglot import exp

from text2sql.data.spider import Manifest, SpiderExample, TableSchema

CONSTRUCTS = (
    "join", "where", "group_by", "having", "order_by", "limit", "aggregate", "distinct",
    "like", "nested_select", "set_operation",
)  # fmt: skip


def sql_constructs(sql: str) -> set[str]:
    """Which SQL constructs a query uses (empty set if sqlglot cannot parse it)."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return set()
    found: set[str] = set()
    checks: dict[str, type[exp.Expr]] = {
        "join": exp.Join,
        "where": exp.Where,
        "group_by": exp.Group,
        "having": exp.Having,
        "order_by": exp.Order,
        "limit": exp.Limit,
        "aggregate": exp.AggFunc,
        "distinct": exp.Distinct,
        "like": exp.Like,
        "set_operation": exp.SetOperation,
    }
    for name, node in checks.items():
        if tree.find(node) is not None:
            found.add(name)
    # A SELECT nested inside another SELECT (subquery), not a branch of UNION/INTERSECT/EXCEPT.
    for select in tree.find_all(exp.Select):
        parent = select.parent
        if parent is not None and not isinstance(parent, exp.SetOperation):
            found.add("nested_select")
            break
    return found


def _summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "min": float(min(values)),
        "median": float(statistics.median(values)),
        "mean": round(statistics.fmean(values), 2),
        "max": float(max(values)),
    }


def split_stats(examples: list[SpiderExample], tables: dict[str, TableSchema]) -> dict[str, Any]:
    per_db = Counter(e.db_id for e in examples)
    constructs: Counter[str] = Counter()
    n_constructs = []
    for e in examples:
        found = sql_constructs(e.query)
        constructs.update(found)
        n_constructs.append(len(found))
    dbs = sorted(per_db)
    n_tables = [len(tables[d].table_names_original) for d in dbs]
    n_columns = [len(tables[d].column_names_original) - 1 for d in dbs]  # minus the "*" entry
    n_fks = [len(tables[d].foreign_keys) for d in dbs]
    n = len(examples)
    return {
        "n_questions": n,
        "n_databases": len(dbs),
        "questions_per_database": _summary(list(per_db.values())),
        "question_words": _summary([len(e.question.split()) for e in examples]),
        "question_chars": _summary([len(e.question) for e in examples]),
        "sql_chars": _summary([len(e.query) for e in examples]),
        "sql_tokens": _summary([len(e.query.split()) for e in examples]),
        "constructs_per_query": _summary(n_constructs),
        "construct_share": {c: round(constructs[c] / n, 4) if n else 0.0 for c in CONSTRUCTS},
        "tables_per_database": _summary(n_tables),
        "columns_per_database": _summary(n_columns),
        "foreign_keys_per_database": _summary(n_fks),
    }


def dataset_stats(
    manifest: Manifest,
    examples: dict[str, list[SpiderExample]],
    tables: dict[str, TableSchema],
) -> dict[str, Any]:
    return {
        "dataset": manifest.dataset,
        "zip_sha256": manifest.zip_sha256,
        "config_hash": manifest.config_hash,
        "excluded": len(manifest.excluded),
        "splits": {name: split_stats(ex, tables) for name, ex in examples.items()},
    }
