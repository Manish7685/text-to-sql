"""Composite execution reward for SQL-4 (design §5; P1-R05...R09). CPU-only and unit-tested.

    total = 0.1 * format + 0.2 * validity + 1.0 * match + 0.3 * partial

* ``format``   - exactly one ```sql block and nothing else (same rule as everywhere).
* ``validity`` - a single read-only SELECT that runs within the timeout.
* ``match``    - the evaluation harness's execution match (official preprocessing and
  ``result_eq``), with ``value_placeholder`` off, as approved for rewards.
* ``partial``  - only without a match: half column overlap, half row overlap with the gold query.

Every wrong answer scores at most 0.6 and every match at least 1.2, so no amount of partial credit
can outrank a correct result (tested).

Guards against reward hacking (each has a test):

* a query that reads no table, or whose SELECT list is constant (``SELECT 3``, ``SELECT 3 FROM t``),
  gets no validity, match or partial credit - 37% of train gold results are a single cell, so
  guessing a number would otherwise pay;
* partial credit is zero when the query returns more than ``max_row_ratio`` times the gold rows
  (``SELECT *`` / cross-join farming), or an empty result;
* several statements, writes and non-SELECT statements are refused on the raw SQL;
* prompts whose gold result is empty are not used for RL at all (any empty result would match).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from text2sql.config import RewardConfig
from text2sql.data.spider import SpiderExample, db_path
from text2sql.eval.official import SpiderEvaluator
from text2sql.eval.taxonomy import as_strings
from text2sql.sql.executor import check_statement, execute_read_only
from text2sql.sql.extract import extract_sql

Row = tuple[Any, ...]


@dataclass(frozen=True)
class RewardParts:
    """Unweighted components in [0, 1], plus the weighted total and the guards that fired."""

    format: float
    validity: float
    match: float
    partial: float
    total: float
    sql: str | None
    guards: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class Gold:
    example: SpiderExample
    rows: tuple[Row, ...]
    columns: frozenset[str]


def parse_sql(sql: str) -> exp.Expr | None:
    try:
        return sqlglot.parse_one(as_strings(sql), read="sqlite")
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError, RecursionError):
        return None


def _outer_select(tree: exp.Expr) -> exp.Select | None:
    while isinstance(tree, exp.SetOperation):
        tree = tree.this
    return tree if isinstance(tree, exp.Select) else tree.find(exp.Select)


def selected_columns(sql: str) -> frozenset[str]:
    """Outer SELECT expressions, lower-cased, without table qualifiers or aliases."""
    tree = parse_sql(sql)
    select = _outer_select(tree) if tree is not None else None
    if select is None:
        return frozenset()
    names = set()
    for e in select.expressions:
        e = e.unalias().copy()
        for col in e.find_all(exp.Column):
            col.set("table", None)
        names.add(e.sql(dialect="sqlite").lower())
    return frozenset(names)


def guards(sql: str) -> tuple[str, ...]:
    """Structural shortcuts that must not be rewarded (empty tuple = none)."""
    tree = parse_sql(sql)
    if tree is None:
        return ()  # cannot be judged here; the executor and the result comparison still apply
    found = []
    if not any(True for _ in tree.find_all(exp.Table)):
        found.append("no_table")
    select = _outer_select(tree)
    if select is not None and not any(
        e.find(exp.Column, exp.Star, exp.AggFunc, exp.Subquery) for e in select.expressions
    ):
        found.append("constant_select")
    return tuple(found)


def jaccard_rows(gold: Iterable[Row], pred: Iterable[Row]) -> float:
    """Multiset Jaccard of rows (column order matters, row order does not)."""
    a = Counter(tuple(map(repr, r)) for r in gold)
    b = Counter(tuple(map(repr, r)) for r in pred)
    union = sum((a | b).values())
    return sum((a & b).values()) / union if union else 0.0


def jaccard_sets(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


class RewardModel:
    """Scores completions for a fixed set of examples; gold queries are executed once, up front."""

    def __init__(
        self,
        examples: Sequence[SpiderExample],
        root: Path,
        evaluator: SpiderEvaluator,
        cfg: RewardConfig,
    ) -> None:
        if evaluator.value_placeholder:
            raise ValueError("rewards need SpiderEvaluator(value_placeholder=False)")
        self.root, self.evaluator, self.cfg = root, evaluator, cfg
        self.golds: dict[str, Gold] = {}
        self.rejected: dict[str, str] = {}
        for e in examples:
            _, g_sql, _ = evaluator.execution_inputs(e.query, e.query)
            r = execute_read_only(
                db_path(root, e.db_id), g_sql, timeout_s=cfg.timeout_s, row_cap=cfg.row_cap
            )
            if not r.ok:
                self.rejected[e.id] = f"gold failed: {r.error_kind}"
            elif not r.rows:
                self.rejected[e.id] = "empty gold result"
            elif len(r.rows) > cfg.max_gold_rows or r.truncated:
                self.rejected[e.id] = "gold result too large"
            elif guards(e.query):
                self.rejected[e.id] = f"gold trips guard {guards(e.query)}"
            else:
                self.golds[e.id] = Gold(e, tuple(r.rows), selected_columns(e.query))

    def score(self, example_id: str, completion: str) -> RewardParts:
        gold = self.golds[example_id]
        ex = extract_sql(completion)
        fmt = 1.0 if ex.format_ok else 0.0
        if ex.sql is None:
            return self._parts(fmt, 0.0, 0.0, 0.0, None, ())
        # Checked on the raw SQL: Spider's preprocessing silently drops everything after the first
        # statement, so the executor alone would never see a second one.
        refused = check_statement(ex.sql)
        if refused is not None:
            return self._parts(fmt, 0.0, 0.0, 0.0, ex.sql, ("refused_statement",), refused)
        fired = guards(ex.sql)
        e = gold.example
        p_sql, _, order = self.evaluator.execution_inputs(ex.sql, e.query)
        r = execute_read_only(
            db_path(self.root, e.db_id),
            p_sql,
            timeout_s=self.cfg.timeout_s,
            row_cap=self.cfg.row_cap,
        )
        if fired or not r.ok:
            return self._parts(fmt, 0.0, 0.0, 0.0, ex.sql, fired, r.error)
        if not r.truncated and self.evaluator.results_equal(list(gold.rows), list(r.rows), order):
            return self._parts(fmt, 1.0, 1.0, 0.0, ex.sql, ())
        partial = 0.0
        if r.truncated or len(r.rows) > self.cfg.max_row_ratio * len(gold.rows):
            fired = ("too_many_rows",)
        elif not r.rows:
            fired = ("empty_result",)
        else:
            partial = 0.5 * jaccard_sets(gold.columns, selected_columns(ex.sql))
            partial += 0.5 * jaccard_rows(gold.rows, r.rows)
        return self._parts(fmt, 1.0, 0.0, partial, ex.sql, fired)

    def _parts(
        self,
        fmt: float,
        valid: float,
        match: float,
        partial: float,
        sql: str | None,
        fired: tuple[str, ...],
        error: str | None = None,
    ) -> RewardParts:
        c = self.cfg
        total = c.w_format * fmt + c.w_validity * valid + c.w_match * match + c.w_partial * partial
        return RewardParts(fmt, valid, match, partial, round(total, 6), sql, fired, error)
