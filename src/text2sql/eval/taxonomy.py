"""Error taxonomy for failed predictions (SQL-2 step 6). Multi-label, deterministic.

A failure is any item with EX = 0. Each failure gets every label whose rule fires (labels are
not exclusive: one query can link the wrong column *and* miss a GROUP BY). Sources:

1. **Outcome** (from the harness): ``no_sql``, ``generation_error``, ``syntax_error``,
   ``rejected``, ``timeout``, ``execution_error``, ``empty_result``.
2. **Execution error text**: ``no such column`` / ``no such table`` (schema linking),
   ``ambiguous column`` (join), ``misuse of aggregate`` (aggregation).
3. **Official per-clause comparison** (``partial_f1`` from the vendored evaluator), used ONLY when
   the official parser could read the prediction (``em_parsed``). Upstream compares an unparsable
   prediction against an empty query, so its clause scores would all be 0 and are not evidence.
4. **Structural comparison with sqlglot** (no schema needed, so it also covers predictions the
   official parser rejects): tables used, number of joins, aggregate functions, and presence of
   WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, nested SELECT and set operations.
5. **Values**: the official exact-set match ignores literal values, so EM = 1 with EX = 0 means
   the structure matches and the values (or row order) are wrong.

``wrong_database`` is listed for completeness and is structurally 0: in this protocol the database
is part of the input, so the model cannot pick a different one.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import sqlglot
from sqlglot import exp

from text2sql.data.schema import serialize_schema
from text2sql.data.spider import SpiderExample, TableSchema
from text2sql.data.stats import sql_constructs
from text2sql.eval.records import ItemResult

CATEGORIES = (
    "schema_linking",  # umbrella: any of the four below
    "unknown_column", "unknown_table", "column_selection", "table_selection",
    "join", "aggregation", "filter", "group_having", "order_limit", "nested_or_set",
    "values_or_literals", "syntax_or_format", "execution_failure", "empty_result",
    "generation_failure", "wrong_database", "other",
)  # fmt: skip
DEFINITIONS = {
    "schema_linking": "any column/table linking error (the four labels below)",
    "unknown_column": "SQLite error 'no such column': a column that does not exist where used",
    "unknown_table": "SQLite error 'no such table'",
    "column_selection": "wrong columns: official SELECT mismatch (parsed predictions), a column "
    "the gold query does not use, or a different number of SELECT expressions (sqlglot)",
    "table_selection": "the set of tables read differs from the gold query",
    "join": "different number of joins with the same tables, or an ambiguous-column error",
    "aggregation": "aggregate functions differ, the official SELECT differs only in aggregates, "
    "or SQLite reports aggregate misuse",
    "filter": "WHERE present/absent or number-of-conditions mismatch, or official WHERE mismatch",
    "group_having": "GROUP BY / HAVING present/absent mismatch or official GROUP mismatch",
    "order_limit": "ORDER BY / LIMIT present/absent mismatch or official ORDER mismatch",
    "nested_or_set": "nested SELECT or INTERSECT/UNION/EXCEPT mismatch, or official IUEN mismatch",
    "values_or_literals": "official exact match (which ignores values) is 1 but EX is 0, or the "
    "prediction uses a literal the gold query does not (e.g. 'Haiti' vs 'haiti'; SQLite compares "
    "case-sensitively)",
    "syntax_or_format": "unparsable or rejected SQL",
    "execution_failure": "any SQLite runtime error or timeout",
    "empty_result": "executed, returned no rows while the gold query returns rows",
    "generation_failure": "no ```sql block or the model call failed",
    "wrong_database": "not applicable: the database is given in this protocol (always 0)",
    "other": "a failure no rule explains (structure and clauses look the same)",
}


_DOUBLE_QUOTED = re.compile(r'"([^"]*)"')


def as_strings(sql: str) -> str:
    """Treat double-quoted tokens as string values, as SQLite does for Spider's gold SQL
    (``WHERE Language = "English"``) and as the official evaluator's tokenizer does."""
    return _DOUBLE_QUOTED.sub(lambda m: "'" + m.group(1).replace("'", "''") + "'", sql)


def _parse(sql: str | None) -> exp.Expr | None:
    if not sql:
        return None
    try:
        return sqlglot.parse_one(as_strings(sql), read="sqlite")
    except sqlglot.errors.ParseError:
        return None


def _tables(tree: exp.Expr) -> set[str]:
    return {t.name.lower() for t in tree.find_all(exp.Table)}


def _aggs(tree: exp.Expr) -> Counter[str]:
    return Counter(type(a).__name__.lower() for a in tree.find_all(exp.AggFunc))


def _columns(tree: exp.Expr) -> set[str]:
    """Column names used outside JOIN ... ON conditions (join keys belong to the table/join
    labels); table aliases dropped; SELECT aliases are not columns."""
    aliases = {a.alias.lower() for a in tree.find_all(exp.Alias)}
    names = {c.name.lower() for c in tree.find_all(exp.Column) if c.find_ancestor(exp.Join) is None}
    return names - aliases - {"*"}


def _n_selected(tree: exp.Expr) -> int:
    return len(tree.selects) if isinstance(tree, exp.Query) else 0


def _group_columns(tree: exp.Expr) -> set[str]:
    """GROUP BY column names over every SELECT (including INTERSECT/UNION branches, subqueries)."""
    return {c.name.lower() for g in tree.find_all(exp.Group) for c in g.find_all(exp.Column)}


_PREDICATES = (
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.Like,
    exp.In,
    exp.Is,
    exp.Between,
)


def _n_conditions(tree: exp.Expr) -> int:
    """Number of comparison predicates inside WHERE clauses (all nesting levels)."""
    return sum(len(list(w.find_all(*_PREDICATES))) for w in tree.find_all(exp.Where))


def _literals(tree: exp.Expr) -> Counter[str]:
    return Counter(str(lit.this) for lit in tree.find_all(exp.Literal))


def categorize(item: ItemResult, gold_sql: str) -> tuple[list[str], str]:
    """(labels, explanation) for one failed item. Raises if the item is correct."""
    if item.ex:
        raise ValueError(f"{item.id} is correct (EX = 1); only failures are categorized")
    labels: set[str] = set()
    notes: list[str] = []
    err = (item.error or "").lower()

    if item.outcome in ("no_sql", "generation_error"):
        labels.add("generation_failure")
        notes.append(item.outcome.replace("_", " "))
    if item.outcome in ("syntax_error", "rejected"):
        labels.add("syntax_or_format")
        notes.append(f"{item.outcome}: {item.error or ''}"[:120])
    if item.outcome in ("execution_error", "timeout"):
        labels.add("execution_failure")
    if item.outcome == "empty_result":
        labels.add("empty_result")
    if "no such column" in err:
        labels.add("unknown_column")
        notes.append(item.error or "")
    if "no such table" in err:
        labels.add("unknown_table")
        notes.append(item.error or "")
    if "ambiguous column" in err:
        labels.add("join")
        notes.append(item.error or "")
    if "misuse of aggregate" in err:
        labels.add("aggregation")
        notes.append(item.error or "")

    if item.em_parsed:  # official clause comparison is meaningful only for parsed predictions
        f1 = item.partial_f1
        clause = []
        if f1.get("select(no AGG)", 1.0) < 1:
            labels.add("column_selection")
            clause.append("SELECT columns")
        elif f1.get("select", 1.0) < 1:
            labels.add("aggregation")
            clause.append("SELECT aggregates")
        if f1.get("where", 1.0) < 1:
            labels.add("filter")
            clause.append("WHERE")
        if f1.get("group", 1.0) < 1 or f1.get("group(no Having)", 1.0) < 1:
            labels.add("group_having")
            clause.append("GROUP BY/HAVING")
        if f1.get("order", 1.0) < 1:
            labels.add("order_limit")
            clause.append("ORDER BY")
        if f1.get("IUEN", 1.0) < 1:
            labels.add("nested_or_set")
            clause.append("INTERSECT/UNION/EXCEPT/nested")
        if clause:
            notes.append("official clause mismatch: " + ", ".join(clause))
        if item.em:
            labels.add("values_or_literals")
            notes.append("same structure as gold (EM ignores values): wrong values or row order")

    gold, pred = _parse(gold_sql), _parse(item.pred_sql)
    if gold is not None and pred is not None:
        g_t, p_t = _tables(gold), _tables(pred)
        if g_t != p_t:
            labels.add("table_selection")
            notes.append(f"tables missing {sorted(g_t - p_t)}, extra {sorted(p_t - g_t)}")
        elif len(list(gold.find_all(exp.Join))) != len(list(pred.find_all(exp.Join))):
            labels.add("join")
            notes.append("same tables, different number of joins")
        if _aggs(gold) != _aggs(pred):
            labels.add("aggregation")
            notes.append(f"aggregates gold {dict(_aggs(gold))} vs pred {dict(_aggs(pred))}")
        g_cols, p_cols = _columns(gold), _columns(pred)
        if p_cols - g_cols:  # a column the gold query does not use = a wrong column choice
            labels.add("column_selection")
            notes.append(
                f"columns not in gold {sorted(p_cols - g_cols)}"
                + (f" (gold uses {sorted(g_cols - p_cols)})" if g_cols - p_cols else "")
            )
        if _n_selected(gold) != _n_selected(pred):
            labels.add("column_selection")
            notes.append(f"SELECT has {_n_selected(pred)} expressions, gold {_n_selected(gold)}")
        if _group_columns(gold) != _group_columns(pred):
            labels.add("group_having")
            notes.append(
                f"GROUP BY {sorted(_group_columns(pred))} vs gold {sorted(_group_columns(gold))}"
            )
        if _literals(pred) - _literals(gold):  # a value the gold query does not use
            labels.add("values_or_literals")
            notes.append(
                f"literals gold {sorted(_literals(gold).elements())} vs pred "
                f"{sorted(_literals(pred).elements())}"
            )
        if _n_conditions(gold) != _n_conditions(pred):
            labels.add("filter")
            notes.append(f"WHERE has {_n_conditions(pred)} conditions, gold {_n_conditions(gold)}")
        g_c, p_c = sql_constructs(gold_sql), sql_constructs(item.pred_sql or "")
        for label, keys in (
            ("filter", ("where",)),
            ("group_having", ("group_by", "having")),
            ("order_limit", ("order_by", "limit")),
            ("nested_or_set", ("nested_select", "set_operation")),
        ):
            diff = [k for k in keys if (k in g_c) != (k in p_c)]
            if diff:
                labels.add(label)
                notes.append(f"{'/'.join(diff)} {'missing' if diff[0] in g_c else 'extra'}")

    if labels & {"unknown_column", "unknown_table", "column_selection", "table_selection"}:
        labels.add("schema_linking")
    content = labels - {"execution_failure", "empty_result", "schema_linking"}
    if not content and item.outcome == "wrong_result":
        labels.add("other")
    if not labels:
        labels.add("other")
    ordered = [c for c in CATEGORIES if c in labels]
    return ordered, "; ".join(dict.fromkeys(n for n in notes if n)) or "no rule matched"


def analyze(
    items: Sequence[ItemResult],
    examples: dict[str, SpiderExample],
    tables: dict[str, TableSchema],
    *,
    n_examples: int = 2,
    seed: int = 1234,
) -> dict[str, Any]:
    """Label counts over failures plus up to ``n_examples`` seeded examples per label."""
    failures = [i for i in items if not i.ex]
    counts: Counter[str] = Counter()
    labelled: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for item in failures:
        ex = examples[item.id]
        labels, why = categorize(item, ex.query)
        counts.update(labels)
        for label in labels:
            labelled[label].append({"item": item, "labels": labels, "why": why, "example": ex})
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    samples: dict[str, list[dict[str, Any]]] = {}
    for label, rows in labelled.items():
        if not rows:
            continue
        picked = rng.sample(rows, min(n_examples, len(rows)))
        samples[label] = [_example(r, tables) for r in sorted(picked, key=lambda r: r["item"].id)]
    n = len(items)
    return {
        "n_items": n,
        "n_failures": len(failures),
        "ex_correct_em_wrong": sum(1 for i in items if i.ex and not i.em),
        "labels": {c: counts.get(c, 0) for c in CATEGORIES},
        "label_share_of_failures": {
            c: round(counts.get(c, 0) / len(failures), 4) if failures else 0.0 for c in CATEGORIES
        },
        "examples": samples,
    }


# Runs whose meta.json ``generation.provider`` is an external API (Gemini, Groq): their
# per-question outputs are never written to the publishable report, only aggregates (SQL-6 step 7).
EXTERNAL_API_PROVIDERS = frozenset({"google-genai", "groq"})
EXAMPLES_WITHHELD_NOTE = (
    "Per-question examples for the external API runs (Groq, Gemini) are not published; "
    "only their aggregate labels and counts are shared."
)


def withhold_examples(result: dict[str, Any]) -> dict[str, Any]:
    """``analyze`` output without per-question examples; every aggregate is kept unchanged."""
    return {**result, "examples": {}, "examples_note": EXAMPLES_WITHHELD_NOTE}


def _example(row: dict[str, Any], tables: dict[str, TableSchema]) -> dict[str, Any]:
    from text2sql.generate.prompts import referenced_tables

    item: ItemResult = row["item"]
    ex: SpiderExample = row["example"]
    schema = tables[ex.db_id]
    idx = referenced_tables(ex.query, schema) or None
    return {
        "id": item.id,
        "db_id": ex.db_id,
        "difficulty": item.difficulty,
        "question": ex.question,
        "relevant_schema": serialize_schema(schema, idx),
        "gold_sql": ex.query,
        "pred_sql": item.pred_sql,
        "outcome": item.outcome,
        "error": item.error,
        "labels": row["labels"],
        "explanation": row["why"],
    }


def to_markdown(runs: dict[str, dict[str, Any]], subset_note: str | None = None) -> str:
    """Label table (share of failures) for every run, definitions, then examples per run."""
    names = list(runs)
    lines = [
        "# Error analysis: " + ", ".join(names),
        "",
        "Multi-label: a failure can have several labels, so shares can exceed 100%.",
        "Labels from execution errors, the official per-clause comparison (parsed predictions "
        "only) and a structural comparison with sqlglot; see `text2sql.eval.taxonomy`.",
        "",
    ]
    if subset_note:
        lines += [subset_note, ""]
    lines += ["| Label | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines.append(
        "| failures / n | "
        + " | ".join(f"{runs[n]['n_failures']} / {runs[n]['n_items']}" for n in names)
        + " |"
    )
    for c in CATEGORIES:
        cells = [
            f"{runs[n]['labels'][c]} ({100 * runs[n]['label_share_of_failures'][c]:.0f}%)"
            for n in names
        ]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append(
        "| EX right, EM wrong (not a failure) | "
        + " | ".join(str(runs[n]["ex_correct_em_wrong"]) for n in names)
        + " |"
    )
    lines += ["", "## Label definitions", ""]
    lines += [f"- **{c}**: {DEFINITIONS[c]}" for c in CATEGORIES]
    withheld = [n for n in names if runs[n].get("examples_note")]
    for n in names:
        if n in withheld:
            continue
        lines += ["", f"## Representative examples: {n}", ""]
        for label, rows in runs[n]["examples"].items():
            r = rows[0]
            lines += [
                f"### {label} - {r['id']} ({r['db_id']}, {r['difficulty']})",
                "",
                f"- **Question:** {r['question']}",
                f"- **Gold:** `{r['gold_sql']}`",
                f"- **Predicted:** `{r['pred_sql']}`",
                f"- **Outcome:** {r['outcome']}" + (f" ({r['error']})" if r["error"] else ""),
                f"- **Labels:** {', '.join(r['labels'])}",
                f"- **Why:** {r['explanation']}",
                "",
                "<details><summary>Relevant schema</summary>",
                "",
                "```sql",
                r["relevant_schema"],
                "```",
                "",
                "</details>",
                "",
            ]
    if withheld:  # one combined note for every external API run, after the local runs' examples
        notes = dict.fromkeys(runs[n]["examples_note"] for n in withheld)
        lines += ["", "## Representative examples: " + " and ".join(withheld), "", *notes]
    return "\n".join(lines).rstrip("\n") + "\n"  # exactly one trailing newline
