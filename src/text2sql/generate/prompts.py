"""Few-shot selection and prompt assembly for the SQL-2 baselines (design §4).

Few-shot demonstrations are fixed: the same ``k`` train examples for every question and every
model (base few-shot and Gemini get identical messages). They are drawn with a fixed seed from
the **train split only**, one per difficulty level (easy, medium, hard, ...), each from a
different database, so no demonstration shares a database with any val or test question.
Each demonstration shows only the tables its own gold SQL uses, to keep prompts short; the
question being answered always gets its database's full schema.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import sqlglot
from sqlglot import exp

from text2sql.data.schema import serialize_schema
from text2sql.data.spider import Manifest, SpiderExample, TableSchema, db_path
from text2sql.data.variants import SchemaVariant, variant_ddl
from text2sql.eval.harness import DIFFICULTIES
from text2sql.eval.official import SpiderEvaluator
from text2sql.generate.runner import PromptItem
from text2sql.prompting import Shot, build_messages


def referenced_tables(sql: str, schema: TableSchema) -> list[int]:
    """Indices (in ``tables.json`` order) of the tables a query reads."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return []
    names = {t.name.lower() for t in tree.find_all(exp.Table)}
    return [i for i, n in enumerate(schema.table_names_original) if n.lower() in names]


def select_shots(
    train: Sequence[SpiderExample],
    tables: dict[str, TableSchema],
    root: Path,
    evaluator: SpiderEvaluator,
    *,
    k: int = 3,
    seed: int = 1234,
    max_schema_chars: int = 1500,
) -> list[Shot]:
    """``k`` demonstrations, one per difficulty level in turn, from distinct databases."""
    if k == 0:
        return []
    pool = sorted(train, key=lambda e: e.id)
    random.Random(seed).shuffle(pool)  # noqa: S311 - reproducible sampling, not security
    levels = [DIFFICULTIES[i % len(DIFFICULTIES)] for i in range(k)]
    shots: list[Shot] = []
    used_dbs: set[str] = set()
    for level in levels:
        for e in pool:
            if e.db_id in used_dbs:
                continue
            if evaluator.difficulty(e.query, db_path(root, e.db_id)) != level:
                continue
            idx = referenced_tables(e.query, tables[e.db_id])
            if not idx:
                continue
            ddl = serialize_schema(tables[e.db_id], idx)
            if len(ddl) > max_schema_chars:
                continue
            shots.append(
                Shot(id=e.id, db_id=e.db_id, schema_ddl=ddl, question=e.question, sql=e.query)
            )
            used_dbs.add(e.db_id)
            break
        else:
            raise ValueError(f"no train example of difficulty {level!r} fits the shot filters")
    return shots


def check_shots(shots: Sequence[Shot], manifest: Manifest) -> None:
    """Raise if a demonstration is not a train example or shares a database with val/test."""
    train_ids = set(manifest.splits["train"].ids)
    held_out = set(manifest.splits["val"].db_ids) | set(manifest.splits["test"].db_ids)
    for s in shots:
        if s.id not in train_ids:
            raise ValueError(f"shot {s.id} is not in the train split")
        if s.db_id in held_out:
            raise ValueError(f"shot {s.id} uses held-out database {s.db_id}")


def select_subset(
    examples: Sequence[SpiderExample],
    difficulty: dict[str, str],
    size: int,
    seed: int,
) -> list[SpiderExample]:
    """A fixed, seeded subset stratified by difficulty (proportional), in original order.

    Used only if a baseline cannot be run on the full split (e.g. the Gemini free tier's
    20 requests/day); other systems can then be compared on exactly the same subset.
    """
    if size >= len(examples):
        return list(examples)
    by_level: dict[str, list[SpiderExample]] = {}
    for e in examples:
        by_level.setdefault(difficulty[e.id], []).append(e)
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    quotas = {lv: round(size * len(xs) / len(examples)) for lv, xs in by_level.items()}
    while sum(quotas.values()) != size:  # fix rounding drift on the largest level
        biggest = max(by_level, key=lambda lv: len(by_level[lv]))
        quotas[biggest] += 1 if sum(quotas.values()) < size else -1
    chosen: set[str] = set()
    for lv, xs in sorted(by_level.items()):
        chosen.update(e.id for e in rng.sample(xs, quotas[lv]))
    return [e for e in examples if e.id in chosen]


def build_prompt_items(
    examples: Sequence[SpiderExample],
    tables: dict[str, TableSchema],
    shots: Sequence[Shot],
    variant: SchemaVariant = "full",
    root: Path | None = None,
) -> list[PromptItem]:
    cache: dict[str, str] = {}
    items = []
    if variant != "full":  # SQL-4 ablation: the schema text depends on the question
        if root is None:
            raise ValueError("schema variants need the Spider root")
        for e in examples:
            ddl = variant_ddl(variant, tables[e.db_id], e.query, db_path(root, e.db_id))
            items.append(PromptItem(e.id, build_messages(ddl, e.question, shots=shots)))
        return items
    for e in examples:
        if e.db_id not in cache:
            cache[e.db_id] = serialize_schema(tables[e.db_id])
        items.append(PromptItem(e.id, build_messages(cache[e.db_id], e.question, shots=shots)))
    return items
