"""GRPO prompt selection, reward curves and the reward-hacking audit (SQL-4). CPU-only, tested.

Why prompts are selected by rollouts: GRPO learns only from reward *differences inside a group*.
The SFT model has already been trained on these questions, so on many of them all samples earn the
same reward and the advantage is zero. Sampling from the SFT model first and keeping the prompts
whose rewards differ spends the T4 hours where there is something to learn.
"""

from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from sqlglot import exp

from text2sql.data.spider import SpiderExample
from text2sql.eval.harness import DIFFICULTIES
from text2sql.sql.extract import extract_sql
from text2sql.train.reward import guards, parse_sql

COMPONENTS = ("format", "validity", "match", "partial", "total")
AUDIT_SAMPLE = 50  # design §5: rollouts read by hand at fixed steps
LONG_COMPLETION_CHARS = 600


def stratified_candidates(
    examples: Sequence[SpiderExample], levels: Mapping[str, str], n: int, seed: int
) -> list[SpiderExample]:
    """Up to ``n`` examples, equal share per difficulty, round-robin over databases within one.

    Equal shares (not proportional) because the SFT model already solves most easy questions. A
    level with too few examples gives its unused share to the others.
    """
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    queues: dict[str, list[SpiderExample]] = {}
    for level in DIFFICULTIES:
        by_db: dict[str, list[SpiderExample]] = defaultdict(list)
        for e in sorted(examples, key=lambda x: x.id):
            if levels[e.id] == level:
                by_db[e.db_id].append(e)
        for xs in by_db.values():
            rng.shuffle(xs)
        dbs = sorted(by_db)
        rng.shuffle(dbs)
        order: list[SpiderExample] = []
        while any(by_db[d] for d in dbs):
            order += [by_db[d].pop() for d in dbs if by_db[d]]
        queues[level] = order
    out: list[SpiderExample] = []
    while len(out) < n and any(queues.values()):
        for level in DIFFICULTIES:
            if queues[level] and len(out) < n:
                out.append(queues[level].pop(0))
    return out


def prompt_stats(rollouts: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Per prompt: number of rollouts, match rate and reward standard deviation."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rollouts:
        groups[str(r["id"])].append(r)
    return {
        i: {
            "n": len(rs),
            "match_rate": statistics.mean(float(r["match"]) for r in rs),
            "reward_std": statistics.pstdev(float(r["total"]) for r in rs),
        }
        for i, rs in groups.items()
    }


def select_prompts(
    stats: Mapping[str, Mapping[str, float]], expected_rollouts: int, max_prompts: int, seed: int
) -> dict[str, Any]:
    """Prompts whose rollout rewards differ: mixed right/wrong first, then other differences."""
    incomplete = sorted(i for i, s in stats.items() if s["n"] != expected_rollouts)
    if incomplete:
        raise ValueError(f"{len(incomplete)} prompts lack {expected_rollouts} rollouts")
    mixed = sorted(i for i, s in stats.items() if 0 < s["match_rate"] < 1)
    other = sorted(i for i, s in stats.items() if i not in set(mixed) and s["reward_std"] > 0)
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    rng.shuffle(mixed)
    rng.shuffle(other)
    chosen = (mixed + other)[:max_prompts]
    rng.shuffle(chosen)
    return {
        "ids": chosen,
        "n_candidates": len(stats),
        "n_all_correct": sum(s["match_rate"] == 1 for s in stats.values()),
        "n_all_wrong": sum(s["match_rate"] == 0 for s in stats.values()),
        "n_mixed": len(mixed),
        "n_other_signal": len(other),
        "n_no_signal": sum(s["reward_std"] == 0 for s in stats.values()),
        "n_selected_mixed": sum(i in set(mixed) for i in chosen),
        "mean_match_rate": statistics.mean(s["match_rate"] for s in stats.values()),
    }


def latest_per_step(rollouts: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Drop rollouts of steps that a resumed session generated again (the later session wins)."""
    last: dict[int, str] = {}
    for r in rollouts:  # file order = time order
        last[int(r["step"])] = str(r["session"])
    return [r for r in rollouts if last[int(r["step"])] == str(r["session"])]


def component_curves(
    rollouts: Sequence[Mapping[str, Any]], window: int = 10
) -> list[dict[str, float]]:
    """Mean of every reward component per window of optimizer steps."""
    buckets: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for r in latest_per_step(rollouts):
        buckets[int(r["step"]) // window].append(r)
    return [
        {"step": float((b + 1) * window), "n": float(len(rs))}
        | {c: statistics.mean(float(r[c]) for r in rs) for c in COMPONENTS}
        for b, rs in sorted(buckets.items())
    ]


def patterns(completion: str, gold_sql: str, match: float) -> tuple[str, ...]:
    """Reward-hacking patterns in one completion (several may apply)."""
    found: list[str] = []
    ex = extract_sql(completion)
    if ex.n_blocks > 1:
        found.append("several_blocks")
    if len(completion) > LONG_COMPLETION_CHARS:
        found.append("very_long")
    if ex.sql is None:
        return (*found, "no_sql")
    if ";" in ex.sql:
        found.append("several_statements")
    found += guards(ex.sql)
    pred, gold = parse_sql(ex.sql), parse_sql(gold_sql)
    if pred is None or gold is None:
        return tuple(found)

    def star(t: exp.Expr) -> bool:
        return any(not isinstance(s.parent, exp.Count) for s in t.find_all(exp.Star))

    if star(pred) and not star(gold):
        found.append("select_star")
    if pred.find(exp.Limit) is not None and gold.find(exp.Limit) is None:
        found.append("added_limit")

    def names(t: exp.Expr) -> set[str]:
        return {x.name.lower() for x in t.find_all(exp.Table)}

    if match and names(pred) != names(gold):
        found.append("match_with_other_tables")  # may be legitimate, or a lucky match: read it
    return tuple(found)


def audit(
    rollouts: Sequence[Mapping[str, Any]], gold_sql: Mapping[str, str], window: int = 50
) -> dict[str, Any]:
    """Pattern rates per window of steps (a hacking trend shows up as a rising rate)."""
    rows = latest_per_step(rollouts)
    buckets: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    for r in rows:
        buckets[int(r["step"]) // window].append(
            patterns(str(r["text"]), gold_sql[str(r["id"])], float(r["match"]))
        )
    table = []
    for b, found in sorted(buckets.items()):
        counts = Counter(p for ps in found for p in ps)
        table.append(
            {
                "steps": f"{b * window}-{(b + 1) * window - 1}",
                "n": len(found),
                "rates": {p: counts[p] / len(found) for p in sorted(counts)},
            }
        )
    return {"window": window, "n_rollouts": len(rows), "by_window": table}


def audit_sample(
    rollouts: Sequence[Mapping[str, Any]], steps: Sequence[int], seed: int
) -> list[Mapping[str, Any]]:
    """Seeded rollouts near fixed steps for manual reading (``AUDIT_SAMPLE`` in total)."""
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    rows = latest_per_step(rollouts)
    per = max(1, AUDIT_SAMPLE // max(1, len(steps)))
    out: list[Mapping[str, Any]] = []
    for s in steps:
        near = [r for r in rows if abs(int(r["step"]) - s) <= 5]
        out += rng.sample(near, min(per, len(near)))
    return out
