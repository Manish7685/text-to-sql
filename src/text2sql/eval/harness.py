"""The common evaluation harness: one verdict per example, then aggregate metrics (SQL-2).

Every system (base, SFT, RL, Gemini) is scored by :func:`evaluate` on the same split, so
differences come from the models, not the scoring. For each example:

1. Join the prediction with the official example (gold SQL and database come from the dataset
   via the manifest, never from the prediction file). A missing prediction is a
   ``generation_error``: the denominator is always the full split.
2. **EX** - upstream preprocessing, then predicted and gold SQL both run through the read-only
   executor, then upstream's ``result_eq``. This is the official *single-database* execution
   match on the original Spider databases. It is **not** Test Suite Accuracy, which needs the
   separate test-suite database variants.
3. **EM** - upstream exact-set match (a prediction it cannot parse scores 0).
4. **Diagnostics** - outcome category, validity, empty result, timeout, latency. These describe
   engineering behaviour and are reported apart from the two benchmark metrics.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from text2sql.data.spider import SpiderExample, db_path
from text2sql.eval.official import UPSTREAM_COMMIT, SpiderEvaluator
from text2sql.eval.records import ItemResult, Outcome, Prediction
from text2sql.eval.stats import paired_cluster_bootstrap
from text2sql.sql.executor import ExecutionResult, execute_read_only

DIFFICULTIES = ("easy", "medium", "hard", "extra")
_INVALID = frozenset({"syntax_error", "rejected", "no_sql", "generation_error"})
_ERROR_OUTCOME: dict[str, Outcome] = {
    "syntax": "syntax_error",
    "rejected": "rejected",
    "denied": "rejected",
    "timeout": "timeout",
    "execution": "execution_error",
    "missing_db": "execution_error",
}


def scoring_env() -> dict[str, str]:
    """Where scores were computed. SQLite's name resolution differs slightly across versions
    (one Spider dev prediction errors on 3.45 and runs on 3.53), so it is recorded."""
    import platform
    import sqlite3
    import sys

    return {
        "sqlite": sqlite3.sqlite_version,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def harness_version() -> str:
    from text2sql import __version__

    return f"text2sql-{__version__}+spider-eval-{UPSTREAM_COMMIT[:7]}"


class GoldExecutionError(RuntimeError):
    """The gold query failed: the dataset or the environment is broken, not the model."""


def evaluate_item(
    example: SpiderExample,
    prediction: Prediction | None,
    root: Path,
    evaluator: SpiderEvaluator,
    *,
    timeout_s: float = 30.0,
    row_cap: int = 1_000_000,
) -> ItemResult:
    db = db_path(root, example.db_id)
    try:
        difficulty = evaluator.difficulty(example.query, db)
    except Exception as e:  # upstream raises AssertionError/KeyError on SQL it cannot parse
        raise GoldExecutionError(f"{example.id}: official parser rejected the gold SQL: {e}") from e
    base: dict[str, Any] = {
        "id": example.id,
        "db_id": example.db_id,
        "difficulty": difficulty,
        "gen_latency_ms": prediction.gen_latency_ms if prediction else None,
        "model": prediction.model if prediction else None,
    }
    if prediction is None or (prediction.error is not None and prediction.raw_output is None):
        why = "no prediction" if prediction is None else prediction.error
        return _miss(base, "generation_error", None, error=why)
    if prediction.pred_sql is None or not prediction.pred_sql.strip():
        return _miss(base, "no_sql", None, error="no ```sql block in the model output")

    pred_sql = prediction.pred_sql
    p_exec_sql, g_exec_sql, order_matters = evaluator.execution_inputs(pred_sql, example.query)
    gold = execute_read_only(db, g_exec_sql, timeout_s=timeout_s, row_cap=row_cap)
    if not gold.ok:
        raise GoldExecutionError(f"{example.id}: gold SQL failed: {gold.error_kind} {gold.error}")
    pred = execute_read_only(db, p_exec_sql, timeout_s=timeout_s, row_cap=row_cap)
    em = evaluator.exact_match(pred_sql, example.query, example.db_id, db)
    ex = pred.ok and evaluator.results_equal(list(gold.rows), list(pred.rows), order_matters)
    return ItemResult(
        **base,
        outcome=_outcome(pred, gold, ex),
        ex=ex,
        em=em.exact,
        em_parsed=em.parsed,
        pred_sql=pred_sql,
        executed_ok=pred.ok,
        empty_result=pred.ok and not pred.rows,
        truncated=pred.truncated or gold.truncated,
        error_kind=pred.error_kind,
        error=pred.error,
        exec_latency_ms=round(pred.elapsed_ms, 3),
        partial_f1=em.partial_f1,
    )


def _outcome(pred: ExecutionResult, gold: ExecutionResult, ex: bool) -> Outcome:
    if ex:
        return "correct"
    if not pred.ok:
        return _ERROR_OUTCOME.get(pred.error_kind or "execution", "execution_error")
    if not pred.rows and gold.rows:
        return "empty_result"
    return "wrong_result"


def _miss(
    base: dict[str, Any], outcome: Outcome, pred_sql: str | None, error: str | None
) -> ItemResult:
    return ItemResult(
        **base,
        outcome=outcome,
        ex=False,
        em=False,
        em_parsed=False,
        pred_sql=pred_sql,
        executed_ok=False,
        empty_result=False,
        error=error,
    )


def evaluate(
    examples: Sequence[SpiderExample],
    predictions: Iterable[Prediction],
    root: Path,
    evaluator: SpiderEvaluator,
    *,
    timeout_s: float = 30.0,
    row_cap: int = 1_000_000,
) -> list[ItemResult]:
    """Score every example of a split (missing predictions count as failures)."""
    by_id: dict[str, Prediction] = {}
    known = {e.id for e in examples}
    for p in predictions:
        if p.id not in known:
            raise ValueError(f"prediction {p.id} is not in this split")
        # A resumed run may hold several records per id: a completed one wins over failures,
        # otherwise the latest record counts.
        current = by_id.get(p.id)
        if current is None or p.raw_output is not None or current.raw_output is None:
            by_id[p.id] = p
    return [
        evaluate_item(e, by_id.get(e.id), root, evaluator, timeout_s=timeout_s, row_cap=row_cap)
        for e in examples
    ]


def gold_as_predictions(examples: Iterable[SpiderExample]) -> list[Prediction]:
    """Predictions that are exactly the gold SQL (the "gold scores 100%" harness check)."""
    return [
        Prediction(id=e.id, raw_output=f"```sql\n{e.query}\n```", pred_sql=e.query, format_ok=True)
        for e in examples
    ]


# ----------------------------------------------------------------------------- aggregation
def _rate(n: int, total: int) -> float:
    return round(n / total, 4) if total else 0.0


def _latency(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    s = sorted(values)
    return {
        "mean": round(statistics.fmean(s), 3),
        "p50": round(s[(len(s) - 1) // 2], 3),
        "p95": round(s[min(len(s) - 1, int(0.95 * len(s)))], 3),
        "max": round(s[-1], 3),
    }


def summarize(
    items: Sequence[ItemResult], *, n_resamples: int = 10_000, seed: int = 20261125
) -> dict[str, Any]:
    """Aggregate metrics. ``benchmark`` (EX, EM) and ``diagnostics`` are kept separate."""
    n = len(items)
    clusters = [i.db_id for i in items]
    ci = paired_cluster_bootstrap(
        {"ex": [float(i.ex) for i in items], "em": [float(i.em) for i in items]},
        clusters,
        n_resamples,
        seed,
    ) if n else {}  # fmt: skip
    by_diff: dict[str, dict[str, Any]] = {}
    for d in DIFFICULTIES:
        sub = [i for i in items if i.difficulty == d]
        by_diff[d] = {
            "n": len(sub),
            "ex": _rate(sum(i.ex for i in sub), len(sub)),
            "em": _rate(sum(i.em for i in sub), len(sub)),
        }
    per_db: dict[str, list[ItemResult]] = defaultdict(list)
    for i in items:
        per_db[i.db_id].append(i)
    outcomes = Counter(i.outcome for i in items)
    return {
        "n_examples": n,
        "benchmark": {
            "ex_single_db": _rate(sum(i.ex for i in items), n),
            "ex_ci95": [ci["ex"]["ci_low"], ci["ex"]["ci_high"]] if n else None,
            "em": _rate(sum(i.em for i in items), n),
            "em_ci95": [ci["em"]["ci_low"], ci["em"]["ci_high"]] if n else None,
            "by_difficulty": by_diff,
            "ci_method": (
                f"percentile bootstrap over databases, {n_resamples} resamples, seed {seed}"
            ),
            "note": "EX = official single-database execution match on the original Spider "
            "databases; not Test Suite Accuracy.",
        },
        "diagnostics": {
            "outcomes": {k: outcomes.get(k, 0) for k in Outcome.__args__},  # type: ignore[attr-defined]
            # valid = a single read-only query that parses (it may still fail at run time)
            "valid_sql_rate": _rate(sum(i.outcome not in _INVALID for i in items), n),
            # success = executed without any error or timeout (the result may still be wrong)
            "execution_success_rate": _rate(sum(i.executed_ok for i in items), n),
            "invalid_sql_rate": _rate(outcomes["syntax_error"] + outcomes["rejected"], n),
            "execution_error_rate": _rate(outcomes["execution_error"], n),
            "timeout_rate": _rate(outcomes["timeout"], n),
            "empty_result_rate": _rate(sum(i.empty_result for i in items), n),
            "no_sql_rate": _rate(outcomes["no_sql"], n),
            "generation_error_rate": _rate(outcomes["generation_error"], n),
            "em_unparsed_rate": _rate(sum(not i.em_parsed for i in items), n),
            "truncated": sum(i.truncated for i in items),
            "exec_latency_ms": _latency(
                [i.exec_latency_ms for i in items if i.exec_latency_ms is not None]
            ),
            "gen_latency_ms": _latency(
                [i.gen_latency_ms for i in items if i.gen_latency_ms is not None]
            ),
        },
        "per_database": {
            db: {
                "n": len(xs),
                "ex": _rate(sum(i.ex for i in xs), len(xs)),
                "em": _rate(sum(i.em for i in xs), len(xs)),
            }
            for db, xs in sorted(per_db.items())
        },
        "harness_version": harness_version(),
        "scoring_env": scoring_env(),
    }
