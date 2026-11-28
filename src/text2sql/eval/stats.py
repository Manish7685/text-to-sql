"""Confidence intervals and paired tests for per-question 0/1 scores (design §4).

``paired_cluster_bootstrap``, ``paired_difference_ci``, ``bootstrap_p_value`` and ``holm`` are
copied from the RAG project (``version_aware_rag.retrieval.metrics``, with its tests), as the
design asks. Clusters are Spider databases: questions on the same database are correlated, so
whole databases are resampled. ``mcnemar_exact`` is new: the exact two-sided McNemar test on the
discordant pairs of two systems scored on the same questions.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

DEFAULT_SEED = 20261125


def paired_cluster_bootstrap(
    values: Mapping[str, Sequence[float]],
    clusters: Sequence[str],
    n_resamples: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, float]]:
    """Mean and percentile 95% CI per method, resampling clusters; every method shares every
    resample (paired). NaN items are dropped per method."""
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    keys = sorted(groups)
    rng = random.Random(seed)  # noqa: S311 - statistical resampling, not security
    samples: dict[str, list[float]] = {m: [] for m in values}
    for _ in range(n_resamples):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        idx = [i for k in pick for i in groups[k]]
        for m, vals in values.items():
            xs = [vals[i] for i in idx if not math.isnan(vals[i])]
            samples[m].append(sum(xs) / len(xs) if xs else math.nan)
    out = {}
    for m, vals in values.items():
        xs = [v for v in vals if not math.isnan(v)]
        s = sorted(v for v in samples[m] if not math.isnan(v))
        lo = s[int(0.025 * (len(s) - 1))] if s else math.nan
        hi = s[int(0.975 * (len(s) - 1))] if s else math.nan
        out[m] = {
            "mean": sum(xs) / len(xs) if xs else math.nan,
            "ci_low": lo,
            "ci_high": hi,
            "n": len(xs),
        }
    return out


def paired_difference_ci(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[str],
    n_resamples: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Mean of (b - a) with a percentile 95% CI from the same paired cluster resamples."""
    diff = [
        y - x if not (math.isnan(x) or math.isnan(y)) else math.nan
        for x, y in zip(a, b, strict=True)
    ]
    return paired_cluster_bootstrap({"diff": diff}, clusters, n_resamples, seed)["diff"]


def bootstrap_p_value(
    diff: Sequence[float],
    clusters: Sequence[str],
    n_resamples: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> float:
    """Two-sided paired cluster bootstrap p-value for a mean difference of zero: twice the smaller
    share of resampled means on either side of zero (capped at 1)."""
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    keys = sorted(groups)
    rng = random.Random(seed)  # noqa: S311 - statistical resampling, not security
    le = ge = total = 0
    for _ in range(n_resamples):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        xs = [diff[i] for k in pick for i in groups[k] if not math.isnan(diff[i])]
        if not xs:
            continue
        mean = sum(xs) / len(xs)
        total += 1
        le += mean <= 0
        ge += mean >= 0
    if total == 0:
        return math.nan
    return min(1.0, 2 * min(le, ge) / total)


def holm(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm-Bonferroni step-down: which hypotheses are rejected at family-wise level ``alpha``.
    NaN p-values are never rejected."""
    ordered = sorted((p, k) for k, p in p_values.items() if not math.isnan(p))
    rejected = {k: False for k in p_values}
    m = len(ordered)
    for rank, (p, k) in enumerate(ordered):
        if p > alpha / (m - rank):
            break
        rejected[k] = True
    return rejected


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, float]:
    """Exact two-sided McNemar test: binomial test of the discordant pairs at p = 0.5.

    ``a_only`` = questions only A got right, ``b_only`` = only B. With n = a_only + b_only, the
    p-value is ``min(1, 2 * P(X <= min(a_only, b_only)))`` for X ~ Binomial(n, 0.5); 1.0 if n = 0.
    """
    a_only = sum(1 for a, b in zip(a_correct, b_correct, strict=True) if a and not b)
    b_only = sum(1 for a, b in zip(a_correct, b_correct, strict=True) if b and not a)
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"a_only": float(a_only), "b_only": float(b_only), "p_value": p}
