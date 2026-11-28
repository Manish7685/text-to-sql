"""Statistics: the RAG project's bootstrap tests (copied with the code) plus exact McNemar."""

from __future__ import annotations

import math

from text2sql.eval import stats as m


def test_bootstrap_is_seeded_paired_and_cluster_aware() -> None:
    vals = {"a": [1.0, 0.0, 1.0, 0.0], "b": [1.0, 1.0, 1.0, 1.0]}
    clusters = ["s1", "s1", "x", "y"]
    r1 = m.paired_cluster_bootstrap(vals, clusters, 2000, seed=1)
    r2 = m.paired_cluster_bootstrap(vals, clusters, 2000, seed=1)
    assert r1 == r2 and r1["a"]["mean"] == 0.5 and r1["b"]["ci_low"] == r1["b"]["ci_high"] == 1.0
    d = m.paired_difference_ci(vals["a"], vals["b"], clusters, 2000, seed=1)
    assert d["mean"] == 0.5 and d["ci_low"] >= 0.0


def test_bootstrap_handles_nan() -> None:
    r = m.paired_cluster_bootstrap({"a": [math.nan, math.nan]}, ["x", "y"], 50, seed=1)
    assert math.isnan(r["a"]["mean"]) and r["a"]["n"] == 0


def test_holm_step_down_by_hand() -> None:
    assert m.holm({"a": 0.01, "b": 0.04, "c": 0.02}) == {"a": True, "b": True, "c": True}
    assert m.holm({"a": 0.01, "b": 0.03, "c": 0.04}) == {"a": True, "b": False, "c": False}
    assert m.holm({"a": math.nan, "b": 0.001}) == {"a": False, "b": True}


def test_bootstrap_p_value_is_seeded_and_extreme_for_a_constant_shift() -> None:
    clusters = [str(i) for i in range(20)]
    assert m.bootstrap_p_value([0.5] * 20, clusters, 500) == 0.0
    assert m.bootstrap_p_value([0.0] * 20, clusters, 500) == 1.0
    mixed = [0.3, -0.1] * 10
    assert m.bootstrap_p_value(mixed, clusters, 500) == m.bootstrap_p_value(mixed, clusters, 500)
    assert math.isnan(m.bootstrap_p_value([math.nan], ["a"], 10))


def test_mcnemar_exact_by_hand() -> None:
    a = [True] * 5 + [False] * 5
    b = [False] * 5 + [False] * 5
    r = m.mcnemar_exact(a, b)  # 5 discordant pairs, all favour A: p = 2 * (1/2)^5
    assert r == {"a_only": 5.0, "b_only": 0.0, "p_value": 0.0625}
    assert m.mcnemar_exact([True, False], [True, False])["p_value"] == 1.0  # no discordance
    balanced = m.mcnemar_exact([True, False, True, False], [False, True, False, True])
    assert balanced["p_value"] == 1.0
    # 1 vs 7 discordant: p = 2 * (C(8,0) + C(8,1)) / 2^8 = 18/256
    a2 = [True] + [False] * 7
    b2 = [False] + [True] * 7
    assert m.mcnemar_exact(a2, b2)["p_value"] == 18 / 256
