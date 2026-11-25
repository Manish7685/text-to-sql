"""Spike data, stub reward and the approved go/no-go rule (owner decision F)."""

from __future__ import annotations

from pathlib import Path

import pytest

from text2sql.config import SpikeConfig
from text2sql.spike import toy
from text2sql.spike.decision import TrialResult, completion_blockers, decide, length_scale
from text2sql.spike.reward_stub import completion_text, stub_reward
from text2sql.sql.executor import execute_read_only


def test_toy_gold_sql_all_execute_with_rows(tmp_path: Path) -> None:
    db = toy.build_toy_db(tmp_path / "toy.sqlite")
    qs = toy.questions()
    assert len(qs) == 16
    for q in qs:
        r = execute_read_only(db, q.sql)
        assert r.ok and r.rows, q.question


def test_schema_ddl_and_distractors() -> None:
    ddl = toy.schema_ddl()
    assert ddl.count("CREATE TABLE") == 7 and "INSERT" not in ddl and "--" not in ddl
    assert len(toy.distractor_tables()) == 12


def test_stub_reward_scores(tmp_path: Path) -> None:
    db = str(toy.build_toy_db(tmp_path / "toy.sqlite"))
    completions = [
        "```sql\nSELECT COUNT(*) FROM books\n```",  # format + executes
        "Answer:\n```sql\nSELECT COUNT(*) FROM books\n```",  # executes only
        "```sql\nSELECT nope FROM books\n```",  # format only
        "```sql\nDELETE FROM books\n```",  # format only (rejected)
        "no sql",
        [{"role": "assistant", "content": "```sql\nSELECT 1\n```"}],  # chat-format completion
    ]
    scores = stub_reward(completions, db_path=[db] * len(completions))
    assert scores == [1.0, 0.5, 0.5, 0.5, 0.0, 1.0]
    assert completion_text(42) == "42"


def _grpo(g: int, sec: float | None, ok: bool = True, mean: float | None = 192.0) -> TrialResult:
    return TrialResult(
        kind="grpo", backend="unsloth_vllm", group_size=g, ok=ok, oom=not ok,
        error=None if ok else "CUDA out of memory", sec_per_step_median=sec,
        mean_completion_tokens=mean, max_completion_tokens=192,
    )  # fmt: skip


CFG = SpikeConfig()  # 300 steps, 6 sessions x 3 h = 18 h budget


def test_grpo_when_g4_fits_within_budget() -> None:
    d = decide([_grpo(4, 60.0), _grpo(8, None, ok=False)], CFG)  # 60 s x 300 = 5 h
    assert d.method == "GRPO" and d.projected_hours == pytest.approx(5.0)
    assert d.projected_sessions == 2 and d.backend == "unsloth_vllm"


def test_dpo_when_g4_ooms() -> None:
    d = decide([_grpo(4, None, ok=False), _grpo(6, None, ok=False)], CFG)
    assert d.method == "DPO" and "OOM" in d.reason and d.projected_hours is None


def test_dpo_when_projection_exceeds_budget() -> None:
    d = decide([_grpo(4, 240.0)], CFG)  # 240 s x 300 = 20 h > 18 h
    assert d.method == "DPO" and d.projected_hours == pytest.approx(20.0)


def test_boundary_is_inclusive() -> None:
    assert decide([_grpo(4, 216.0)], CFG).method == "GRPO"  # exactly 18 h


def test_short_completions_make_projection_conservative() -> None:
    t = _grpo(4, 100.0, mean=96.0)  # half-length completions -> scale 2
    assert length_scale(t) == 2.0
    d = decide([t], CFG)
    assert d.projected_hours == pytest.approx(100 * 2 * 300 / 3600)
    assert length_scale(_grpo(4, 1.0, mean=None)) == 4.0
    assert length_scale(_grpo(4, 1.0, mean=10.0)) == 4.0  # capped
    assert length_scale(_grpo(4, 1.0, mean=300.0)) == 1.0  # never below 1


def test_only_g4_counts_for_the_decision() -> None:
    d = decide([_grpo(6, 10.0), _grpo(8, 10.0)], CFG)
    assert d.method == "INCONCLUSIVE" and "no trial" in d.reason


def test_environment_failures_are_inconclusive_not_dpo() -> None:
    broken = _grpo(4, None, ok=False).model_copy(update={"oom": False, "error": "ImportError"})
    d = decide([broken], CFG)
    assert d.method == "INCONCLUSIVE"
    # One backend with real OOM evidence is enough for DPO, even if another failed to import.
    d2 = decide([broken, _grpo(4, None, ok=False)], CFG)
    assert d2.method == "DPO"


def test_spike_completes_only_with_decision_and_verified_resume() -> None:
    go = decide([_grpo(4, 60.0)], CFG)
    assert completion_blockers(go, resume_ok=True) == []
    assert "resume_check.json missing" in completion_blockers(go, resume_ok=None)[0]
    assert "resume check failed" in completion_blockers(go, resume_ok=False)[0]
    inconclusive = decide([], CFG)
    assert len(completion_blockers(inconclusive, resume_ok=None)) == 2
