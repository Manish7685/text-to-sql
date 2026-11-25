"""Trial records and the approved GRPO-vs-DPO go/no-go rule (owner decision F, design §7).

Rule: choose GRPO iff a trial with group size G=4 completed without running out of memory AND
the projected time for 300 GRPO steps is at most 6 T4 sessions of 3 hours. Otherwise DPO.

DPO needs *evidence*: a G=4 out-of-memory error, or a projection over budget. If every G=4
attempt failed for another reason (broken install, API mismatch, missing GPU), the result is
INCONCLUSIVE: the environment is fixed and the spike re-run, never silently replaced by DPO.

Projection detail: the stub reward does not push completions to full length, so measured step
time can be optimistic. The projection therefore scales the measured time by
``max_completion_tokens / mean_completion_tokens`` (capped at a factor of 4) whenever completions
were shorter than the limit. That overestimates the real cost (prompt processing does not grow
with completion length), so the rule errs towards DPO, never towards a false GRPO claim.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from text2sql.config import Backend, SpikeConfig

TrialKind = Literal["sft", "grpo"]
MAX_LENGTH_SCALE = 4.0


class TrialResult(BaseModel):
    kind: TrialKind
    backend: Backend
    group_size: int | None = None
    ok: bool
    oom: bool = False
    error: str | None = None
    steps: int = 0
    sec_per_step_median: float | None = Field(None, description="excludes the first step")
    peak_allocated_gib: float | None = None
    peak_reserved_gib: float | None = None
    device_used_gib: float | None = Field(None, description="total - free at the end (incl. vLLM)")
    prompt_tokens: int | None = None
    mean_completion_tokens: float | None = None
    max_completion_tokens: int | None = None
    gpu_name: str | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    ignored_config_keys: list[str] = Field(default_factory=list)


class Decision(BaseModel):
    method: Literal["GRPO", "DPO", "INCONCLUSIVE"]
    reason: str
    group_size: int
    backend: Backend | None
    measured_sec_per_step: float | None
    length_scale: float | None
    projected_hours: float | None
    projected_sessions: int | None
    budget_hours: float
    planned_steps: int


def length_scale(trial: TrialResult) -> float:
    if not trial.mean_completion_tokens or not trial.max_completion_tokens:
        return MAX_LENGTH_SCALE
    ratio = trial.max_completion_tokens / trial.mean_completion_tokens
    return min(max(ratio, 1.0), MAX_LENGTH_SCALE)


def decide(trials: list[TrialResult], cfg: SpikeConfig) -> Decision:
    budget = cfg.session_hours * cfg.max_sessions
    g = cfg.decision_group_size
    fits = [
        t
        for t in trials
        if t.kind == "grpo" and t.group_size == g and t.ok and t.sec_per_step_median is not None
    ]
    common = {"group_size": g, "budget_hours": budget, "planned_steps": cfg.planned_grpo_steps}
    if not fits:
        tried = [t for t in trials if t.kind == "grpo" and t.group_size == g]
        why = "; ".join(f"{t.backend}: {'OOM' if t.oom else t.error}" for t in tried) or "no trial"
        method: Literal["DPO", "INCONCLUSIVE"] = (
            "DPO" if any(t.oom for t in tried) else "INCONCLUSIVE"
        )
        return Decision(
            method=method,
            reason=f"G={g} did not complete ({why})",
            backend=None,
            measured_sec_per_step=None,
            length_scale=None,
            projected_hours=None,
            projected_sessions=None,
            **common,
        )
    best = min(fits, key=lambda t: t.sec_per_step_median or math.inf)
    sec = best.sec_per_step_median or 0.0
    scale = length_scale(best)
    hours = sec * scale * cfg.planned_grpo_steps / 3600
    sessions = math.ceil(hours / cfg.session_hours) if hours > 0 else 0
    go = hours <= budget
    reason = (
        f"G={g} fits on {best.backend}; projected {hours:.1f} h for {cfg.planned_grpo_steps} "
        f"steps ({'within' if go else 'over'} the {budget:.0f} h budget)"
    )
    return Decision(
        method="GRPO" if go else "DPO",
        reason=reason,
        backend=best.backend,
        measured_sec_per_step=best.sec_per_step_median,
        length_scale=scale,
        projected_hours=hours,
        projected_sessions=sessions,
        **common,
    )


def completion_blockers(decision: Decision, resume_ok: bool | None) -> list[str]:
    """Reasons the spike stage must NOT be marked complete (empty list = complete).

    SQL-1 needs both halves of the evidence: a GRPO/DPO decision backed by measurements, and a
    verified checkpoint resume (``resume_ok`` is None when ``resume_check.json`` is missing).
    """
    blockers = []
    if decision.method == "INCONCLUSIVE":
        blockers.append(f"decision INCONCLUSIVE: {decision.reason}; fix the environment, re-run")
    if resume_ok is None:
        blockers.append("resume_check.json missing: run resume1, restart the session, resume2")
    elif not resume_ok:
        blockers.append("resume check failed: see resume_check.json")
    return blockers


def load_trials(directory: Path) -> list[TrialResult]:
    return [
        TrialResult.model_validate(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(directory.glob("trial_*.json"))
    ]
