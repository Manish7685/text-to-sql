"""Find a resumable Hugging Face Trainer checkpoint and verify a resume (P1-R27, R35, R36).

Trainer writes ``checkpoint-<step>/`` directories. A directory only counts as resumable when it
holds ``trainer_state.json`` (written at the end of a save); a half-written directory from a
disconnect is skipped, and the next older complete checkpoint is used instead.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel

_CKPT = re.compile(r"^checkpoint-(\d+)$")
STATE_FILE = "trainer_state.json"
# Files Trainer needs to continue exactly where it stopped (weights are adapter or full model).
RESUME_FILES = ("optimizer.pt", "scheduler.pt", STATE_FILE)


def checkpoint_step(path: Path) -> int | None:
    m = _CKPT.match(path.name)
    return int(m.group(1)) if m else None


def latest_checkpoint(output_dir: Path) -> Path | None:
    """Newest complete checkpoint under ``output_dir``, or None if there is none."""
    if not output_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        step = checkpoint_step(child)
        if step is not None and child.is_dir() and (child / STATE_FILE).is_file():
            candidates.append((step, child))
    return max(candidates)[1] if candidates else None


def global_step(checkpoint: Path) -> int:
    state = json.loads((checkpoint / STATE_FILE).read_text(encoding="utf-8"))
    return int(state["global_step"])


class ResumeCheck(BaseModel):
    resumed_from: str
    step_at_save: int
    step_after_resume: int
    expected_final_step: int
    has_optimizer_state: bool
    has_rng_state: bool
    steps_run_after_resume: int
    ok: bool


def verify_resume(
    saved: Path, final: Path, expected_final_step: int, steps_run_after_resume: int
) -> ResumeCheck:
    """Check that training continued from ``saved`` (same counter, optimizer and RNG state).

    ``steps_run_after_resume`` is the number of optimizer steps the resuming process actually
    executed. A run that silently restarted from step 0 also ends at ``expected_final_step``, but
    it executes every step again, so this count is what proves the checkpoint was used.
    """
    step_at_save = global_step(saved)
    step_after = global_step(final)
    has_opt = all((saved / f).is_file() for f in RESUME_FILES)
    has_rng = any(saved.glob("rng_state*.pth"))
    ok = (
        has_opt
        and has_rng
        and step_after == expected_final_step
        and step_after > step_at_save
        and steps_run_after_resume == expected_final_step - step_at_save
    )
    return ResumeCheck(
        resumed_from=saved.name,
        step_at_save=step_at_save,
        step_after_resume=step_after,
        expected_final_step=expected_final_step,
        has_optimizer_state=has_opt,
        has_rng_state=has_rng,
        steps_run_after_resume=steps_run_after_resume,
        ok=ok,
    )
