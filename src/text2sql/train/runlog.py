"""Training-log bookkeeping for the SQL-3 runner. CPU-only, so it is unit-tested.

The GPU runner (:mod:`text2sql.train.sft`) appends every Trainer log entry to
``train_log.jsonl`` tagged with a **session** (one Python process / Colab runtime), and one line
per session to ``sessions.jsonl``. That is enough to prove an interrupt-and-resume worked
(P1-R27, R36):

* the counters: the resumed session started at the checkpoint step and ran exactly the
  remaining steps (:func:`text2sql.checkpointing.verify_resume`);
* the numbers: steps between the checkpoint and the interruption were trained twice, once in
  each session, and their logged losses must agree (:func:`loss_overlap`). Different data order
  or lost optimizer state would show up as a clear gap; GPU non-determinism only as a tiny one.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

LOSS_MATCH_TOL = 0.02  # absolute difference in the logged (window-averaged) training loss


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        f.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut by a disconnect: skip it
                continue
    return out


def missing_required(ignored: Iterable[str], required: Iterable[str]) -> list[str]:
    """Required trainer settings that this library version silently does not know."""
    return sorted(set(ignored) & set(required))


def loss_overlap(
    log: Sequence[dict[str, Any]], first: str, second: str, after_step: int
) -> dict[str, Any]:
    """Compare training losses logged by two sessions for the same steps (> ``after_step``)."""

    def losses(session: str) -> dict[int, float]:
        return {
            int(e["step"]): float(e["loss"])
            for e in log
            if e.get("session") == session and "loss" in e and int(e["step"]) > after_step
        }

    a, b = losses(first), losses(second)
    common = sorted(set(a) & set(b))
    diffs = [abs(a[s] - b[s]) for s in common]
    return {
        "steps_compared": common,
        "max_abs_diff": max(diffs) if diffs else None,
        "mean_abs_diff": statistics.mean(diffs) if diffs else None,
        "tolerance": LOSS_MATCH_TOL,
        "ok": bool(diffs) and max(diffs) <= LOSS_MATCH_TOL,
        "pairs": [{"step": s, "first": a[s], "second": b[s]} for s in common],
    }


def peak_vram(sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Largest peak memory over all sessions (P1-R41: logged and under the T4 limit)."""
    alloc = [s["peak_allocated_gib"] for s in sessions if s.get("peak_allocated_gib") is not None]
    reserved = [s["peak_reserved_gib"] for s in sessions if s.get("peak_reserved_gib") is not None]
    totals = [s["gpu_total_gib"] for s in sessions if s.get("gpu_total_gib") is not None]
    peak = max(reserved) if reserved else None
    limit = min(totals) if totals else None
    return {
        "peak_allocated_gib": max(alloc) if alloc else None,
        "peak_reserved_gib": peak,
        "gpu_total_gib": limit,
        "under_limit": peak is not None and limit is not None and peak < limit,
    }


def final_logged(log: Sequence[dict[str, Any]], key: str) -> float | None:
    """Value of ``key`` in the last log entry that has it (e.g. the final training loss)."""
    for e in reversed(log):
        if key in e:
            return float(e[key])
    return None


def loss_curve(log: Sequence[dict[str, Any]]) -> list[tuple[int, float]]:
    """(step, loss) per step; for steps logged twice (the resume overlap) the later session
    wins, i.e. the curve of the run that actually produced the final checkpoint."""
    points: dict[int, float] = {}
    for e in log:
        if "loss" in e and "step" in e:
            points[int(e["step"])] = float(e["loss"])
    return sorted(points.items())
