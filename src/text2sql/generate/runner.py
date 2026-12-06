"""Resumable, crash-safe generation into ``predictions.jsonl`` (SQL-2).

``predictions.jsonl`` is an append-only log keyed by the stable example ID. Each record is
flushed as soon as it exists, so an interrupted run (Colab disconnect, quota exhausted, crash)
loses at most the batch in flight. Re-running the same command continues where it stopped:

* IDs with a **completed** record (the model returned text) are never generated again, so a
  completed ID is never duplicated;
* IDs whose latest record is a **failure** are retried while they have fewer than
  ``max_failed_runs`` failure records; after that the failure stands and is scored as a
  ``generation_error`` (it never silently disappears);
* a torn final line from an interrupted write is removed before appending.

:func:`final_predictions` rebuilds one record per ID in the original example order (a
completed record wins over failures), which is what the harness scores.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ValidationError

from text2sql.eval.records import Prediction, append_jsonl, read_jsonl, write_jsonl
from text2sql.prompting import Message
from text2sql.sql.extract import extract_sql


@dataclass(frozen=True)
class PromptItem:
    id: str
    messages: list[Message]


@dataclass(frozen=True)
class GenOutput:
    """What a generator returns for one prompt. ``text`` is None if the call failed."""

    text: str | None
    latency_ms: float | None = None
    attempts: int = 1
    error: str | None = None
    model: str | None = None  # which model answered (pooled runs)
    timing: dict[str, Any] | None = None  # SQL-5 CPU benchmark measurements


class QuotaExhausted(Exception):
    """The provider's (or our configured) request budget is used up: stop and resume later."""


class FatalGenerationError(RuntimeError):
    """An error that would repeat for every example (bad key or model, billing risk): the run
    stops at once instead of recording it per example and spending more quota."""


class Generator(Protocol):
    name: str

    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        """One output per prompt, in order. Raise QuotaExhausted to stop the whole run."""
        ...


StopReason = Literal["done", "quota_exhausted", "limit_reached", "too_many_failures"]


@dataclass
class RunSummary:
    total: int
    already_done: int
    attempted: int = 0
    completed: int = 0
    failed: int = 0
    remaining: int = 0
    stopped: StopReason = "done"
    seconds: float = 0.0
    failures: list[str] = field(default_factory=list)
    stop_detail: str | None = None  # why the run stopped early (e.g. the provider's message)


class TooManyFailures(RuntimeError):
    """Many consecutive failures: something systemic is wrong (bad config, model, network)."""


def repair_jsonl(path: Path, model: type[BaseModel] = Prediction) -> int:
    """Drop a torn final line (interrupted write) so appends start on a clean line.

    Returns how many records were kept. Corruption anywhere else raises, as in ``read_jsonl``.
    """
    if not path.is_file():
        return 0
    raw = path.read_bytes()
    records = read_jsonl(path, model)
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    torn = len(lines) != len(records) or (raw and not raw.endswith(b"\n"))
    if torn:
        write_jsonl(path, list(records))
    return len(records)


def _plan(
    items: Sequence[PromptItem], existing: list[Prediction], max_failed_runs: int
) -> tuple[list[PromptItem], int]:
    completed = {p.id for p in existing if p.raw_output is not None}
    failures: dict[str, int] = {}
    for p in existing:
        if p.raw_output is None:
            failures[p.id] = failures.get(p.id, 0) + 1
    todo = [
        it for it in items if it.id not in completed and failures.get(it.id, 0) < max_failed_runs
    ]
    return todo, len(items) - len(todo)


def _record(item: PromptItem, out: GenOutput) -> Prediction:
    if out.text is None:
        return Prediction(
            id=item.id,
            gen_latency_ms=out.latency_ms,
            attempts=out.attempts,
            error=out.error or "generation failed",
            model=out.model,
            timing=out.timing,
        )
    ex = extract_sql(out.text)
    return Prediction(
        id=item.id,
        raw_output=out.text,
        pred_sql=ex.sql,
        format_ok=ex.format_ok,
        gen_latency_ms=out.latency_ms,
        attempts=out.attempts,
        error=out.error,
        model=out.model,
        timing=out.timing,
    )


def run_generation(
    items: Sequence[PromptItem],
    generator: Generator,
    out_path: Path,
    *,
    batch_size: int = 8,
    max_failed_runs: int = 3,
    limit: int | None = None,
    max_consecutive_failures: int = 25,
    progress: Callable[[RunSummary], None] | None = None,
) -> RunSummary:
    """Generate predictions for ``items`` not yet done, appending to ``out_path``.

    ``limit`` caps how many prompts this call attempts (for example a daily API budget).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    ids = [it.id for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate example IDs in the prompt list")
    repair_jsonl(out_path)
    todo, done = _plan(items, read_jsonl(out_path, Prediction), max_failed_runs)
    summary = RunSummary(total=len(items), already_done=done, remaining=len(todo))
    if limit is not None:
        todo = todo[:limit]
    start = time.monotonic()
    consecutive = 0
    try:
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            try:
                outputs = generator.generate(batch)
            except QuotaExhausted as e:
                summary.stopped = "quota_exhausted"
                summary.stop_detail = str(e)[:500]
                break
            except (KeyboardInterrupt, SystemExit, FatalGenerationError):
                raise
            except Exception as e:  # a crash for the whole batch is recorded per example
                msg = f"{type(e).__name__}: {str(e)[:300]}"
                outputs = [GenOutput(text=None, error=msg) for _ in batch]
            if len(outputs) != len(batch):
                raise RuntimeError(f"{generator.name} returned {len(outputs)} for {len(batch)}")
            for item, out in zip(batch, outputs, strict=True):
                record = _record(item, out)
                append_jsonl(out_path, record)
                summary.attempted += 1
                summary.remaining -= 1
                if record.raw_output is None:
                    summary.failed += 1
                    summary.failures.append(item.id)
                    consecutive += 1
                else:
                    summary.completed += 1
                    consecutive = 0
            if progress is not None:
                progress(summary)
            if consecutive >= max_consecutive_failures:
                summary.stopped = "too_many_failures"
                raise TooManyFailures(
                    f"{consecutive} consecutive failures; last: {summary.failures[-1]}"
                )
        else:
            if limit is not None and summary.remaining > 0:
                summary.stopped = "limit_reached"
    finally:
        summary.seconds = round(time.monotonic() - start, 3)
    return summary


def final_predictions(path: Path, ids: Sequence[str]) -> list[Prediction]:
    """One record per ID in ``ids`` order: the last completed record, else the last failure.

    IDs without any record are omitted; the harness scores them as generation errors.
    """
    best: dict[str, Prediction] = {}
    for p in read_jsonl(path, Prediction):
        current = best.get(p.id)
        if current is None or p.raw_output is not None or current.raw_output is None:
            best[p.id] = p
    return [best[i] for i in ids if i in best]


def is_complete(path: Path, ids: Sequence[str], max_failed_runs: int) -> bool:
    """True when every ID is completed or has used up its failure retries."""
    try:
        existing = read_jsonl(path, Prediction)
    except ValidationError:
        return False
    todo, _ = _plan([PromptItem(i, []) for i in ids], existing, max_failed_runs)
    return not todo
