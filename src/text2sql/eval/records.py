"""Records shared by generation and evaluation (SQL-2), and crash-safe JSONL helpers.

A run directory holds::

    meta.json          RunMeta: what produced the predictions (model, prompt, settings, data)
    predictions.jsonl  one Prediction per example, appended as generated (resumable)
    items.jsonl        one ItemResult per example, written by the harness
    metrics.json       aggregate metrics (benchmark metrics and diagnostics kept apart)

Gold SQL and questions are *not* copied into predictions: the harness always joins predictions
with the official dataset files through the manifest, so a prediction file cannot carry a
modified gold query.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Outcome = Literal[
    "correct",  # execution match with the gold query (EX = 1)
    "wrong_result",  # executed, non-empty result that differs from gold
    "empty_result",  # executed, returned no rows, gold returned rows
    "execution_error",  # SQLite error at run time (unknown table/column, ...)
    "syntax_error",  # SQL could not be parsed
    "rejected",  # not a single read-only query (executor layer 1) or denied (layer 3)
    "timeout",  # exceeded the execution timeout
    "no_sql",  # the model output had no ```sql block
    "generation_error",  # the model call failed (API error, crash) or no prediction exists
]


class Prediction(BaseModel):
    """One line of ``predictions.jsonl`` (written by the generation runner)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    raw_output: str | None = Field(None, description="model text; None if the call failed")
    pred_sql: str | None = Field(None, description="extracted SQL; None if no ```sql block")
    format_ok: bool = False
    gen_latency_ms: float | None = None
    attempts: int = Field(1, ge=0)
    error: str | None = Field(None, description="generation error after all retries")
    model: str | None = Field(None, description="model that answered (set by pooled runs)")
    # SQL-5 CPU benchmark: per-question timings and memory, written on the same line as the
    # output (so a timing never exists without its prediction). Omitted when None, so records
    # of every other engine serialise exactly as before.
    timing: dict[str, Any] | None = Field(None, exclude_if=lambda v: v is None)


class ItemResult(BaseModel):
    """One line of ``items.jsonl``: the harness's verdict for one example."""

    model_config = ConfigDict(extra="forbid")

    id: str
    db_id: str
    difficulty: str
    outcome: Outcome
    ex: bool = Field(description="official single-database execution match")
    em: bool = Field(description="official exact-set match")
    em_parsed: bool = Field(description="official parser could read the prediction")
    pred_sql: str | None
    executed_ok: bool
    empty_result: bool
    truncated: bool = False
    error_kind: str | None = None
    error: str | None = None
    exec_latency_ms: float | None = None
    gen_latency_ms: float | None = None
    partial_f1: dict[str, float] = Field(default_factory=dict)
    model: str | None = None  # the answering model, for pooled (mixed-model) runs


class RunMeta(BaseModel):
    """``meta.json``: everything needed to trace a run back to its inputs. Never holds secrets."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    created_at: str
    split: Literal["train", "val", "test"]
    n_examples: int
    example_ids: list[str] | None = Field(
        None, description="the scored examples if a subset of the split (else the whole split)"
    )
    dataset: dict[str, str]  # name, zip_sha256, manifest config hash
    model_id: str
    model_revision: str | None = None
    prompt_version: str
    generation: dict[str, Any]
    seed: int
    harness_version: str
    hardware: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None


# ----------------------------------------------------------------------------- JSONL
def append_jsonl(path: Path, record: BaseModel) -> None:
    """Append one record and flush it to disk, so a crash loses at most the line in progress."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(record.model_dump_json() + "\n")
        f.flush()


def read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    """Read records; a malformed *last* line (crash mid-write) is ignored, any other raises."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[M] = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(model.model_validate_json(line))
        except ValidationError:
            if i == len(lines) - 1:
                break  # torn final write from an interrupted run; it will be redone
            raise
    return out


def write_jsonl(path: Path, records: list[BaseModel]) -> None:
    """Write all records atomically (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
    tmp.replace(path)


def dump_json(path: Path, data: Any) -> None:
    from text2sql.artifacts import write_json_atomic

    write_json_atomic(path, json.loads(json.dumps(data, default=str)))
