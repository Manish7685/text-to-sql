"""Stand-in reward for the feasibility spike: format + executes.

It exists only so GRPO has *some* signal while memory and step time are measured. It does not
check correctness and says nothing about reward quality; the real composite reward
(design §5) is built and tested in SQL-4.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from text2sql.sql.executor import execute_read_only
from text2sql.sql.extract import extract_sql


def completion_text(completion: Any) -> str:
    """TRL passes plain strings, or for chat datasets a list of message dicts."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content", ""))
    return str(completion)


def stub_score(text: str, db_path: Path) -> float:
    ex = extract_sql(text)
    score = 0.5 if ex.format_ok else 0.0
    if ex.sql is not None and execute_read_only(db_path, ex.sql, timeout_s=2.0).ok:
        score += 0.5
    return score


def stub_reward(completions: Sequence[Any], db_path: Sequence[str], **_: Any) -> list[float]:
    """TRL reward-function signature: dataset columns arrive as keyword lists."""
    return [
        stub_score(completion_text(c), Path(p)) for c, p in zip(completions, db_path, strict=True)
    ]
