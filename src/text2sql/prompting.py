"""The one prompt format shared by every model and method (design §4; P1-R22).

Base, SFT, RL and Gemini all receive exactly these messages, so differences in results come
from the models, not the prompts. Few-shot demonstrations are earlier user/assistant turns in
the same format as the real question; with no demonstrations the messages are exactly the
zero-shot prompt used since SQL-1.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You are a SQLite expert. Write one SQLite query that answers the question using the "
    "schema. Return only the query in a ```sql block."
)

Message = dict[str, str]


def user_message(schema_ddl: str, question: str) -> str:
    return f"Database schema:\n{schema_ddl.strip()}\n\nQuestion: {question.strip()}"


def assistant_message(sql: str) -> str:
    return f"```sql\n{sql.strip()}\n```"


@dataclass(frozen=True)
class Shot:
    """One few-shot demonstration: a train example with the schema it is shown with."""

    id: str
    db_id: str
    schema_ddl: str
    question: str
    sql: str


def build_messages(
    schema_ddl: str,
    question: str,
    answer_sql: str | None = None,
    shots: Sequence[Shot] = (),
) -> list[Message]:
    """Chat messages; with ``answer_sql`` the assistant turn is included (SFT targets)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot in shots:
        messages.append({"role": "user", "content": user_message(shot.schema_ddl, shot.question)})
        messages.append({"role": "assistant", "content": assistant_message(shot.sql)})
    messages.append({"role": "user", "content": user_message(schema_ddl, question)})
    if answer_sql is not None:
        messages.append({"role": "assistant", "content": assistant_message(answer_sql)})
    return messages


def prompt_version(shots: Sequence[Shot] = ()) -> str:
    """Short hash of everything that defines a prompt: system text, template and shots."""
    spec = {
        "system": SYSTEM_PROMPT,
        "template": user_message("{schema}", "{question}"),
        "assistant": assistant_message("{sql}"),
        "shots": [[s.id, s.schema_ddl, s.question, s.sql] for s in shots],
    }
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()
    return f"p-{len(shots)}shot-{digest[:10]}"


def pad_schema(
    schema_ddl: str,
    distractors: Sequence[str],
    count_tokens: Callable[[str], int],
    target_tokens: int,
) -> str:
    """Append distractor ``CREATE TABLE`` statements until ``count_tokens`` reaches the target.

    Distractors are cycled with a numeric suffix if the list runs out. Used only by the
    feasibility spike, to measure memory at realistic prompt lengths.
    """
    if not distractors:
        raise ValueError("need at least one distractor table")
    padded = schema_ddl.strip()
    i = 0
    while count_tokens(padded) < target_tokens:
        stmt = distractors[i % len(distractors)]
        rnd = i // len(distractors)
        if rnd:
            name_end = stmt.index("(")
            stmt = f"{stmt[:name_end].rstrip()}_{rnd} {stmt[name_end:]}"
        padded = f"{padded}\n{stmt}"
        i += 1
        if i > 10_000:
            raise RuntimeError("token counter never reached the target")
    return padded
