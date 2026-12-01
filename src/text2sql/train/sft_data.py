"""SFT examples, step arithmetic and checkpoint selection for SQL-3 (P1-M5). CPU-only and tested.

Training uses **exactly** the zero-shot inference prompt (system message, then schema and
question), so the fine-tuned model is evaluated on the format it was trained on, and its
results compare directly with the base model's zero-shot run (design §1, P1-R22). The target
is the assistant turn ```` ```sql <gold>``` ````, and the loss is computed on that turn only
(prompt/completion format: TRL masks the prompt tokens).

Only Spider train gold SQL is used. No API output is ever used as a training target (Gemini and
Groq terms; SQL-2 rule).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

from text2sql.data.schema import serialize_schema
from text2sql.data.spider import Manifest, SpiderExample, TableSchema
from text2sql.prompting import Message, assistant_message, build_messages

# A quoted literal or identifier ('...', "...", `...`, [...]) is kept verbatim; '' / "" escape.
_QUOTED = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]")


def normalize_sql(sql: str) -> str:
    """Collapse whitespace runs to one space outside quoted text and drop trailing semicolons.

    Spider gold SQL has irregular spacing (``T1.Code  =  T2.CountryCode``); training on it would
    teach the model to emit that noise. Quoted values keep their exact spacing, so the query's
    meaning (and its execution result) is unchanged.
    """
    out: list[str] = []
    pos = 0
    for m in _QUOTED.finditer(sql):
        out.append(re.sub(r"\s+", " ", sql[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(re.sub(r"\s+", " ", sql[pos:]))
    text = "".join(out).strip()
    while text.endswith(";"):
        text = text[:-1].rstrip()
    return text


def sft_row(example: SpiderExample, schema_ddl: str) -> dict[str, Any]:
    """One training row: prompt = the zero-shot inference messages, completion = gold SQL."""
    messages = build_messages(schema_ddl, example.question)
    completion: list[Message] = [
        {"role": "assistant", "content": assistant_message(normalize_sql(example.query))}
    ]
    return {"id": example.id, "db_id": example.db_id, "prompt": messages, "completion": completion}


def build_sft_rows(
    examples: Sequence[SpiderExample], tables: dict[str, TableSchema], manifest: Manifest
) -> list[dict[str, Any]]:
    """Rows for every train example, after checking that no val/test database leaks in."""
    held_out = set(manifest.splits["val"].db_ids) | set(manifest.splits["test"].db_ids)
    train_ids = set(manifest.splits["train"].ids)
    leaked = sorted({e.db_id for e in examples if e.db_id in held_out})
    if leaked:
        raise ValueError(f"train examples use held-out databases: {leaked}")
    foreign = [e.id for e in examples if e.id not in train_ids]
    if foreign:
        raise ValueError(f"{len(foreign)} examples are not in the manifest's train split")
    cache: dict[str, str] = {}
    rows = []
    for e in examples:
        if e.db_id not in cache:
            cache[e.db_id] = serialize_schema(tables[e.db_id])
        rows.append(sft_row(e, cache[e.db_id]))
    return rows


def fingerprint(rows: Iterable[dict[str, Any]]) -> str:
    """SHA-256 of the exact training rows (recorded with every run)."""
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def token_lengths(tokenizer: Any, rows: Sequence[dict[str, Any]]) -> list[int]:
    """Token count of each rendered row (prompt + answer).

    The text is rendered first and tokenized separately: since Transformers 5,
    ``apply_chat_template(tokenize=True)`` returns a dict, whose ``len()`` is its number of keys.
    """
    lengths = []
    for r in rows:
        text = tokenizer.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
        n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if n < 10:
            raise ValueError(f"row {r['id']}: implausible token count {n}")
        lengths.append(n)
    return lengths


def length_report(lengths: Sequence[int], max_seq_length: int) -> dict[str, Any]:
    """Token-length summary of the rendered training rows; ``n_over`` must be 0 to train."""
    if not lengths:
        raise ValueError("no lengths")
    s = sorted(lengths)

    def q(p: float) -> int:
        return s[min(len(s) - 1, math.ceil(p * len(s)) - 1)]

    return {
        "n": len(s),
        "max_seq_length": max_seq_length,
        "min": s[0],
        "p50": q(0.50),
        "p95": q(0.95),
        "p99": q(0.99),
        "max": s[-1],
        "n_over": sum(n > max_seq_length for n in s),
    }


def steps_per_epoch(n_examples: int, per_device_batch: int, grad_accum: int) -> int:
    """Optimizer steps per epoch on one GPU, as the HF Trainer counts them."""
    batches = math.ceil(n_examples / per_device_batch)
    return math.ceil(batches / grad_accum)


def candidate_steps(total_steps: int, every: int) -> list[int]:
    """Checkpoints evaluated on val: every ``every`` steps, plus the final step."""
    steps = list(range(every, total_steps + 1, every))
    if not steps or steps[-1] != total_steps:
        steps.append(total_steps)
    return steps


def choose_best(val_ex: dict[int, float]) -> int:
    """Checkpoint step with the highest val EX; ties go to the earlier (less trained) step."""
    if not val_ex:
        raise ValueError("no validation results")
    return min(val_ex, key=lambda step: (-val_ex[step], step))
