from __future__ import annotations

import json
import logging
import random

import pytest

from text2sql.runtime import configure_logging, seed_everything


def test_seed_everything_is_reproducible() -> None:
    seed_everything(7)
    a = [random.random() for _ in range(3)]  # noqa: S311
    seed_everything(7)
    assert [random.random() for _ in range(3)] == a  # noqa: S311


def test_json_logging_includes_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    logging.getLogger("t2s.test").info("hello", extra={"fields": {"request_id": "r1"}})
    line = capsys.readouterr().err.strip().splitlines()[-1]
    record = json.loads(line)
    assert record["msg"] == "hello" and record["request_id"] == "r1" and record["level"] == "INFO"
