"""Resumable generation runner: fresh runs, resume, retries, corruption, ordering, batching."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from text2sql.eval.records import Prediction, append_jsonl, read_jsonl
from text2sql.generate.runner import (
    GenOutput,
    PromptItem,
    QuotaExhausted,
    TooManyFailures,
    final_predictions,
    is_complete,
    repair_jsonl,
    run_generation,
)


def _items(n: int) -> list[PromptItem]:
    return [PromptItem(f"dev-{i:04d}", [{"role": "user", "content": f"q{i}"}]) for i in range(n)]


class FakeGen:
    """Answers ```sql SELECT i```; ids in ``fail`` fail; can raise after N calls."""

    name = "fake"

    def __init__(
        self,
        fail: set[str] | None = None,
        quota_after: int | None = None,
        interrupt_after: int | None = None,
        crash: bool = False,
    ) -> None:
        self.fail = fail or set()
        self.quota_after = quota_after
        self.interrupt_after = interrupt_after
        self.crash = crash
        self.batches: list[list[str]] = []

    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        if self.quota_after is not None and len(self.batches) >= self.quota_after:
            raise QuotaExhausted("budget")
        if self.interrupt_after is not None and len(self.batches) >= self.interrupt_after:
            raise KeyboardInterrupt
        self.batches.append([it.id for it in batch])
        if self.crash:
            raise RuntimeError("model exploded")
        return [
            GenOutput(text=None, error="boom", attempts=2)
            if it.id in self.fail
            else GenOutput(text=f"```sql\nSELECT {it.id[-1]}\n```", latency_ms=5.0)
            for it in batch
        ]


def test_fresh_run_writes_every_example_in_batches(tmp_path: Path) -> None:
    out = tmp_path / "run" / "predictions.jsonl"
    gen = FakeGen()
    s = run_generation(_items(5), gen, out, batch_size=2)
    assert gen.batches == [["dev-0000", "dev-0001"], ["dev-0002", "dev-0003"], ["dev-0004"]]
    assert (s.completed, s.failed, s.remaining, s.stopped) == (5, 0, 0, "done")
    preds = read_jsonl(out, Prediction)
    assert [p.id for p in preds] == [f"dev-{i:04d}" for i in range(5)]
    assert preds[0].pred_sql == "SELECT 0" and preds[0].format_ok and preds[0].gen_latency_ms == 5.0
    assert is_complete(out, [it.id for it in _items(5)], max_failed_runs=3)


def test_resume_skips_completed_and_never_duplicates(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    run_generation(_items(3), FakeGen(), out)
    gen = FakeGen()
    s = run_generation(_items(5), gen, out)
    assert gen.batches == [["dev-0003", "dev-0004"]] and s.already_done == 3
    ids = [p.id for p in read_jsonl(out, Prediction)]
    assert len(ids) == len(set(ids)) == 5


def test_failures_are_kept_and_retried_up_to_policy(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    ids = [it.id for it in _items(3)]
    for run in range(4):
        s = run_generation(_items(3), FakeGen(fail={"dev-0001"}), out, max_failed_runs=2)
        if run < 2:
            assert s.failed == 1 and s.failures == ["dev-0001"]
        else:
            assert s.attempted == 0  # retries used up: the failure stands
    records = read_jsonl(out, Prediction)
    assert sum(p.id == "dev-0001" for p in records) == 2
    final = final_predictions(out, ids)
    assert [p.id for p in final] == ids and final[1].error == "boom" and final[1].attempts == 2
    assert is_complete(out, ids, max_failed_runs=2)
    assert not is_complete(out, ids, max_failed_runs=3)
    # A later success replaces the failure in the final view.
    run_generation(_items(3), FakeGen(), out, max_failed_runs=3)
    assert final_predictions(out, ids)[1].raw_output is not None


def test_torn_last_line_is_repaired_and_middle_corruption_raises(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    run_generation(_items(2), FakeGen(), out)
    with out.open("a", encoding="utf-8") as f:
        f.write('{"id": "dev-0002", "raw_ou')  # crash mid-write
    s = run_generation(_items(3), FakeGen(), out)
    assert s.completed == 1 and [p.id for p in read_jsonl(out, Prediction)] == [
        "dev-0000",
        "dev-0001",
        "dev-0002",
    ]
    assert repair_jsonl(out) == 3 and repair_jsonl(tmp_path / "absent.jsonl") == 0
    out.write_text('{"id": "dev-0000"\n' + Prediction(id="dev-0001").model_dump_json() + "\n")
    with pytest.raises(ValueError):
        run_generation(_items(2), FakeGen(), out)


def test_missing_final_newline_is_repaired(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    out.write_text(Prediction(id="dev-0000", raw_output="x").model_dump_json(), encoding="utf-8")
    run_generation(_items(2), FakeGen(), out)
    assert [p.id for p in read_jsonl(out, Prediction)] == ["dev-0000", "dev-0001"]


def test_duplicate_prompt_ids_are_rejected(tmp_path: Path) -> None:
    items = _items(2) + _items(1)
    with pytest.raises(ValueError, match="duplicate"):
        run_generation(items, FakeGen(), tmp_path / "p.jsonl")
    with pytest.raises(ValueError, match="batch_size"):
        run_generation(_items(1), FakeGen(), tmp_path / "p.jsonl", batch_size=0)


def test_final_predictions_follow_example_order(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    for i in (2, 0, 1):  # log order differs from example order
        append_jsonl(out, Prediction(id=f"dev-{i:04d}", raw_output="x"))
    ids = [f"dev-{i:04d}" for i in range(4)]
    assert [p.id for p in final_predictions(out, ids)] == ids[:3]  # dev-0003 has no record


def test_interrupted_run_keeps_written_records_and_resumes(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    with pytest.raises(KeyboardInterrupt):
        run_generation(_items(6), FakeGen(interrupt_after=2), out, batch_size=2)
    assert len(read_jsonl(out, Prediction)) == 4
    gen = FakeGen()
    run_generation(_items(6), gen, out, batch_size=2)
    assert gen.batches == [["dev-0004", "dev-0005"]]


def test_quota_exhaustion_stops_cleanly_and_limit_caps_attempts(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    s = run_generation(_items(5), FakeGen(quota_after=2), out, batch_size=1)
    assert s.stopped == "quota_exhausted" and s.completed == 2 and s.remaining == 3
    s2 = run_generation(_items(5), FakeGen(), out, batch_size=1, limit=2)
    assert s2.stopped == "limit_reached" and s2.completed == 2 and s2.remaining == 1
    s3 = run_generation(_items(5), FakeGen(), out, limit=10)
    assert s3.stopped == "done" and s3.completed == 1


def test_batch_crash_is_recorded_per_example_and_systemic_failure_stops(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    s = run_generation(_items(2), FakeGen(crash=True), out, batch_size=2)
    assert s.failed == 2 and all(
        "model exploded" in (p.error or "") for p in read_jsonl(out, Prediction)
    )
    with pytest.raises(TooManyFailures):
        run_generation(
            _items(10),
            FakeGen(crash=True),
            tmp_path / "q.jsonl",
            batch_size=1,
            max_consecutive_failures=3,
        )
    assert len(read_jsonl(tmp_path / "q.jsonl", Prediction)) == 3


def test_progress_callback_and_output_count_check(tmp_path: Path) -> None:
    seen: list[int] = []
    run_generation(
        _items(3),
        FakeGen(),
        tmp_path / "p.jsonl",
        batch_size=2,
        progress=lambda s: seen.append(s.attempted),
    )
    assert seen == [2, 3]

    class Short(FakeGen):
        def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
            return super().generate(batch)[:-1]

    with pytest.raises(RuntimeError, match="returned 1 for 2"):
        run_generation(_items(2), Short(), tmp_path / "s.jsonl", batch_size=2)


def test_is_complete_on_corrupt_log(tmp_path: Path) -> None:
    out = tmp_path / "p.jsonl"
    out.write_text('{"bad"\n{"id": "x"}\n', encoding="utf-8")
    assert not is_complete(out, ["x"], 3)
