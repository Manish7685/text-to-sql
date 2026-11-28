"""Harness verdicts for every outcome, aggregation, gold check, records and the CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from mini_spider import build_spider

from text2sql.config import DataConfig, config_hash
from text2sql.data.spider import SpiderExample, build_manifest, db_path, load_examples
from text2sql.eval import __main__ as eval_cli
from text2sql.eval.harness import (
    GoldExecutionError,
    evaluate,
    evaluate_item,
    gold_as_predictions,
    summarize,
)
from text2sql.eval.official import SpiderEvaluator
from text2sql.eval.records import (
    ItemResult,
    Prediction,
    RunMeta,
    append_jsonl,
    read_jsonl,
    write_jsonl,
)

GOLD = SpiderExample(
    id="dev-0001",
    db_id="school",
    question="Students with grade above 75?",
    query="SELECT student_id FROM student WHERE grade > 75 ORDER BY student_id",
)


def _pred(sql: str | None, **kw: object) -> Prediction:
    return Prediction.model_validate({"id": GOLD.id, "pred_sql": sql, "raw_output": "x", **kw})


@pytest.fixture
def ev(mini_spider: Path) -> SpiderEvaluator:
    return SpiderEvaluator(mini_spider / "tables.json")


@pytest.mark.parametrize(
    ("sql", "outcome", "ex"),
    [
        (
            "SELECT DISTINCT student_id FROM student WHERE grade >= 76 ORDER BY student_id",
            "correct",
            True,
        ),
        ("SELECT student_id FROM student ORDER BY student_id", "wrong_result", False),
        ("SELECT student_id FROM student WHERE grade > 100", "empty_result", False),
        ("SELECT nope FROM student", "execution_error", False),
        ("SELEC student_id FROM", "syntax_error", False),
        ("DROP TABLE student", "rejected", False),
        ("SELECT load_extension('x')", "rejected", False),
    ],
)
def test_outcomes(ev: SpiderEvaluator, mini_spider: Path, sql: str, outcome: str, ex: bool) -> None:
    r = evaluate_item(GOLD, _pred(sql), mini_spider, ev)
    assert (r.outcome, r.ex) == (outcome, ex)
    assert r.difficulty in {"easy", "medium", "hard", "extra"}


def test_timeout_no_sql_and_generation_errors(ev: SpiderEvaluator, mini_spider: Path) -> None:
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n"
    assert evaluate_item(GOLD, _pred(endless), mini_spider, ev, timeout_s=0.2).outcome == "timeout"
    assert evaluate_item(GOLD, _pred(None), mini_spider, ev).outcome == "no_sql"
    assert evaluate_item(GOLD, _pred("  "), mini_spider, ev).outcome == "no_sql"
    failed = Prediction(id=GOLD.id, error="429 quota exceeded", attempts=5)
    r = evaluate_item(GOLD, failed, mini_spider, ev)
    assert r.outcome == "generation_error" and "429" in (r.error or "")
    missing = evaluate_item(GOLD, None, mini_spider, ev)
    assert missing.outcome == "generation_error" and not missing.ex


def test_em_and_ex_are_separate_metrics(ev: SpiderEvaluator, mini_spider: Path) -> None:
    # Same result, different SQL structure: EX credits it, EM does not.
    r = evaluate_item(
        GOLD,
        _pred(
            "SELECT student_id FROM student WHERE grade > 75 "
            "AND student_id < 99 ORDER BY student_id"
        ),
        mini_spider,
        ev,
    )
    assert r.ex and not r.em and r.em_parsed


def test_gold_failure_is_an_error_not_a_model_miss(ev: SpiderEvaluator, mini_spider: Path) -> None:
    broken = GOLD.model_copy(update={"query": "SELECT nope FROM student"})
    with pytest.raises(GoldExecutionError):
        evaluate_item(broken, _pred("SELECT student_id FROM student"), mini_spider, ev)


def test_evaluate_keeps_full_denominator_and_db_unchanged(
    ev: SpiderEvaluator, mini_spider: Path
) -> None:
    examples = load_examples(mini_spider, "dev.json")
    school = db_path(mini_spider, "school")
    before = hashlib.sha256(school.read_bytes()).hexdigest()
    preds = [
        Prediction(id="dev-0000", raw_output="x", pred_sql="DELETE FROM student"),
        Prediction(id="dev-0000", raw_output="x", pred_sql="SELECT avg(grade) FROM student"),
    ]  # the later record for an id wins (resumed runs)
    items = evaluate(examples, preds, mini_spider, ev)
    assert [i.id for i in items] == ["dev-0000", "dev-0001"]
    assert items[0].ex and items[1].outcome == "generation_error"
    assert hashlib.sha256(school.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="not in this split"):
        evaluate(examples, [Prediction(id="train_spider-0000")], mini_spider, ev)


def test_gold_scores_100_percent(ev: SpiderEvaluator, mini_spider: Path) -> None:
    examples = [
        e for e in load_examples(mini_spider, "train_spider.json") if e.id != "train_spider-0002"
    ]
    examples += load_examples(mini_spider, "dev.json")
    items = evaluate(examples, gold_as_predictions(examples), mini_spider, ev)
    assert all(i.ex and i.em for i in items)


def test_summarize_separates_benchmark_and_diagnostics(
    ev: SpiderEvaluator, mini_spider: Path
) -> None:
    sqls = [
        "SELECT student_id FROM student WHERE grade > 75 ORDER BY student_id",
        "SELECT nope FROM student",
        "SELEC x",
        None,
    ]
    items = [
        evaluate_item(GOLD, _pred(s, gen_latency_ms=10.0 * (k + 1)), mini_spider, ev)
        for k, s in enumerate(sqls)
    ]
    m = summarize(items, n_resamples=200)
    b, d = m["benchmark"], m["diagnostics"]
    assert b["ex_single_db"] == 0.25 and b["em"] == 0.25 and "Test Suite" in b["note"]
    assert len(b["ex_ci95"]) == 2 and b["by_difficulty"][items[0].difficulty]["n"] == 4
    assert d["valid_sql_rate"] == 0.5  # correct + execution error parse; syntax and no-sql do not
    assert d["execution_success_rate"] == 0.25
    assert d["invalid_sql_rate"] == 0.25 and d["no_sql_rate"] == 0.25
    assert d["execution_error_rate"] == 0.25 and sum(d["outcomes"].values()) == 4
    assert d["gen_latency_ms"]["max"] == 40.0 and d["exec_latency_ms"] is not None
    assert m["per_database"]["school"] == {"n": 4, "ex": 0.25, "em": 0.25}
    assert summarize([])["n_examples"] == 0


# ----------------------------------------------------------------------------- records
def test_jsonl_append_resume_and_torn_last_line(tmp_path: Path) -> None:
    path = tmp_path / "run" / "predictions.jsonl"
    append_jsonl(path, Prediction(id="a", pred_sql="SELECT 1"))
    append_jsonl(path, Prediction(id="b"))
    with path.open("a", encoding="utf-8") as f:
        f.write('{"id": "c", "pred_s')  # interrupted mid-write
    assert [p.id for p in read_jsonl(path, Prediction)] == ["a", "b"]
    path.write_text('{"broken"\n{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_jsonl(path, Prediction)  # corruption in the middle is never ignored
    assert read_jsonl(tmp_path / "absent.jsonl", Prediction) == []
    out = tmp_path / "items.jsonl"
    write_jsonl(out, [Prediction(id="z")])
    assert [p.id for p in read_jsonl(out, Prediction)] == ["z"] and not out.with_suffix(
        ".jsonl.tmp"
    ).exists()


def test_records_reject_unknown_fields() -> None:
    with pytest.raises(ValueError):
        Prediction.model_validate({"id": "a", "api_key": "secret"})


# ----------------------------------------------------------------------------- CLI
def _manifest(root: Path, tmp_path: Path) -> Path:
    cfg = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    m = build_manifest(root, cfg, config_hash(cfg))
    path = tmp_path / "manifest.json"
    path.write_text(m.model_dump_json(), encoding="utf-8")
    return path


def test_cli_gold_check_and_evaluate(mini_spider: Path, tmp_path: Path) -> None:
    manifest = _manifest(mini_spider, tmp_path)
    common = ["--spider-root", str(mini_spider), "--manifest", str(manifest)]
    out = tmp_path / "gold.json"
    eval_cli.main(["gold-check", *common, "--split", "test", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] and report["ex"] == 1.0 and report["value_placeholder"] is True

    run = tmp_path / "run"
    meta = RunMeta(
        experiment_id="t-1",
        created_at="2026-11-26T00:00:00Z",
        split="test",
        n_examples=2,
        dataset={"name": "mini"},
        model_id="m",
        prompt_version="p",
        generation={"temperature": 0},
        seed=1,
        harness_version="h",
    )
    run.mkdir()
    (run / "meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    append_jsonl(
        run / "predictions.jsonl",
        Prediction(id="dev-0000", raw_output="x", pred_sql="SELECT avg(grade) FROM student"),
    )
    eval_cli.main(["evaluate", *common, "--run", str(run), "--no-value-placeholder"])
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    items = read_jsonl(run / "items.jsonl", ItemResult)
    assert metrics["benchmark"]["ex_single_db"] == 0.5 and metrics["value_placeholder"] is False
    assert [i.outcome for i in items] == ["correct", "generation_error"]
    import sqlite3

    assert metrics["scoring_env"]["sqlite"] == sqlite3.sqlite_version
    with pytest.raises(SystemExit):
        eval_cli.main(["evaluate", *common])  # --run required


def test_cli_refuses_a_modified_copy_and_failing_gold(mini_spider: Path, tmp_path: Path) -> None:
    manifest = _manifest(mini_spider, tmp_path)
    with db_path(mini_spider, "school").open("ab") as f:
        f.write(b"\0")
    with pytest.raises(SystemExit, match="does not match the manifest"):
        eval_cli.main(
            ["gold-check", "--spider-root", str(mini_spider), "--manifest", str(manifest)]
        )
    other = build_spider(
        tmp_path / "other",
        dev=[
            {
                "db_id": "school",
                "question": "q",
                "query": "SELECT student_id FROM student",
                "query_toks": [],
                "query_toks_no_value": [],
                "question_toks": [],
                "sql": {},
            }
        ],
    )
    (tmp_path / "m2").mkdir()
    m2 = _manifest(other, tmp_path / "m2")
    assert eval_cli.gold_check(other, eval_cli._load_manifest(m2), "test", None)["passed"]


def test_gold_that_parses_but_fails_to_execute_is_an_error(
    ev: SpiderEvaluator, mini_spider: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from text2sql.eval import harness
    from text2sql.sql.executor import ExecutionResult

    def failing(*_: object, **__: object) -> ExecutionResult:
        return ExecutionResult(ok=False, error_kind="timeout", error="exceeded")

    monkeypatch.setattr(harness, "execute_read_only", failing)
    with pytest.raises(GoldExecutionError, match="gold SQL failed"):
        evaluate_item(GOLD, _pred("SELECT student_id FROM student"), mini_spider, ev)


def test_cli_exits_nonzero_when_gold_check_fails(
    mini_spider: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(mini_spider, tmp_path)
    monkeypatch.setattr(eval_cli, "gold_check", lambda *a, **k: {"passed": False, "failures": [1]})
    with pytest.raises(SystemExit, match="gold check FAILED"):
        eval_cli.main(
            ["gold-check", "--spider-root", str(mini_spider), "--manifest", str(manifest)]
        )


def test_cli_evaluates_a_subset_run_on_its_own_examples(mini_spider: Path, tmp_path: Path) -> None:
    manifest = _manifest(mini_spider, tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    meta = RunMeta(
        experiment_id="s-1",
        created_at="t",
        split="test",
        n_examples=1,
        example_ids=["dev-0001"],
        dataset={},
        model_id="m",
        prompt_version="p",
        generation={},
        seed=1,
        harness_version="h",
    )
    (run / "meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    common = ["--spider-root", str(mini_spider), "--manifest", str(manifest), "--run", str(run)]
    eval_cli.main(["evaluate", *common])
    assert [i.id for i in read_jsonl(run / "items.jsonl", ItemResult)] == ["dev-0001"]
    bad = meta.model_copy(update={"example_ids": ["dev-0001", "dev-9999"]})
    (run / "meta.json").write_text(bad.model_dump_json(), encoding="utf-8")
    with pytest.raises(SystemExit, match="not in the split"):
        eval_cli.main(["evaluate", *common])
