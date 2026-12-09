"""Error taxonomy rules (one test per rule, plus the regressions found by manual review)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from text2sql.eval.records import ItemResult
from text2sql.eval.taxonomy import CATEGORIES, DEFINITIONS, analyze, categorize, to_markdown

GOLD = "SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.id = T2.sid WHERE T2.year = 2014"


def _item(pred: str | None, **kw: Any) -> ItemResult:
    base: dict[str, Any] = {
        "id": "dev-0001",
        "db_id": "d",
        "difficulty": "medium",
        "outcome": "wrong_result",
        "ex": False,
        "em": False,
        "em_parsed": False,
        "pred_sql": pred,
        "executed_ok": True,
        "empty_result": False,
    }
    return ItemResult.model_validate(base | kw)


def labels(pred: str | None, gold: str = GOLD, **kw: Any) -> list[str]:
    return categorize(_item(pred, **kw), gold)[0]


def test_definitions_cover_every_category() -> None:
    assert set(DEFINITIONS) == set(CATEGORIES)


def test_correct_items_are_not_categorized() -> None:
    with pytest.raises(ValueError, match="correct"):
        categorize(_item("SELECT 1", ex=True), GOLD)


def test_execution_error_labels() -> None:
    unknown = labels(
        "SELECT nme FROM singer",
        outcome="execution_error",
        executed_ok=False,
        error="no such column: nme",
    )
    assert {"unknown_column", "schema_linking", "execution_failure"} <= set(unknown)
    assert "unknown_table" in labels(
        "SELECT a FROM nope", outcome="execution_error", error="no such table: nope"
    )
    assert "join" in labels(GOLD, outcome="execution_error", error="ambiguous column name: id")
    assert "aggregation" in labels(
        GOLD, outcome="execution_error", error="misuse of aggregate function count()"
    )
    assert labels(None, outcome="no_sql", executed_ok=False) == ["generation_failure"]
    assert "syntax_or_format" in labels("SELEC x", outcome="syntax_error", executed_ok=False)
    assert "execution_failure" in labels(GOLD, outcome="timeout", executed_ok=False)


def test_official_clause_scores_only_count_for_parsed_predictions() -> None:
    zeros = {k: 0.0 for k in ("select", "select(no AGG)", "where", "group", "order", "IUEN")}
    unparsed = labels(GOLD, em_parsed=False, partial_f1=zeros)  # same SQL: no structural diff
    assert unparsed == ["other"]  # upstream's all-zero scores for unparsable SQL are ignored
    parsed = labels(GOLD, em_parsed=True, partial_f1=zeros)
    assert {"column_selection", "filter", "group_having", "order_limit", "nested_or_set"} <= set(
        parsed
    )
    agg_only = labels(GOLD, em_parsed=True, partial_f1={"select": 0.5, "select(no AGG)": 1.0})
    assert "aggregation" in agg_only and "column_selection" not in agg_only
    assert "values_or_literals" in labels(GOLD, em_parsed=True, em=True)


def test_structural_rules() -> None:
    assert "table_selection" in labels("SELECT name FROM singer WHERE year = 2014")
    same_tables_more_joins = labels(
        "SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.id = T2.sid "
        "JOIN concert AS T3 ON T3.sid = T1.id WHERE T2.year = 2014"
    )
    assert "join" in same_tables_more_joins
    assert "aggregation" in labels(GOLD.replace("SELECT T1.name", "SELECT count(T1.name)"))
    assert "column_selection" in labels(GOLD.replace("T1.name", "T1.age"))  # wrong column
    assert "column_selection" in labels(GOLD.replace("T1.name", "T1.name, T1.age"))  # wider
    assert "order_limit" in labels(GOLD + " ORDER BY T1.name LIMIT 3")
    assert "nested_or_set" in labels(GOLD + " UNION SELECT name FROM singer")
    grouped = "SELECT name, count(*) FROM singer GROUP BY name"
    assert "group_having" in labels("SELECT name, count(*) FROM singer GROUP BY id", gold=grouped)


def test_regressions_found_by_manual_review() -> None:
    # 1. Spider gold writes strings in double quotes: they are values, not columns.
    gold_dq = 'SELECT name FROM country WHERE language = "English"'
    assert labels("SELECT name FROM country WHERE language = 'English'", gold=gold_dq) == ["other"]
    # 2. Join keys are not "wrong columns"; a missing join is a table problem.
    two = "SELECT T1.name FROM people AS T1 JOIN poker AS T2 ON T1.pid = T2.pid"
    missing_join = labels("SELECT T1.name FROM people AS T1", gold=two)
    assert "table_selection" in missing_join and "column_selection" not in missing_join
    # 3. A missing WHERE condition is a filter error only (not column/value errors).
    gold3 = 'SELECT lang FROM c WHERE head = "Beatrix" AND official = "T"'
    assert labels("SELECT lang FROM c WHERE head = 'Beatrix'", gold=gold3) == ["filter"]
    # 4. A wrong-case literal is a value error (SQLite compares strings case-sensitively).
    gold4 = "SELECT name FROM students WHERE country = 'haiti'"
    assert labels("SELECT name FROM students WHERE country = 'Haiti'", gold=gold4) == [
        "values_or_literals"
    ]


def test_wrong_database_is_never_assigned() -> None:
    for pred in ("SELECT 1", "SELECT nope FROM x", None):
        assert "wrong_database" not in labels(pred)


def test_analyze_counts_shares_and_seeded_examples(mini_spider: Path) -> None:
    from text2sql.data.spider import load_examples, load_tables

    tables = load_tables(mini_spider)
    exs = {e.id: e for e in load_examples(mini_spider, "dev.json")}
    items = [
        _item("SELECT avg(grade) FROM student", id="dev-0000", db_id="school", ex=True),
        _item("SELECT student_id FROM student", id="dev-0001", db_id="school"),
    ]
    r1 = analyze(items, exs, tables, n_examples=2, seed=3)
    assert r1 == analyze(items, exs, tables, n_examples=2, seed=3)  # deterministic
    assert r1["n_items"] == 2 and r1["n_failures"] == 1 and r1["ex_correct_em_wrong"] == 1
    assert sum(r1["labels"].values()) >= 1 and r1["label_share_of_failures"]["other"] <= 1.0
    some = next(iter(r1["examples"].values()))[0]
    assert some["id"] == "dev-0001" and "CREATE TABLE student" in some["relevant_schema"]
    md = to_markdown({"run": r1})
    assert "| failures / n | 1 / 2 |" in md and "Representative examples: run" in md


def test_cli_errors_command(mini_spider: Path, tmp_path: Path) -> None:
    from text2sql.config import DataConfig, config_hash
    from text2sql.data.spider import build_manifest
    from text2sql.eval import __main__ as eval_cli
    from text2sql.eval.records import Prediction, RunMeta, append_jsonl

    cfg = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        build_manifest(mini_spider, cfg, config_hash(cfg)).model_dump_json(), "utf-8"
    )
    run = tmp_path / "run"
    run.mkdir()
    meta = RunMeta(
        experiment_id="r-1",
        created_at="t",
        split="test",
        n_examples=2,
        dataset={},
        model_id="m",
        prompt_version="p",
        generation={},
        seed=1,
        harness_version="h",
    )
    (run / "meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    append_jsonl(
        run / "predictions.jsonl",
        Prediction(id="dev-0000", raw_output="x", pred_sql="SELECT grade FROM student"),
    )
    common = ["--spider-root", str(mini_spider), "--manifest", str(manifest)]
    with pytest.raises(SystemExit, match="not scored"):
        eval_cli.main(["errors", *common, "--runs", str(run), "--out", str(tmp_path / "out")])
    eval_cli.main(["evaluate", *common, "--run", str(run)])
    eval_cli.main(["errors", *common, "--runs", str(run), "--out", str(tmp_path / "out")])
    data = json.loads((tmp_path / "out" / "error_analysis.json").read_text(encoding="utf-8"))
    assert data["runs"]["r-1"]["n_failures"] == 2 and "definitions" in data
    assert (tmp_path / "out" / "error_analysis.md").is_file()
    with pytest.raises(SystemExit):
        eval_cli.main(["errors", *common])  # --runs/--out required


def test_withhold_examples_keeps_every_aggregate(mini_spider: Path) -> None:
    from text2sql.data.spider import load_examples, load_tables
    from text2sql.eval import taxonomy

    exs = {e.id: e for e in load_examples(mini_spider, "dev.json")}
    items = [_item("SELECT student_id FROM student", id="dev-0001", db_id="school")]
    full = analyze(items, exs, load_tables(mini_spider))
    held = taxonomy.withhold_examples(full)
    assert full["examples"] and held["examples"] == {}
    assert held["examples_note"] == taxonomy.EXAMPLES_WITHHELD_NOTE
    assert {k: v for k, v in held.items() if k not in ("examples", "examples_note")} == {
        k: v for k, v in full.items() if k != "examples"
    }
    md_full, md_held = to_markdown({"run": full}), to_markdown({"run": held})
    assert md_held.split("## Label definitions")[0] == md_full.split("## Label definitions")[0]
    assert "**Predicted:**" in md_full and "**Predicted:**" not in md_held


def test_cli_errors_withholds_api_provider_examples(mini_spider: Path, tmp_path: Path) -> None:
    """Regression (SQL-6 step 7): Gemini/Groq runs get aggregates only; local runs keep examples."""
    from text2sql.config import DataConfig, config_hash
    from text2sql.data.spider import build_manifest
    from text2sql.eval import __main__ as eval_cli
    from text2sql.eval import taxonomy
    from text2sql.eval.records import Prediction, RunMeta, append_jsonl

    cfg = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        build_manifest(mini_spider, cfg, config_hash(cfg)).model_dump_json(), "utf-8"
    )
    runs = {  # experiment id: (meta.json generation.provider, a wrong prediction for dev-0000)
        "base-1": ("transformers", "SELECT grade FROM student"),
        "gemini-1": ("google-genai", "SELECT grade FROM student WHERE grade = 4242"),
        "groq-1": ("groq", "SELECT grade FROM student WHERE grade = 5353"),
    }
    common = ["--spider-root", str(mini_spider), "--manifest", str(manifest)]
    dirs = []
    for name, (provider, sql) in runs.items():
        run = tmp_path / name
        run.mkdir()
        meta = RunMeta(experiment_id=name, created_at="t", split="test", n_examples=2,
                       dataset={}, model_id="m", prompt_version="p",
                       generation={"provider": provider}, seed=1, harness_version="h")  # fmt: skip
        (run / "meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
        append_jsonl(
            run / "predictions.jsonl", Prediction(id="dev-0000", raw_output=sql, pred_sql=sql)
        )
        eval_cli.main(["evaluate", *common, "--run", str(run)])
        dirs.append(str(run))
    out = tmp_path / "out"
    eval_cli.main(["errors", *common, "--runs", *dirs, "--out", str(out)])
    raw_json = (out / "error_analysis.json").read_text(encoding="utf-8")
    md = (out / "error_analysis.md").read_text(encoding="utf-8")
    data = json.loads(raw_json)["runs"]

    base = data["base-1"]  # local runs keep their seeded examples, with predicted SQL
    assert base["examples"] and "examples_note" not in base
    assert any(
        r["pred_sql"] == runs["base-1"][1] for rows in base["examples"].values() for r in rows
    )
    assert f"- **Predicted:** `{runs['base-1'][1]}`" in md
    for name in ("gemini-1", "groq-1"):
        r = data[name]
        assert r["examples"] == {} and r["examples_note"] == taxonomy.EXAMPLES_WITHHELD_NOTE
        assert r["n_items"] == 2 and r["n_failures"] == 2  # aggregates retained
        assert set(r["labels"]) == set(CATEGORIES) and sum(r["labels"].values()) >= 2
        assert set(r["label_share_of_failures"]) == set(CATEGORIES)
        assert "pred_sql" not in json.dumps(r)
        assert runs[name][1] not in raw_json and runs[name][1] not in md
        assert f"## Representative examples: {name}\n" not in md  # no per-run section
    assert "| failures / n | 2 / 2 | 2 / 2 | 2 / 2 |" in md  # summary table covers all runs
    # One combined section with a single note, after the local runs' examples (as in the
    # cleaned results/sql2/error_analysis.md).
    head = "## Representative examples: gemini-1 and groq-1\n"
    assert md.count("## Representative examples:") == 2 and md.count(head) == 1
    assert md.index("## Representative examples: base-1\n") < md.index(head)
    assert md.split(head, 1)[1] == f"\n{taxonomy.EXAMPLES_WITHHELD_NOTE}\n"
