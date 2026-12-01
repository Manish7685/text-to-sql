"""Comparison report: full-split vs shared-subset tables, paired tests, guards, plot."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from text2sql.eval import __main__ as eval_cli
from text2sql.eval.records import ItemResult, RunMeta, dump_json, write_jsonl
from text2sql.eval.report import compare, to_markdown, write_report

IDS = [f"dev-{i:04d}" for i in range(12)]
SUBSET = IDS[::2]


def _item(i: str, ex: bool) -> ItemResult:
    return ItemResult(
        id=i,
        db_id=f"db{int(i[-1]) % 3}",
        difficulty="easy" if i < "dev-0006" else "hard",
        outcome="correct" if ex else "wrong_result",
        ex=ex,
        em=ex,
        em_parsed=True,
        pred_sql="SELECT 1",
        executed_ok=True,
        empty_result=False,
        exec_latency_ms=1.0,
        gen_latency_ms=10.0,
    )


def _run(
    root: Path,
    name: str,
    correct: set[str],
    subset: list[str] | None = None,
    placeholder: bool = True,
    scored: bool = True,
    adapter: str | None = None,
) -> Path:
    d = root / name
    d.mkdir(parents=True)
    ids = subset or IDS
    meta = RunMeta(
        experiment_id=name,
        created_at="t",
        split="test",
        n_examples=len(ids),
        example_ids=subset,
        dataset={},
        model_id=f"model-{name}",
        prompt_version="p",
        generation={"adapter": {"path": adapter}} if adapter else {},
        seed=1,
        harness_version="h",
    )
    (d / "meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    if scored:
        write_jsonl(d / "items.jsonl", [_item(i, i in correct) for i in ids])
        dump_json(d / "metrics.json", {"value_placeholder": placeholder})
    return d


def test_full_and_subset_tables_with_paired_tests(tmp_path: Path) -> None:
    qwen = _run(tmp_path, "qwen", set(IDS[:3]))
    gem = _run(tmp_path, "gemini", set(SUBSET), subset=SUBSET)
    report = compare([qwen, gem], n_resamples=200)
    assert [r["run"] for r in report["full_split"]] == ["qwen"]
    assert report["full_split"][0]["n"] == 12 and report["full_split"][0]["ex_single_db"] == 0.25
    sub = report["subset"]
    assert sub["n"] == 6 and "NOT the full" in sub["label"]
    rows = {r["run"]: r for r in sub["rows"]}
    assert rows["gemini"]["ex_single_db"] == 1.0
    assert rows["qwen"]["ex_single_db"] == pytest.approx(2 / 6, abs=1e-4)  # dev-0000, dev-0002
    [pair] = sub["paired"]
    assert (pair["a"], pair["b"]) == ("qwen", "gemini") and pair["b_only"] == 4.0
    assert pair["ex_diff_b_minus_a"] == pytest.approx(4 / 6) and "holm_significant" in pair
    md = to_markdown(report)
    assert "Shared subset" in md and "not Test Suite Accuracy" in md and "| qwen |" in md


def test_guards_never_mix_or_fill_in(tmp_path: Path) -> None:
    a = _run(tmp_path, "a", set(), placeholder=True)
    b = _run(tmp_path, "b", set(), placeholder=False)
    with pytest.raises(SystemExit, match="different evaluator settings"):
        compare([a, b])
    s1 = _run(tmp_path, "s1", set(), subset=SUBSET)
    s2 = _run(tmp_path, "s2", set(), subset=SUBSET[:-1])
    with pytest.raises(SystemExit, match="same question IDs"):
        compare([s1, s2])
    partial = _run(tmp_path, "partial", set(), subset=IDS[1::2])
    other = _run(tmp_path, "other", set(), subset=SUBSET)
    with pytest.raises(SystemExit):
        compare([partial, other])
    unscored = _run(tmp_path, "unscored", set(), scored=False)
    with pytest.raises(SystemExit, match="not scored"):
        compare([unscored])
    with pytest.raises(SystemExit, match="no runs"):
        compare([])


def test_qwen_full_run_missing_subset_questions_is_an_error(tmp_path: Path) -> None:
    small = tmp_path / "small"
    _run(tmp_path, "small", set())
    write_jsonl(small / "items.jsonl", [_item(i, False) for i in IDS[1::2]])  # lacks subset ids
    gem = _run(tmp_path, "gem", set(), subset=SUBSET)
    with pytest.raises(SystemExit, match="lacks"):
        compare([small, gem])


def test_write_report_and_cli(tmp_path: Path) -> None:
    qwen = _run(tmp_path / "runs", "qwen", set(IDS[:6]))
    gem = _run(tmp_path / "runs", "gemini", set(SUBSET[:2]), subset=SUBSET)
    out = tmp_path / "results"
    eval_cli.main(["compare", "--runs", str(qwen), str(gem), "--out", str(out)])
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert data["subset"]["n"] == 6 and (out / "comparison.md").is_file()
    assert (out / "ex_by_difficulty.png").stat().st_size > 1000
    with pytest.raises(SystemExit):
        eval_cli.main(["compare", "--out", str(out)])  # --runs required
    with pytest.raises(SystemExit):
        eval_cli.main(["evaluate", "--run", str(qwen)])  # needs --spider-root/--manifest
    only_full = write_report([qwen], tmp_path / "r2", n_resamples=50)
    assert "subset" not in only_full


def test_full_split_runs_get_paired_tests(tmp_path: Path) -> None:
    zero = _run(tmp_path, "zero", set(IDS[:4]))
    few = _run(tmp_path, "few", set(IDS[:8]))
    report = compare([zero, few], n_resamples=200)
    [pair] = report["full_split_paired"]
    assert (pair["a"], pair["b"]) == ("zero", "few") and pair["b_only"] == 4.0
    assert pair["ex_diff_b_minus_a"] == pytest.approx(4 / 12)
    assert "Paired comparisons on the full split" in to_markdown(report)
    single = compare([zero], n_resamples=50)
    assert "full_split_paired" not in single
    odd = tmp_path / "odd"
    _run(tmp_path, "odd", set())
    write_jsonl(odd / "items.jsonl", [_item(i, False) for i in reversed(IDS)])
    with pytest.raises(SystemExit, match="same questions"):
        compare([zero, odd])


def test_fine_tuned_runs_are_labelled_with_their_adapter(tmp_path: Path) -> None:
    base = _run(tmp_path, "base", set(IDS[:3]))
    sft = _run(tmp_path, "sft", set(IDS[:6]), adapter="/d/sql3/h/checkpoints/checkpoint-816")
    extra = [_run(tmp_path, f"x{i}", set(IDS[:i])) for i in range(1, 4)]
    report = compare([base, sft, *extra], n_resamples=200)
    assert [r["model"] for r in report["full_split"]][:2] == [
        "model-base",
        "model-sft + LoRA checkpoint-816",
    ]
    assert to_markdown(report).startswith("# SQL-3 SFT comparison")
    write_report([base, sft, *extra], tmp_path / "out")  # five systems: legend below the plot
    assert (tmp_path / "out" / "ex_by_difficulty.png").is_file()
    plain = to_markdown(compare([base], n_resamples=200))
    assert plain.startswith("# SQL-2 baseline comparison")  # SQL-2 output is unchanged
