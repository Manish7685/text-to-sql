"""``python -m text2sql.eval`` - harness commands (SQL-2).

    python -m text2sql.eval gold-check --spider-root DIR --manifest data/manifest.json \
        --split test --out results/sql2/gold_check_test.json
    python -m text2sql.eval evaluate --spider-root DIR --manifest data/manifest.json --run RUN_DIR

``gold-check`` scores the gold SQL as if it were a prediction: it must reach EX = EM = 100%.
``compare`` builds the baseline comparison (JSON, Markdown, plot) from scored runs:
``python -m text2sql.eval compare --runs RUN_DIR... --out results/sql2``.
``evaluate`` reads ``RUN_DIR/meta.json`` and ``predictions.jsonl`` and writes ``items.jsonl`` and
``metrics.json``. It never calls a model, so it can be re-run any time on saved predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from text2sql.data.spider import (
    TABLES_FILE,
    Manifest,
    load_tables,
    split_examples,
    verify_against_manifest,
)
from text2sql.eval import ablation, taxonomy
from text2sql.eval.harness import evaluate, gold_as_predictions, harness_version, summarize
from text2sql.eval.official import SpiderEvaluator
from text2sql.eval.records import (
    ItemResult,
    Prediction,
    RunMeta,
    dump_json,
    read_jsonl,
    write_jsonl,
)
from text2sql.eval.report import to_markdown, write_report


def _load_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_text(encoding="utf-8"))


def _check_copy(root: Path, manifest: Manifest) -> None:
    problems = verify_against_manifest(root, manifest)
    if problems:
        raise SystemExit("Spider copy does not match the manifest:\n- " + "\n- ".join(problems))


def gold_check(
    root: Path, manifest: Manifest, split: str, out: Path | None, *, value_placeholder: bool = True
) -> dict[str, Any]:
    _check_copy(root, manifest)
    examples = split_examples(root, manifest, split)  # type: ignore[arg-type]
    evaluator = SpiderEvaluator(root / TABLES_FILE, value_placeholder=value_placeholder)
    items = evaluate(examples, gold_as_predictions(examples), root, evaluator)
    metrics = summarize(items, n_resamples=200)
    failures = [i.model_dump() for i in items if not (i.ex and i.em)]
    report = {
        "split": split,
        "n": len(items),
        "ex": metrics["benchmark"]["ex_single_db"],
        "em": metrics["benchmark"]["em"],
        "by_difficulty": metrics["benchmark"]["by_difficulty"],
        "failures": failures,
        "passed": not failures,
        "value_placeholder": value_placeholder,
        "harness_version": harness_version(),
    }
    if out is not None:
        dump_json(out, report)
    print(json.dumps({k: report[k] for k in ("split", "n", "ex", "em", "passed")}), flush=True)
    return report


def evaluate_run(
    root: Path, manifest: Manifest, run: Path, *, value_placeholder: bool = True
) -> dict[str, Any]:
    _check_copy(root, manifest)
    meta = RunMeta.model_validate_json((run / "meta.json").read_text(encoding="utf-8"))
    examples = split_examples(root, manifest, meta.split)
    if meta.example_ids is not None:  # a subset run is scored on exactly its own examples
        wanted = set(meta.example_ids)
        examples = [e for e in examples if e.id in wanted]
        if len(examples) != len(wanted):
            raise SystemExit("meta.json lists example IDs that are not in the split")
    predictions = read_jsonl(run / "predictions.jsonl", Prediction)
    evaluator = SpiderEvaluator(root / TABLES_FILE, value_placeholder=value_placeholder)
    items = evaluate(examples, predictions, root, evaluator)
    write_jsonl(run / "items.jsonl", list(items))
    metrics = summarize(items) | {
        "experiment_id": meta.experiment_id,
        "split": meta.split,
        "value_placeholder": value_placeholder,
    }
    dump_json(run / "metrics.json", metrics)
    print(json.dumps({"experiment_id": meta.experiment_id, **metrics["benchmark"]}, default=str))
    return metrics


def error_analysis(root: Path, manifest: Manifest, runs: list[Path], out: Path) -> dict[str, Any]:
    """Error taxonomy for scored runs -> ``error_analysis.json`` and ``error_analysis.md``."""
    _check_copy(root, manifest)
    tables = load_tables(root)
    results: dict[str, dict[str, Any]] = {}
    for run in runs:
        meta = RunMeta.model_validate_json((run / "meta.json").read_text(encoding="utf-8"))
        items = read_jsonl(run / "items.jsonl", ItemResult)
        if not items:
            raise SystemExit(f"{run}: not scored yet (run `evaluate` first)")
        examples = {e.id: e for e in split_examples(root, manifest, meta.split)}
        result = taxonomy.analyze(items, examples, tables)
        if meta.generation.get("provider") in taxonomy.EXTERNAL_API_PROVIDERS:
            result = taxonomy.withhold_examples(result)  # aggregates only for API runs
        results[meta.experiment_id] = result
    dump_json(out / "error_analysis.json", {"definitions": taxonomy.DEFINITIONS, "runs": results})
    (out / "error_analysis.md").write_text(
        taxonomy.to_markdown(results), encoding="utf-8", newline="\n"
    )
    for name, r in results.items():
        top = sorted(((v, k) for k, v in r["labels"].items() if v), reverse=True)[:5]
        print(f"{name}: {r['n_failures']} failures; top labels {[(k, v) for v, k in top]}")
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.eval")
    p.add_argument("command", choices=["gold-check", "evaluate", "compare", "errors", "ablation"])
    p.add_argument("--spider-root", type=Path, help="extracted spider_data/")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--runs", type=Path, nargs="+", help="scored run directories (compare)")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--out", type=Path)
    p.add_argument("--run", type=Path, help="run directory (evaluate)")
    p.add_argument(
        "--no-value-placeholder",
        action="store_true",
        help="skip upstream's pred.replace('value', '1') (needed for train/val; see official.py)",
    )
    a = p.parse_args(argv)
    if a.command == "compare":
        if not a.runs or a.out is None:
            p.error("compare needs --runs and --out")
        report = write_report(a.runs, a.out)
        print(to_markdown(report), flush=True)
        return
    if a.command == "ablation":
        if not a.runs or a.out is None:
            p.error("ablation needs --runs and --out")
        print(ablation.to_markdown(ablation.write_ablation(a.runs, a.out)), flush=True)
        return
    if a.spider_root is None or a.manifest is None:
        p.error(f"{a.command} needs --spider-root and --manifest")
    manifest = _load_manifest(a.manifest)
    if a.command == "errors":
        if not a.runs or a.out is None:
            p.error("errors needs --runs and --out")
        error_analysis(a.spider_root, manifest, a.runs, a.out)
        return
    if a.command == "gold-check":
        report = gold_check(
            a.spider_root, manifest, a.split, a.out, value_placeholder=not a.no_value_placeholder
        )
        if not report["passed"]:
            raise SystemExit(f"gold check FAILED on {a.split}: {len(report['failures'])} items")
        return
    if a.run is None:
        p.error("evaluate needs --run")
    evaluate_run(a.spider_root, manifest, a.run, value_placeholder=not a.no_value_placeholder)


if __name__ == "__main__":
    main()
