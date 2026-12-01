"""``python -m text2sql.train report`` - SQL-3 artifacts and checkpoint selection (runs locally).

    python -m text2sql.train report --stage DRIVE/sql3/<hash> \
        --val-runs DRIVE/sql3/sft_zero_shot-<id>... [--base-val DRIVE/sql3/base_zero_shot-<id>] \
        --out results/sql3

Inputs are the training stage directory written by :mod:`text2sql.train.sft` and the **scored**
val runs of each candidate checkpoint (``python -m text2sql.eval evaluate --no-value-placeholder``,
the setting approved for model selection). The checkpoint with the highest val EX is selected
(ties: the earlier step); test is then run once, on that checkpoint only.

Writes ``val_selection.{json,md}``, ``loss_curve.png`` and copies of ``train_summary.json``,
``data_report.json`` and ``resume_check.json`` (no weights, no raw predictions).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

from text2sql.artifacts import write_json_atomic
from text2sql.eval.records import RunMeta
from text2sql.train import runlog
from text2sql.train.sft_data import choose_best

_STEP = re.compile(r"checkpoint-(\d+)$")
COPIED = ("train_summary.json", "data_report.json", "resume_check.json")


def _load_run(run: Path) -> tuple[RunMeta, dict[str, Any]]:
    meta = RunMeta.model_validate_json((run / "meta.json").read_text(encoding="utf-8"))
    metrics_file = run / "metrics.json"
    if not metrics_file.is_file():
        raise SystemExit(f"{run} is not scored: run `python -m text2sql.eval evaluate` first")
    return meta, json.loads(metrics_file.read_text(encoding="utf-8"))


def _row(run: Path, meta: RunMeta, metrics: dict[str, Any]) -> dict[str, Any]:
    if meta.split != "val":
        raise SystemExit(f"{run}: split is {meta.split!r}, selection must use val")
    if metrics.get("value_placeholder") is not False:
        raise SystemExit(f"{run}: selection runs must be scored with --no-value-placeholder")
    bench = metrics["benchmark"]
    return {
        "experiment_id": meta.experiment_id,
        "n": metrics["n_examples"],
        "ex_single_db": bench["ex_single_db"],
        "ex_ci95": bench.get("ex_ci95"),
        "em": bench["em"],
    }


def select(val_runs: list[Path], candidates: list[int]) -> dict[str, Any]:
    rows: dict[int, dict[str, Any]] = {}
    for run in val_runs:
        meta, metrics = _load_run(run)
        adapter = (meta.generation or {}).get("adapter") or {}
        m = _STEP.search(str(adapter.get("path", "")))
        if m is None:
            raise SystemExit(f"{run}: no adapter checkpoint recorded in meta.json")
        step = int(m.group(1))
        if step in rows:
            raise SystemExit(f"two val runs for checkpoint-{step}")
        rows[step] = _row(run, meta, metrics) | {"adapter": adapter}
    missing = sorted(set(candidates) - set(rows))
    if missing:
        raise SystemExit(f"candidate checkpoints without a val run: {missing}")
    sizes = {r["n"] for r in rows.values()}
    if len(sizes) != 1:
        raise SystemExit(f"val runs have different sizes {sorted(sizes)}")
    best = choose_best({s: rows[s]["ex_single_db"] for s in candidates})
    return {
        "rule": "highest val ex_single_db (value_placeholder off); ties -> earlier step",
        "candidates": candidates,
        "by_step": {str(s): rows[s] for s in sorted(rows)},
        "selected_step": best,
        "selected_adapter": rows[best]["adapter"],
    }


def _markdown(sel: dict[str, Any], base: dict[str, Any] | None) -> str:
    lines = [
        "# SQL-3 checkpoint selection (val split)",
        "",
        f"Rule: {sel['rule']}. Selected: **checkpoint-{sel['selected_step']}**.",
        "",
        "| Checkpoint | n | EX | EX 95% CI | EM |",
        "|---|---|---|---|---|",
    ]

    def fmt(r: dict[str, Any], name: str) -> str:
        ci = r.get("ex_ci95")
        ci_s = f"{100 * ci[0]:.1f}-{100 * ci[1]:.1f}" if ci else "-"
        return (
            f"| {name} | {r['n']} | {100 * r['ex_single_db']:.1f} | {ci_s} | {100 * r['em']:.1f} |"
        )

    for step, r in sel["by_step"].items():
        mark = " (selected)" if int(step) == sel["selected_step"] else ""
        lines.append(fmt(r, f"checkpoint-{step}{mark}"))
    if base:
        lines.append(fmt(base, "base model, zero-shot (reference)"))
    lines += [
        "",
        "Val is used only for this choice; the test split is evaluated once, on the selected",
        "checkpoint. Scores use `value_placeholder` off (the approved selection setting), so they",
        "are not comparable with the official-setting test numbers.",
    ]
    return "\n".join(lines) + "\n"


def _plot(log: list[dict[str, Any]], out: Path, candidates: list[int], best: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = runlog.loss_curve(log)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#3266ad", linewidth=1.6)
    for s in candidates:
        ax.axvline(s, color="#b0b0b0", linewidth=0.8, linestyle=":")
    ax.axvline(best, color="#c0392b", linewidth=1.2, label=f"selected checkpoint-{best}")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss (answer tokens)")
    ax.set_title("SQL-3 QLoRA SFT: training loss")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def report(stage: Path, val_runs: list[Path], base_val: Path | None, out: Path) -> dict[str, Any]:
    summary_file = stage / "train_summary.json"
    if not summary_file.is_file():
        raise SystemExit(f"{stage} has no train_summary.json: training is not finished")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    sel = select(val_runs, [int(s) for s in summary["candidate_steps"]])
    base = None
    if base_val is not None:
        meta, metrics = _load_run(base_val)
        if (meta.generation or {}).get("adapter"):
            raise SystemExit(f"{base_val} is not a base-model run")
        base = _row(base_val, meta, metrics)
        sel["base_zero_shot_val"] = base
    sel["config_hash"] = summary["config_hash"]
    out.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        if (stage / name).is_file():
            shutil.copyfile(stage / name, out / name)
    write_json_atomic(out / "val_selection.json", sel)
    (out / "val_selection.md").write_text(_markdown(sel, base), encoding="utf-8", newline="\n")
    _plot(runlog.read_jsonl(stage / "train_log.jsonl"), out / "loss_curve.png",
          [int(s) for s in summary["candidate_steps"]], sel["selected_step"])  # fmt: skip
    return sel


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.train")
    p.add_argument("command", choices=["report"])
    p.add_argument("--stage", type=Path, required=True, help="Drive sql3/<config_hash> folder")
    p.add_argument("--val-runs", type=Path, nargs="+", required=True)
    p.add_argument("--base-val", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    sel = report(a.stage, a.val_runs, a.base_val, a.out)
    print(
        f"selected checkpoint-{sel['selected_step']} "
        f"(val EX {100 * sel['by_step'][str(sel['selected_step'])]['ex_single_db']:.1f}%) "
        f"-> {sel['selected_adapter']['path']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
