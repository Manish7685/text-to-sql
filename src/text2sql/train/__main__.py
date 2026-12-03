"""``python -m text2sql.train report|audit`` - training artifacts and checkpoint selection (local).

    python -m text2sql.train report --stage DRIVE/sql3/<hash> \
        --val-runs DRIVE/sql3/sft_zero_shot-<id>... [--base-val DRIVE/sql3/base_zero_shot-<id>] \
        --out results/sql3

Inputs are the training stage directory written by :mod:`text2sql.train.sft` and the **scored**
val runs of each candidate checkpoint (``python -m text2sql.eval evaluate --no-value-placeholder``,
the setting approved for model selection). The checkpoint with the highest val EX is selected
(ties: the earlier step); test is then run once, on that checkpoint only.

Writes ``val_selection.{json,md}``, ``loss_curve.png`` and copies of ``train_summary.json``,
``data_report.json`` and ``resume_check.json`` (no weights, no raw predictions).

SQL-4 (``train_summary.json`` has ``kind: grpo``): ``report`` applies the same selection rule to the
GRPO checkpoints (``--base-val`` is then the SFT val run) and plots the reward-component curves.
``audit --spider-root DIR --manifest FILE`` writes the reward-hacking pattern rates and the seeded
sample of rollouts for manual reading.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

from text2sql.artifacts import write_json_atomic
from text2sql.data.spider import Manifest, split_examples
from text2sql.eval.records import RunMeta
from text2sql.train import runlog
from text2sql.train.grpo_data import COMPONENTS, audit, audit_sample, component_curves
from text2sql.train.sft_data import choose_best

_STEP = re.compile(r"checkpoint-(\d+)$")
COPIED = ("train_summary.json", "data_report.json", "resume_check.json", "smoke.json")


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


def _markdown(sel: dict[str, Any], base: dict[str, Any] | None, grpo: bool = False) -> str:
    lines = [
        f"# {'SQL-4 GRPO' if grpo else 'SQL-3'} checkpoint selection (val split)",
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
        lines.append(fmt(base, "SFT (reference)" if grpo else "base model, zero-shot (reference)"))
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


def _plot_rewards(curves: list[dict[str, float]], out: Path, best: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    steps = [c["step"] for c in curves]
    for name in COMPONENTS[:-1]:
        axes[0].plot(steps, [c[name] for c in curves], linewidth=1.6, label=name)
    axes[0].set_title("reward components (mean per rollout, unweighted)")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(steps, [c["total"] for c in curves], color="#3266ad", linewidth=1.6)
    axes[1].set_title("total weighted reward")
    for ax in axes:
        ax.axvline(best, color="#c0392b", linewidth=1.0, linestyle="--")
        ax.set_xlabel("optimizer step (dashed: selected checkpoint)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SQL-4 GRPO: training rollouts (not an accuracy measure)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_audit(stage: Path, gold_sql: dict[str, str], out: Path, seed: int = 1234) -> None:
    """Hacking-pattern rates and the manual-reading sample (design §5)."""
    rollouts = runlog.read_jsonl(stage / "rollouts_train.jsonl")
    if not rollouts:
        raise SystemExit(f"{stage} has no training rollouts")
    rep = audit(rollouts, gold_sql)
    before = runlog.read_jsonl(stage / "rollouts_sft.jsonl")
    if before:  # the same patterns in the SFT model's own samples, as the reference
        rows = [dict(r, step=0, session="sft") for r in before if r["id"] in gold_sql]
        rep["sft_reference"] = audit(rows, gold_sql)["by_window"][0]
    out.mkdir(parents=True, exist_ok=True)
    last = max(int(r["step"]) for r in rollouts)
    steps = sorted({1, *(round(last * f) for f in (0.25, 0.5, 0.75, 1.0))})
    sample = audit_sample(rollouts, steps, seed)
    write_json_atomic(out / "hacking_audit.json", rep)
    lines = [
        "# SQL-4 reward-hacking audit",
        "",
        f"{rep['n_rollouts']} training rollouts. Share showing each pattern, per window of "
        f"{rep['window']} steps",
        "(a rising rate would suggest hacking). `sft` = the SFT model's own samples.",
        "",
    ]
    tables = rep["by_window"] + (
        [dict(rep["sft_reference"], steps="sft")] if "sft_reference" in rep else []
    )
    names = sorted({p for w in tables for p in w["rates"]})
    lines += ["| Steps | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for w in tables:
        cells = " | ".join(f"{100 * w['rates'].get(p, 0.0):.1f}%" for p in names)
        lines.append(f"| {w['steps']} | {w['n']} | {cells} |")
    lines += ["", f"## Manual-reading sample ({len(sample)} rollouts, seed {seed})", ""]
    for r in sample:
        lines += [
            f"**step {r['step']}, {r['id']}** - total {r['total']}, match {r['match']:.0f}, "
            f"partial {r['partial']:.2f}, guards {list(r['guards'])}",
            "",
            f"- gold: `{' '.join(gold_sql[str(r['id'])].split())}`",
            f"- output: `{' '.join(str(r['text']).replace('`', '').split())[:400]}`",
            "",
        ]
    text = "\n".join(lines).rstrip("\n") + "\n"
    (out / "hacking_audit.md").write_text(text, encoding="utf-8", newline="\n")


def report(stage: Path, val_runs: list[Path], base_val: Path | None, out: Path) -> dict[str, Any]:
    summary_file = stage / "train_summary.json"
    if not summary_file.is_file():
        raise SystemExit(f"{stage} has no train_summary.json: training is not finished")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    grpo = summary.get("kind") == "grpo"
    sel = select(val_runs, [int(s) for s in summary["candidate_steps"]])
    base = None
    if base_val is not None:
        meta, metrics = _load_run(base_val)
        tuned = bool((meta.generation or {}).get("adapter"))
        if grpo and (not tuned or meta.generation.get("base_adapter")):
            raise SystemExit(f"{base_val} is not an SFT run")
        if not grpo and tuned:
            raise SystemExit(f"{base_val} is not a base-model run")
        base = _row(base_val, meta, metrics)
        sel["sft_val" if grpo else "base_zero_shot_val"] = base
    sel["config_hash"] = summary["config_hash"]
    out.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        if (stage / name).is_file():
            shutil.copyfile(stage / name, out / name)
    write_json_atomic(out / "val_selection.json", sel)
    (out / "val_selection.md").write_text(
        _markdown(sel, base, grpo), encoding="utf-8", newline="\n"
    )
    if grpo:
        curves = component_curves(runlog.read_jsonl(stage / "rollouts_train.jsonl"))
        write_json_atomic(out / "reward_curves.json", curves)
        _plot_rewards(curves, out / "reward_curves.png", sel["selected_step"])
        picked = json.loads((stage / "selection.json").read_text(encoding="utf-8"))
        write_json_atomic(out / "prompt_selection.json", picked)
        return sel
    _plot(runlog.read_jsonl(stage / "train_log.jsonl"), out / "loss_curve.png",
          [int(s) for s in summary["candidate_steps"]], sel["selected_step"])  # fmt: skip
    return sel


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.train")
    p.add_argument("command", choices=["report", "audit"])
    p.add_argument("--stage", type=Path, required=True, help="Drive sql3|sql4/<config_hash> folder")
    p.add_argument("--val-runs", type=Path, nargs="+")
    p.add_argument("--base-val", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--spider-root", type=Path)
    p.add_argument("--manifest", type=Path)
    a = p.parse_args(argv)
    if a.command == "audit":
        if a.spider_root is None or a.manifest is None:
            p.error("audit needs --spider-root and --manifest")
        manifest = Manifest.model_validate_json(a.manifest.read_text(encoding="utf-8"))
        gold = {e.id: e.query for e in split_examples(a.spider_root, manifest, "train")}
        write_audit(a.stage, gold, a.out)
        return
    if not a.val_runs:
        p.error("report needs --val-runs")
    sel = report(a.stage, a.val_runs, a.base_val, a.out)
    print(
        f"selected checkpoint-{sel['selected_step']} "
        f"(val EX {100 * sel['by_step'][str(sel['selected_step'])]['ex_single_db']:.1f}%) "
        f"-> {sel['selected_adapter']['path']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
