"""Baseline comparison report (SQL-2, P1-M4 "baseline results table: JSON + plot").

Inputs are scored run directories (``meta.json``, ``items.jsonl``, ``metrics.json``). Output:

* **full split** table - runs that cover the whole split (the Qwen baselines);
* **shared subset** table - every run restricted to the same seeded subset of question IDs
  (the API baselines' subset). It is labelled as a subset, never as the full benchmark;
* **paired comparisons** on the subset - EX difference with a paired cluster-bootstrap 95% CI
  (clusters = databases), exact McNemar p-value, Holm-adjusted decisions;
* an EX-by-difficulty plot.

Runs scored with different evaluator settings (``value_placeholder``) or on different splits
are never mixed. Nothing is estimated or filled in: a run without ``items.jsonl`` is an error.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from text2sql.eval.harness import DIFFICULTIES, summarize
from text2sql.eval.records import ItemResult, RunMeta, dump_json, read_jsonl
from text2sql.eval.stats import holm, mcnemar_exact, paired_difference_ci


@dataclass
class Run:
    name: str
    meta: RunMeta
    items: list[ItemResult]
    value_placeholder: bool

    @property
    def ids(self) -> list[str]:
        return [i.id for i in self.items]


def load_run(run_dir: Path) -> Run:
    meta = RunMeta.model_validate_json((run_dir / "meta.json").read_text(encoding="utf-8"))
    items_path = run_dir / "items.jsonl"
    if not items_path.is_file():
        raise SystemExit(f"{run_dir}: not scored yet (run `python -m text2sql.eval evaluate`)")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return Run(
        meta.experiment_id,
        meta,
        read_jsonl(items_path, ItemResult),
        bool(metrics.get("value_placeholder", True)),
    )


def model_name(meta: RunMeta) -> str:
    """Base model ID, plus the merged adapter's checkpoint for fine-tuned runs (SQL-3)."""
    adapter = meta.generation.get("adapter")
    if not adapter:
        return meta.model_id
    last = str(adapter["path"]).rstrip("/").rsplit("/", 1)[-1]
    base = meta.generation.get("base_adapter")
    if base:  # SQL-4: GRPO adapter on top of the merged SFT adapter
        sft = str(base["path"]).rstrip("/").rsplit("/", 1)[-1]
        return f"{meta.model_id} + LoRA SFT {sft} + GRPO {last}"
    return f"{meta.model_id} + LoRA {last}"


def _row(run: Run, items: list[ItemResult], n_resamples: int) -> dict[str, Any]:
    m = summarize(items, n_resamples=n_resamples)
    b, d = m["benchmark"], m["diagnostics"]
    return {
        "run": run.name,
        "model": model_name(run.meta),
        "prompt_version": run.meta.prompt_version,
        "n": m["n_examples"],
        "ex_single_db": b["ex_single_db"],
        "ex_ci95": b["ex_ci95"],
        "em": b["em"],
        "em_ci95": b["em_ci95"],
        "by_difficulty": b["by_difficulty"],
        "valid_sql_rate": d["valid_sql_rate"],
        "execution_success_rate": d["execution_success_rate"],
        "invalid_sql_rate": d["invalid_sql_rate"],
        "execution_error_rate": d["execution_error_rate"],
        "timeout_rate": d["timeout_rate"],
        "empty_result_rate": d["empty_result_rate"],
        "no_sql_rate": d["no_sql_rate"],
        "generation_error_rate": d["generation_error_rate"],
        "gen_latency_ms": d["gen_latency_ms"],
        "exec_latency_ms": d["exec_latency_ms"],
        "outcomes": d["outcomes"],
        "per_database": m["per_database"],
        # Mixed-model (pooled) runs: which model answered how many questions.
        "answered_by": dict(Counter(i.model for i in items if i.model)) or None,
    }


def compare(run_dirs: list[Path], *, n_resamples: int = 10_000) -> dict[str, Any]:
    runs = [load_run(d) for d in run_dirs]
    if not runs:
        raise SystemExit("no runs given")
    settings = {r.value_placeholder for r in runs}
    splits = {r.meta.split for r in runs}
    if len(settings) > 1 or len(splits) > 1:
        raise SystemExit("runs were scored with different evaluator settings or splits")
    full = [r for r in runs if r.meta.example_ids is None]
    subsets = {tuple(r.meta.example_ids) for r in runs if r.meta.example_ids is not None}
    if len(subsets) > 1:
        raise SystemExit("subset runs do not share the same question IDs")
    report: dict[str, Any] = {
        "split": splits.pop(),
        "value_placeholder": settings.pop(),
        "metric_note": "ex_single_db = official single-database execution match on the original "
        "Spider databases (not Test Suite Accuracy); em = official exact-set match.",
        "full_split": [_row(r, r.items, n_resamples) for r in full],
    }
    if len(full) >= 2:
        ids = full[0].ids
        if any(r.ids != ids for r in full[1:]):
            raise SystemExit("full-split runs do not cover the same questions in the same order")
        report["full_split_paired"] = _paired(full, {r.name: r.items for r in full}, n_resamples)
    if subsets:
        subset_ids = list(subsets.pop())
        wanted = set(subset_ids)
        restricted: dict[str, list[ItemResult]] = {}
        for r in runs:
            by_id = {i.id: i for i in r.items}
            missing = wanted - set(by_id)
            if missing:
                raise SystemExit(f"{r.name} lacks {len(missing)} subset questions")
            restricted[r.name] = [by_id[i] for i in subset_ids]
        report["subset"] = {
            "label": f"seeded difficulty-stratified subset of {len(subset_ids)} questions "
            "(NOT the full Spider dev benchmark)",
            "n": len(subset_ids),
            "rows": [_row(r, restricted[r.name], n_resamples) for r in runs],
            "paired": _paired(runs, restricted, n_resamples),
        }
    return report


def _paired(
    runs: list[Run], items: dict[str, list[ItemResult]], n_resamples: int
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a, b in itertools.combinations([r.name for r in runs], 2):
        xa, xb = items[a], items[b]
        clusters = [i.db_id for i in xa]
        diff = paired_difference_ci(
            [float(i.ex) for i in xa], [float(i.ex) for i in xb], clusters, n_resamples
        )
        mc = mcnemar_exact([i.ex for i in xa], [i.ex for i in xb])
        out.append(
            {
                "a": a,
                "b": b,
                "ex_diff_b_minus_a": diff["mean"],
                "ci95": [diff["ci_low"], diff["ci_high"]],
                "a_only": mc["a_only"],
                "b_only": mc["b_only"],
                "mcnemar_p": mc["p_value"],
            }
        )
    rejected = holm({f"{p['a']}|{p['b']}": float(p["mcnemar_p"]) for p in out})
    for p in out:
        p["holm_significant"] = rejected[f"{p['a']}|{p['b']}"]
    return out


def to_markdown(report: dict[str, Any]) -> str:
    def pct(x: float | None) -> str:
        return "-" if x is None else f"{100 * x:.1f}"

    def table(rows: list[dict[str, Any]]) -> list[str]:
        head = (
            "| Run | Model | n | EX | EX 95% CI | EM | valid | exec ok | empty | no SQL | "
            "gen fail | " + " | ".join(f"EX {d}" for d in DIFFICULTIES) + " |"
        )
        lines = [head, "|" + "---|" * (11 + len(DIFFICULTIES))]
        for r in rows:
            ci = r["ex_ci95"] or [None, None]
            lines.append(
                f"| {r['run']} | {r['model']} | {r['n']} | {pct(r['ex_single_db'])} | "
                f"{pct(ci[0])}-{pct(ci[1])} | {pct(r['em'])} | {pct(r['valid_sql_rate'])} | "
                f"{pct(r['execution_success_rate'])} | {pct(r['empty_result_rate'])} | "
                f"{pct(r['no_sql_rate'])} | {pct(r['generation_error_rate'])} | "
                + " | ".join(pct(r["by_difficulty"][d]["ex"]) for d in DIFFICULTIES)
                + " |"
            )
        return lines

    tuned = any(" + LoRA " in r["model"] for r in report["full_split"])
    title = "SQL-3 SFT comparison" if tuned else "SQL-2 baseline comparison"
    if any(" + GRPO " in r["model"] for r in report["full_split"]):
        title = "SQL-4 base / SFT / GRPO comparison"
    lines = [
        f"# {title} ({report['split']} split)",
        "",
        report["metric_note"],
        f"Evaluator `value_placeholder`: {report['value_placeholder']}.",
        "All rates in %.",
        "",
    ]

    def paired(pairs: list[dict[str, Any]]) -> list[str]:
        out = [
            "| A | B | EX(B) - EX(A) | 95% CI | only A | only B | McNemar p | Holm |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for p in pairs:
            out.append(
                f"| {p['a']} | {p['b']} | {pct(p['ex_diff_b_minus_a'])} | "
                f"{pct(p['ci95'][0])} to {pct(p['ci95'][1])} | {int(p['a_only'])} | "
                f"{int(p['b_only'])} | {p['mcnemar_p']:.4f} | "
                f"{'significant' if p['holm_significant'] else 'n.s.'} |"
            )
        return out

    if report["full_split"]:
        lines += ["## Full split", "", *table(report["full_split"]), ""]
    if report.get("full_split_paired"):
        lines += ["### Paired comparisons on the full split (EX)", ""]
        lines += [*paired(report["full_split_paired"]), ""]
    if "subset" in report:
        sub = report["subset"]
        lines += [f"## Shared subset: {sub['label']}", "", *table(sub["rows"]), ""]
        for r in sub["rows"]:
            if r.get("answered_by"):
                counts = ", ".join(f"{k}: {v}" for k, v in sorted(r["answered_by"].items()))
                lines += [f"**{r['run']} is a MIXED-MODEL pool** (answered by {counts}).", ""]
        lines += ["### Paired comparisons on the subset (EX)", "", *paired(sub["paired"])]
    return "\n".join(lines) + "\n"


def plot(report: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [("full", report["full_split"])]
    if "subset" in report:
        groups.append(("subset", report["subset"]["rows"]))
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4), squeeze=False)
    for ax, (title, rows) in zip(axes[0], groups, strict=True):
        width = 0.8 / max(1, len(rows))
        for k, r in enumerate(rows):
            xs = [i + k * width for i in range(len(DIFFICULTIES))]
            ax.bar(
                xs,
                [100 * r["by_difficulty"][d]["ex"] for d in DIFFICULTIES],
                width,
                label=f"{r['run']} (n={r['n']})",
            )
        ax.set_xticks([i + 0.4 - width / 2 for i in range(len(DIFFICULTIES))], DIFFICULTIES)
        ax.set_ylabel("EX single-DB (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"{title} ({report['split']})")
        if len(rows) > 4:  # too many to fit inside without covering bars
            ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
        else:
            ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(run_dirs: list[Path], out: Path, *, n_resamples: int = 10_000) -> dict[str, Any]:
    report = compare(run_dirs, n_resamples=n_resamples)
    dump_json(out / "comparison.json", report)
    (out / "comparison.md").write_text(to_markdown(report), encoding="utf-8", newline="\n")
    plot(report, out / "ex_by_difficulty.png")
    return report
