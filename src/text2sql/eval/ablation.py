"""Schema-linking ablation report (SQL-4, P1-R10): every model x every schema-prompt variant.

Each variant is compared with the same model's ``full`` run: EX difference, paired
cluster-bootstrap 95% CI, exact McNemar, and Holm over all comparisons in the table. A missing
``full`` run, a duplicate cell, different questions or different evaluator settings are errors;
nothing is filled in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from text2sql.eval.records import dump_json
from text2sql.eval.report import Run, load_run, model_name
from text2sql.eval.stats import holm, mcnemar_exact, paired_difference_ci

VARIANTS = ("full", "tables", "columns", "samples")
NOTE = (
    "`tables` and `columns` are ORACLE linkings built from the gold SQL: upper bounds, not usable "
    "systems. `samples` (3 rows per table) uses only database content available at inference. "
    "A difference counts as established only when BOTH the database-clustered 95% CI excludes 0 "
    "and Holm-corrected McNemar rejects: McNemar treats questions as independent, while questions "
    "of one database are correlated, which the clustered CI accounts for."
)


def ablation(run_dirs: list[Path], *, n_resamples: int = 10_000) -> dict[str, Any]:
    cells: dict[tuple[str, str], Run] = {}
    for d in run_dirs:
        r = load_run(d)
        key = (model_name(r.meta), str(r.meta.generation.get("schema_variant", "full")))
        if key in cells:
            raise SystemExit(f"two runs for {key}: {cells[key].name}, {r.name}")
        cells[key] = r
    runs = list(cells.values())
    if not runs:
        raise SystemExit("no runs given")
    if len({(r.meta.split, r.value_placeholder, r.meta.prompt_version) for r in runs}) > 1:
        raise SystemExit("runs differ in split, evaluator setting or prompt template")
    if any(r.ids != runs[0].ids for r in runs):
        raise SystemExit("runs do not cover the same questions in the same order")
    models = list(dict.fromkeys(m for m, _ in cells))
    rows: list[dict[str, Any]] = []
    for m in models:
        if (m, "full") not in cells:
            raise SystemExit(f"{m}: no run with the full schema")
        full = cells[(m, "full")].items
        for v in VARIANTS:
            if (m, v) not in cells:
                continue
            r = cells[(m, v)]
            n = len(r.items)
            row: dict[str, Any] = {
                "model": m, "variant": v, "run": r.name, "n": n,
                "ex": sum(i.ex for i in r.items) / n,
                "em": sum(i.em for i in r.items) / n,
                "execution_error_rate": sum(i.outcome == "execution_error" for i in r.items) / n,
            }  # fmt: skip
            if v != "full":
                a, b = [i.ex for i in full], [i.ex for i in r.items]
                diff = paired_difference_ci(
                    [float(x) for x in a],
                    [float(x) for x in b],
                    [i.db_id for i in full],
                    n_resamples,
                )
                mc = mcnemar_exact(a, b)
                row |= {
                    "ex_diff_vs_full": diff["mean"],
                    "ci95": [diff["ci_low"], diff["ci_high"]],
                    "ci_excludes_zero": diff["ci_low"] > 0 or diff["ci_high"] < 0,
                    "full_only": mc["a_only"],
                    "variant_only": mc["b_only"],
                    "mcnemar_p": mc["p_value"],
                }
            rows.append(row)
    tested = [row for row in rows if "mcnemar_p" in row]
    rejected = holm({f"{t['model']}|{t['variant']}": float(t["mcnemar_p"]) for t in tested})
    for t in tested:
        t["holm_significant"] = rejected[f"{t['model']}|{t['variant']}"]
        t["established"] = bool(t["holm_significant"] and t["ci_excludes_zero"])
    return {
        "split": runs[0].meta.split,
        "value_placeholder": runs[0].value_placeholder,
        "note": NOTE,
        "missing_cells": [f"{m}|{v}" for m in models for v in VARIANTS if (m, v) not in cells],
        "rows": rows,
    }


def to_markdown(rep: dict[str, Any]) -> str:
    lines = [
        f"# Schema-linking ablation ({rep['split']} split)", "", rep["note"],
        f"Evaluator `value_placeholder`: {rep['value_placeholder']}. All rates in %.", "",
        "| Model | Schema prompt | n | EX | EM | exec errors | EX vs full | 95% CI | only full | "
        "only variant | McNemar p | Holm | CI excludes 0 | established |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for r in rep["rows"]:
        base = (
            f"| {r['model']} | {r['variant']} | {r['n']} | {100 * r['ex']:.1f} | "
            f"{100 * r['em']:.1f} | {100 * r['execution_error_rate']:.1f} | "
        )
        if "mcnemar_p" not in r:
            lines.append(base + "- | - | - | - | - | - | - | - |")
            continue
        lo, hi = r["ci95"]
        lines.append(
            base + f"{100 * r['ex_diff_vs_full']:+.1f} | {100 * lo:.1f} to {100 * hi:.1f} | "
            f"{r['full_only']:.0f} | {r['variant_only']:.0f} | {r['mcnemar_p']:.3g} | "
            f"{'significant' if r['holm_significant'] else 'n.s.'} | "
            f"{'yes' if r['ci_excludes_zero'] else 'no'} | {'yes' if r['established'] else 'no'} |"
        )
    if rep["missing_cells"]:
        lines += ["", "Cells not run: " + ", ".join(rep["missing_cells"])]
    return "\n".join(lines) + "\n"


def write_ablation(run_dirs: list[Path], out: Path) -> dict[str, Any]:
    rep = ablation(run_dirs)
    dump_json(out / "ablation.json", rep)
    (out / "ablation.md").write_text(to_markdown(rep), encoding="utf-8", newline="\n")
    return rep
