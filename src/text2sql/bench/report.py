"""SQL-5 trade-off report (P1-R20, R21, R19): accuracy, reliability, speed and memory of the
GGUF variants on the laptop CPU, plus the KV-cache experiment.

Inputs are scored run directories (``python -m text2sql.eval evaluate`` already run): the
GGUF runs, optionally the Colab Hugging Face fp16 runs of the same models as references, and
optionally the KV-cache stage folder. Nothing is estimated: timings come from
``Prediction.timing`` of the final prediction per question, accuracy from ``items.jsonl``.

Paired comparisons (same questions): HF fp16 (Colab) vs GGUF F16 measures the engine change;
F16 vs Q8_0 and F16 vs Q4_K_M measure quantization. Each pair has the EX difference with a
database-clustered bootstrap CI, exact McNemar and Holm correction over all pairs, and how many
outputs are byte-identical. The references ran on a T4 GPU in batches, so their latency is not
comparable and is left out of the speed columns and plots.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from text2sql.bench.kv import KV_FILE, KVRecord, summarize_kv
from text2sql.eval.records import Prediction, dump_json, read_jsonl
from text2sql.eval.report import Run, _row, load_run
from text2sql.eval.stats import holm, mcnemar_exact, paired_difference_ci
from text2sql.generate.runner import final_predictions

QUANT_ORDER = {"f16": 0, "q8_0": 1, "q4_k_m": 2}


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def _p90(values: list[float]) -> float | None:
    if len(values) < 2:
        return round(values[0], 3) if values else None
    return round(statistics.quantiles(values, n=10, method="inclusive")[-1], 3)


def timing_summary(preds: list[Prediction]) -> dict[str, Any]:
    """Speed and memory over the questions that have llama.cpp timings."""
    t = [p.timing for p in preds if p.timing]
    total = [float(x["total_ms"]) for x in t]
    ttft = [float(x["ttft_ms"]) for x in t]
    peaks = [float(x["peak_rss_mib"]) for x in t if x.get("peak_rss_mib") is not None]
    return {
        "n_timed": len(t),
        "median_ttft_ms": _median(ttft),
        "p90_ttft_ms": _p90(ttft),
        "median_total_ms": _median(total),
        "mean_total_ms": round(statistics.fmean(total), 3) if total else None,
        "p90_total_ms": _p90(total),
        "median_decode_tok_s": _median([float(x["decode_tok_s"]) for x in t if x["decode_tok_s"]]),
        "median_prompt_tok_s": _median([float(x["prompt_tok_s"]) for x in t if x["prompt_tok_s"]]),
        "mean_prompt_tokens": round(statistics.fmean(x["prompt_tokens"] for x in t), 1)
        if t
        else None,
        "mean_gen_tokens": round(statistics.fmean(x["gen_tokens"] for x in t), 1) if t else None,
        "peak_rss_mib": max(peaks) if peaks else None,
        "stop": dict(Counter(x["stop"] for x in t)),
        "other_special_tokens": sum(int(x.get("other_special_tokens", 0)) for x in t),
        "gguf_tokenizer_match": sum(1 for x in t if x.get("gguf_tokenizer_match")),
        "sessions": len({x.get("session") for x in t}),
        "ac_power_all": all(x.get("ac_power") is not False for x in t),
        "generation_hours": round(sum(total) / 3.6e6, 3),
    }


class BenchRun:
    def __init__(self, run_dir: Path, ids: list[str] | None = None) -> None:
        run = load_run(run_dir)
        if ids is not None:  # restrict a full-split reference to the benchmarked questions
            by_id = {i.id: i for i in run.items}
            missing = [i for i in ids if i not in by_id]
            if missing:
                raise SystemExit(f"{run_dir.name} lacks {len(missing)} benchmarked questions")
            run = Run(run.name, run.meta, [by_id[i] for i in ids], run.value_placeholder)
        self.run = run
        self.preds = {p.id: p for p in final_predictions(run_dir / "predictions.jsonl", run.ids)}
        self.gen = run.meta.generation

    @property
    def is_gguf(self) -> bool:
        return self.gen.get("provider") == "llama.cpp"

    @property
    def label(self) -> str:
        if self.is_gguf:
            return f"{self.gen['source']} GGUF {str(self.gen['quant']).upper()}"
        return f"{'sft' if self.gen.get('adapter') else 'base'} HF fp16 (Colab T4)"


def _pair(a: BenchRun, b: BenchRun, n_resamples: int) -> dict[str, Any]:
    xa, xb = a.run.items, b.run.items
    if [i.id for i in xa] != [i.id for i in xb]:
        raise SystemExit(f"{a.label} and {b.label} do not cover the same questions")
    diff = paired_difference_ci(
        [float(i.ex) for i in xa], [float(i.ex) for i in xb], [i.db_id for i in xa], n_resamples
    )
    mc = mcnemar_exact([i.ex for i in xa], [i.ex for i in xb])
    ids = [i.id for i in xa]

    def same(field: str) -> int:
        return sum(
            1
            for i in ids
            if i in a.preds
            and i in b.preds
            and getattr(a.preds[i], field) == getattr(b.preds[i], field)
            and getattr(a.preds[i], field) is not None
        )

    return {
        "a": a.label,
        "b": b.label,
        "n": len(ids),
        "ex_diff_b_minus_a": diff["mean"],
        "ci95": [diff["ci_low"], diff["ci_high"]],
        "a_only": mc["a_only"],
        "b_only": mc["b_only"],
        "mcnemar_p": mc["p_value"],
        "identical_raw_output": same("raw_output"),
        "identical_pred_sql": same("pred_sql"),
    }


def _row_for(br: BenchRun, n_resamples: int) -> dict[str, Any]:
    row = _row(br.run, br.run.items, n_resamples)
    row |= {"label": br.label, "engine": "llama.cpp" if br.is_gguf else "transformers"}
    if br.is_gguf:
        row |= {
            "source": br.gen["source"],
            "quant": br.gen["quant"],
            "gguf_bytes": br.gen.get("gguf_bytes"),
            "gguf_sha256": br.gen.get("gguf_sha256"),
            "n_threads": br.gen.get("n_threads"),
            "timing": timing_summary(list(br.preds.values())),
        }
    for key in ("per_database", "outcomes"):
        row.pop(key, None)
    return row


def benchmark_report(
    gguf_runs: list[Path],
    references: dict[str, Path] | None = None,
    kv_dir: Path | None = None,
    *,
    n_resamples: int = 10_000,
) -> dict[str, Any]:
    if not gguf_runs:
        raise SystemExit("no GGUF runs given")
    runs = [BenchRun(d) for d in gguf_runs]
    if not all(r.is_gguf for r in runs):
        raise SystemExit("--runs must be llama.cpp runs; pass Colab runs with --reference")
    ids = runs[0].run.ids
    if any(r.run.ids != ids for r in runs[1:]):
        raise SystemExit("GGUF runs do not cover the same questions in the same order")
    runs.sort(key=lambda r: (r.gen["source"], QUANT_ORDER[r.gen["quant"]]))
    refs = {src: BenchRun(path, ids) for src, path in (references or {}).items()}
    pairs: list[dict[str, Any]] = []
    for source in ("base", "sft"):
        by_quant = {r.gen["quant"]: r for r in runs if r.gen["source"] == source}
        f16 = by_quant.get("f16")
        if f16 is None:
            continue
        if source in refs:
            pairs.append(_pair(refs[source], f16, n_resamples) | {"kind": "engine"})
        for q in ("q8_0", "q4_k_m"):
            if q in by_quant:
                pairs.append(_pair(f16, by_quant[q], n_resamples) | {"kind": "quantization"})
    rejected = holm({f"{p['a']}|{p['b']}": float(p["mcnemar_p"]) for p in pairs})
    for p in pairs:
        p["holm_significant"] = rejected[f"{p['a']}|{p['b']}"]
    first = runs[0].run.meta
    report: dict[str, Any] = {
        "split": first.split,
        "n_questions": len(ids),
        "subset": first.example_ids is not None,
        "hardware": first.hardware.get("host"),
        "metric_note": "EX = official single-database execution match; rates over all questions; "
        "latency = wall time per question on the laptop CPU, one prompt at a time.",
        "gguf": [_row_for(r, n_resamples) for r in runs],
        "references": [_row_for(r, n_resamples) for r in refs.values()],
        "paired": pairs,
    }
    if kv_dir is not None:
        cfg = json.loads((kv_dir / "config.json").read_text(encoding="utf-8"))
        records = read_jsonl(kv_dir / KV_FILE, KVRecord)
        model_cfg = json.loads((kv_dir / "model_config.json").read_text(encoding="utf-8"))
        report["kv_cache"] = summarize_kv(records, cfg["example_ids"], model_cfg)
    return report


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def _num(x: float | None, scale: float = 1.0, digits: int = 1) -> str:
    return "-" if x is None else f"{x / scale:.{digits}f}"


KV_EXPLANATION = (
    "**What the KV cache does.** Each decoding step attends over every earlier token and needs "
    "their attention keys and values. With the cache they are computed once and kept, so a new "
    "token costs one token's forward pass. Without it, every step recomputes the whole prompt and "
    "all tokens so far, so each step costs about as much as reading the full prompt again. The "
    "cache trades memory (computed below from the model config) for that repeated compute. "
    "Greedy outputs should be identical with and without it."
)


def to_markdown(report: dict[str, Any]) -> str:
    lines = [f"# SQL-5 GGUF benchmark ({report['split']} split, n = {report['n_questions']})", ""]
    if report["subset"]:
        lines += ["**Pilot subset, not the full test split.**", ""]
    hw = report.get("hardware") or {}
    if hw:
        v = hw.get("versions", {})
        lines += [
            f"Hardware: {hw.get('cpu')}, {hw.get('cores_physical')} cores / "
            f"{hw.get('cores_logical')} threads, {hw.get('ram_total_gib')} GiB RAM, no GPU; "
            f"{hw.get('os')}; llama-cpp-python {v.get('llama-cpp-python', '?')}.",
            "",
        ]
    lines += [report["metric_note"], "Rates in %.", ""]
    head = (
        "| System | File MiB | EX | EX 95% CI | EM | valid SQL | exec error | timeout | no SQL | "
        "gen error | TTFT median ms | latency median s | latency p90 s | decode tok/s | "
        "prompt tok/s | peak RSS GiB |"
    )
    lines += [head, "|" + "---|" * 16]
    for r in report["gguf"] + report["references"]:
        t = r.get("timing") or {}
        ci = r["ex_ci95"] or [None, None]
        lines.append(
            f"| {r['label']} | {_num(r.get('gguf_bytes'), 2**20, 0)} | {_pct(r['ex_single_db'])} | "
            f"{_pct(ci[0])}-{_pct(ci[1])} | {_pct(r['em'])} | {_pct(r['valid_sql_rate'])} | "
            f"{_pct(r['execution_error_rate'])} | {_pct(r['timeout_rate'])} | "
            f"{_pct(r['no_sql_rate'])} | {_pct(r['generation_error_rate'])} | "
            f"{_num(t.get('median_ttft_ms'), 1, 0)} | {_num(t.get('median_total_ms'), 1000, 2)} | "
            f"{_num(t.get('p90_total_ms'), 1000, 2)} | {_num(t.get('median_decode_tok_s'))} | "
            f"{_num(t.get('median_prompt_tok_s'))} | {_num(t.get('peak_rss_mib'), 1024, 2)} |"
        )
    if report["references"]:
        lines += ["", "HF fp16 references ran on a Colab T4 in batches of 8: speed not comparable."]
    lines += [
        "",
        "## Paired comparisons (EX, same questions)",
        "",
        "| Kind | A | B | EX(B) - EX(A) | 95% CI | only A | only B | McNemar p | Holm | "
        "identical output | identical SQL |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in report["paired"]:
        lines.append(
            f"| {p['kind']} | {p['a']} | {p['b']} | {_pct(p['ex_diff_b_minus_a'])} | "
            f"{_pct(p['ci95'][0])} to {_pct(p['ci95'][1])} | {int(p['a_only'])} | "
            f"{int(p['b_only'])} | {p['mcnemar_p']:.4f} | "
            f"{'significant' if p['holm_significant'] else 'n.s.'} | "
            f"{p['identical_raw_output']}/{p['n']} | {p['identical_pred_sql']}/{p['n']} |"
        )
    lines += ["", "## Run checks", ""]
    for r in report["gguf"]:
        t = r["timing"]
        lines.append(
            f"- {r['label']}: {t['n_timed']} timed; stops {t['stop']}; GGUF tokenizer matched the "
            f"HF prompt IDs on {t['gguf_tokenizer_match']}/{t['n_timed']}; other special tokens "
            f"generated {t['other_special_tokens']}; sessions {t['sessions']}; on mains power "
            f"throughout: {t['ac_power_all']}; generation {t['generation_hours']} h."
        )
    kv = report.get("kv_cache")
    if kv:
        on, off = kv["modes"]["cache_on"], kv["modes"]["cache_off"]
        s = kv["slowdown_without_cache"]
        lines += [
            "",
            "## KV cache (SFT model, Transformers FP32, CPU)",
            "",
            KV_EXPLANATION,
            "",
            "| Mode | n | latency median s | TTFT median ms | decode tok/s | mean new tokens |",
            "|---|---|---|---|---|---|",
            f"| cache on | {on['n']} | {_num(on['median_total_ms'], 1000, 2)} | "
            f"{_num(on['median_ttft_ms'], 1, 0)} | {_num(on['median_decode_tok_s'])} | "
            f"{on['mean_gen_tokens']} |",
            f"| cache off | {off['n']} | {_num(off['median_total_ms'], 1000, 2)} | "
            f"{_num(off['median_ttft_ms'], 1, 0)} | {_num(off['median_decode_tok_s'])} | "
            f"{off['mean_gen_tokens']} |",
            "",
            f"Without the cache a question took {s['median']}x as long (median over "
            f"{kv['n_pairs']} paired questions; range {s['min']}-{s['max']}). Identical outputs: "
            f"{kv['identical_outputs']}/{kv['n_pairs']}"
            + (f" (differing: {', '.join(kv['differing_ids'])})" if kv["differing_ids"] else "")
            + f". KV cache size: {kv['kv_cache_bytes_per_token_fp32']} bytes per token in FP32, "
            f"{kv['kv_cache_mib_at_median_length']} MiB at the median sequence length of "
            f"{kv['median_sequence_tokens']} tokens.",
        ]
    return "\n".join(lines) + "\n"


def plot(report: dict[str, Any], out: Path) -> list[Path]:
    """Accuracy vs latency and accuracy vs peak memory (GGUF runs only; error bars = EX CI)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: list[Path] = []
    axes_spec = [
        ("accuracy_vs_latency.png", "median_total_ms", 1000, "Median latency per question (s)"),
        ("accuracy_vs_memory.png", "peak_rss_mib", 1024, "Peak process memory (GiB)"),
    ]
    markers = {"base": "o", "sft": "s"}
    for name, key, scale, xlabel in axes_spec:
        fig, ax = plt.subplots(figsize=(6, 4))
        for source in ("base", "sft"):
            rows = [r for r in report["gguf"] if r["source"] == source and r["timing"].get(key)]
            if not rows:
                continue
            xs = [r["timing"][key] / scale for r in rows]
            ys = [100 * r["ex_single_db"] for r in rows]
            lo = [
                100 * (r["ex_single_db"] - (r["ex_ci95"] or [r["ex_single_db"]])[0]) for r in rows
            ]
            hi = [
                100 * ((r["ex_ci95"] or [0, r["ex_single_db"]])[1] - r["ex_single_db"])
                for r in rows
            ]
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=markers[source], capsize=3, label=source)
            for x, y, r in zip(xs, ys, rows, strict=True):
                ax.annotate(
                    str(r["quant"]).upper(), (x, y), textcoords="offset points", xytext=(5, 4)
                )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("EX (%)")
        ax.set_title(f"GGUF on CPU, {report['split']} (n = {report['n_questions']})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def write_report(
    gguf_runs: list[Path],
    out: Path,
    references: dict[str, Path] | None = None,
    kv_dir: Path | None = None,
    *,
    n_resamples: int = 10_000,
) -> dict[str, Any]:
    report = benchmark_report(gguf_runs, references, kv_dir, n_resamples=n_resamples)
    stem = "benchmark_pilot" if report["subset"] else "benchmark"
    dump_json(out / f"{stem}.json", report)
    (out / f"{stem}.md").write_text(to_markdown(report), encoding="utf-8", newline="\n")
    if not report["subset"]:
        plot(report, out)
    return report
