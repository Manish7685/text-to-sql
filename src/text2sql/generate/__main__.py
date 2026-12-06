"""``python -m text2sql.generate`` - SQL-2 baseline generation (runs in Colab).

    python -m text2sql.generate shots   --config configs/sql2_baselines.yaml --spider-root DIR \
        --manifest data/manifest.json --out ROOT
    python -m text2sql.generate run     ... --baseline base_zero_shot [--limit N]
    python -m text2sql.generate preflight ... --baseline gemini_few_shot [--call]

``run`` writes to ``ROOT/<runs_dir>/<experiment_id>/`` (``runs_dir`` = ``sql2`` or ``sql3``, from
the config): ``meta.json`` (what produced the run),
``predictions.jsonl`` (appended, resumable) and ``DONE.json`` once every example is completed or
has used its retries. Re-running the same command resumes. ``experiment_id`` is the baseline
name plus a hash of everything that defines the run (engine, prompt version, decoding, seed,
split, subset, dataset manifest), so a changed setting starts a new directory.

``preflight`` checks the Gemini key is present (never shows it) and that the configured model
exists for the key (a metadata call). With ``--call`` it also makes ONE real generation request
(it counts against the daily quota).

SQL-5 reuses it for GGUF files on the laptop CPU (``kind: llamacpp`` in
``configs/sql5_gguf.yaml``): runs go to ``ROOT/sql5/<experiment_id>/``, the GGUF hash (from the
manifest next to the file) is part of the experiment ID, and ``--subset-size N`` runs a seeded
difficulty-stratified pilot of N questions in its own directory.

SQL-3 reuses this runner: ``--split val|test`` overrides the config's split and
``--adapter sql3/<hash>/checkpoints/checkpoint-N`` (relative to ``--out``) merges a LoRA
adapter into the fp16 base. Both are part of the experiment ID and of ``meta.json``.
API quota ledgers always live in ``ROOT/sql2/`` (quotas are shared by every stage).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from text2sql.artifacts import write_json_atomic
from text2sql.config import (
    BaselinesConfig,
    BaselineSpec,
    Engine,
    GeminiEngine,
    GeminiPoolEngine,
    GeminiPoolMember,
    GroqEngine,
    HFEngine,
    LlamaCppEngine,
    load_config,
)
from text2sql.data.spider import (
    TABLES_FILE,
    Manifest,
    SpiderExample,
    db_path,
    load_tables,
    split_examples,
    verify_against_manifest,
)
from text2sql.eval.harness import harness_version
from text2sql.eval.official import SpiderEvaluator
from text2sql.eval.records import RunMeta
from text2sql.generate.prompts import (
    build_prompt_items,
    check_shots,
    select_shots,
    select_subset,
)
from text2sql.generate.quota import Pacer, QuotaLedger, Window
from text2sql.generate.runner import (
    Generator,
    PromptItem,
    RunSummary,
    is_complete,
    run_generation,
)
from text2sql.prompting import Shot, prompt_version
from text2sql.runtime import Settings, seed_everything


def versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("text2sql", "torch", "transformers", "accelerate", "google-genai"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return out


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"versions": versions()}
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
            info["gpu_memory_gib"] = round(
                torch.cuda.get_device_properties(0).total_memory / 2**30, 2
            )
    except ImportError:
        info["gpu"] = None
    return info


class Plan:
    """Everything a baseline run needs, built deterministically from config + data."""

    def __init__(self, cfg: BaselinesConfig, spec: BaselineSpec, root: Path, manifest: Manifest):
        problems = verify_against_manifest(root, manifest)
        if problems:
            raise SystemExit("Spider copy does not match the manifest:\n- " + "\n- ".join(problems))
        self.cfg, self.spec, self.root, self.manifest = cfg, spec, root, manifest
        self.tables = load_tables(root)
        self.evaluator = SpiderEvaluator(root / TABLES_FILE)
        self.shots: list[Shot] = []
        if spec.shots:
            train = split_examples(root, manifest, "train")
            self.shots = select_shots(
                train,
                self.tables,
                root,
                self.evaluator,
                k=spec.shots,
                seed=cfg.few_shot.seed,
                max_schema_chars=cfg.few_shot.max_schema_chars,
            )
            check_shots(self.shots, manifest)
        examples = split_examples(root, manifest, cfg.split)
        self.subset = spec.subset_size is not None and spec.subset_size < len(examples)
        if spec.subset_size is not None:
            levels = {
                e.id: self.evaluator.difficulty(e.query, db_path(root, e.db_id)) for e in examples
            }
            examples = select_subset(examples, levels, spec.subset_size, cfg.subset_seed)
        self.examples: list[SpiderExample] = examples
        self.items = build_prompt_items(
            examples, self.tables, self.shots, spec.schema_variant, root
        )
        self.prompt_version = prompt_version(self.shots)

    @property
    def experiment_id(self) -> str:
        spec = {
            "engine": self.spec.engine.identity(),  # decoding only, not quota limits
            "shots": [s.id for s in self.shots],
            "prompt_version": self.prompt_version,
            "max_new_tokens": self.cfg.max_new_tokens,
            "seed": self.cfg.seed,
            "split": self.cfg.split,
            "subset": [e.id for e in self.examples] if self.subset else None,
            "manifest": self.manifest.config_hash,
            "dataset": self.manifest.zip_sha256,
        }
        if self.spec.schema_variant != "full":  # full = every earlier run: IDs unchanged
            spec["schema_variant"] = self.spec.schema_variant
        canonical = json.dumps(spec, sort_keys=True).encode("utf-8")
        return f"{self.spec.name}-{hashlib.sha256(canonical).hexdigest()[:10]}"

    def meta(self, generation: dict[str, Any]) -> RunMeta:
        engine = self.spec.engine
        return RunMeta(
            experiment_id=self.experiment_id,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            split=self.cfg.split,
            n_examples=len(self.examples),
            example_ids=[e.id for e in self.examples] if self.subset else None,
            dataset={
                "name": self.manifest.dataset,
                "zip_sha256": self.manifest.zip_sha256,
                "manifest_config_hash": self.manifest.config_hash,
            },
            model_id=model_label(engine),
            model_revision=engine.revision
            if isinstance(engine, HFEngine | LlamaCppEngine)
            else None,
            prompt_version=self.prompt_version,
            generation=generation
            | {"shots": [s.id for s in self.shots]}
            | (
                {"schema_variant": self.spec.schema_variant}
                if self.spec.schema_variant != "full"
                else {}
            ),
            seed=self.cfg.seed,
            harness_version=harness_version(),
            hardware=hardware(),
        )


def model_label(engine: Engine) -> str:
    if isinstance(engine, HFEngine):
        return engine.model_id
    if isinstance(engine, LlamaCppEngine):
        source = "base" if engine.source == "base" else "SFT merged"
        return f"{engine.model_id} ({source}, GGUF {engine.quant.upper()})"
    if isinstance(engine, GeminiPoolEngine):
        return "gemini_pool[" + ",".join(m.model for m in engine.members) + "]"
    return engine.model


ApiLimits = GeminiEngine | GroqEngine | GeminiPoolMember


def ledger_for(engine: ApiLimits, sql2_dir: Path) -> QuotaLedger:
    """One persistent ledger per provider+model, shared by every run and the preflight,
    because provider quotas are per project/organisation and model, not per run."""
    window: Window = "rolling_24h" if isinstance(engine, GroqEngine) else "pacific_day"
    return QuotaLedger(
        sql2_dir / f"quota_{engine.kind}_{engine.model.replace('/', '_')}.json",
        engine.daily_request_budget,
        daily_token_budget=engine.daily_token_budget,
        window=window,
    )


def require_verified(engine: ApiLimits) -> None:
    if engine.verified is None:
        raise SystemExit(
            f"{engine.kind}/{engine.model}: free-tier limits are not verified. Copy them from the "
            "provider console into `verified` in the config first (no request was sent)."
        )


def build_generator(plan: Plan, run_dir: Path) -> tuple[Generator, dict[str, Any]]:
    engine = plan.spec.engine
    if isinstance(engine, HFEngine):
        from text2sql.generate.hf import HFGenerator

        out_root = run_dir.parent.parent
        hf = HFGenerator.load(
            engine.model_id,
            engine.revision,
            adapter=out_root / engine.adapter if engine.adapter else None,
            base_adapter=out_root / engine.base_adapter if engine.base_adapter else None,
            max_new_tokens=plan.cfg.max_new_tokens,
            max_input_tokens=engine.max_input_tokens,
        )
        return hf, hf.settings_record() | {"batch_size": engine.batch_size}
    if isinstance(engine, LlamaCppEngine):
        from text2sql.generate.llamacpp import LlamaCppGenerator

        lc = LlamaCppGenerator.load(
            engine,
            run_dir.parent.parent,
            max_new_tokens=plan.cfg.max_new_tokens,
            seed=plan.cfg.seed,
        )
        return lc, lc.settings_record(engine)
    if isinstance(engine, GeminiPoolEngine):
        return _gemini_pool(plan, engine, run_dir)
    require_verified(engine)
    ledger = ledger_for(engine, run_dir.parent.parent / "sql2")
    pacer = Pacer(max_rpm=engine.max_rpm, max_tpm=engine.max_tpm)
    limits = {"verified_limits": engine.verified.model_dump() if engine.verified else None}
    if isinstance(engine, GeminiEngine):
        from text2sql.generate.gemini import GeminiGenerator, make_client

        client, key = make_client(Settings())
        gem = GeminiGenerator(
            client=client,
            model=engine.model,
            ledger=ledger,
            pacer=pacer,
            temperature=engine.temperature,
            max_output_tokens=plan.cfg.max_new_tokens,
            seed=plan.cfg.seed,
            thinking=dict(engine.thinking) if engine.thinking else None,
            max_retries=engine.max_retries,
            secret=key,
        )
        return gem, gem.settings_record() | limits
    from text2sql.generate.groq import GroqGenerator, api_key

    groq = GroqGenerator(
        api_key=api_key(Settings()),
        model=engine.model,
        ledger=ledger,
        pacer=pacer,
        temperature=engine.temperature,
        max_output_tokens=plan.cfg.max_new_tokens,
        seed=plan.cfg.seed,
        extra=dict(engine.extra),
        max_retries=engine.max_retries,
    )
    return groq, groq.settings_record() | limits


def _gemini_pool(
    plan: Plan, engine: GeminiPoolEngine, run_dir: Path
) -> tuple[Generator, dict[str, Any]]:
    from text2sql.generate.gemini import GeminiGenerator, GeminiPoolGenerator, make_client

    for member in engine.members:
        require_verified(member)
    client, key = make_client(Settings())
    members = [
        GeminiGenerator(
            client=client,
            model=m.model,
            ledger=ledger_for(m, run_dir.parent.parent / "sql2"),
            pacer=Pacer(max_rpm=m.max_rpm, max_tpm=m.max_tpm),
            temperature=engine.temperature,
            max_output_tokens=plan.cfg.max_new_tokens,
            seed=plan.cfg.seed,
            thinking=dict(engine.thinking) if engine.thinking else None,
            max_retries=engine.max_retries,
            secret=key,
        )
        for m in engine.members
    ]
    pool = GeminiPoolGenerator(members)
    limits = {
        "limits": {m.model: m.verified.model_dump() if m.verified else None for m in engine.members}
    }
    return pool, pool.settings_record() | limits


def _usage(led: QuotaLedger) -> dict[str, Any]:
    return {
        "window": led.window,
        "requests_used": led.used_today,
        "requests_remaining": led.remaining_today,
        "tokens_used": led.tokens_today,
        "exhausted": led.exhausted,
    }


def limits_report(plan: Plan, out_root: Path | None) -> dict[str, Any]:
    """Model, verified free-tier limits, the stricter application limits and current usage."""
    engine = plan.spec.engine
    report: dict[str, Any] = {
        "baseline": plan.spec.name,
        "engine": engine.model_dump(mode="json"),
        "n_examples": len(plan.items),
        "experiment_id": plan.experiment_id,
    }
    if isinstance(engine, GeminiPoolEngine) and out_root is not None:
        report["usage"] = {
            m.model: _usage(ledger_for(m, out_root / "sql2")) for m in engine.members
        }
    elif isinstance(engine, GeminiEngine | GroqEngine) and out_root is not None:
        report["usage"] = _usage(ledger_for(engine, out_root / "sql2"))
    print(json.dumps(report, indent=2, default=str), flush=True)
    return report


def run(plan: Plan, out_root: Path, limit: int | None) -> RunSummary:
    seed_everything(plan.cfg.seed)
    run_dir = out_root / plan.cfg.runs_dir / plan.experiment_id
    ids = [it.id for it in plan.items]
    if (run_dir / "DONE.json").is_file():
        print(f"skip (done): {run_dir}", flush=True)
        return RunSummary(total=len(ids), already_done=len(ids))
    generator, settings = build_generator(plan, run_dir)
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        old = RunMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
        if old.experiment_id != plan.experiment_id or old.prompt_version != plan.prompt_version:
            raise SystemExit(f"{meta_path} belongs to a different run")
    else:
        meta = plan.meta(settings)
        host = getattr(generator, "host", None)
        if host:  # SQL-5: the CPU machine the timings come from
            meta.hardware["host"] = host
        write_json_atomic(meta_path, meta.model_dump(mode="json"))
    batch = plan.spec.engine.batch_size if isinstance(plan.spec.engine, HFEngine) else 1

    def progress(s: RunSummary) -> None:
        print(
            f"{plan.spec.name}: +{s.attempted} ({s.completed} ok, {s.failed} failed), "
            f"{s.remaining} left",
            flush=True,
        )

    summary = run_generation(
        plan.items,
        generator,
        run_dir / "predictions.jsonl",
        batch_size=batch,
        max_failed_runs=plan.cfg.max_failed_runs,
        limit=limit,
        progress=progress,
    )
    usage = getattr(generator, "usage", None)
    log = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "summary": summary.__dict__,
        "finish_reasons": dict(Counter(u.get("finish_reason") for u in usage or [])),
        "oom_events": getattr(generator, "oom_events", 0),
    }
    session = getattr(generator, "session_info", None)
    if session:  # SQL-5: load time, power and RAM of this session (a resumed run has several)
        log["session"] = session
    with (run_dir / "generation_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(log, default=str) + "\n")
    if is_complete(run_dir / "predictions.jsonl", ids, plan.cfg.max_failed_runs):
        write_json_atomic(
            run_dir / "DONE.json", {"experiment_id": plan.experiment_id, "completed_at": log["at"]}
        )
    print(json.dumps({"run_dir": str(run_dir), **log}, default=str), flush=True)
    return summary


def preflight(plan: Plan, call: bool, out_root: Path | None = None) -> dict[str, Any]:
    """Key present? Model visible to the key? (metadata only, no generation quota).

    With ``--call``: ONE real generation request through the same quota-aware path as a run
    (counted in the shared ledger, every safeguard active).
    """
    engine = plan.spec.engine
    if isinstance(engine, HFEngine | LlamaCppEngine):
        raise SystemExit("preflight is for API baselines (Gemini, Groq)")
    if isinstance(engine, GeminiPoolEngine):
        return _pool_preflight(engine, call)
    report: dict[str, Any] = {
        "provider": engine.kind,
        "model": engine.model,
        "verified_limits": engine.verified.model_dump() if engine.verified else None,
    }
    if isinstance(engine, GeminiEngine):
        from text2sql.generate import gemini

        report["key"] = gemini.key_status()
        if report["key"] == "available":
            client, _ = gemini.make_client(Settings())
            report["model_info"] = gemini.verify_model(client, engine.model)
    else:
        from text2sql.generate import groq

        report["key"] = groq.key_status()
        if report["key"] == "available":
            models = groq.list_models(groq.api_key(Settings()))
            report["model_available"] = engine.model in models
    if call and report["key"] == "available":
        if out_root is None:
            raise SystemExit("preflight --call needs --out (the request is counted in the ledger)")
        gen, _ = build_generator(plan, out_root / "sql2" / "_preflight")
        item = PromptItem("preflight", [{"role": "user", "content": "Reply with the word OK."}])
        [out] = gen.generate([item])
        led = ledger_for(engine, out_root / "sql2")
        report["call"] = {
            "ok": out.text is not None,
            "text": (out.text or "")[:40],
            "error": out.error,
            "usage": getattr(gen, "usage", [])[-1:],
            "requests_used_today": led.used_today,
            "live_limits": getattr(gen, "live_limits", None),  # Groq: account limits
        }
    print(json.dumps(report, default=str), flush=True)
    return report


def _pool_preflight(engine: GeminiPoolEngine, call: bool) -> dict[str, Any]:
    """Metadata only: the key is present and every pool model exists for it (no quota used)."""
    from text2sql.generate import gemini

    if call:
        raise SystemExit(
            "no --call for the pool: use the single-model preflights (each costs one request)"
        )
    report: dict[str, Any] = {"provider": "gemini_pool", "key": gemini.key_status()}
    if report["key"] == "available":
        client, _ = gemini.make_client(Settings())
        report["models"] = {}
        for m in engine.members:
            try:
                report["models"][m.model] = gemini.verify_model(client, m.model)
            except Exception as e:  # report every model, then stop if any is unavailable
                report["models"][m.model] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        missing = [k for k, v in report["models"].items() if "error" in v]
        report["all_models_available"] = not missing
    print(json.dumps(report, default=str), flush=True)
    return report


def gguf_sha_from_manifest(out_root: Path, gguf: str) -> str | None:
    """The recorded SHA-256 of ``gguf`` from ``manifest.json`` in the same folder, if built."""
    path = out_root / gguf
    manifest = path.parent / "manifest.json"
    if not manifest.is_file():
        return None
    entry = json.loads(manifest.read_text(encoding="utf-8")).get("files", {}).get(path.name)
    return str(entry["sha256"]) if entry else None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.generate")
    p.add_argument("command", choices=["shots", "limits", "run", "preflight"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--spider-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, help="artifact root (Drive)")
    p.add_argument("--baseline", default="base_few_shot")
    p.add_argument("--limit", type=int, help="attempt at most N prompts in this call")
    p.add_argument("--call", action="store_true", help="preflight: make one real request")
    p.add_argument("--split", choices=["val", "test"], help="override the config's split")
    p.add_argument("--adapter", help="HF baselines: LoRA adapter dir relative to --out")
    p.add_argument("--base-adapter", help="adapter merged before --adapter (GRPO on merged SFT)")
    p.add_argument("--schema-variant", choices=["full", "tables", "columns", "samples"])
    p.add_argument("--subset-size", type=int, help="seeded stratified subset (SQL-5 pilot)")
    a = p.parse_args(argv)
    cfg = load_config(a.config, BaselinesConfig)
    if a.split:
        cfg = cfg.model_copy(update={"split": a.split})
    spec = cfg.get(a.baseline)
    if a.adapter:
        if not isinstance(spec.engine, HFEngine):
            p.error("--adapter applies only to Hugging Face baselines")
        engine = spec.engine.model_copy(
            update={
                "adapter": a.adapter.strip("/"),
                "base_adapter": a.base_adapter.strip("/") if a.base_adapter else None,
            }
        )
        spec = spec.model_copy(update={"engine": engine})
    elif a.base_adapter:
        p.error("--base-adapter needs --adapter")
    if a.schema_variant:
        spec = spec.model_copy(update={"schema_variant": a.schema_variant})
    if a.subset_size:
        spec = spec.model_copy(update={"subset_size": a.subset_size})
    if isinstance(spec.engine, LlamaCppEngine) and spec.engine.gguf_sha256 is None and a.out:
        sha = gguf_sha_from_manifest(a.out, spec.engine.gguf)
        spec = spec.model_copy(
            update={"engine": spec.engine.model_copy(update={"gguf_sha256": sha})}
        )
    manifest = Manifest.model_validate_json(a.manifest.read_text(encoding="utf-8"))
    plan = Plan(cfg, spec, a.spider_root, manifest)
    if a.command == "shots":
        report = {
            "baseline": a.baseline,
            "prompt_version": plan.prompt_version,
            "experiment_id": plan.experiment_id,
            "shots": [s.__dict__ for s in plan.shots],
            "n_examples": len(plan.items),
        }
        if a.out:
            write_json_atomic(a.out / cfg.runs_dir / f"shots_{plan.prompt_version}.json", report)
        print(json.dumps(report, indent=2), flush=True)
    elif a.command == "limits":
        limits_report(plan, a.out)
    elif a.command == "preflight":
        preflight(plan, a.call, a.out)
    else:
        if a.out is None:
            p.error("run needs --out")
        run(plan, a.out, a.limit)


if __name__ == "__main__":
    main()
