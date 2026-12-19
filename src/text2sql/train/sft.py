"""GPU side of SQL-3: QLoRA supervised fine-tuning on Spider train (P1-M5). Colab T4 only.

Usage (from ``notebooks/sql3_sft.ipynb``)::

    ROOT=/content/drive/MyDrive/text2sql
    python -m text2sql.train.sft prepare --config configs/sql3_sft.yaml --spider-root DIR \
        --manifest data/manifest.json --root $ROOT
    python -m text2sql.train.sft train ... --interrupt-at-step 350   # resume test, part 1
    # restart the Colab runtime here
    python -m text2sql.train.sft train ...                           # resumes, runs to the end

Everything goes to ``ROOT/sql3/<config_hash>/`` (P1-R35): ``config.json``, ``train_rows.jsonl``
and ``data_report.json`` (prepare), ``checkpoints/checkpoint-<step>/`` (LoRA adapter, optimizer,
scheduler and RNG state every ``save_steps``), ``train_log.jsonl`` and ``sessions.jsonl``,
``interrupt.json``/``resume_check.json`` (the resume test), ``train_summary.json`` and
``DONE.json``. ``train`` resumes from the newest complete checkpoint by itself, and does nothing
once ``DONE.json`` exists (P1-R37).

Pre-flight checks before step 1, each failing in seconds instead of hours:
* every rendered row fits ``max_seq_length`` (TRL would silently truncate the SQL);
* every required trainer setting is known to the installed TRL (nothing silently dropped);
* trainable LoRA weights are float32 under the fp16 GradScaler (SQL-1 lesson, T4 has no bf16);
* the loss mask covers the assistant answer only (prompt tokens are ignored by the loss).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.metadata as md
import json
import math
import os
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from text2sql.artifacts import StageDir, write_json_atomic
from text2sql.checkpointing import latest_checkpoint, verify_resume
from text2sql.config import SFTConfig, load_config
from text2sql.data.spider import Manifest, load_tables, split_examples, verify_against_manifest
from text2sql.prompting import SYSTEM_PROMPT
from text2sql.runtime import seed_everything
from text2sql.spike.precision import T4_PRECISION, precision_problems
from text2sql.train import runlog
from text2sql.train.sft_data import (
    build_sft_rows,
    candidate_steps,
    fingerprint,
    length_report,
    steps_per_epoch,
    token_lengths,
)

GIB = 1024**3
ROWS_FILE = "train_rows.jsonl"
MLFLOW_EXPERIMENT = "text2sql-sql3-sft"
_VERSION_PKGS = (
    "text2sql", "torch", "transformers", "trl", "peft", "bitsandbytes", "unsloth", "unsloth_zoo",
    "datasets", "accelerate", "mlflow-skinny",
)  # fmt: skip
# Settings whose silent loss would change the experiment: abort instead of training.
REQUIRED_ARGS = (
    "output_dir", "num_train_epochs", "per_device_train_batch_size",
    "gradient_accumulation_steps", "learning_rate", "lr_scheduler_type", "warmup_steps",
    "weight_decay", "max_grad_norm", "optim", "fp16", "bf16", "save_steps", "seed", "data_seed",
    "max_length", "packing", "padding_free", "completion_only_loss",
)  # fmt: skip


def versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in _VERSION_PKGS:
        with contextlib.suppress(md.PackageNotFoundError):
            out[pkg] = md.version(pkg)
    return out


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _snapshot(cfg: SFTConfig) -> str:
    """Download the base model at the pinned commit (the same weights as the SQL-2 baselines)."""
    from huggingface_hub import snapshot_download

    return str(snapshot_download(cfg.model_id, revision=cfg.model_revision))


# ----------------------------------------------------------------------------- prepare
def cmd_prepare(cfg: SFTConfig, stage: StageDir, spider_root: Path, manifest: Manifest) -> None:
    out = stage.ensure()
    problems = verify_against_manifest(spider_root, manifest)
    if problems:
        raise SystemExit("Spider copy does not match the manifest:\n- " + "\n- ".join(problems))
    rows = build_sft_rows(
        split_examples(spider_root, manifest, "train"), load_tables(spider_root), manifest
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_snapshot(cfg))
    lengths = token_lengths(tok, rows)
    per_epoch = steps_per_epoch(len(rows), cfg.per_device_batch_size, cfg.grad_accum)
    total = per_epoch * cfg.epochs
    tokens = length_report(lengths, cfg.max_seq_length)
    report: dict[str, Any] = {
        "n_rows": len(rows),
        "fingerprint": fingerprint(rows),
        "tokens": tokens,
        "steps_per_epoch": per_epoch,
        "total_steps": total,
        "candidate_steps": candidate_steps(total, cfg.select_every_steps),
        "manifest_config_hash": manifest.config_hash,
        "versions": versions(),
        "created_at": _now(),
    }
    tmp = out / (ROWS_FILE + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(out / ROWS_FILE)
    write_json_atomic(out / "data_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "versions"}, indent=2), flush=True)
    if tokens["n_over"]:
        raise SystemExit(f"{tokens['n_over']} rows exceed max_seq_length")


# ----------------------------------------------------------------------------- train
def _load_model(cfg: SFTConfig) -> tuple[Any, Any]:
    from unsloth import FastLanguageModel  # must be imported before transformers / trl

    model, tok = FastLanguageModel.from_pretrained(
        model_name=_snapshot(cfg), max_seq_length=cfg.max_seq_length, load_in_4bit=True
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
        use_gradient_checkpointing="unsloth",  # P1-R41: memory
        random_state=cfg.seed,
    )
    return model, tok


def _trainer_args(
    cfg: SFTConfig, out: Path, total_steps: int, run_name: str, *, evaluate: bool = False
) -> tuple[Any, list[str]]:
    from trl import SFTConfig as TrlSFTConfig

    wanted: dict[str, Any] = {
        "output_dir": str(out / "checkpoints"),
        "num_train_epochs": cfg.epochs,
        "per_device_train_batch_size": cfg.per_device_batch_size,
        "gradient_accumulation_steps": cfg.grad_accum,
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": cfg.lr_scheduler,
        "warmup_steps": math.ceil(cfg.warmup_ratio * total_steps),
        "weight_decay": cfg.weight_decay,
        "max_grad_norm": cfg.max_grad_norm,
        "optim": cfg.optim,
        **T4_PRECISION,
        "logging_steps": cfg.logging_steps,
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "save_total_limit": None,  # keep every checkpoint: candidates are evaluated on val
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "report_to": list(cfg.report_to),
        "run_name": run_name,
        "max_length": cfg.max_seq_length,
        "packing": False,
        # Explicit: Unsloth turns padding-free batching on by itself when this is unset.
        "padding_free": False,
        "completion_only_loss": True,  # loss on the assistant answer only
        "dataset_num_proc": 1,
    }
    if evaluate:  # validation loss at every checkpoint (checkpoint selection)
        wanted |= {
            "eval_strategy": "steps",
            "eval_steps": cfg.save_steps,
            "per_device_eval_batch_size": cfg.per_device_batch_size,
        }
    known = {f.name for f in dataclasses.fields(TrlSFTConfig)}
    ignored = sorted(k for k in wanted if k not in known)
    lost = runlog.missing_required(ignored, REQUIRED_ARGS)
    if lost:
        raise SystemExit(f"installed TRL does not know required settings: {lost}")
    return TrlSFTConfig(**{k: v for k, v in wanted.items() if k in known}), ignored


def _check_loss_mask(trainer: Any, max_seq_length: int) -> dict[str, Any]:
    """The collated labels must cover the answer (```sql ...) and none of the prompt."""
    ds = trainer.train_dataset
    longest = max(len(x) for x in ds["input_ids"])
    if longest > max_seq_length:
        raise SystemExit(f"tokenized row of {longest} tokens > max_seq_length {max_seq_length}")
    batch = trainer.data_collator([ds[0]])
    labels = batch["labels"][0].tolist()
    kept = [t for t in labels if t != -100]
    text = trainer.processing_class.decode(kept)
    problems = []
    if getattr(trainer.data_collator, "padding_free", False):
        problems.append("padding-free batching is on (the plan uses padded batches)")
    if not kept or len(kept) == len(labels):
        problems.append(f"{len(kept)} of {len(labels)} tokens are trained (expected the answer)")
    if "```sql" not in text:
        problems.append("the trained tokens do not contain the ```sql answer")
    if SYSTEM_PROMPT[:40] in text or "Database schema:" in text:
        problems.append("the trained tokens include the prompt")
    if problems:
        raise SystemExit("loss-mask pre-flight failed:\n- " + "\n- ".join(problems))
    print(f"loss-mask pre-flight ok: {len(kept)}/{len(labels)} tokens trained", flush=True)
    return {"trained_tokens_row0": len(kept), "total_tokens_row0": len(labels), "longest": longest}


def _memory() -> dict[str, Any]:
    import torch

    free, total = torch.cuda.mem_get_info()
    return {
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 3),
        "device_used_gib": round((total - free) / GIB, 3),
        "gpu_total_gib": round(total / GIB, 3),
        "gpu_name": torch.cuda.get_device_name(0),
    }


def cmd_train(
    cfg: SFTConfig,
    stage: StageDir,
    interrupt_at: int | None,
    *,
    load_model: Callable[[SFTConfig], tuple[Any, Any]] | None = None,
    experiment: str = MLFLOW_EXPERIMENT,
    run_prefix: str = "sft",
    eval_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Train (or resume). SQL-3 uses the defaults; later stages pass their own model loader
    (e.g. a merged SFT model with a fresh LoRA) and a validation set, whose loss is logged at
    every checkpoint."""
    out = stage.ensure()
    if stage.is_complete():
        print(f"skip (done): {out}", flush=True)
        return
    report_file = out / "data_report.json"
    if not report_file.is_file() or not (out / ROWS_FILE).is_file():
        raise SystemExit("run `prepare` first")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    total = int(report["total_steps"])
    rows = runlog.read_jsonl(out / ROWS_FILE)
    if fingerprint(rows) != report["fingerprint"] or len(rows) != report["n_rows"]:
        raise SystemExit(f"{ROWS_FILE} does not match data_report.json; re-run prepare")
    ckpt_dir = out / "checkpoints"
    resume_from = latest_checkpoint(ckpt_dir)
    interrupt_file = out / "interrupt.json"
    if interrupt_at is not None and (interrupt_file.is_file() or resume_from is not None):
        print(
            "resume test already interrupted (or checkpoints exist): no new interrupt", flush=True
        )
        interrupt_at = None
    if interrupt_at is not None and (interrupt_at % cfg.save_steps == 0 or interrupt_at >= total):
        raise SystemExit("--interrupt-at-step must fall between two checkpoints, before the end")

    session = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
    os.environ.setdefault("MLFLOW_TRACKING_URI", (stage.root / "mlruns").resolve().as_uri())
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", experiment)
    # MLflow 3.17 refuses the file store (our approved tracker, D8) without this opt-in.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    seed_everything(cfg.seed)
    model, tok = (load_model or _load_model)(cfg)  # imports unsloth first: patched TRL
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTTrainer

    args, ignored = _trainer_args(
        cfg, out, total, f"{run_prefix}-{stage.hash}-{session}", evaluate=eval_rows is not None
    )

    def dataset(items: list[dict[str, Any]]) -> Any:
        return Dataset.from_list(
            [{"prompt": r["prompt"], "completion": r["completion"]} for r in items]
        )

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=dataset(rows),
        eval_dataset=dataset(eval_rows) if eval_rows is not None else None,
        args=args,
    )
    problems = precision_problems(
        trainer.model.named_parameters(),
        fp16=bool(trainer.args.fp16),
        bf16=bool(trainer.args.bf16),
        trainer_class=type(trainer).__name__,
        expect_unsloth_trainer=True,
    )
    if problems:
        raise SystemExit("precision pre-flight failed:\n- " + "\n- ".join(problems))
    mask = _check_loss_mask(trainer, cfg.max_seq_length)

    start_step = int(resume_from.name.split("-")[1]) if resume_from else 0
    record: dict[str, Any] = {
        "session": session,
        "started_at": _now(),
        "resumed_from": resume_from.name if resume_from else None,
        "start_step": start_step,
        "ignored_args": ignored,
        "loss_mask": mask,
        "versions": versions(),
    }
    log_file, sessions_file = out / "train_log.jsonl", out / "sessions.jsonl"
    steps_run: list[int] = []
    t0 = time.perf_counter()

    def close(kind: str, end_step: int) -> None:
        record.update(
            {"ended_at": _now(), "exit": kind, "end_step": end_step, "steps_run": len(steps_run)}
        )
        record["wall_seconds"] = round(time.perf_counter() - t0, 1)
        record.update(_memory())
        runlog.append_jsonl(sessions_file, record)

    class _Log(TrainerCallback):  # type: ignore[misc]
        def on_log(self, a: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
            if logs:
                runlog.append_jsonl(
                    log_file, {"session": session, "step": int(state.global_step), **logs}
                )

        def on_step_end(self, a: Any, state: Any, control: Any, **kw: Any) -> None:
            steps_run.append(int(state.global_step))
            if interrupt_at is not None and state.global_step == interrupt_at:
                saved = latest_checkpoint(ckpt_dir)
                write_json_atomic(
                    interrupt_file,
                    {
                        "session": session,
                        "interrupted_at_step": interrupt_at,
                        "latest_checkpoint": saved.name if saved else None,
                        "at": _now(),
                    },
                )
                close("interrupted", interrupt_at)
                print(f"step {interrupt_at}: simulating a Colab disconnect (hard exit)", flush=True)
                os._exit(0)  # no cleanup, like a dropped runtime

    trainer.add_callback(_Log())
    print(f"session {session}: {'resume from ' + resume_from.name if resume_from else 'start'}")
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    end = int(trainer.state.global_step)
    final = ckpt_dir / f"checkpoint-{end}"
    if not (final / "trainer_state.json").is_file():  # total not a multiple of save_steps
        trainer.save_model(str(final))
        trainer.state.save_to_json(str(final / "trainer_state.json"))
    close("completed", end)
    if end != total:
        raise SystemExit(f"training stopped at step {end}, expected {total}")
    _finish(cfg, stage, report, ckpt_dir, total)


def _finish(
    cfg: SFTConfig, stage: StageDir, report: dict[str, Any], ckpt: Path, total: int
) -> None:
    out = stage.path
    log = runlog.read_jsonl(out / "train_log.jsonl")
    sessions = runlog.read_jsonl(out / "sessions.jsonl")
    final = ckpt / f"checkpoint-{total}"
    resume = None
    interrupt_file = out / "interrupt.json"
    if interrupt_file.is_file():
        intr = json.loads(interrupt_file.read_text(encoding="utf-8"))
        resumed = next(
            (s for s in sessions if s.get("resumed_from") == intr["latest_checkpoint"]), None
        )
        if intr["latest_checkpoint"] and resumed is not None:
            saved = ckpt / intr["latest_checkpoint"]
            check = verify_resume(saved, final, total, int(resumed["steps_run"]))
            overlap = runlog.loss_overlap(
                log, intr["session"], resumed["session"], after_step=check.step_at_save
            )
            resume = {
                "interrupted_at_step": intr["interrupted_at_step"],
                **check.model_dump(),
                "loss_overlap": overlap,
                "ok": check.ok and overlap["ok"],
            }
            write_json_atomic(out / "resume_check.json", resume)
    steps = sorted(int(p.name.split("-")[1]) for p in ckpt.glob("checkpoint-*"))
    summary = {
        "config_hash": stage.hash,
        "config": cfg.model_dump(mode="json"),
        "data": {k: report[k] for k in ("n_rows", "fingerprint", "tokens", "steps_per_epoch")},
        "total_steps": total,
        "effective_batch_size": cfg.effective_batch_size,
        "checkpoints": steps,
        "candidate_steps": report["candidate_steps"],
        "final_train_loss": runlog.final_logged(log, "loss"),
        "train_runtime_s": sum(float(s.get("wall_seconds", 0)) for s in sessions),
        "memory": runlog.peak_vram(sessions),
        "sessions": [
            {
                k: s.get(k)
                for k in (
                    "session",
                    "resumed_from",
                    "start_step",
                    "end_step",
                    "exit",
                    "steps_run",
                    "wall_seconds",
                    "peak_reserved_gib",
                    "gpu_name",
                )
            }
            for s in sessions
        ],
        "resume_check_ok": resume["ok"] if resume else None,
        "versions": sessions[-1].get("versions") if sessions else versions(),
    }
    write_json_atomic(out / "train_summary.json", summary)
    stage.mark_complete({"total_steps": total, "final_train_loss": summary["final_train_loss"]})
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2), flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.train.sft")
    p.add_argument("command", choices=["prepare", "train"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True, help="artifact root (Drive)")
    p.add_argument("--spider-root", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--interrupt-at-step", type=int, help="resume test: hard exit at this step")
    a = p.parse_args(argv)
    cfg = load_config(a.config, SFTConfig)
    stage = StageDir(a.root, "sql3", cfg)
    if a.command == "prepare":
        if a.spider_root is None or a.manifest is None:
            p.error("prepare needs --spider-root and --manifest")
        manifest = Manifest.model_validate_json(a.manifest.read_text(encoding="utf-8"))
        cmd_prepare(cfg, stage, a.spider_root, manifest)
    else:
        cmd_train(cfg, stage, a.interrupt_at_step)


if __name__ == "__main__":
    main()
