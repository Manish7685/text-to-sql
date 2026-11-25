"""GPU side of the SQL-1 feasibility spike (design §7). Runs in Colab only.

Usage (from the notebook)::

    ROOT=/content/drive/MyDrive/text2sql
    python -m text2sql.spike.runner all     --config configs/spike.yaml --root $ROOT
    python -m text2sql.spike.runner resume1 --config configs/spike.yaml --root ...
    # restart the Colab runtime here
    python -m text2sql.spike.runner resume2 --config configs/spike.yaml --root ...
    python -m text2sql.spike.runner decide  --config configs/spike.yaml --root ...

``all`` launches every trial in a **separate Python process**. A CUDA out-of-memory error, or
vLLM's process-wide GPU state, cannot leak into the next trial, and each trial's peak-memory
reading starts from zero. A trial whose result file already exists is skipped (P1-R37).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.metadata as md
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from text2sql.artifacts import DONE_FILE, StageDir, write_json_atomic
from text2sql.checkpointing import global_step, latest_checkpoint, verify_resume
from text2sql.config import Backend, SpikeConfig, load_config
from text2sql.prompting import build_messages, pad_schema
from text2sql.runtime import seed_everything
from text2sql.spike import toy
from text2sql.spike.decision import TrialResult, completion_blockers, decide, load_trials
from text2sql.spike.precision import T4_PRECISION, precision_problems
from text2sql.spike.reward_stub import stub_reward

GIB = 1024**3
ResumeTrainerFactory = Callable[[SpikeConfig, Backend, Path], Any]
_VERSION_PKGS = (
    "text2sql", "torch", "transformers", "trl", "peft", "bitsandbytes", "unsloth", "vllm",
    "datasets", "accelerate",
)  # fmt: skip


# ----------------------------------------------------------------------------- helpers
def _versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in _VERSION_PKGS:
        with contextlib.suppress(md.PackageNotFoundError):
            out[pkg] = md.version(pkg)
    return out


def _make_args(cls: Any, wanted: dict[str, Any]) -> tuple[Any, list[str]]:
    """Build a TRL config, dropping keys this TRL version does not know (and reporting them)."""
    known = {f.name for f in dataclasses.fields(cls)}
    ignored = sorted(k for k in wanted if k not in known)
    return cls(**{k: v for k, v in wanted.items() if k in known}), ignored


def _is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "out of memory" in text or "outofmemory" in text


def _load_model(cfg: SpikeConfig, backend: Backend) -> tuple[Any, Any, Any]:
    """Return (model, tokenizer, peft_config_for_trainer_or_None)."""
    if backend in ("unsloth_vllm", "unsloth"):
        from unsloth import FastLanguageModel  # must be imported before transformers / trl

        extra: dict[str, Any] = {}
        if backend == "unsloth_vllm":
            extra = {
                "fast_inference": True,
                "max_lora_rank": cfg.lora.r,
                "gpu_memory_utilization": cfg.vllm_gpu_memory_utilization,
            }
        model, tok = FastLanguageModel.from_pretrained(
            model_name=cfg.model_id,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=cfg.load_in_4bit,
            **extra,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=list(cfg.lora.target_modules),
            use_gradient_checkpointing="unsloth",
            random_state=cfg.seed,
        )
        return model, tok, None

    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,  # T4 has no bf16
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id, quantization_config=bnb, dtype=torch.float16, device_map={"": 0}
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    peft_cfg = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
        task_type="CAUSAL_LM",
    )
    return model, tok, peft_cfg


def _padded_schema(cfg: SpikeConfig, tok: Any) -> tuple[str, int]:
    """Pad the toy schema so the *full chat prompt* reaches the target token count."""
    q = toy.questions()[0].question

    def prompt_tokens(schema: str) -> int:
        ids = tok.apply_chat_template(
            build_messages(schema, q), tokenize=True, add_generation_prompt=True
        )
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return len(ids)

    schema = pad_schema(
        toy.schema_ddl(), toy.distractor_tables(), prompt_tokens, cfg.prompt_tokens_target
    )
    return schema, prompt_tokens(schema)


class _StepTimer:
    """Trainer callback recording wall time per optimizer step (lazily subclassed)."""

    def __init__(self) -> None:
        self.times: list[float] = []
        self._t0 = 0.0

    def as_callback(self) -> Any:
        from transformers import TrainerCallback

        timer = self

        class _CB(TrainerCallback):  # type: ignore[misc]
            def on_step_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
                timer._t0 = time.perf_counter()

            def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
                timer.times.append(time.perf_counter() - timer._t0)

        return _CB()

    def median_excluding_first(self) -> float | None:
        rest = self.times[1:] if len(self.times) > 1 else self.times
        return statistics.median(rest) if rest else None


def _mean_completion_len(log_history: list[dict[str, Any]]) -> float | None:
    vals = [
        float(v)
        for e in log_history
        for k, v in e.items()
        if k in ("completions/mean_length", "completion_length") and isinstance(v, int | float)
    ]
    return statistics.mean(vals) if vals else None


def _memory(result: dict[str, Any]) -> None:
    import torch

    result["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 3)
    result["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / GIB, 3)
    free, total = torch.cuda.mem_get_info()
    result["device_used_gib"] = round((total - free) / GIB, 3)
    result["gpu_name"] = torch.cuda.get_device_name(0)


def _grpo_dataset(schema: str, db_path: Path) -> Any:
    from datasets import Dataset

    rows = [
        {"prompt": build_messages(schema, q.question), "db_path": str(db_path)}
        for q in toy.questions()
    ]
    return Dataset.from_list(rows)


def _grpo_args(cfg: SpikeConfig, g: int, out: Path, max_steps: int, save_steps: int | None) -> Any:
    from trl import GRPOConfig

    wanted: dict[str, Any] = {
        "output_dir": str(out),
        "max_steps": max_steps,
        "per_device_train_batch_size": g,  # counted in completions: one prompt x G
        "gradient_accumulation_steps": cfg.prompts_per_step,
        "num_generations": g,
        "max_prompt_length": cfg.prompt_tokens_target + 64,
        "max_completion_length": cfg.max_completion_tokens,
        "learning_rate": cfg.learning_rate,
        "beta": 0.04,  # keep the KL term, so memory reflects the design
        "temperature": 1.0,
        **T4_PRECISION,  # fp16 + GradScaler, no bf16 (same values as before)
        "logging_steps": 1,
        "seed": cfg.seed,
        "report_to": "none",
        "save_strategy": "steps" if save_steps else "no",
        "save_steps": save_steps or 500,
        "save_total_limit": 3,
    }
    return _make_args(GRPOConfig, wanted)


# ----------------------------------------------------------------------------- trials
def run_trial(
    cfg: SpikeConfig, kind: str, backend: Backend, g: int | None, work: Path
) -> dict[str, Any]:
    result: dict[str, Any] = {"kind": kind, "backend": backend, "group_size": g, "ok": False}
    result["versions"] = _versions()
    result["max_completion_tokens"] = cfg.max_completion_tokens
    seed_everything(cfg.seed)
    try:
        model, tok, peft_cfg = _load_model(cfg, backend)
        schema, n_prompt = _padded_schema(cfg, tok)
        result["prompt_tokens"] = n_prompt
        db = toy.build_toy_db(work / "toy.sqlite")
        timer = _StepTimer()
        if kind == "sft":
            from datasets import Dataset
            from trl import SFTConfig, SFTTrainer

            ds = Dataset.from_list(
                [{"messages": build_messages(schema, q.question, q.sql)} for q in toy.questions()]
            )
            args, ignored = _make_args(
                SFTConfig,
                {
                    "output_dir": str(work / "sft"),
                    "max_steps": cfg.sft_steps,
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "learning_rate": 2e-4,
                    "fp16": True,
                    "bf16": False,
                    "logging_steps": 1,
                    "seed": cfg.seed,
                    "report_to": "none",
                    "save_strategy": "no",
                    "max_length": cfg.max_seq_length,
                    "max_seq_length": cfg.max_seq_length,
                },
            )
            trainer = SFTTrainer(
                model=model, processing_class=tok, train_dataset=ds, args=args,
                peft_config=peft_cfg, callbacks=[timer.as_callback()],
            )  # fmt: skip
        else:
            from trl import GRPOTrainer

            if g is None:
                raise ValueError("GRPO trial needs --group-size")
            args, ignored = _grpo_args(cfg, g, work / f"grpo_g{g}", cfg.grpo_steps_per_trial, None)
            trainer = GRPOTrainer(
                model=model, processing_class=tok, reward_funcs=[stub_reward],
                train_dataset=_grpo_dataset(schema, db), args=args, peft_config=peft_cfg,
                callbacks=[timer.as_callback()],
            )  # fmt: skip
        result["ignored_config_keys"] = ignored
        trainer.train()
        result["steps"] = int(trainer.state.global_step)
        result["sec_per_step_median"] = timer.median_excluding_first()
        result["mean_completion_tokens"] = _mean_completion_len(trainer.state.log_history)
        result["ok"] = result["steps"] == args.max_steps
        if not result["ok"]:
            result["error"] = f"stopped at step {result['steps']} of {args.max_steps}"
    except Exception as exc:
        result["oom"] = _is_oom(exc)
        result["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        result["traceback_tail"] = traceback.format_exc()[-2000:]
    try:
        _memory(result)
    except Exception as exc:  # GPU unavailable: record it, never hide it
        result["memory_error"] = str(exc)[:200]
    return result


def _trial_file(spike_dir: Path, kind: str, backend: str, g: int | None) -> Path:
    return spike_dir / f"trial_{kind}_{'g' + str(g) if g else 'na'}_{backend}.json"


def _settled(path: Path) -> bool:
    """A trial counts as done only if it succeeded or genuinely ran out of memory.

    Environment failures (import errors, API mismatches) are re-run, so fixing the install and
    re-running the cell retries them instead of reusing a stale failure.
    """
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    return bool(data.get("ok") or data.get("oom"))


def _spawn(argv: list[str]) -> int:
    print("$", " ".join(argv), flush=True)
    return subprocess.run(argv, check=False).returncode


def cmd_all(cfg: SpikeConfig, config_path: Path, stage: StageDir) -> None:
    """SFT first, then each group size; per group size, backends in order until one completes."""
    spike_dir = stage.ensure()
    plan: list[tuple[str, int | None]] = [("sft", None)] + [("grpo", g) for g in cfg.group_sizes]
    for kind, g in plan:
        for backend in cfg.backends:
            out = _trial_file(spike_dir, kind, backend, g)
            if not _settled(out):
                argv = [
                    sys.executable, "-m", "text2sql.spike.runner", "trial",
                    "--config", str(config_path), "--root", str(stage.root),
                    "--kind", kind, "--backend", backend, "--out", str(out),
                ] + (["--group-size", str(g)] if g else [])  # fmt: skip
                _spawn(argv)
            else:
                print(f"skip (settled): {out.name}", flush=True)
            if out.exists() and json.loads(out.read_text(encoding="utf-8")).get("ok"):
                break  # this kind/G works on this backend; no need to try slower fallbacks


def _resume_backend(cfg: SpikeConfig, spike_dir: Path) -> Backend:
    for t in load_trials(spike_dir):
        if t.kind == "grpo" and t.group_size == cfg.resume_group_size and t.ok:
            return t.backend
    raise SystemExit(f"no successful G={cfg.resume_group_size} trial; run `all` first")


def _resume_trainer(cfg: SpikeConfig, backend: Backend, work: Path) -> Any:
    # Load the model FIRST: `_load_model` imports unsloth, which replaces trl's GRPOTrainer with
    # its patched version. Importing GRPOTrainer before that binds the stock TRL class, which
    # casts the LoRA adapters of a 4-bit model to bfloat16 and crashes the fp16 GradScaler on a
    # T4 (the first resume1 failure). `run_trial` already used this order, which is why the GRPO
    # trials worked.
    model, tok, peft_cfg = _load_model(cfg, backend)
    from trl import GRPOTrainer

    schema, _ = _padded_schema(cfg, tok)
    db = toy.build_toy_db(work / "toy.sqlite")
    args, _ignored = _grpo_args(
        cfg, cfg.resume_group_size, work / "resume", cfg.resume_total_steps, cfg.resume_save_step
    )
    return GRPOTrainer(
        model=model, processing_class=tok, reward_funcs=[stub_reward],
        train_dataset=_grpo_dataset(schema, db), args=args, peft_config=peft_cfg,
    )  # fmt: skip


def _callback_base() -> type:
    from transformers import TrainerCallback  # imported after unsloth (trainer already built)

    return TrainerCallback  # type: ignore[no-any-return]


def _require_t4_precision(trainer: Any, backend: Backend) -> None:
    """Fail before step 1 if the trainable parameters cannot train under the T4 settings."""
    problems = precision_problems(
        trainer.model.named_parameters(),
        fp16=bool(trainer.args.fp16),
        bf16=bool(trainer.args.bf16),
        trainer_class=type(trainer).__name__,
        expect_unsloth_trainer=backend in ("unsloth", "unsloth_vllm"),
    )
    if problems:
        raise SystemExit("precision pre-flight failed:\n- " + "\n- ".join(problems))
    print(f"precision pre-flight ok ({type(trainer).__name__}, fp16 GradScaler)", flush=True)


def cmd_resume1(
    cfg: SpikeConfig,
    stage: StageDir,
    *,
    make_trainer: ResumeTrainerFactory = _resume_trainer,
    callback_base: type | None = None,
    exit_fn: Callable[[int], Any] = os._exit,
) -> None:
    """Train until the checkpoint at ``resume_save_step`` is on Drive, then kill the process.

    ``make_trainer``, ``callback_base`` and ``exit_fn`` exist so tests can drive this logic with a
    fake trainer on a CPU; Colab always uses the defaults.
    """
    spike_dir = stage.ensure()
    work = spike_dir / "work"
    out = work / "resume"
    if latest_checkpoint(out) is not None:
        print("checkpoint already on Drive; continue with resume2", flush=True)
        return
    seed_everything(cfg.seed)
    backend = _resume_backend(cfg, spike_dir)
    trainer = make_trainer(cfg, backend, work)
    _require_t4_precision(trainer, backend)
    base = callback_base or _callback_base()
    save_step = cfg.resume_save_step

    class _KillAfterSave(base):  # type: ignore[misc,valid-type]
        def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            if state.global_step < save_step:
                return
            saved = latest_checkpoint(out)
            if saved is None or global_step(saved) != state.global_step:
                print(f"no complete checkpoint for step {state.global_step} in {out}", flush=True)
                exit_fn(1)
                return
            print(f"saved {saved}; simulating a disconnect", flush=True)
            exit_fn(0)  # hard exit, like a dropped Colab session

    trainer.add_callback(_KillAfterSave())
    trainer.train()
    # Only reached if training finished without the save above: the resume test did not happen.
    raise SystemExit(f"resume1 finished without saving a checkpoint at step {save_step}")


def cmd_resume2(
    cfg: SpikeConfig,
    stage: StageDir,
    *,
    make_trainer: ResumeTrainerFactory = _resume_trainer,
    callback_base: type | None = None,
) -> None:
    spike_dir = stage.ensure()
    work = spike_dir / "work"
    saved = latest_checkpoint(work / "resume")
    if saved is None:
        raise SystemExit("no checkpoint found; run resume1 first")
    seed_everything(cfg.seed)
    backend = _resume_backend(cfg, spike_dir)
    trainer = make_trainer(cfg, backend, work)
    _require_t4_precision(trainer, backend)
    base = callback_base or _callback_base()
    executed: list[int] = []

    class _CountSteps(base):  # type: ignore[misc,valid-type]
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            executed.append(int(state.global_step))

    trainer.add_callback(_CountSteps())
    print(f"resuming from {saved}", flush=True)
    trainer.train(resume_from_checkpoint=str(saved))
    final = work / "resume" / "final"
    final.mkdir(parents=True, exist_ok=True)
    trainer.state.save_to_json(str(final / "trainer_state.json"))
    check = verify_resume(saved, final, cfg.resume_total_steps, len(executed))
    write_json_atomic(spike_dir / "resume_check.json", check.model_dump())
    print(check.model_dump_json(indent=2), flush=True)
    if not check.ok:
        raise SystemExit("resume check FAILED (see resume_check.json)")


def cmd_decide(cfg: SpikeConfig, stage: StageDir) -> None:
    spike_dir = stage.ensure()
    decision = decide(load_trials(spike_dir), cfg)
    write_json_atomic(spike_dir / "decision.json", decision.model_dump())
    print(decision.model_dump_json(indent=2), flush=True)
    resume = spike_dir / "resume_check.json"
    resume_ok = (
        bool(json.loads(resume.read_text(encoding="utf-8"))["ok"]) if resume.exists() else None
    )
    blockers = completion_blockers(decision, resume_ok)
    if blockers:
        # A DONE.json from an earlier, incomplete run would wrongly mark the stage finished.
        (spike_dir / DONE_FILE).unlink(missing_ok=True)
        raise SystemExit("spike NOT complete:\n- " + "\n- ".join(blockers))
    stage.mark_complete({"decision": decision.method, "resume_ok": resume_ok})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.spike.runner")
    p.add_argument("command", choices=["all", "trial", "resume1", "resume2", "decide"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True, help="Drive folder for artifacts")
    p.add_argument("--kind", choices=["sft", "grpo"])
    p.add_argument("--backend", choices=["unsloth_vllm", "unsloth", "trl"])
    p.add_argument("--group-size", type=int)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    cfg = load_config(a.config, SpikeConfig)
    stage = StageDir(a.root, "spike", cfg)
    if a.command == "trial":
        work = stage.ensure() / "work"
        result = run_trial(cfg, a.kind, a.backend, a.group_size, work)
        TrialResult.model_validate(result)  # schema check before writing
        write_json_atomic(a.out, result)
        print(
            json.dumps(
                {k: result.get(k) for k in ("kind", "backend", "group_size", "ok", "oom", "error")}
            ),
            flush=True,
        )
    elif a.command == "all":
        cmd_all(cfg, a.config, stage)
    elif a.command == "resume1":
        cmd_resume1(cfg, stage)
    elif a.command == "resume2":
        cmd_resume2(cfg, stage)
    else:
        cmd_decide(cfg, stage)


if __name__ == "__main__":
    main()
