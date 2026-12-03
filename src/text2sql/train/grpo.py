"""GPU side of SQL-4: GRPO from the SFT checkpoint (P1-M6). Colab T4 only.

    python -m text2sql.train.grpo merge    --config configs/sql4_grpo.yaml --root $ROOT \\
        --work /content/sql4 --spider-root DIR --manifest data/manifest.json
    python -m text2sql.train.grpo rollout  ...
    python -m text2sql.train.grpo smoke    ...      # 3 steps in a scratch folder, then a projection
    python -m text2sql.train.grpo train    ...      # resumes by itself

Every command takes the same options. ``merge`` writes the merged SFT model (fp16) to the local
``--work`` directory; it is rebuilt in every runtime and never uploaded. ``rollout`` samples the
SFT model and chooses the RL prompts (``selection.json``). ``smoke`` checks that GRPO runs at all in
this environment and projects the time (the design's go/no-go limit); ``train`` refuses to start
without a passing smoke test.

Artifacts: ``ROOT/sql4/<config_hash>/`` with ``rollouts_sft.jsonl``, ``selection.json``,
``smoke.json``, ``rollouts_train.jsonl`` (every training completion with its reward components),
``train_log.jsonl``, ``sessions.jsonl``, ``checkpoints/``, ``train_summary.json``, ``DONE.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from text2sql.artifacts import StageDir, write_json_atomic
from text2sql.checkpointing import latest_checkpoint
from text2sql.config import GRPOConfig, load_config
from text2sql.data.schema import serialize_schema
from text2sql.data.spider import (
    TABLES_FILE,
    Manifest,
    db_path,
    load_tables,
    split_examples,
    verify_against_manifest,
)
from text2sql.eval.official import SpiderEvaluator
from text2sql.generate.hf import adapter_record
from text2sql.prompting import build_messages
from text2sql.runtime import seed_everything
from text2sql.spike.precision import T4_PRECISION, precision_problems
from text2sql.spike.reward_stub import completion_text
from text2sql.train import runlog
from text2sql.train.grpo_data import (
    latest_per_step,
    prompt_stats,
    select_prompts,
    stratified_candidates,
)
from text2sql.train.reward import RewardModel
from text2sql.train.sft import _memory, _now, versions
from text2sql.train.sft_data import candidate_steps

SMOKE_STEPS = 3
MAX_HOURS = 18.0  # design §7 go/no-go: 6 sessions x 3 h
ROLLOUT_BATCH = 4  # prompts per generate call (x rollouts_per_prompt sequences)
REQUIRED_ARGS = (
    "output_dir", "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
    "num_generations", "max_completion_length", "learning_rate", "warmup_steps", "beta",
    "temperature", "max_grad_norm", "fp16", "bf16", "save_steps", "seed",
)  # fmt: skip


class Context:
    """Config, data and reward model shared by the commands."""

    def __init__(self, a: argparse.Namespace):
        self.cfg = load_config(a.config, GRPOConfig)
        self.root, self.work, self.spider = a.root, a.work, a.spider_root
        self.stage = StageDir(a.root, "sql4", self.cfg)
        self.out = self.stage.ensure()
        self.merged = a.work / "sft_merged"
        self.manifest = Manifest.model_validate_json(a.manifest.read_text(encoding="utf-8"))
        problems = verify_against_manifest(a.spider_root, self.manifest)
        if problems:
            raise SystemExit("Spider copy does not match the manifest: " + "; ".join(problems))
        self.tables = load_tables(a.spider_root)
        self.train = {e.id: e for e in split_examples(a.spider_root, self.manifest, "train")}

    def prompt(self, example_id: str) -> list[dict[str, str]]:
        """The zero-shot inference prompt (same as SFT training and every evaluation)."""
        e = self.train[example_id]
        return build_messages(serialize_schema(self.tables[e.db_id]), e.question)

    def reward_model(self, ids: Sequence[str]) -> RewardModel:
        evaluator = SpiderEvaluator(self.spider / TABLES_FILE, value_placeholder=False)
        return RewardModel([self.train[i] for i in ids], self.spider, evaluator, self.cfg.reward)


# ----------------------------------------------------------------------------- merge
def cmd_merge(c: Context) -> None:
    done = c.merged / "MERGED.json"
    rec = adapter_record(c.root / c.cfg.sft_adapter)
    if rec["sha256"] != c.cfg.sft_adapter_sha256:
        raise SystemExit(f"SFT adapter hash {rec['sha256']} != config {c.cfg.sft_adapter_sha256}")
    print("SFT adapter hash verified against the config", flush=True)
    if done.is_file():
        print(f"skip (done): {c.merged}", flush=True)
        return
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = snapshot_download(c.cfg.model_id, revision=c.cfg.model_revision)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
    model = PeftModel.from_pretrained(model, rec["path"]).merge_and_unload().to(torch.float16)
    model.save_pretrained(str(c.merged))
    AutoTokenizer.from_pretrained(base).save_pretrained(str(c.merged))
    write_json_atomic(done, {"adapter": rec, "base": c.cfg.model_revision, "at": _now()})
    print(f"merged SFT model written to {c.merged}", flush=True)


def _load(c: Context, *, lora: bool) -> tuple[Any, Any]:
    if not (c.merged / "MERGED.json").is_file():
        raise SystemExit("run `merge` first (the merged model lives in the local --work folder)")
    from unsloth import FastLanguageModel  # must be imported before transformers / trl

    model, tok = FastLanguageModel.from_pretrained(
        model_name=str(c.merged), max_seq_length=c.cfg.max_seq_length, load_in_4bit=True
    )
    if not lora:
        return FastLanguageModel.for_inference(model), tok
    model = FastLanguageModel.get_peft_model(
        model,
        r=c.cfg.lora.r,
        lora_alpha=c.cfg.lora.alpha,
        lora_dropout=c.cfg.lora.dropout,
        target_modules=list(c.cfg.lora.target_modules),
        use_gradient_checkpointing="unsloth",
        random_state=c.cfg.seed,
    )
    return model, tok


# ----------------------------------------------------------------------------- rollout
def cmd_rollout(c: Context) -> None:
    sel_file = c.out / "selection.json"
    if sel_file.is_file():
        print(f"skip (done): {sel_file}", flush=True)
        return
    import torch

    cfg = c.cfg
    seed_everything(cfg.seed)
    model, tok = _load(c, lora=False)
    tok.padding_side = "left"

    def n_tokens(i: str) -> int:
        text = tok.apply_chat_template(c.prompt(i), tokenize=False, add_generation_prompt=True)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    # Candidates are fixed on Drive at the first call, so a resumed rollout uses the same list.
    cand_file = c.out / "candidates.json"
    if not cand_file.is_file():
        rm = c.reward_model(list(c.train))
        fits = [e for i, e in c.train.items() if i in rm.golds]
        fits = [e for e in fits if n_tokens(e.id) <= cfg.max_prompt_tokens]
        ev = SpiderEvaluator(c.spider / TABLES_FILE, value_placeholder=False)
        levels = {e.id: ev.difficulty(e.query, db_path(c.spider, e.db_id)) for e in fits}
        chosen = stratified_candidates(fits, levels, cfg.n_candidates, cfg.seed)
        reasons: dict[str, int] = {}
        for why in rm.rejected.values():
            reasons[why] = reasons.get(why, 0) + 1
        write_json_atomic(
            cand_file,
            {"ids": [e.id for e in chosen], "levels": {e.id: levels[e.id] for e in chosen},
             "n_train": len(c.train), "n_eligible": len(fits), "gold_rejected": reasons},
        )  # fmt: skip
    cand = json.loads(cand_file.read_text(encoding="utf-8"))
    rm = c.reward_model(cand["ids"])
    ids = [i for i in cand["ids"] if i in rm.golds]
    roll_file = c.out / "rollouts_sft.jsonl"
    have = prompt_stats(runlog.read_jsonl(roll_file)) if roll_file.is_file() else {}
    todo = [i for i in ids if have.get(i, {}).get("n") != cfg.rollouts_per_prompt]
    partial = [i for i in todo if i in have]
    if partial:
        raise SystemExit(f"{len(partial)} prompts have an incomplete group in {roll_file}")
    print(f"rollouts: {len(ids)} prompts, {len(todo)} to do", flush=True)
    t0 = time.perf_counter()
    for k in range(0, len(todo), ROLLOUT_BATCH):
        batch = todo[k : k + ROLLOUT_BATCH]
        texts = [
            tok.apply_chat_template(c.prompt(i), tokenize=False, add_generation_prompt=True)
            for i in batch
        ]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            gen = model.generate(
                **enc, do_sample=True, temperature=cfg.temperature, top_p=1.0, top_k=0,
                repetition_penalty=1.0, num_return_sequences=cfg.rollouts_per_prompt,
                max_new_tokens=cfg.max_completion_tokens, pad_token_id=tok.pad_token_id,
            )  # fmt: skip
        out = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        lines = []
        for j, text in enumerate(out):
            i = batch[j // cfg.rollouts_per_prompt]
            p = dataclasses.asdict(rm.score(i, text))
            lines.append(json.dumps({"id": i, "text": text, **p}, sort_keys=True, default=str))
        with roll_file.open("a", encoding="utf-8", newline="\n") as f:  # one write per batch
            f.write("\n".join(lines) + "\n")
        done = k + len(batch)
        if (k // ROLLOUT_BATCH) % 10 == 0 or done == len(todo):
            rate = (time.perf_counter() - t0) / done
            print(
                f"{done}/{len(todo)} prompts, {rate * (len(todo) - done) / 60:.0f} min left",
                flush=True,
            )
    stats = {i: s for i, s in prompt_stats(runlog.read_jsonl(roll_file)).items() if i in set(ids)}
    sel = select_prompts(stats, cfg.rollouts_per_prompt, cfg.max_prompts, cfg.seed)
    picked = [str(cand["levels"][i]) for i in sel["ids"]]
    sel["selected_by_difficulty"] = {lv: picked.count(lv) for lv in sorted(set(picked))}
    sel["versions"] = versions()
    write_json_atomic(sel_file, sel)
    print(json.dumps({k: v for k, v in sel.items() if k not in ("ids", "versions")}, indent=1))


# ----------------------------------------------------------------------------- GRPO
def _trainer_args(cfg: GRPOConfig, out: Path, steps: int, save: bool, name: str) -> Any:
    from trl import GRPOConfig as TrlGRPOConfig

    wanted: dict[str, Any] = {
        "output_dir": str(out),
        "max_steps": steps,
        "per_device_train_batch_size": cfg.group_size,  # completions: one prompt x group
        "gradient_accumulation_steps": cfg.prompts_per_step,
        "num_generations": cfg.group_size,
        "max_completion_length": cfg.max_completion_tokens,
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": min(cfg.warmup_steps, steps),
        "beta": cfg.beta,
        "temperature": cfg.temperature,
        "top_p": 1.0,
        "top_k": 0,
        "max_grad_norm": cfg.max_grad_norm,
        "optim": "adamw_8bit",
        **T4_PRECISION,
        "logging_steps": 1,
        "save_strategy": "steps" if save else "no",
        "save_steps": cfg.save_steps,
        "save_total_limit": None,
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "report_to": list(cfg.report_to) if save else "none",
        "run_name": name,
        "remove_unused_columns": False,  # the reward needs example_id
    }
    known = {f.name for f in dataclasses.fields(TrlGRPOConfig)}
    ignored = sorted(k for k in wanted if k not in known)
    lost = runlog.missing_required(ignored, REQUIRED_ARGS)
    if lost:
        raise SystemExit(f"installed TRL does not know required settings: {lost}")
    return TrlGRPOConfig(**{k: v for k, v in wanted.items() if k in known}), ignored


def _build(c: Context, out: Path, steps: int, save: bool, session: str, log: Path) -> Any:
    """Trainer plus the list of ignored settings; every completion is logged with its components."""
    os.environ.setdefault("MLFLOW_TRACKING_URI", (c.root / "mlruns").resolve().as_uri())
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "text2sql-sql4-grpo")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    seed_everything(c.cfg.seed)
    ids = json.loads((c.out / "selection.json").read_text(encoding="utf-8"))["ids"]
    rm = c.reward_model(ids)
    ids = [i for i in ids if i in rm.golds]
    for i in ids[:50]:  # the reward must give gold SQL full marks in this environment too
        gold = rm.golds[i].example.query.strip().rstrip(";").strip()
        if rm.score(i, f"```sql\n{gold}\n```").match != 1.0:
            raise SystemExit(f"reward pre-flight failed: gold SQL of {i} does not match")
    model, tok = _load(c, lora=True)
    from datasets import Dataset
    from trl import GRPOTrainer

    holder: dict[str, Any] = {}

    def execution_reward(
        completions: Sequence[Any], example_id: Sequence[str], **_: Any
    ) -> list[float]:
        step = int(holder["trainer"].state.global_step) + 1
        totals = []
        for i, comp in zip(example_id, completions, strict=True):
            text = completion_text(comp)
            p = rm.score(i, text)
            runlog.append_jsonl(
                log,
                {"session": session, "step": step, "id": i, "text": text, **dataclasses.asdict(p)},
            )
            totals.append(p.total)
        return totals

    args, ignored = _trainer_args(c.cfg, out, steps, save, f"grpo-{c.stage.hash}-{session}")
    ds = Dataset.from_list([{"prompt": c.prompt(i), "example_id": i} for i in ids])
    trainer = GRPOTrainer(
        model=model, processing_class=tok, reward_funcs=[execution_reward], train_dataset=ds,
        args=args,
    )  # fmt: skip
    holder["trainer"] = trainer
    problems = precision_problems(
        trainer.model.named_parameters(),
        fp16=bool(trainer.args.fp16),
        bf16=bool(trainer.args.bf16),
        trainer_class=type(trainer).__name__,
        expect_unsloth_trainer=True,
    )
    # KL reference = adapter disabled = merged SFT, only if the fresh adapter starts at zero.
    nonzero = [
        n for n, p in trainer.model.named_parameters()
        if "lora_B" in n and bool(p.detach().abs().max() > 0)
    ]  # fmt: skip
    if nonzero:
        problems.append(f"{len(nonzero)} LoRA B matrices are not zero at the start")
    if problems:
        raise SystemExit("pre-flight failed:\n- " + "\n- ".join(problems))
    print(
        f"pre-flight ok ({type(trainer).__name__}, {len(ids)} prompts, ignored {ignored})",
        flush=True,
    )
    return trainer, ignored, len(ids)


def cmd_smoke(c: Context) -> None:
    out = c.work / "smoke"
    log = out / f"rollouts-{os.getpid()}.jsonl"
    trainer, ignored, n = _build(c, out, SMOKE_STEPS, False, "smoke", log)
    from transformers import TrainerCallback

    times: list[float] = []

    class _Time(TrainerCallback):  # type: ignore[misc]
        def on_step_begin(self, a: Any, state: Any, control: Any, **kw: Any) -> None:
            times.append(-time.perf_counter())

        def on_step_end(self, a: Any, state: Any, control: Any, **kw: Any) -> None:
            times[-1] += time.perf_counter()

    trainer.add_callback(_Time())
    trainer.train()
    rows = runlog.read_jsonl(log)
    per_step = c.cfg.group_size * c.cfg.prompts_per_step
    groups: dict[tuple[int, str], int] = {}
    for r in rows:
        key = (int(r["step"]), str(r["id"]))
        groups[key] = groups.get(key, 0) + 1
    sec = max(times[1:])  # the first step includes compilation; the slowest of the rest is safe
    hours = sec * c.cfg.max_steps / 3600
    checks = {
        "steps": int(trainer.state.global_step) == SMOKE_STEPS,
        "completions_per_step": len(rows) == SMOKE_STEPS * per_step,
        "whole_groups": all(v % c.cfg.group_size == 0 for v in groups.values()),
        "within_time_limit": hours <= MAX_HOURS,
    }
    result = {
        "ok": all(checks.values()), "checks": checks, "sec_per_step": round(sec, 2),
        "step_seconds": [round(t, 2) for t in times], "projected_hours": round(hours, 2),
        "limit_hours": MAX_HOURS, "n_prompts": n, "ignored_args": ignored,
        "mean_reward": statistics.mean(float(r["total"]) for r in rows) if rows else None,
        "memory": _memory(), "versions": versions(), "at": _now(),
    }  # fmt: skip
    write_json_atomic(c.out / "smoke.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "versions"}, indent=1), flush=True)
    if not result["ok"]:
        raise SystemExit("smoke test FAILED: do not train; send this output to Claude")


def cmd_train(c: Context) -> None:
    if c.stage.is_complete():
        print(f"skip (done): {c.out}", flush=True)
        return
    smoke = c.out / "smoke.json"
    if not smoke.is_file() or not json.loads(smoke.read_text(encoding="utf-8"))["ok"]:
        raise SystemExit("no passing smoke test; run `smoke` first")
    session = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
    ckpt = c.out / "checkpoints"
    resume = latest_checkpoint(ckpt)
    total = c.cfg.max_steps
    trainer, ignored, n = _build(c, ckpt, total, True, session, c.out / "rollouts_train.jsonl")
    from transformers import TrainerCallback

    t0 = time.perf_counter()
    record: dict[str, Any] = {
        "session": session, "started_at": _now(), "ignored_args": ignored, "n_prompts": n,
        "resumed_from": resume.name if resume else None,
        "start_step": int(resume.name.split("-")[1]) if resume else 0, "versions": versions(),
    }  # fmt: skip

    class _Log(TrainerCallback):  # type: ignore[misc]
        def on_log(self, a: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
            if logs:
                runlog.append_jsonl(
                    c.out / "train_log.jsonl",
                    {"session": session, "step": int(state.global_step), **logs},
                )

        def on_save(self, a: Any, state: Any, control: Any, **kw: Any) -> None:
            # One line per checkpoint, so a disconnected session still leaves a record.
            runlog.append_jsonl(
                c.out / "sessions.jsonl",
                record | {"exit": "checkpoint", "end_step": int(state.global_step),
                          "wall_seconds": round(time.perf_counter() - t0, 1), **_memory()},
            )  # fmt: skip

    trainer.add_callback(_Log())
    print(f"session {session}: {'resume from ' + resume.name if resume else 'start'}", flush=True)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    end = int(trainer.state.global_step)
    final = ckpt / f"checkpoint-{end}"
    if not (final / "trainer_state.json").is_file():
        trainer.save_model(str(final))
        trainer.state.save_to_json(str(final / "trainer_state.json"))
    runlog.append_jsonl(
        c.out / "sessions.jsonl",
        record | {"exit": "completed", "end_step": end, "ended_at": _now(),
                  "wall_seconds": round(time.perf_counter() - t0, 1), **_memory()},
    )  # fmt: skip
    if end != total:
        raise SystemExit(f"training stopped at step {end}, expected {total}")
    rows = latest_per_step(runlog.read_jsonl(c.out / "rollouts_train.jsonl"))
    last: dict[str, dict[str, Any]] = {}
    for s in runlog.read_jsonl(c.out / "sessions.jsonl"):
        last[s["session"]] = s  # the latest line of each session
    summary = {
        "kind": "grpo", "config_hash": c.stage.hash, "config": c.cfg.model_dump(mode="json"),
        "total_steps": total, "n_prompts": n,
        "checkpoints": sorted(int(p.name.split("-")[1]) for p in ckpt.glob("checkpoint-*")),
        "candidate_steps": candidate_steps(total, c.cfg.select_every_steps),
        "n_rollouts": len(rows), "memory": runlog.peak_vram(list(last.values())),
        "train_runtime_s": sum(float(s["wall_seconds"]) for s in last.values()),
        "sessions": [
            {k: s.get(k) for k in ("session", "resumed_from", "start_step", "end_step", "exit",
                                   "wall_seconds", "peak_reserved_gib", "gpu_name")}
            for s in last.values()
        ],
        "versions": versions(),
    }  # fmt: skip
    write_json_atomic(c.out / "train_summary.json", summary)
    c.stage.mark_complete({"total_steps": total})
    print(
        json.dumps({k: v for k, v in summary.items() if k not in ("config", "versions")}, indent=1)
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.train.grpo")
    p.add_argument("command", choices=["merge", "rollout", "smoke", "train"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True, help="artifact root (Drive)")
    p.add_argument("--work", type=Path, required=True, help="local scratch (merged model)")
    p.add_argument("--spider-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args(argv)
    c = Context(a)
    {"merge": cmd_merge, "rollout": cmd_rollout, "smoke": cmd_smoke, "train": cmd_train}[a.command](
        c
    )


if __name__ == "__main__":
    main()
