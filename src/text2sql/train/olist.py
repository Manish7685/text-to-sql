"""SQL-7: adapt the SFT model to the Olist warehouse (COP-6 design, analytics-copilot repo).

    python -m text2sql.train.olist prepare --config configs/sql7_olist.yaml --root R --data D
    python -m text2sql.train.olist merge   --config ... --root R --work W   # SFT merged, local
    python -m text2sql.train.olist train   --config ... --root R --work W [--interrupt-at-step N]
    python -m text2sql.train.olist select  --config ... --root R

``D`` holds ``train.jsonl`` and ``val.jsonl`` from ``copilot_eval synth-split``: execution-checked
question/SQL pairs with the Olist schema text, pinned here by SHA-256. Rows use exactly the
inference prompt (``build_messages``), so training matches serving through the SQL API.

As in SQL-4, the SFT adapter is merged into the fp16 base (``merge``, verified by hash) and a fresh
LoRA is trained on top with the SQL-3 trainer (``sft.cmd_train``: Drive checkpoints, resume,
pre-flight checks). Validation loss is logged at every checkpoint; ``select`` names the checkpoint
with the lowest one, the rule fixed before training. Everything lands in ``R/sql7/<hash>/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from text2sql.artifacts import StageDir, write_json_atomic
from text2sql.config import OlistSFTConfig, SFTConfig, load_config
from text2sql.data.spider import sha256_file
from text2sql.generate.hf import adapter_record
from text2sql.prompting import assistant_message, build_messages
from text2sql.train import runlog, sft
from text2sql.train.sft_data import (
    candidate_steps,
    fingerprint,
    length_report,
    normalize_sql,
    steps_per_epoch,
    token_lengths,
)

VAL_FILE = "val_rows.jsonl"
MLFLOW_EXPERIMENT = "text2sql-sql7-olist"


def rows_from(path: Path) -> list[dict[str, Any]]:
    """Prompt/completion rows from a COP ``train.jsonl`` or ``val.jsonl``."""
    rows = []
    for record in runlog.read_jsonl(path):
        completion = [
            {"role": "assistant", "content": assistant_message(normalize_sql(record["sql"]))}
        ]
        rows.append(
            {
                "id": record["id"],
                "db_id": "olist",
                "prompt": build_messages(record["schema_ddl"], record["question"]),
                "completion": completion,
            }
        )
    return rows


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def check_inputs(cfg: OlistSFTConfig, data: Path) -> None:
    for name, expected in (("train.jsonl", cfg.train_sha256), ("val.jsonl", cfg.val_sha256)):
        actual = sha256_file(data / name)
        if actual != expected:
            raise SystemExit(f"{name}: SHA-256 {actual} != config {expected}")


def cmd_prepare(cfg: OlistSFTConfig, stage: StageDir, data: Path, tokenizer: Any = None) -> None:
    check_inputs(cfg, data)
    out = stage.ensure()
    train, val = rows_from(data / "train.jsonl"), rows_from(data / "val.jsonl")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(sft._snapshot(cfg))
    tokens = length_report(token_lengths(tokenizer, train + val), cfg.max_seq_length)
    per_epoch = steps_per_epoch(len(train), cfg.per_device_batch_size, cfg.grad_accum)
    total = per_epoch * cfg.epochs
    report: dict[str, Any] = {
        "n_rows": len(train),
        "n_val": len(val),
        "fingerprint": fingerprint(train),
        "val_fingerprint": fingerprint(val),
        "tokens": tokens,
        "steps_per_epoch": per_epoch,
        "total_steps": total,
        "candidate_steps": candidate_steps(total, cfg.select_every_steps),
        "versions": sft.versions(),
        "created_at": sft._now(),
    }
    _write_rows(out / sft.ROWS_FILE, train)
    _write_rows(out / VAL_FILE, val)
    write_json_atomic(out / "data_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "versions"}, indent=2), flush=True)
    if tokens["n_over"]:
        raise SystemExit(f"{tokens['n_over']} rows exceed max_seq_length")


def cmd_merge(cfg: OlistSFTConfig, root: Path, work: Path) -> Path:
    """The SFT adapter merged into the fp16 base, in a local folder (as SQL-4 did)."""
    merged = work / "merged_sft"
    done = merged / "MERGED.json"
    rec = adapter_record(root / cfg.sft_adapter)
    if rec["sha256"] != cfg.sft_adapter_sha256:
        raise SystemExit(f"SFT adapter hash {rec['sha256']} != config {cfg.sft_adapter_sha256}")
    if done.is_file():
        print(f"skip (done): {merged}", flush=True)
        return merged
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = snapshot_download(cfg.model_id, revision=cfg.model_revision)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
    model = PeftModel.from_pretrained(model, rec["path"]).merge_and_unload().to(torch.float16)
    model.save_pretrained(str(merged))
    AutoTokenizer.from_pretrained(base).save_pretrained(str(merged))
    write_json_atomic(done, {"adapter": rec, "base": cfg.model_revision, "at": sft._now()})
    print(f"merged SFT model written to {merged}", flush=True)
    return merged


def merged_loader(work: Path) -> Any:
    def load(cfg: SFTConfig) -> tuple[Any, Any]:
        merged = work / "merged_sft"
        done = merged / "MERGED.json"
        if not done.is_file():
            raise SystemExit("run `merge` first (the merged model lives in the --work folder)")
        made_from = json.loads(done.read_text(encoding="utf-8"))["adapter"]["sha256"]
        if made_from != cfg.sft_adapter_sha256:  # type: ignore[attr-defined]
            raise SystemExit(f"{merged} was merged from adapter {made_from}, not the config's")
        from unsloth import FastLanguageModel  # must be imported before transformers / trl

        model, tok = FastLanguageModel.from_pretrained(
            model_name=str(merged), max_seq_length=cfg.max_seq_length, load_in_4bit=True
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
        return model, tok

    return load


def cmd_train(cfg: OlistSFTConfig, stage: StageDir, work: Path, interrupt_at: int | None) -> None:
    val = runlog.read_jsonl(stage.path / VAL_FILE)
    report = json.loads((stage.path / "data_report.json").read_text(encoding="utf-8"))
    if fingerprint(val) != report["val_fingerprint"]:
        raise SystemExit(f"{VAL_FILE} does not match data_report.json; re-run prepare")
    sft.cmd_train(
        cfg,
        stage,
        interrupt_at,
        load_model=merged_loader(work),
        experiment=MLFLOW_EXPERIMENT,
        run_prefix="olist",
        eval_rows=val,
    )


def select(log: list[dict[str, Any]], checkpoints: list[int]) -> dict[str, Any]:
    """The saved checkpoint with the lowest logged validation loss (ties: the earlier one)."""
    losses = {int(r["step"]): float(r["eval_loss"]) for r in log if "eval_loss" in r}
    scored = [(losses[s], s) for s in checkpoints if s in losses]
    if not scored:
        raise SystemExit("no checkpoint has a logged validation loss")
    best_loss, best = min(scored)
    by_step = {str(s): loss for s, loss in sorted(losses.items())}  # JSON keys
    return {"step": best, "eval_loss": best_loss, "eval_loss_by_step": by_step}


def cmd_select(stage: StageDir) -> dict[str, Any]:
    if not stage.is_complete():
        raise SystemExit("training is not complete")
    out = stage.path
    steps = sorted(int(p.name.split("-")[1]) for p in (out / "checkpoints").glob("checkpoint-*"))
    choice = select(runlog.read_jsonl(out / "train_log.jsonl"), steps)
    rec = adapter_record(out / "checkpoints" / f"checkpoint-{choice['step']}")
    choice |= {"adapter": f"checkpoint-{choice['step']}", "adapter_sha256": rec["sha256"]}
    write_json_atomic(out / "selection.json", choice)
    print(json.dumps(choice, indent=2), flush=True)
    return choice


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.train.olist")
    p.add_argument("command", choices=["prepare", "merge", "train", "select"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True, help="artifact root (Drive)")
    p.add_argument("--data", type=Path, help="prepare: folder with train.jsonl and val.jsonl")
    p.add_argument("--work", type=Path, help="merge, train: local folder for the merged model")
    p.add_argument("--interrupt-at-step", type=int, help="resume test: hard exit at this step")
    a = p.parse_args(argv)
    cfg = load_config(a.config, OlistSFTConfig)
    stage = StageDir(a.root, "sql7", cfg)
    if a.command == "prepare":
        if a.data is None:
            p.error("prepare needs --data")
        cmd_prepare(cfg, stage, a.data)
    elif a.command == "select":
        cmd_select(stage)
    else:
        if a.work is None:
            p.error(f"{a.command} needs --work")
        if a.command == "merge":
            cmd_merge(cfg, a.root, a.work)
        else:
            cmd_train(cfg, stage, a.work, a.interrupt_at_step)


if __name__ == "__main__":
    main()
