"""SQL-7 (Olist adaptation): data loading, input pinning, preparation and checkpoint selection.
Training itself needs a GPU and runs only in Colab."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from text2sql.artifacts import StageDir
from text2sql.config import OlistSFTConfig, SFTConfig, config_hash, load_config
from text2sql.prompting import SYSTEM_PROMPT, build_messages
from text2sql.train import olist
from text2sql.train.sft import ROWS_FILE

ROOT = Path(__file__).resolve().parents[2]
DDL = "CREATE TABLE orders (order_id TEXT, order_status TEXT);"


class _Tok:
    def apply_chat_template(self, messages: Any, tokenize: bool = True) -> Any:
        text = " ".join(m["content"] for m in messages)
        return {"input_ids": text.split(), "attention_mask": []} if tokenize else text

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[str]]:
        return {"input_ids": text.split()}


def _write(path: Path, n: int, split: str) -> str:
    rows = [
        {
            "id": f"olist-{split}-{i:04d}",
            "schema_ddl": DDL,
            "question": f"How many orders have status s{i}?",
            "sql": f"SELECT   COUNT(*) FROM orders WHERE order_status = 's{i}'",
            "template": "status",
        }
        for i in range(n)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def data(tmp_path: Path) -> tuple[Path, OlistSFTConfig]:
    d = tmp_path / "data"
    d.mkdir()
    train, val = _write(d / "train.jsonl", 20, "train"), _write(d / "val.jsonl", 4, "val")
    base = load_config(ROOT / "configs" / "sql7_olist.yaml", OlistSFTConfig)
    return d, base.model_copy(update={"train_sha256": train, "val_sha256": val})


def test_config_validates_and_sql3_hash_is_unchanged() -> None:
    cfg = load_config(ROOT / "configs" / "sql7_olist.yaml", OlistSFTConfig)
    assert cfg.stage == "sql7-olist" and cfg.effective_batch_size == 16
    assert cfg.sft_adapter.endswith("checkpoint-816")
    sql3 = load_config(ROOT / "configs" / "sql3_sft.yaml", SFTConfig)
    assert config_hash(sql3).startswith("06bd7994c89a")  # the finished SQL-3 run keeps its folder


def test_rows_use_the_inference_prompt_and_normalised_sql(data: tuple[Path, Any]) -> None:
    d, _ = data
    [row, *_] = olist.rows_from(d / "train.jsonl")
    assert row["prompt"] == build_messages(DDL, "How many orders have status s0?")
    assert row["prompt"][0]["content"] == SYSTEM_PROMPT
    answer = row["completion"][0]["content"]
    assert "SELECT COUNT(*) FROM orders WHERE order_status = 's0'" in answer  # spaces collapsed
    assert answer.startswith("```sql") and row["db_id"] == "olist"


def test_prepare_refuses_data_that_does_not_match_the_pinned_hashes(
    data: tuple[Path, OlistSFTConfig], tmp_path: Path
) -> None:
    d, cfg = data
    with (d / "val.jsonl").open("a", encoding="utf-8") as f:
        f.write("{}\n")
    with pytest.raises(SystemExit, match=r"val\.jsonl"):
        olist.cmd_prepare(cfg, StageDir(tmp_path / "root", "sql7", cfg), d, _Tok())


def test_prepare_writes_rows_and_a_report_sized_for_the_run(
    data: tuple[Path, OlistSFTConfig], tmp_path: Path
) -> None:
    d, cfg = data
    stage = StageDir(tmp_path / "root", "sql7", cfg)
    olist.cmd_prepare(cfg, stage, d, _Tok())
    report = json.loads((stage.path / "data_report.json").read_text(encoding="utf-8"))
    assert report["n_rows"] == 20 and report["n_val"] == 4
    assert report["total_steps"] == 4  # 20 rows / effective batch 16 -> 2 per epoch, 2 epochs
    assert report["tokens"]["n_over"] == 0
    assert len((stage.path / ROWS_FILE).read_text("utf-8").splitlines()) == 20
    assert len((stage.path / olist.VAL_FILE).read_text("utf-8").splitlines()) == 4
    assert stage.path.parent.name == "sql7" and stage.path.name == stage.hash


def test_train_refuses_a_changed_validation_file(
    data: tuple[Path, OlistSFTConfig], tmp_path: Path
) -> None:
    d, cfg = data
    stage = StageDir(tmp_path / "root", "sql7", cfg)
    olist.cmd_prepare(cfg, stage, d, _Tok())
    (stage.path / olist.VAL_FILE).write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="re-run prepare"):
        olist.cmd_train(cfg, stage, tmp_path / "work", None)


def test_merged_model_must_come_from_the_configured_adapter(
    data: tuple[Path, OlistSFTConfig], tmp_path: Path
) -> None:
    _, cfg = data
    load = olist.merged_loader(tmp_path)
    with pytest.raises(SystemExit, match="run `merge` first"):
        load(cfg)
    merged = tmp_path / "merged_sft"
    merged.mkdir()
    (merged / "MERGED.json").write_text(json.dumps({"adapter": {"sha256": "0" * 64}}), "utf-8")
    with pytest.raises(SystemExit, match="not the config's"):
        load(cfg)


def test_select_takes_the_lowest_validation_loss_and_the_earlier_on_ties() -> None:
    log = [
        {"step": 5, "loss": 1.0},
        {"step": 41, "eval_loss": 0.50},
        {"step": 82, "eval_loss": 0.40},
        {"step": 123, "eval_loss": 0.40},
        {"step": 164, "eval_loss": 0.45},
    ]
    choice = olist.select(log, [41, 82, 123, 164])
    assert choice["step"] == 82 and choice["eval_loss"] == 0.40
    assert list(choice["eval_loss_by_step"]) == ["41", "82", "123", "164"]
    assert olist.select(log, [41, 164])["step"] == 164  # only saved checkpoints count
    with pytest.raises(SystemExit, match="no checkpoint"):
        olist.select([{"step": 5, "loss": 1.0}], [41])


def test_cli_needs_its_folders(tmp_path: Path) -> None:
    cfg = str(ROOT / "configs" / "sql7_olist.yaml")
    for command in ("prepare", "merge", "train"):
        with pytest.raises(SystemExit):
            olist.main([command, "--config", cfg, "--root", str(tmp_path)])


def test_cmd_select_records_the_chosen_adapter_and_its_hash(
    data: tuple[Path, OlistSFTConfig], tmp_path: Path
) -> None:
    _, cfg = data
    stage = StageDir(tmp_path / "root", "sql7", cfg)
    out = stage.ensure()
    with pytest.raises(SystemExit, match="not complete"):
        olist.cmd_select(stage)
    for step in (41, 82):
        ckpt = out / "checkpoints" / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_model.safetensors").write_bytes(f"weights {step}".encode())
        (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
    log = [{"step": 41, "eval_loss": 0.3}, {"step": 82, "eval_loss": 0.35}]
    (out / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log), "utf-8")
    stage.mark_complete({"total_steps": 82})
    choice = olist.cmd_select(stage)
    assert choice["adapter"] == "checkpoint-41"
    assert choice["adapter_sha256"] == hashlib.sha256(b"weights 41").hexdigest()
    assert json.loads((out / "selection.json").read_text(encoding="utf-8")) == choice
