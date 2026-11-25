"""Config validation and hashing, skip-if-done stages (P1-R37), checkpoint resume (R27, R36)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from text2sql.artifacts import StageDir
from text2sql.checkpointing import latest_checkpoint, verify_resume
from text2sql.config import SpikeConfig, config_hash, load_config

REPO = Path(__file__).resolve().parents[2]


def test_repo_spike_config_validates_and_matches_approved_rule() -> None:
    cfg = load_config(REPO / "configs" / "spike.yaml", SpikeConfig)
    assert cfg.model_id == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert cfg.group_sizes == (4, 6, 8)
    assert cfg.sft_steps == 5
    assert (cfg.decision_group_size, cfg.planned_grpo_steps, cfg.max_sessions) == (4, 300, 6)


def test_hash_ignores_yaml_formatting_but_not_values(tmp_path: Path) -> None:
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("seed: 1\nsft_steps: 5\n", encoding="utf-8")
    b.write_text("# comment\nsft_steps:   5\nseed: 1\n", encoding="utf-8")
    ha = config_hash(load_config(a, SpikeConfig))
    assert ha == config_hash(load_config(b, SpikeConfig))
    assert ha != config_hash(SpikeConfig(seed=2))


def test_unknown_keys_and_bad_values_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("sedd: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad, SpikeConfig)
    with pytest.raises(ValidationError):
        SpikeConfig(resume_save_step=5, resume_total_steps=5)
    with pytest.raises(ValidationError):
        SpikeConfig(decision_group_size=3)


def test_stage_dir_skip_if_done(tmp_path: Path) -> None:
    stage = StageDir(tmp_path, "spike", SpikeConfig())
    assert not stage.is_complete()
    stage.ensure()
    assert (stage.path / "config.json").is_file()
    assert not stage.is_complete()  # a started but unfinished stage is not complete
    stage.mark_complete({"x": 1})
    assert stage.is_complete()
    assert json.loads((stage.path / "DONE.json").read_text())["summary"] == {"x": 1}
    # Same config -> same directory (skipped); different config -> new directory.
    assert StageDir(tmp_path, "spike", SpikeConfig()).is_complete()
    assert not StageDir(tmp_path, "spike", SpikeConfig(seed=7)).is_complete()


def _fake_ckpt(root: Path, step: int, complete: bool = True) -> Path:
    d = root / f"checkpoint-{step}"
    d.mkdir(parents=True)
    if complete:
        (d / "trainer_state.json").write_text(json.dumps({"global_step": step}))
        for f in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (d / f).write_bytes(b"x")
    return d


def test_latest_checkpoint_skips_partial_dirs(tmp_path: Path) -> None:
    assert latest_checkpoint(tmp_path / "missing") is None
    _fake_ckpt(tmp_path, 3)
    _fake_ckpt(tmp_path, 10)
    _fake_ckpt(tmp_path, 12, complete=False)  # disconnect during save
    (tmp_path / "logs").mkdir()
    found = latest_checkpoint(tmp_path)
    assert found is not None and found.name == "checkpoint-10"


def test_verify_resume_dummy_checkpoint(tmp_path: Path) -> None:
    saved = _fake_ckpt(tmp_path, 3)
    final = tmp_path / "final"
    final.mkdir()
    (final / "trainer_state.json").write_text(json.dumps({"global_step": 5}))
    assert verify_resume(saved, final, expected_final_step=5, steps_run_after_resume=2).ok
    assert not verify_resume(saved, final, expected_final_step=6, steps_run_after_resume=2).ok
    # Restarted from scratch: reaches step 5 too, but ran all 5 steps again.
    assert not verify_resume(saved, final, expected_final_step=5, steps_run_after_resume=5).ok
    (saved / "optimizer.pt").unlink()
    assert not verify_resume(saved, final, expected_final_step=5, steps_run_after_resume=2).ok
