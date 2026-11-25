"""Resume test orchestration (resume1 -> restart -> resume2 -> decide) with a CPU fake trainer.

The fake mimics the parts of the Hugging Face Trainer the runner relies on: callbacks for
``on_step_end`` / ``on_save``, ``checkpoint-<step>/`` directories with ``trainer_state.json``,
and ``train(resume_from_checkpoint=...)`` continuing from the saved step.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from text2sql.artifacts import DONE_FILE, StageDir
from text2sql.checkpointing import global_step, latest_checkpoint
from text2sql.config import SpikeConfig
from text2sql.spike import runner
from text2sql.spike.decision import TrialResult
from text2sql.spike.precision import T4_PRECISION, precision_problems

CFG = SpikeConfig()  # resume: G=4, save at step 3, total 5


class _Param:
    def __init__(self, dtype: str, requires_grad: bool = True) -> None:
        self.dtype = dtype
        self.requires_grad = requires_grad


class _Base:  # stands in for transformers.TrainerCallback
    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None: ...

    def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None: ...


class _State:
    def __init__(self) -> None:
        self.global_step = 0

    def save_to_json(self, path: str) -> None:
        Path(path).write_text(json.dumps({"global_step": self.global_step}), encoding="utf-8")


class _Model:
    def __init__(self, lora_dtype: str) -> None:
        self.params = [
            ("base.layers.0.q_proj.weight", _Param("torch.uint8", requires_grad=False)),
            ("base.layers.0.q_proj.lora_A.default.weight", _Param(lora_dtype)),
            ("base.layers.0.q_proj.lora_B.default.weight", _Param(lora_dtype)),
        ]

    def named_parameters(self) -> list[tuple[str, _Param]]:
        return self.params


class UnslothGRPOTrainer:
    """Fake of Unsloth's patched trainer (float32 LoRA masters, honours resume)."""

    honour_resume = True

    def __init__(self, out: Path, lora_dtype: str = "torch.float32", save_steps: int = 3) -> None:
        self.out = out
        self.model = _Model(lora_dtype)
        self.args = type("Args", (), {**T4_PRECISION, "max_steps": CFG.resume_total_steps})()
        self.save_steps = save_steps
        self.state = _State()
        self.callbacks: list[Any] = []
        self.train_calls = 0

    def add_callback(self, cb: Any) -> None:
        self.callbacks.append(cb)

    def train(self, resume_from_checkpoint: str | None = None) -> None:
        self.train_calls += 1
        start = 0
        if resume_from_checkpoint and self.honour_resume:
            start = global_step(Path(resume_from_checkpoint))
        self.state.global_step = start
        for step in range(start + 1, self.args.max_steps + 1):
            self.state.global_step = step
            for cb in self.callbacks:
                cb.on_step_end(self.args, self.state, None)
            if step % self.save_steps == 0:
                ckpt = self.out / f"checkpoint-{step}"
                ckpt.mkdir(parents=True, exist_ok=True)
                for f in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                    (ckpt / f).write_bytes(b"x")
                self.state.save_to_json(str(ckpt / "trainer_state.json"))
                for cb in self.callbacks:
                    cb.on_save(self.args, self.state, None)


class GRPOTrainer(UnslothGRPOTrainer):
    """Fake of the stock TRL trainer (what the old import order produced)."""


class UnslothRestartingTrainer(UnslothGRPOTrainer):
    """Ignores resume_from_checkpoint and starts again from step 0."""

    honour_resume = False


class _Exit(Exception):
    def __init__(self, code: int) -> None:
        self.code = code


def _raise_exit(code: int) -> None:
    raise _Exit(code)


@pytest.fixture
def stage(tmp_path: Path) -> StageDir:
    st = StageDir(tmp_path, "spike", CFG)
    spike_dir = st.ensure()
    trial = TrialResult(
        kind="grpo", backend="unsloth", group_size=4, ok=True, steps=5,
        sec_per_step_median=17.5, mean_completion_tokens=86.7, max_completion_tokens=192,
    )  # fmt: skip
    (spike_dir / "trial_grpo_g4_unsloth.json").write_text(trial.model_dump_json(), "utf-8")
    return st


def _factory(cls: type[UnslothGRPOTrainer], made: list[Any], **kw: Any) -> Any:
    def make(cfg: SpikeConfig, backend: str, work: Path) -> Any:
        assert backend == "unsloth"  # taken from the successful G=4 trial
        t = cls(work / "resume", **kw)
        made.append(t)
        return t

    return make


def _resume1(stage: StageDir, cls: type[UnslothGRPOTrainer] = UnslothGRPOTrainer, **kw: Any) -> Any:
    made: list[Any] = []
    with pytest.raises(_Exit) as e:
        runner.cmd_resume1(
            CFG, stage, make_trainer=_factory(cls, made, **kw), callback_base=_Base,
            exit_fn=_raise_exit,
        )  # fmt: skip
    return e.value.code, made[0]


# ----------------------------------------------------------------------------- precision
def test_t4_precision_is_fp16_without_bf16() -> None:
    assert T4_PRECISION == {"fp16": True, "bf16": False}


def test_precision_rejects_bf16_lora_under_fp16_scaler() -> None:
    bf16_lora = _Model("torch.bfloat16").named_parameters()
    problems = precision_problems(bf16_lora, fp16=True, bf16=False)
    assert len(problems) == 1 and "lora_A" in problems[0] and "torch.bfloat16" in problems[0]
    fp16_lora = _Model("torch.float16").named_parameters()  # GradScaler refuses fp16 grads too
    assert precision_problems(fp16_lora, fp16=True, bf16=False)
    assert (
        precision_problems(_Model("torch.float32").named_parameters(), fp16=True, bf16=False) == []
    )


def test_precision_other_failures() -> None:
    ok = _Model("torch.float32").named_parameters()
    assert "both enabled" in precision_problems(ok, fp16=True, bf16=True)[0]
    frozen = [("w", _Param("torch.float32", requires_grad=False))]
    assert precision_problems(frozen, fp16=True, bf16=False) == ["no trainable parameters"]
    stock = precision_problems(
        ok, fp16=True, bf16=False, trainer_class="GRPOTrainer", expect_unsloth_trainer=True
    )
    assert "imported before trl" in stock[0]
    many = [(f"p{i}", _Param("torch.bfloat16")) for i in range(7)]
    assert "(7 total)" in precision_problems(many, fp16=True, bf16=False)[0]


# ----------------------------------------------------------------------------- resume1/2
def test_resume1_saves_checkpoint_then_exits(stage: StageDir) -> None:
    code, trainer = _resume1(stage)
    out = stage.path / "work" / "resume"
    saved = latest_checkpoint(out)
    assert code == 0 and saved is not None and saved.name == "checkpoint-3"
    assert trainer.state.global_step == 3  # killed right after the save, before step 4
    # Re-running the cell after a restart does not train again.
    runner.cmd_resume1(CFG, stage, make_trainer=_factory(UnslothGRPOTrainer, []))


def test_resume2_continues_from_checkpoint(stage: StageDir) -> None:
    _resume1(stage)
    made: list[Any] = []
    runner.cmd_resume2(
        CFG, stage, make_trainer=_factory(UnslothGRPOTrainer, made), callback_base=_Base
    )
    check = json.loads((stage.path / "resume_check.json").read_text(encoding="utf-8"))
    assert check["ok"] and check["resumed_from"] == "checkpoint-3"
    assert check["step_at_save"] == 3 and check["step_after_resume"] == 5
    assert check["steps_run_after_resume"] == 2


def test_resume2_that_restarts_from_scratch_fails(stage: StageDir) -> None:
    _resume1(stage)
    with pytest.raises(SystemExit, match="resume check FAILED"):
        runner.cmd_resume2(
            CFG, stage, make_trainer=_factory(UnslothRestartingTrainer, []), callback_base=_Base
        )
    check = json.loads((stage.path / "resume_check.json").read_text(encoding="utf-8"))
    assert not check["ok"] and check["steps_run_after_resume"] == 5


def test_resume2_without_checkpoint(stage: StageDir) -> None:
    with pytest.raises(SystemExit, match="no checkpoint found"):
        runner.cmd_resume2(CFG, stage, make_trainer=_factory(UnslothGRPOTrainer, []))


def test_resume1_preflight_blocks_bf16_adapters_before_training(stage: StageDir) -> None:
    made: list[Any] = []
    with pytest.raises(SystemExit, match="precision pre-flight failed"):
        runner.cmd_resume1(
            CFG, stage, make_trainer=_factory(UnslothGRPOTrainer, made, lora_dtype="torch.bfloat16")
        )
    assert made[0].train_calls == 0 and latest_checkpoint(stage.path / "work" / "resume") is None


def test_resume1_preflight_blocks_stock_trl_trainer(stage: StageDir) -> None:
    with pytest.raises(SystemExit, match="imported before trl"):
        runner.cmd_resume1(CFG, stage, make_trainer=_factory(GRPOTrainer, []))


def test_resume1_without_a_save_is_an_error(stage: StageDir) -> None:
    with pytest.raises(SystemExit, match="without saving a checkpoint"):
        runner.cmd_resume1(
            CFG, stage, make_trainer=_factory(UnslothGRPOTrainer, [], save_steps=100),
            callback_base=_Base, exit_fn=_raise_exit,
        )  # fmt: skip


# ----------------------------------------------------------------------------- DONE.json
def test_decide_marks_done_only_after_a_passing_resume(stage: StageDir) -> None:
    done = stage.path / DONE_FILE
    done.write_text("{}", encoding="utf-8")  # stale marker from the first Colab run
    with pytest.raises(SystemExit, match=r"resume_check.json missing"):
        runner.cmd_decide(CFG, stage)
    assert not done.exists() and (stage.path / "decision.json").exists()

    _resume1(stage)
    with pytest.raises(SystemExit, match="resume check FAILED"):
        runner.cmd_resume2(
            CFG, stage, make_trainer=_factory(UnslothRestartingTrainer, []), callback_base=_Base
        )
    with pytest.raises(SystemExit, match="resume check failed"):
        runner.cmd_decide(CFG, stage)
    assert not done.exists()

    runner.cmd_resume2(
        CFG, stage, make_trainer=_factory(UnslothGRPOTrainer, []), callback_base=_Base
    )
    runner.cmd_decide(CFG, stage)
    record = json.loads(done.read_text(encoding="utf-8"))
    assert record["summary"] == {"decision": "GRPO", "resume_ok": True}
