"""YAML configuration files validated by Pydantic, plus a stable config hash.

Every pipeline stage is driven by one config file. The hash of the *validated* config (not the
raw YAML text) names the stage's output directory, so formatting or key-order changes in the
YAML do not trigger retraining, while any real setting change does (requirement P1-R37).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

Backend = Literal["unsloth_vllm", "unsloth", "trl"]


class StrictModel(BaseModel):
    """Base for config models: unknown keys are an error, values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LoraConfig(StrictModel):
    r: int = Field(16, ge=1, le=256)
    alpha: int = Field(16, ge=1)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


class SpikeConfig(StrictModel):
    """GRPO feasibility spike (design §7). Measures resources only, never reward quality."""

    stage: Literal["spike"] = "spike"
    model_id: str = BASE_MODEL_ID
    seed: int = 1234
    load_in_4bit: bool = True
    lora: LoraConfig = LoraConfig()
    prompt_tokens_target: int = Field(1000, ge=64, description="pad prompts to about this length")
    max_completion_tokens: int = Field(192, ge=16)
    sft_steps: int = Field(5, ge=1)
    grpo_steps_per_trial: int = Field(5, ge=1)
    group_sizes: tuple[int, ...] = (4, 6, 8)
    backends: tuple[Backend, ...] = ("unsloth_vllm", "unsloth", "trl")
    prompts_per_step: int = Field(2, ge=1, description="prompts per optimizer step in GRPO")
    learning_rate: float = Field(5e-6, gt=0)
    vllm_gpu_memory_utilization: float = Field(0.5, gt=0.0, le=0.95)
    # Resume check: train to `resume_save_step`, restart the runtime, continue to `resume_total`.
    resume_group_size: int = Field(4, ge=2)
    resume_save_step: int = Field(3, ge=1)
    resume_total_steps: int = Field(5, ge=2)
    # Go/no-go rule (owner decision F): GRPO iff G=4 fits and the projected time for
    # `planned_grpo_steps` steps is at most `max_sessions` sessions of `session_hours` each.
    decision_group_size: int = 4
    planned_grpo_steps: int = 300
    session_hours: float = 3.0
    max_sessions: int = 6

    @model_validator(mode="after")
    def _check(self) -> SpikeConfig:
        if self.resume_save_step >= self.resume_total_steps:
            raise ValueError("resume_save_step must be smaller than resume_total_steps")
        if self.decision_group_size not in self.group_sizes:
            raise ValueError("decision_group_size must be one of group_sizes")
        if any(g < 2 for g in self.group_sizes):
            raise ValueError("GRPO needs at least 2 completions per group")
        return self

    @property
    def max_seq_length(self) -> int:
        # Prompt padding target plus completion plus a small margin for the chat template.
        return self.prompt_tokens_target + self.max_completion_tokens + 128


def load_config[T: StrictModel](path: Path, model: type[T]) -> T:
    """Read a YAML file and validate it against `model`."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return model.model_validate(data)


def config_hash(config: BaseModel, length: int = 12) -> str:
    """Stable short hash of a validated config (canonical JSON, sorted keys)."""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]
