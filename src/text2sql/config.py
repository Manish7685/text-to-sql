"""YAML configuration files validated by Pydantic, plus a stable config hash.

Every pipeline stage is driven by one config file. The hash of the *validated* config (not the
raw YAML text) names the stage's output directory, so formatting or key-order changes in the
YAML do not trigger retraining, while any real setting change does (requirement P1-R37).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import ClassVar, Literal, Self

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


class DataConfig(StrictModel):
    """Spider acquisition and split settings (SQL-2, design §2).

    The hash of this config names the prepared-data stage directory, so changing the seed, the
    validation size or the source zip produces a new manifest instead of overwriting one.
    """

    stage: Literal["data"] = "data"
    dataset: Literal["spider-1.0"] = "spider-1.0"
    source_page: str = "https://yale-lily.github.io/spider"
    drive_file_id: str = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
    zip_name: str = "spider_data.zip"
    zip_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    licence: str = "CC BY-SA 4.0"
    train_files: tuple[str, ...] = ("train_spider.json",)
    test_file: str = "dev.json"
    seed: int = 1234
    val_target_questions: int = Field(450, ge=1, description="held-out train DBs, ~this many q")
    gold_timeout_s: float = Field(30.0, gt=0)


BASE_MODEL_REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"  # weights used by SQL-2


class SFTConfig(StrictModel):
    """SQL-3 QLoRA supervised fine-tuning (P1-M5; design §2, §4, §7).

    One configuration, no sweep (P1-R33: limited training configurations). The hash of this
    config names the Drive stage directory ``<root>/sql3/<hash>/``, so a finished run is never
    retrained (P1-R37) and a changed setting never overwrites an old run.
    """

    stage: Literal["sql3-sft"] = "sql3-sft"
    model_id: str = BASE_MODEL_ID
    model_revision: str = Field(BASE_MODEL_REVISION, pattern=r"^[0-9a-f]{40}$")
    seed: int = 1234
    load_in_4bit: Literal[True] = True  # QLoRA (P1-R02); T4 memory (P1-R41)
    lora: LoraConfig = LoraConfig(alpha=32)
    max_seq_length: int = Field(3072, ge=256, description="no train row may be longer")
    epochs: int = Field(2, ge=1, le=5)
    learning_rate: float = Field(2e-4, gt=0)
    lr_scheduler: Literal["cosine", "linear", "constant_with_warmup"] = "cosine"
    warmup_ratio: float = Field(0.03, ge=0.0, lt=0.5)
    weight_decay: float = Field(0.0, ge=0.0)
    max_grad_norm: float = Field(1.0, gt=0)
    optim: Literal["adamw_8bit", "adamw_torch"] = "adamw_8bit"
    per_device_batch_size: int = Field(2, ge=1)
    grad_accum: int = Field(8, ge=1)
    logging_steps: int = Field(5, ge=1)
    save_steps: int = Field(102, ge=1, description="Drive checkpoint interval (P1-R35)")
    select_every_steps: int = Field(204, ge=1, description="checkpoints evaluated on val")
    report_to: tuple[Literal["mlflow", "none"], ...] = ("mlflow",)

    @model_validator(mode="after")
    def _check(self) -> SFTConfig:
        if self.select_every_steps % self.save_steps:
            raise ValueError("select_every_steps must be a multiple of save_steps")
        return self

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_batch_size * self.grad_accum


class OlistSFTConfig(SFTConfig):
    """SQL-7 (COP-6 design): continue from the SQL-3 SFT model on synthetic Olist pairs.

    As in SQL-4, the SFT adapter is merged into the base first and a fresh LoRA is trained on
    top. The training file is pinned by hash; the checkpoint with the lowest validation loss
    (logged at every ``save_steps``) is the one exported (rule fixed before training).
    """

    stage: Literal["sql7-olist"] = "sql7-olist"  # type: ignore[assignment]
    sft_adapter: str = Field(description="SFT adapter directory, relative to the artifact root")
    sft_adapter_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    train_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="train.jsonl from COP")
    val_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="val.jsonl from COP")


class RewardConfig(StrictModel):
    """Composite reward (design §5). The weights are the design's starting point, not tuned."""

    w_format: float = Field(0.1, ge=0)
    w_validity: float = Field(0.2, ge=0)
    w_match: float = Field(1.0, gt=0)
    w_partial: float = Field(0.3, ge=0)
    max_row_ratio: float = Field(5.0, ge=1)
    timeout_s: float = Field(2.0, gt=0)
    row_cap: int = Field(10_000, ge=1)
    max_gold_rows: int = Field(1_000, ge=1)

    @model_validator(mode="after")
    def _match_dominates(self) -> RewardConfig:
        if self.w_match + self.w_validity <= self.w_format + self.w_validity + self.w_partial:
            raise ValueError("a wrong answer could outscore a correct one")
        return self


class GRPOConfig(StrictModel):
    """SQL-4 GRPO from the SFT checkpoint (P1-M6; design §5, §7, §13). One configuration.

    The SFT adapter is merged into the base first and a fresh LoRA is trained on top, so the KL
    reference (adapter disabled) is exactly the SFT model.
    """

    stage: Literal["sql4-grpo"] = "sql4-grpo"
    model_id: str = BASE_MODEL_ID
    model_revision: str = Field(BASE_MODEL_REVISION, pattern=r"^[0-9a-f]{40}$")
    sft_adapter: str = Field(description="SFT adapter directory, relative to the artifact root")
    sft_adapter_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed: int = 1234
    lora: LoraConfig = LoraConfig()
    reward: RewardConfig = RewardConfig()
    # prompt selection: sample from SFT, keep prompts whose rewards differ within the group
    n_candidates: int = Field(1500, ge=1)
    rollouts_per_prompt: int = Field(4, ge=2)
    max_prompts: int = Field(600, ge=1)
    max_prompt_tokens: int = Field(1000, ge=64)
    max_completion_tokens: int = Field(192, ge=16)  # P1-R32: short rollouts
    group_size: int = Field(4, ge=2)
    prompts_per_step: int = Field(2, ge=1)
    max_steps: int = Field(300, ge=1)
    learning_rate: float = Field(2e-5, gt=0)
    warmup_steps: int = Field(10, ge=0)
    beta: float = Field(0.04, gt=0, description="KL weight; 0 would remove the SFT reference")
    temperature: float = Field(1.0, gt=0)
    max_grad_norm: float = Field(0.5, gt=0)
    save_steps: int = Field(50, ge=1)
    select_every_steps: int = Field(100, ge=1)
    report_to: tuple[Literal["mlflow", "none"], ...] = ("mlflow",)

    @model_validator(mode="after")
    def _check(self) -> GRPOConfig:
        if self.select_every_steps % self.save_steps:
            raise ValueError("select_every_steps must be a multiple of save_steps")
        return self

    @property
    def max_seq_length(self) -> int:
        return self.max_prompt_tokens + self.max_completion_tokens + 64


GEMINI_MODEL_ID = "gemini-3.5-flash-lite"  # owner decision C


class HFEngine(StrictModel):
    """Hugging Face fp16 greedy generation (decision 3: no 4-bit at inference)."""

    kind: Literal["hf"] = "hf"
    model_id: str = BASE_MODEL_ID
    revision: str | None = None
    batch_size: int = Field(8, ge=1)
    max_input_tokens: int = Field(4096, ge=256)
    # SQL-3: a LoRA adapter directory relative to the artifact root (``--out``), merged into
    # the fp16 base before generation. Usually set per run with ``generate run --adapter``.
    adapter: str | None = None
    # SQL-4: an adapter merged before ``adapter`` (GRPO was trained on top of the merged SFT model).
    base_adapter: str | None = None

    def identity(self) -> dict[str, object]:
        """What defines the outputs (the experiment ID); batch size included: padding can
        change fp16 numerics slightly. The adapter key appears only when one is used, so SQL-2
        experiment IDs are unchanged."""
        ident: dict[str, object] = {
            "kind": self.kind,
            "model": self.model_id,
            "revision": self.revision,
            "batch_size": self.batch_size,
        }
        if self.adapter is not None:
            ident["adapter"] = self.adapter
        if self.base_adapter is not None:
            ident["base_adapter"] = self.base_adapter
        return ident


PROVIDER_ENFORCED_CEILING = 250  # hard per-day cap when the provider's limit is unpublished


class ProviderLimits(StrictModel):
    """Free-tier limits and where they come from.

    ``basis``:

    * ``owner_console`` - read by the owner in the provider's console;
    * ``official_docs`` - published by the provider;
    * ``assumed`` - not published; a conservative value chosen on the owner's instruction;
    * ``provider_enforced`` - not published and deliberately not guessed: the application caps
      requests at ``PROVIDER_ENFORCED_CEILING`` per day and the provider's own daily-quota 429
      (whose limit is recorded) is the real stop.

    Every basis is spend-safe: the project has no billing account, so the provider rejects
    requests above its free quota (429) instead of charging, and the client stops cleanly.
    """

    basis: Literal["owner_console", "official_docs", "assumed", "provider_enforced"] = (
        "owner_console"
    )
    rpm: int | None = Field(None, ge=1)
    tpm: int | None = Field(None, ge=1)
    rpd: int | None = Field(None, ge=1)
    tpd: int | None = Field(None, ge=1)
    checked_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    source: str

    @model_validator(mode="after")
    def _numbers(self) -> Self:
        if self.basis != "provider_enforced" and None in (self.rpm, self.tpm, self.rpd):
            raise ValueError(f"basis {self.basis!r} needs rpm, tpm and rpd")
        return self


class _ApiEngine(StrictModel):
    """Shared hard limits for a free API. Application limits must stay below the verified ones:
    requests/minute strictly below, daily requests at most the verified RPD, tokens at most
    ``SAFETY`` of the verified TPM/TPD."""

    SAFETY: ClassVar[float] = 0.8
    verified: ProviderLimits | None = None
    daily_request_budget: int = Field(ge=0)
    max_rpm: int = Field(ge=1)
    max_tpm: int = Field(ge=100)
    daily_token_budget: int | None = Field(None, ge=1)
    max_retries: int = Field(4, ge=0, le=8)

    @model_validator(mode="after")
    def _below_verified(self) -> Self:
        v = self.verified
        if v is None:
            return self
        if v.basis == "provider_enforced":
            if self.daily_request_budget > PROVIDER_ENFORCED_CEILING:
                raise ValueError(f"daily_request_budget exceeds {PROVIDER_ENFORCED_CEILING}")
            return self
        if v.rpm is None or v.tpm is None or v.rpd is None:  # guaranteed by _numbers
            raise ValueError("verified limits need rpm, tpm and rpd")
        if self.max_rpm >= v.rpm:
            raise ValueError(f"max_rpm {self.max_rpm} must be below the verified {v.rpm} RPM")
        if self.daily_request_budget > v.rpd:
            raise ValueError(f"daily_request_budget exceeds the verified {v.rpd} RPD")
        if self.max_tpm > self.SAFETY * v.tpm:
            raise ValueError(f"max_tpm must be <= {self.SAFETY:.0%} of the verified {v.tpm} TPM")
        if v.tpd is not None and (
            self.daily_token_budget is None or self.daily_token_budget > self.SAFETY * v.tpd
        ):
            raise ValueError(f"daily_token_budget must be set <= {self.SAFETY:.0%} of {v.tpd}")
        return self


class GeminiEngine(_ApiEngine):
    """Gemini free tier (decision C). Owner's AI Studio limits: 15 RPM, 250k TPM, 20 RPD."""

    kind: Literal["gemini"] = "gemini"
    model: str = GEMINI_MODEL_ID
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    thinking: dict[str, str | int] | None = None
    verified: ProviderLimits | None = ProviderLimits(
        rpm=15,
        tpm=250_000,
        rpd=20,
        checked_on="2026-11-26",
        source="owner's Google AI Studio rate-limit page",
    )
    daily_request_budget: int = Field(20, ge=0, le=20)
    max_rpm: int = Field(12, ge=1, le=14)
    max_tpm: int = Field(200_000, ge=100, le=250_000)

    def identity(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "model": self.model,
            "temperature": self.temperature,
            "thinking": self.thinking,
        }


# Groq models shut down for free/developer usage (https://console.groq.com/docs/deprecations,
# checked 2026-11-26): requests to them return errors, so they are rejected in the config.
GROQ_DEPRECATED_MODELS: dict[str, str] = {
    "llama-3.3-70b-versatile": "2026-08-16",
    "llama-3.1-8b-instant": "2026-08-16",
    "qwen/qwen3.6-27b": "2026-09-14",
    "qwen/qwen3-32b": "2026-07-17",
    "meta-llama/llama-4-scout-17b-16e-instruct": "2026-07-17",
    "meta-llama/llama-4-maverick-17b-128e-instruct": "2026-03-09",
    "moonshotai/kimi-k2-instruct-0905": "2026-04-15",
    "groq/compound": "2026-09-21",
    "groq/compound-mini": "2026-09-21",
}


class GeminiPoolMember(_ApiEngine):
    """One model of a :class:`GeminiPoolEngine` (its own free quota and ledger)."""

    kind: Literal["gemini"] = "gemini"  # same ledger file as a single-model run of this model
    model: str
    daily_request_budget: int = Field(20, ge=0, le=PROVIDER_ENFORCED_CEILING)
    max_rpm: int = Field(12, ge=1, le=14)
    max_tpm: int = Field(200_000, ge=100, le=250_000)


class GeminiPoolEngine(StrictModel):
    """Several free Gemini models used in turn so one run can finish sooner (owner decision
    2026-11-28). Each question is answered by the first model with quota left; the model is
    recorded per prediction and the result is reported as a MIXED-MODEL pool, never as any
    single model's score."""

    kind: Literal["gemini_pool"] = "gemini_pool"
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    thinking: dict[str, str | int] | None = None
    max_retries: int = Field(4, ge=0, le=8)
    members: tuple[GeminiPoolMember, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _members(self) -> Self:
        models = [m.model for m in self.members]
        if len(models) != len(set(models)):
            raise ValueError("pool models must be unique")
        if any(m.verified is None for m in self.members):
            raise ValueError("every pool model needs a limits record (`verified`)")
        return self

    def identity(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "models": [m.model for m in self.members],
            "temperature": self.temperature,
            "thinking": self.thinking,
        }


class GroqEngine(_ApiEngine):
    """Groq free plan (no payment method). Its free-plan limits are not published in the docs
    (only the owner's console shows them), so ``verified`` must be filled in from
    https://console.groq.com/settings/limits before any request; until then runs refuse."""

    kind: Literal["groq"] = "groq"
    model: str = "qwen/qwen3.8-27b"
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    extra: dict[str, str | int | bool] = Field(default_factory=dict)
    daily_request_budget: int = Field(100, ge=0)
    max_rpm: int = Field(6, ge=1)
    max_tpm: int = Field(5_000, ge=100)

    @model_validator(mode="after")
    def _not_deprecated(self) -> Self:
        if self.model in GROQ_DEPRECATED_MODELS:
            raise ValueError(
                f"Groq model {self.model!r} was shut down on {GROQ_DEPRECATED_MODELS[self.model]} "
                "(https://console.groq.com/docs/deprecations)"
            )
        return self

    def identity(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "model": self.model,
            "temperature": self.temperature,
            "extra": self.extra,
        }


GgufQuant = Literal["f16", "q8_0", "q4_k_m"]


class LlamaCppEngine(StrictModel):
    """SQL-5: greedy generation from a GGUF file with llama.cpp on the laptop CPU.

    Parity with :class:`HFEngine`: the prompt is rendered and tokenized by the same Hugging Face
    tokenizer and the token IDs are given to llama.cpp; the output IDs are decoded by that
    tokenizer. Paths are relative to the artifact root (``--out``), outside the repository.
    """

    kind: Literal["llamacpp"] = "llamacpp"
    model_id: str = BASE_MODEL_ID  # the Hugging Face model the GGUF was converted from
    revision: str | None = None
    source: Literal["base", "sft"]  # base weights, or base + SFT adapter merged in fp16
    quant: GgufQuant
    gguf: str  # GGUF file, relative to --out
    gguf_sha256: str | None = None  # None: read from the GGUF manifest next to the file
    tokenizer: str  # Hugging Face tokenizer directory, relative to --out
    n_ctx: int = Field(4352, ge=512)  # max_input_tokens + max_new_tokens
    n_threads: int = Field(8, ge=1)
    n_batch: int = Field(512, ge=1)
    max_input_tokens: int = Field(4096, ge=256)
    batch_size: Literal[1] = 1  # one prompt at a time (CPU latency per question)
    # Safety gates (not part of the experiment ID): free RAM before loading, mains power.
    min_free_gib: float = Field(3.0, ge=0)
    require_ac_power: bool = True

    def identity(self) -> dict[str, object]:
        """The file hash defines the weights; threads and batch are included because a run's
        timings are only comparable under the same settings."""
        return {
            "kind": self.kind,
            "model": self.model_id,
            "revision": self.revision,
            "source": self.source,
            "quant": self.quant,
            "gguf_sha256": self.gguf_sha256,
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "n_batch": self.n_batch,
            "max_input_tokens": self.max_input_tokens,
        }


Engine = HFEngine | GeminiEngine | GeminiPoolEngine | GroqEngine | LlamaCppEngine


class BaselineSpec(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9_]+$")
    shots: int = Field(ge=0, le=8)
    engine: Engine = Field(discriminator="kind")
    subset_size: int | None = Field(None, ge=1, description="seeded stratified subset of split")
    schema_variant: Literal["full", "tables", "columns", "samples"] = "full"


class FewShotConfig(StrictModel):
    seed: int = 1234
    max_schema_chars: int = Field(1500, ge=200)


class BaselinesConfig(StrictModel):
    """SQL-2 baselines (P1-M4): identical prompts, decoding and seeds across systems."""

    stage: Literal["sql2-baselines", "sql3-eval", "sql4-eval", "sql5-gguf-eval"] = "sql2-baselines"
    runs_dir: Literal["sql2", "sql3", "sql4", "sql5"] = (
        "sql2"  # run folders: <out>/<runs_dir>/<experiment_id>/
    )
    split: Literal["val", "test"] = "test"
    seed: int = 1234
    max_new_tokens: int = Field(256, ge=16)
    few_shot: FewShotConfig = FewShotConfig()
    subset_seed: int = 1234
    max_failed_runs: int = Field(3, ge=1)
    baselines: tuple[BaselineSpec, ...]

    @model_validator(mode="after")
    def _unique(self) -> BaselinesConfig:
        names = [b.name for b in self.baselines]
        if len(names) != len(set(names)):
            raise ValueError("baseline names must be unique")
        return self

    def get(self, name: str) -> BaselineSpec:
        for b in self.baselines:
            if b.name == name:
                return b
        raise KeyError(f"unknown baseline {name!r}; known: {[b.name for b in self.baselines]}")


class GgufBuildConfig(StrictModel):
    """SQL-5 step 1: merge the SFT adapter on the CPU, convert to GGUF F16, quantize.

    Every path is relative to the artifact root (``--out``), outside the repository.
    """

    base_model_id: str = BASE_MODEL_ID
    base_revision: str
    base_dir: str  # local snapshot of base_revision (Hugging Face layout)
    base_weights_sha256: str  # model.safetensors of base_dir
    adapter_dir: str  # SFT checkpoint used in SQL-3/SQL-4
    adapter_sha256: str  # adapter_model.safetensors
    merged_dir: str  # output: base + adapter merged in fp16 (as in the Colab evaluation)
    gguf_dir: str  # output: <source>-<quant>.gguf and manifest.json
    convert_python: str  # interpreter of the separate converter environment
    convert_script: str  # llama.cpp convert_hf_to_gguf.py at llama_cpp_commit
    llama_cpp_commit: str  # the llama.cpp commit bundled in llama-cpp-python
    quant_types: tuple[Literal["q8_0", "q4_k_m"], ...] = ("q8_0", "q4_k_m")
    quantize_threads: int = Field(8, ge=1)
    # Free RAM (GiB) required before each step starts.
    min_free_gib_merge: float = Field(8.0, ge=0)
    min_free_gib_convert: float = Field(4.0, ge=0)
    min_free_gib_quantize: float = Field(3.0, ge=0)


class KVCacheConfig(StrictModel):
    """SQL-5 KV-cache experiment: Transformers on the CPU, FP32, cache on vs off."""

    model_dir: str  # merged SFT model, relative to --out
    tokenizer_dir: str  # same tokenizer as every other run
    dtype: Literal["float32"] = "float32"  # owner decision 2026-12-03
    n_questions: int = Field(40, ge=2)  # difficulty-stratified subset of the test split
    prompts_from: str = "sft_f16"  # baseline in the generation config whose prompts are used
    max_new_tokens: int = Field(256, ge=1)
    threads: int = Field(8, ge=1)
    min_free_gib: float = Field(9.0, ge=0)
    require_ac_power: bool = True


class Sql5Config(StrictModel):
    stage: Literal["sql5-bench"] = "sql5-bench"
    seed: int = 1234
    build: GgufBuildConfig
    kv: KVCacheConfig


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
