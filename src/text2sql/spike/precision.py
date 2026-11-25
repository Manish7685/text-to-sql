"""T4 mixed-precision settings and a pre-flight check of the trainable parameters.

A Tesla T4 has no bfloat16 support, so training uses fp16 autocast with a GradScaler. The scaler
can only unscale float32 gradients, so every *trainable* parameter (the LoRA adapters) must be a
float32 master copy. Unsloth's patched TRL trainers keep them in float32; the stock TRL
``GRPOTrainer`` casts the adapters of a quantized model to bfloat16, which makes the first
optimizer step fail with ``"_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for
'BFloat16'``. That is what happened when the resume path imported TRL before Unsloth.

The check runs after the trainer is built and before ``train()``, so a wrong setup fails in
seconds with a readable message instead of at the first optimizer step.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

# T4 (compute capability 7.5): fp16 autocast + GradScaler, never bf16.
T4_PRECISION: dict[str, bool] = {"fp16": True, "bf16": False}
MAX_LISTED = 5


def precision_problems(
    named_parameters: Iterable[tuple[str, Any]],
    *,
    fp16: bool,
    bf16: bool,
    trainer_class: str | None = None,
    expect_unsloth_trainer: bool = False,
) -> list[str]:
    """Reasons this trainer would fail or mis-train on a T4 (empty list = OK).

    ``named_parameters`` yields ``(name, param)`` pairs; only ``param.requires_grad`` and
    ``param.dtype`` are read, so tests can pass light fakes instead of torch tensors.
    """
    problems: list[str] = []
    if fp16 and bf16:
        problems.append("fp16 and bf16 are both enabled")
    if (
        expect_unsloth_trainer
        and trainer_class is not None
        and not trainer_class.startswith("Unsloth")
    ):
        problems.append(
            f"trainer is {trainer_class}, not Unsloth's patched trainer: "
            "unsloth must be imported before trl/transformers"
        )
    bad: list[str] = []
    n_trainable = 0
    for name, param in named_parameters:
        if not getattr(param, "requires_grad", False):
            continue
        n_trainable += 1
        dtype = str(param.dtype)
        if (fp16 and dtype != "torch.float32") or (bf16 and dtype == "torch.float16"):
            bad.append(f"{name} ({dtype})")
    if n_trainable == 0:
        problems.append("no trainable parameters")
    if bad:
        need = "float32 (fp16 GradScaler)" if fp16 else "float32 or bfloat16"
        shown = ", ".join(bad[:MAX_LISTED]) + (
            f", ... ({len(bad)} total)" if len(bad) > MAX_LISTED else ""
        )
        problems.append(f"trainable parameters must be {need}: {shown}")
    return problems
