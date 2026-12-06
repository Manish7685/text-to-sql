"""Hugging Face fp16 batched greedy generation for the base-model baselines (SQL-2, decision 3).

Runs in Colab on a T4. Full fp16 weights (no 4-bit), ``do_sample=False``, one beam,
``max_new_tokens=256`` (design §4). Prompts are rendered with the model's own chat template and
left-padded for batching.

Greedy decoding is set **explicitly** in a fresh ``GenerationConfig``: Qwen2.5 ships a
``generation_config.json`` with sampling defaults (``do_sample=True``, temperature, top-p/top-k
and a repetition penalty), and merging with it could silently change the decoding. The
effective settings are returned by :meth:`HFGenerator.settings_record` for ``meta.json``.

Unsloth is not used for inference, so nothing patches Transformers in this process (SQL-1's
"import Unsloth first" rule applies only when Unsloth is used). Out-of-memory errors are
handled by halving the batch and retrying; a single prompt that still does not fit is recorded
as a failed generation.

SQL-3 adapters: a LoRA adapter trained with QLoRA (4-bit base) is loaded with PEFT onto the
**fp16** base and merged, so the fine-tuned model is decoded exactly like the base baselines
(fp16, greedy). The adapter's file hash is recorded, so ``meta.json`` names the exact weights.

Latency: one batch is timed and the time is divided by the batch size (amortised per prompt),
which is what ``gen_latency_ms`` holds for these runs.
"""

from __future__ import annotations

import contextlib
import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from text2sql.generate.runner import GenOutput, PromptItem


def _inference_mode() -> contextlib.AbstractContextManager[Any]:
    try:
        import torch
    except ImportError:  # unit tests run without torch
        return contextlib.nullcontext()
    ctx: contextlib.AbstractContextManager[Any] = torch.inference_mode()
    return ctx


def resolve_revision(model_id: str, revision: str | None, api: Any = None) -> str:
    """The commit SHA of ``revision`` (default ``main``) on the Hugging Face Hub.

    (Transformers 5 no longer exposes ``config._commit_hash``; resolving first both records and
    pins the exact weights.) A 40-character hex revision is already a commit and is returned as is.
    """
    if (
        revision is not None
        and len(revision) == 40
        and all(c in "0123456789abcdef" for c in revision)
    ):
        return revision
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    sha = api.model_info(model_id, revision=revision or "main").sha
    if not sha:
        raise RuntimeError(f"could not resolve {model_id}@{revision or 'main'} to a commit")
    return str(sha)


ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


def adapter_record(adapter: Path) -> dict[str, str]:
    """Path and SHA-256 of a PEFT adapter's weights; raises if the adapter is incomplete."""
    weights, config = adapter / ADAPTER_WEIGHTS, adapter / ADAPTER_CONFIG
    missing = [f.name for f in (weights, config) if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"adapter {adapter} is missing {missing}")
    h = hashlib.sha256()
    with weights.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": str(adapter), "sha256": h.hexdigest()}


def render_prompt(tokenizer: Any, item: PromptItem) -> str:
    """The chat-template text every Hugging Face and llama.cpp run generates from (SQL-5 parity)."""
    return str(
        tokenizer.apply_chat_template(item.messages, tokenize=False, add_generation_prompt=True)
    )


def prompt_token_ids(tokenizer: Any, text: str) -> list[int]:
    """Token IDs of a rendered prompt exactly as :meth:`HFGenerator._decode` encodes them
    (the chat template already contains the special tokens, so none are added)."""
    return list(tokenizer([text], add_special_tokens=False)["input_ids"][0])


def _is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "out of memory" in text or "outofmemory" in text


@dataclass
class HFGenerator:
    """Generator for :func:`text2sql.generate.runner.run_generation`."""

    model: Any  # transformers AutoModelForCausalLM (or a test fake)
    tokenizer: Any
    model_id: str
    max_new_tokens: int = 256
    max_input_tokens: int = 4096
    name: str = "hf"
    oom_events: int = 0
    resolved_revision: str | None = None  # exact Hub commit SHA that was loaded
    adapter: dict[str, str] | None = None  # {"path", "sha256"} of a merged LoRA adapter
    base_adapter: dict[str, str] | None = None  # merged before ``adapter`` (SQL-4)
    _gen_config: Any = field(default=None, repr=False)

    @classmethod
    def load(
        cls,
        model_id: str,
        revision: str | None = None,
        adapter: Path | None = None,
        base_adapter: Path | None = None,
        **kw: Any,
    ) -> HFGenerator:
        """Load fp16 weights onto the GPU (Colab only), pinned to an exact commit.

        A branch name (or ``None`` = ``main``) is first resolved to its commit SHA, and that SHA
        is what is loaded and recorded, so ``meta.json`` names the exact weights used.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        revision = resolve_revision(model_id, revision)
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.float16
        )
        infos: list[dict[str, str] | None] = []
        for path in (base_adapter, adapter):  # merged in this order
            infos.append(adapter_record(path) if path is not None else None)  # fails early
        for path in (base_adapter, adapter):
            if path is None:
                continue
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(path)).merge_and_unload()
            model = model.to(torch.float16)
        model = model.to("cuda")  # whole model on the T4; no accelerate/device_map needed
        model.eval()
        return cls(
            model=model,
            tokenizer=tok,
            model_id=model_id,
            resolved_revision=revision,
            base_adapter=infos[0],
            adapter=infos[1],
            **kw,
        )

    def generation_config(self) -> Any:
        if self._gen_config is None:
            from transformers import GenerationConfig

            self._gen_config = GenerationConfig(
                do_sample=False,
                num_beams=1,
                max_new_tokens=self.max_new_tokens,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self._gen_config

    def settings_record(self) -> dict[str, Any]:
        cfg = self.generation_config()
        return {
            "provider": "transformers",
            "model_id": self.model_id,
            "model_revision": self.resolved_revision,
            "adapter": self.adapter,
            **({"base_adapter": self.base_adapter} if self.base_adapter else {}),
            "dtype": str(getattr(self.model, "dtype", "float16")),
            "do_sample": cfg.do_sample,
            "num_beams": cfg.num_beams,
            "max_new_tokens": cfg.max_new_tokens,
            "repetition_penalty": cfg.repetition_penalty,
            "padding_side": getattr(self.tokenizer, "padding_side", None),
            "max_input_tokens": self.max_input_tokens,
            "latency": "per-batch wall time / batch size (amortised)",
        }

    def render(self, item: PromptItem) -> str:
        return render_prompt(self.tokenizer, item)

    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        try:
            return self._generate(batch)
        except Exception as e:
            if not _is_oom(e):
                raise
            self.oom_events += 1
            self._free()
            if len(batch) == 1:
                return [GenOutput(text=None, error=f"CUDA out of memory: {str(e)[:200]}")]
            mid = len(batch) // 2
            return self.generate(batch[:mid]) + self.generate(batch[mid:])

    def _generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        texts = [self.render(it) for it in batch]
        lengths = [len(ids) for ids in self.tokenizer(texts, add_special_tokens=False)["input_ids"]]
        keep = [i for i, n in enumerate(lengths) if n <= self.max_input_tokens]
        results: list[GenOutput | None] = [None] * len(batch)
        for i, n in enumerate(lengths):
            if n > self.max_input_tokens:
                results[i] = GenOutput(text=None, error=f"prompt of {n} tokens > max_input_tokens")
        if keep:
            for i, out in zip(keep, self._decode([texts[i] for i in keep]), strict=True):
                results[i] = out
        return [r for r in results if r is not None]

    def _decode(self, texts: list[str]) -> list[GenOutput]:
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=False, add_special_tokens=False
        )
        n_input = enc["input_ids"].shape[1]
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        start = time.monotonic()
        with _inference_mode():
            out = self.model.generate(**enc, generation_config=self.generation_config())
        per_item = (time.monotonic() - start) * 1000 / len(texts)
        decoded = self.tokenizer.batch_decode(out[:, n_input:], skip_special_tokens=True)
        return [GenOutput(text=t, latency_ms=round(per_item, 3)) for t in decoded]

    @staticmethod
    def _free() -> None:
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: S110 - best effort; the retry itself reports any real failure
            pass
