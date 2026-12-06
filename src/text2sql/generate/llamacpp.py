"""llama.cpp generation from a GGUF file on the CPU (SQL-5), for the existing resumable runner.

Parity with the Colab Hugging Face runs (:class:`text2sql.generate.hf.HFGenerator`):

* **Prompt.** The same Hugging Face tokenizer renders the chat template
  (:func:`render_prompt`) and encodes it (:func:`prompt_token_ids`); those token IDs are given
  to llama.cpp. The GGUF's own tokenizer is never used for input. As a check, it re-tokenizes the
  same text and the result is recorded per question (``gguf_tokenizer_match``).
* **Decoding.** Greedy (temperature 0 adds only llama.cpp's greedy sampler), repetition penalty
  1.0, at most ``max_new_tokens`` tokens, stopping only on the tokenizer's EOS token, as
  ``HFGenerator.generation_config`` does. Other special tokens (``<|endoftext|>``) do not stop
  generation in either engine; they are counted per question.
* **Output.** The generated IDs are decoded by the Hugging Face tokenizer with
  ``skip_special_tokens=True``, as ``batch_decode`` does in the HF runs.
* **No cache reuse between questions.** ``llm.reset()`` before every question, so llama.cpp's
  prefix matching never reuses the previous prompt's KV cache (it would shorten TTFT).

Differences that remain and are reported, not hidden: llama.cpp kernels and (for Q8_0/Q4_K_M)
quantized weights give different logits from PyTorch fp16 on a T4, and the HF runs were batched
(8, left padding) while llama.cpp runs one prompt at a time.

Timing per question (``Prediction.timing``): time to first token (prompt evaluation plus the
first token), decode speed over the remaining tokens, prompt speed, and process memory.
``gen_latency_ms`` is the full wall time of the question (not amortised over a batch).
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from text2sql.bench import host
from text2sql.config import LlamaCppEngine
from text2sql.generate.hf import prompt_token_ids, render_prompt
from text2sql.generate.runner import GenOutput, PromptItem


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    """SHA-256 of a file, read in 4 MiB chunks (constant memory for multi-GB GGUF files)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class LlamaCppGenerator:
    """Generator for :func:`text2sql.generate.runner.run_generation` (one prompt at a time)."""

    llm: Any  # llama_cpp.Llama (or a test fake)
    tokenizer: Any  # transformers tokenizer (or a test fake)
    max_new_tokens: int = 256
    max_input_tokens: int = 4096
    name: str = "llamacpp"
    info: dict[str, Any] = field(default_factory=dict)  # engine/file facts for meta.json
    host: dict[str, Any] = field(default_factory=dict)  # hardware for meta.json
    session_info: dict[str, Any] = field(default_factory=dict)  # this process (resumes differ)
    ps: Any = None  # psutil module (tests pass a fake)
    clock: Callable[[], float] = time.perf_counter

    @property
    def stop_ids(self) -> frozenset[int]:
        return frozenset({int(self.tokenizer.eos_token_id)})

    @classmethod
    def load(
        cls,
        engine: LlamaCppEngine,
        out_root: Path,
        *,
        max_new_tokens: int,
        seed: int,
        llama_cls: Any = None,
        tokenizer_loader: Callable[[Path], Any] | None = None,
        ps: Any = None,
        system_info: Callable[[], str] | None = None,
    ) -> LlamaCppGenerator:
        """Check the gates, verify the GGUF hash, then load the tokenizer and the model."""
        if engine.n_ctx < engine.max_input_tokens + max_new_tokens:
            raise ValueError(
                f"n_ctx {engine.n_ctx} < max_input_tokens {engine.max_input_tokens} "
                f"+ max_new_tokens {max_new_tokens}"
            )
        if engine.gguf_sha256 is None:
            raise ValueError(f"{engine.gguf}: no SHA-256 (build the GGUF manifest first)")
        what = f"llama.cpp {engine.source}-{engine.quant}"
        if engine.require_ac_power:
            host.require_ac_power(what, ps)
        host.require_free_ram(engine.min_free_gib, what, ps)
        path = out_root / engine.gguf
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != engine.gguf_sha256:
            raise ValueError(f"{path.name}: SHA-256 {actual} != expected {engine.gguf_sha256}")
        if tokenizer_loader is None:
            from transformers import AutoTokenizer

            def tokenizer_loader(p: Path) -> Any:
                return AutoTokenizer.from_pretrained(str(p))

        tok = tokenizer_loader(out_root / engine.tokenizer)
        if llama_cls is None or system_info is None:
            import llama_cpp

            llama_cls = llama_cls or llama_cpp.Llama
            system_info = system_info or (lambda: llama_cpp.llama_print_system_info().decode())
        start = time.perf_counter()
        llm = llama_cls(
            model_path=str(path),
            n_gpu_layers=0,
            n_ctx=engine.n_ctx,
            n_batch=engine.n_batch,
            n_threads=engine.n_threads,
            n_threads_batch=engine.n_threads,
            seed=seed,
            use_mmap=True,
            verbose=False,
        )
        load_s = round(time.perf_counter() - start, 3)
        n_vocab = int(llm.n_vocab())
        if n_vocab < len(tok):
            raise ValueError(f"GGUF vocabulary {n_vocab} < tokenizer vocabulary {len(tok)}")
        gen = cls(
            llm=llm,
            tokenizer=tok,
            max_new_tokens=max_new_tokens,
            max_input_tokens=engine.max_input_tokens,
            ps=ps,
        )
        gen.info = {
            "gguf": engine.gguf,
            "gguf_sha256": actual,
            "gguf_bytes": path.stat().st_size,
            "source": engine.source,
            "quant": engine.quant,
            "n_vocab": n_vocab,
            "tokenizer_dir": engine.tokenizer,
        }
        gen.host = host.host_info(ps, llama_system_info=system_info())
        gen.session_info = {
            "session": datetime.now(UTC).isoformat(timespec="seconds"),
            "load_seconds": load_s,
            "ac_power": host.on_ac_power(ps),
            "ram_free_gib_before_load": gen.host["ram_free_gib_at_start"],
            **host.memory_mib(ps),
        }
        return gen

    def settings_record(self, engine: LlamaCppEngine) -> dict[str, Any]:
        return {
            "provider": "llama.cpp",
            "model_id": engine.model_id,
            "model_revision": engine.revision,
            **self.info,
            "do_sample": False,
            "temperature": 0.0,
            "repeat_penalty": 1.0,
            "max_new_tokens": self.max_new_tokens,
            "max_input_tokens": self.max_input_tokens,
            "stop_token_ids": sorted(self.stop_ids),
            "n_ctx": engine.n_ctx,
            "n_threads": engine.n_threads,
            "n_batch": engine.n_batch,
            "batch_size": 1,
            "prompt_tokens": "Hugging Face tokenizer IDs (chat template), passed to llama.cpp",
            "latency": "wall time per question (one prompt at a time, not amortised)",
            "load": self.session_info,
        }

    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        return [self._one(item) for item in batch]

    def _one(self, item: PromptItem) -> GenOutput:
        text = render_prompt(self.tokenizer, item)
        ids = prompt_token_ids(self.tokenizer, text)
        if len(ids) > self.max_input_tokens:
            return GenOutput(text=None, error=f"prompt of {len(ids)} tokens > max_input_tokens")
        gguf_ids = list(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))
        self.llm.reset()  # no KV-cache reuse from the previous question
        stop_ids = self.stop_ids
        out: list[int] = []
        stop = "max_new_tokens"
        start = self.clock()
        first: float | None = None
        for token in self.llm.generate(
            ids, top_k=1, top_p=1.0, min_p=0.0, temp=0.0, repeat_penalty=1.0, reset=False
        ):
            if first is None:
                first = self.clock()
            out.append(int(token))
            if token in stop_ids:
                stop = "eos"
                break
            if len(out) >= self.max_new_tokens:
                break
        end = self.clock()
        decoded = str(self.tokenizer.decode(out, skip_special_tokens=True))
        ttft = (first if first is not None else end) - start
        decode_s = end - (first if first is not None else end)
        special = set(getattr(self.tokenizer, "all_special_ids", [])) - stop_ids
        timing: dict[str, Any] = {
            "prompt_tokens": len(ids),
            "gen_tokens": len(out),
            "stop": stop,
            "ttft_ms": round(ttft * 1000, 3),
            "total_ms": round((end - start) * 1000, 3),
            "prompt_tok_s": round(len(ids) / ttft, 3) if ttft > 0 else None,
            "decode_tok_s": round((len(out) - 1) / decode_s, 3)
            if len(out) > 1 and decode_s > 0
            else None,
            "other_special_tokens": sum(1 for t in out if t in special),
            "gguf_tokenizer_match": gguf_ids == ids,
            "session": self.session_info.get("session"),
            "ac_power": host.on_ac_power(self.ps),
            **host.memory_mib(self.ps),
        }
        return GenOutput(text=decoded, latency_ms=timing["total_ms"], timing=timing)
