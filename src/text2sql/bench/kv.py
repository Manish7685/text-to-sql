"""KV-cache experiment (P1-R21, design §8 SQL-5): the SFT model in Transformers, FP32 on the CPU,
generating the same questions with ``use_cache=True`` and ``use_cache=False``.

What the KV cache is: at every decoding step a transformer needs the attention keys and values
of all earlier tokens. With the cache, they are computed once and stored, so each new token
costs one token's forward pass. Without it, every step recomputes the whole sequence (prompt +
tokens so far), so decoding cost grows with sequence length at every step. Greedy outputs must be
identical either way (the cache changes cost, not the maths); the experiment checks that per
question and measures the latency difference. Memory for the cache is computed from the model
config (2 x layers x KV heads x head size x bytes per value, per token).

Resumable: one JSONL record per (question, mode), appended as soon as it exists; a restart skips
pairs already recorded and drops a torn final line. Modes alternate per question (cache-on
first for even positions, cache-off first for odd) so slow drift does not favour one mode.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from text2sql.bench import host
from text2sql.eval.records import append_jsonl, read_jsonl
from text2sql.generate.hf import prompt_token_ids, render_prompt
from text2sql.generate.runner import PromptItem, repair_jsonl

KV_FILE = "kv.jsonl"


class KVRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    use_cache: bool
    prompt_tokens: int
    gen_token_ids: list[int]
    text: str
    stop: Literal["eos", "max_new_tokens"]
    ttft_ms: float
    total_ms: float
    decode_tok_s: float | None
    session: str
    ac_power: bool | None
    rss_mib: float | None
    peak_rss_mib: float | None


class KVBackend(Protocol):
    eos_token_id: int

    def generate(
        self, ids: list[int], use_cache: bool, max_new_tokens: int, on_token: Callable[[], None]
    ) -> list[int]:
        """Greedy generation; calls ``on_token`` after each new token; returns the new IDs."""
        ...


class TorchKVBackend:
    """Transformers on the CPU (needs the ``sql5-cpu`` group), decoding as in the HF runs."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model, self.tokenizer = model, tokenizer
        self.eos_token_id = int(tokenizer.eos_token_id)

    @classmethod
    def load(cls, model_dir: Path, tokenizer_dir: Path, threads: int) -> TorchKVBackend:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
        model.eval()
        return cls(model, tok)

    def generate(
        self, ids: list[int], use_cache: bool, max_new_tokens: int, on_token: Callable[[], None]
    ) -> list[int]:
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        class Tick(StoppingCriteria):  # type: ignore[misc]  # once per new token; never stops
            def __call__(self, input_ids: Any, scores: Any, **_: Any) -> Any:
                on_token()
                return torch.zeros(input_ids.shape[0], dtype=torch.bool)

        cfg = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.eos_token_id,
            use_cache=use_cache,
        )
        x = torch.tensor([ids])
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                generation_config=cfg,
                stopping_criteria=StoppingCriteriaList([Tick()]),
            )
        return [int(t) for t in out[0, len(ids) :].tolist()]


def generate_once(
    backend: KVBackend,
    tokenizer: Any,
    item: PromptItem,
    *,
    use_cache: bool,
    max_new_tokens: int,
    session: str,
    clock: Callable[[], float] = time.perf_counter,
    ps: Any = None,
) -> KVRecord:
    ids = prompt_token_ids(tokenizer, render_prompt(tokenizer, item))
    ticks: list[float] = []
    start = clock()
    out = backend.generate(ids, use_cache, max_new_tokens, lambda: ticks.append(clock()))
    end = clock()
    first = ticks[0] if ticks else end
    decode_s = end - first
    mem = host.memory_mib(ps)
    return KVRecord(
        id=item.id,
        use_cache=use_cache,
        prompt_tokens=len(ids),
        gen_token_ids=out,
        text=str(tokenizer.decode(out, skip_special_tokens=True)),
        stop="eos" if out and out[-1] == backend.eos_token_id else "max_new_tokens",
        ttft_ms=round((first - start) * 1000, 3),
        total_ms=round((end - start) * 1000, 3),
        decode_tok_s=round((len(out) - 1) / decode_s, 3) if len(out) > 1 and decode_s > 0 else None,
        session=session,
        ac_power=host.on_ac_power(ps),
        rss_mib=mem["rss_mib"],
        peak_rss_mib=mem["peak_rss_mib"],
    )


def mode_order(index: int) -> tuple[bool, bool]:
    return (True, False) if index % 2 == 0 else (False, True)


def run_kv(
    items: Sequence[PromptItem],
    backend: KVBackend,
    tokenizer: Any,
    out_path: Path,
    *,
    max_new_tokens: int,
    limit: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
    ps: Any = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Generate every missing (question, mode) pair; ``limit`` caps pairs in this call."""
    repair_jsonl(out_path, KVRecord)
    done = {(r.id, r.use_cache) for r in read_jsonl(out_path, KVRecord)}
    session = datetime.now(UTC).isoformat(timespec="seconds")
    attempted = 0
    for index, item in enumerate(items):
        for use_cache in mode_order(index):
            if (item.id, use_cache) in done:
                continue
            if limit is not None and attempted >= limit:
                return {"attempted": attempted, "already_done": len(done)}
            rec = generate_once(
                backend,
                tokenizer,
                item,
                use_cache=use_cache,
                max_new_tokens=max_new_tokens,
                session=session,
                clock=clock,
                ps=ps,
            )
            append_jsonl(out_path, rec)
            attempted += 1
            if progress is not None:
                progress(f"{item.id} cache={'on' if use_cache else 'off'} {rec.total_ms:.0f} ms")
    return {"attempted": attempted, "already_done": len(done)}


def is_complete(path: Path, ids: Sequence[str]) -> bool:
    done = {(r.id, r.use_cache) for r in read_jsonl(path, KVRecord)}
    return all((i, m) in done for i in ids for m in (True, False))


def kv_bytes_per_token(model_config: dict[str, Any], bytes_per_value: int = 4) -> int:
    """K and V for every layer and KV head: 2 x layers x kv_heads x head_dim x bytes."""
    heads = int(model_config["num_attention_heads"])
    head_dim = int(model_config.get("head_dim") or int(model_config["hidden_size"]) // heads)
    kv_heads = int(model_config.get("num_key_value_heads") or heads)
    return 2 * int(model_config["num_hidden_layers"]) * kv_heads * head_dim * bytes_per_value


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def summarize_kv(
    records: Sequence[KVRecord], ids: Sequence[str], model_config: dict[str, Any]
) -> dict[str, Any]:
    """Per-mode medians, paired slowdown without the cache, and the identical-output check."""
    by = {(r.id, r.use_cache): r for r in records}
    pairs = [(by[(i, True)], by[(i, False)]) for i in ids if (i, True) in by and (i, False) in by]
    modes: dict[str, Any] = {}
    for name, flag in (("cache_on", True), ("cache_off", False)):
        rs = [r for r in records if r.use_cache is flag]
        modes[name] = {
            "n": len(rs),
            "median_total_ms": _median([r.total_ms for r in rs]),
            "median_ttft_ms": _median([r.ttft_ms for r in rs]),
            "median_decode_tok_s": _median([r.decode_tok_s for r in rs if r.decode_tok_s]),
            "mean_gen_tokens": round(statistics.fmean(len(r.gen_token_ids) for r in rs), 2)
            if rs
            else None,
        }
    ratios = [off.total_ms / on.total_ms for on, off in pairs if on.total_ms > 0]
    differing = [on.id for on, off in pairs if on.gen_token_ids != off.gen_token_ids]
    per_token = kv_bytes_per_token(model_config)
    lengths = [r.prompt_tokens + len(r.gen_token_ids) for r, _ in pairs]
    median_len = statistics.median(lengths) if lengths else 0
    return {
        "n_questions": len(ids),
        "n_pairs": len(pairs),
        "modes": modes,
        "slowdown_without_cache": {
            "median": _median(ratios),
            "min": round(min(ratios), 3) if ratios else None,
            "max": round(max(ratios), 3) if ratios else None,
        },
        "identical_outputs": len(pairs) - len(differing),
        "differing_ids": differing,
        "kv_cache_bytes_per_token_fp32": per_token,
        "median_sequence_tokens": median_len,
        "kv_cache_mib_at_median_length": round(per_token * median_len / host.MIB, 1),
        # Process-lifetime peak (weights dominate): it cannot separate the modes, and the cache
        # itself is far smaller than measurement noise, so the cache size above is computed.
        "process_peak_rss_mib": max((r.peak_rss_mib or 0 for r in records), default=None),
        "ac_power_all": all(r.ac_power is not False for r in records),
        "sessions": sorted({r.session for r in records}),
    }
