"""Gemini few-shot reference baseline via the ``google-genai`` SDK (SQL-2, decision C).

Free tier only; the quota loop is :func:`text2sql.generate.api_base.quota_aware_call`
(Pacific-day ledger, budget <= 20 requests/day, < 15 RPM, retries counted, daily-quota stop,
billing-risk stop). SDK errors are classified here:

* 429 whose quota violation is per day (``...PerDay...``)  -> daily quota (stop, resume tomorrow)
* 429 per minute, 500/502/503/504                          -> transient (backoff, retryDelay)
* billing / payment wording in a non-429 error             -> billing risk (stop immediately)
* 400/401/403/404                                          -> configuration error (stop)
* anything else                                            -> this request failed

The API key comes only from ``Settings.gemini_api_key`` (env ``T2S_GEMINI_API_KEY``). It is
passed straight to the SDK client, kept on this object only to scrub error text, and never
logged or written.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from text2sql.generate.api_base import (
    ApiFailure,
    CallResult,
    ProviderConfigError,
    Retry,
    looks_like_billing,
    quota_aware_call,
)
from text2sql.generate.quota import Pacer, QuotaLedger, estimate_tokens
from text2sql.generate.runner import GenOutput, PromptItem, QuotaExhausted
from text2sql.prompting import Message
from text2sql.runtime import Settings

TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})
FATAL_CODES = frozenset({400, 401, 403, 404})


class GeminiConfigError(ProviderConfigError):
    """Gemini key, model or request configuration error (stops the run)."""


def key_status(settings: Settings | None = None) -> str:
    """'available' or 'missing' - never the key itself."""
    return "available" if (settings or Settings()).gemini_available else "missing"


def to_gemini(messages: Sequence[Message]) -> tuple[str | None, list[dict[str, Any]]]:
    """Split chat messages into (system instruction, contents) in Gemini's format."""
    system = None
    contents: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        else:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
    return system, contents


def _error_code(e: BaseException) -> int | None:
    code = getattr(e, "code", None)
    return int(code) if isinstance(code, int) else None


def _details_text(e: BaseException) -> str:
    details = getattr(e, "details", None)
    try:
        return json.dumps(details, default=str)
    except (TypeError, ValueError):
        return str(details)


def provider_quota_value(e: BaseException) -> int | None:
    """The limit the provider says was hit (``QuotaFailure`` ``quotaValue``, e.g. ``"20"``)."""
    m = re.search(r'"quotaValue":\s*"?(\d+)', _details_text(e))
    return int(m.group(1)) if m else None


def is_daily_quota(e: BaseException) -> bool:
    """A 429 whose quota violation is per day (e.g. ``GenerateRequestsPerDay...``)."""
    return _error_code(e) == 429 and "PerDay" in (_details_text(e) + str(e))


def retry_delay_s(e: BaseException) -> float | None:
    """The server's suggested delay (``RetryInfo.retryDelay``, e.g. ``"33s"``), if any."""
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', _details_text(e))
    return float(m.group(1)) if m else None


def classify(e: BaseException) -> ApiFailure:
    code = _error_code(e)
    text = f"{type(e).__name__}: {e} {_details_text(e)}"
    # 429 first: Gemini's quota message itself says "check your plan and billing details",
    # which is a rate limit, not a sign of paid usage.
    if is_daily_quota(e):
        limit = provider_quota_value(e)
        note = f"provider daily limit (quotaValue) = {limit}; " if limit is not None else ""
        return ApiFailure("daily_quota", note + text, code)
    if code == 429:
        return ApiFailure("transient", text, code, retry_after=retry_delay_s(e))
    if looks_like_billing(text):
        return ApiFailure("billing", text, code)
    if code in TRANSIENT_CODES:
        return ApiFailure("transient", text, code, retry_after=retry_delay_s(e))
    if code in FATAL_CODES:
        return ApiFailure("fatal", text, code)
    return ApiFailure("permanent", text, code)


@dataclass
class GeminiGenerator:
    """Generator for :func:`text2sql.generate.runner.run_generation` (one request per prompt)."""

    client: Any  # a google.genai.Client, or a fake with .models.generate_content in tests
    model: str
    ledger: QuotaLedger
    pacer: Pacer
    temperature: float = 0.0
    max_output_tokens: int = 256
    seed: int | None = 1234
    thinking: dict[str, Any] | None = None  # e.g. {"thinking_level": "MINIMAL"}; None = default
    max_retries: int = 4
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0
    sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=lambda: random.Random(0))  # noqa: S311 - jitter
    secret: str | None = field(default=None, repr=False)  # only to scrub error text
    name: str = "gemini"
    usage: list[dict[str, Any]] = field(default_factory=list)  # token usage per call, no content

    def config(self, system: str | None) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "system_instruction": system,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "candidate_count": 1,
        }
        if self.seed is not None:
            cfg["seed"] = self.seed
        if self.thinking is not None:
            cfg["thinking_config"] = dict(self.thinking)
        return cfg

    def settings_record(self) -> dict[str, Any]:
        """Generation settings for ``meta.json`` (no secrets)."""
        return {
            "provider": "google-genai",
            "model": self.model,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "candidate_count": 1,
            "seed": self.seed,
            "thinking": self.thinking,
            "max_retries": self.max_retries,
            "daily_budget": self.ledger.daily_budget,
            "quota_window": self.ledger.window,
            "max_rpm": self.pacer.max_rpm,
            "max_tpm": self.pacer.max_tpm,
        }

    def _scrub(self, text: str) -> str:
        return text.replace(self.secret, "[REDACTED]") if self.secret else text

    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        return [self._one(item) for item in batch]

    def _one(self, item: PromptItem) -> GenOutput:
        system, contents = to_gemini(item.messages)
        est = estimate_tokens((system or "") + json.dumps(contents)) + self.max_output_tokens

        def send() -> CallResult:
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=contents, config=self.config(system)
                )
            except Exception as e:
                raise classify(e) from None
            candidates = getattr(resp, "candidates", None) or []
            finish = str(getattr(candidates[0], "finish_reason", "")) if candidates else ""
            meta = getattr(resp, "usage_metadata", None)
            return CallResult(
                text=getattr(resp, "text", None),
                finish_reason=finish or None,
                prompt_tokens=getattr(meta, "prompt_token_count", None),
                output_tokens=getattr(meta, "candidates_token_count", None),
                thought_tokens=getattr(meta, "thoughts_token_count", None),
            )

        return quota_aware_call(
            item.id,
            send,
            ledger=self.ledger,
            pacer=self.pacer,
            est_tokens=est,
            retry=Retry(self.max_retries, self.base_delay_s, self.max_delay_s),
            sleep=self.sleep,
            rng=self.rng,
            scrub=self._scrub,
            usage=self.usage,
        )


@dataclass
class GeminiPoolGenerator:
    """Uses several Gemini models in turn (owner decision 2026-11-28).

    Each prompt goes to the first member that still has quota today (its own persistent ledger,
    shared with any single-model run of the same model). When a member's budget is used or the
    API reports its daily quota exhausted, the next member answers. When every member is
    exhausted the run stops cleanly and resumes on the next quota day. The answering model is
    recorded on every output, so the result is reported as a mixed-model pool.
    """

    members: list[GeminiGenerator]
    name: str = "gemini_pool"

    @property
    def usage(self) -> list[dict[str, Any]]:
        return [u | {"model": m.model} for m in self.members for u in m.usage]

    def settings_record(self) -> dict[str, Any]:
        return {
            "provider": "google-genai",
            "pool": [m.settings_record() for m in self.members],
            "rotation": "first member with quota left answers; recorded per prediction",
            "label": "MIXED-MODEL pool (not a single-model result)",
        }

    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        return [self._one(item) for item in batch]

    def _one(self, item: PromptItem) -> GenOutput:
        for member in self.members:
            if member.ledger.remaining_today <= 0:
                continue
            try:
                out = member._one(item)
            except QuotaExhausted:
                continue  # this model is done for today; try the next one
            return replace(out, model=member.model)
        raise QuotaExhausted("every model in the Gemini pool has used its daily quota")


def make_client(settings: Settings) -> tuple[Any, str]:
    """Build the real SDK client from the env key. Returns (client, key for scrubbing only)."""
    if not settings.gemini_available or settings.gemini_api_key is None:
        raise GeminiConfigError("T2S_GEMINI_API_KEY is not set (Gemini key unavailable)")
    from google import genai  # Colab-only dependency (notebooks/requirements-sql2.txt)

    key = settings.gemini_api_key.get_secret_value()
    return genai.Client(api_key=key), key


def verify_model(client: Any, model: str) -> dict[str, Any]:
    """Check the configured model exists for this key (a metadata call, not a generation)."""
    info = client.models.get(model=model)
    return {
        "name": getattr(info, "name", None),
        "display_name": getattr(info, "display_name", None),
        "input_token_limit": getattr(info, "input_token_limit", None),
        "output_token_limit": getattr(info, "output_token_limit", None),
    }
