"""The quota-aware request loop shared by every free API baseline (SQL-2). Spending limit: zero.

For each prompt :func:`quota_aware_call`:

1. refuses to send if a daily budget (requests or tokens) would be exceeded ->
   :class:`QuotaExhausted` (the run stops cleanly and resumes later without duplicates);
2. waits for the per-minute pacer, then records the attempt in the persistent ledger *before*
   sending (a crash after sending still counts the request);
3. classifies failures (adapters raise :class:`ApiFailure`):

   * ``billing``      - any sign that paid usage could occur -> :class:`BillingRisk`, stop at once;
   * ``daily_quota``  - the provider's daily quota is used up -> ledger blocked, QuotaExhausted;
   * ``fatal``        - bad key / model / request; would repeat for every example -> stop;
   * ``transient``    - 429 per-minute, 5xx, network -> exponential backoff with jitter, honouring
     the provider's retry-after, at most ``max_retries`` times (each retry is counted);
   * ``permanent``    - this one request cannot succeed (e.g. too long) -> recorded as failed.

Error text is scrubbed of the API key before it is recorded anywhere.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from text2sql.generate.quota import Pacer, QuotaLedger
from text2sql.generate.runner import FatalGenerationError, GenOutput, QuotaExhausted

FailureKind = Literal["billing", "daily_quota", "fatal", "transient", "permanent"]
BILLING_MARKERS = (
    "billing",
    "payment",
    "credit card",
    "insufficient_quota",
    "insufficient quota",
    "spend limit",
    "spending limit",
    "upgrade your plan",
    "prepay",
    "purchase credits",
    "paid tier",
    "out of credits",
)


class ProviderConfigError(FatalGenerationError):
    """A request failed in a way that would fail for every example (bad key, model, request)."""


class BillingRisk(FatalGenerationError):
    """The provider indicated billing, payment or paid usage. Generation stops immediately."""


class ApiFailure(Exception):
    """A classified provider error raised by an adapter's ``send``."""

    def __init__(
        self,
        kind: FailureKind,
        message: str,
        code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind, self.message, self.code, self.retry_after = kind, message, code, retry_after


def looks_like_billing(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in BILLING_MARKERS)


@dataclass(frozen=True)
class CallResult:
    text: str | None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    thought_tokens: int | None = None

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None:
            return None
        return self.prompt_tokens + (self.output_tokens or 0) + (self.thought_tokens or 0)


@dataclass
class Retry:
    max_retries: int = 4
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0


def quota_aware_call(
    item_id: str,
    send: Callable[[], CallResult],
    *,
    ledger: QuotaLedger,
    pacer: Pacer,
    est_tokens: int,
    retry: Retry,
    sleep: Callable[[float], None],
    rng: random.Random,
    scrub: Callable[[str], str],
    usage: list[dict[str, Any]],
) -> GenOutput:
    attempts = 0
    while True:
        why = ledger.check(est_tokens)
        if why is not None:
            raise QuotaExhausted(why)
        pacer.wait(est_tokens)
        attempts += 1
        ledger.record(tokens=est_tokens)
        # Latency = the provider call only (not our pacing waits or retry backoff), so it
        # measures the model/API, comparable with the local models' generation time.
        start = time.monotonic()
        try:
            result = send()
        except ApiFailure as f:
            msg = scrub(f"{f.code}: {f.message}"[:500])
            if f.kind == "billing":
                raise BillingRisk(f"stopped: possible paid usage ({msg})") from None
            if f.kind == "daily_quota":
                ledger.mark_exhausted()
                raise QuotaExhausted(f"provider daily quota exhausted: {msg}") from None
            if f.kind == "fatal":
                raise ProviderConfigError(msg) from None
            if f.kind == "transient" and attempts <= retry.max_retries:
                backoff = min(retry.max_delay_s, retry.base_delay_s * 2 ** (attempts - 1))
                sleep((f.retry_after or 0.0) + backoff * (0.5 + rng.random() / 2))
                continue
            latency = round((time.monotonic() - start) * 1000, 3)
            return GenOutput(text=None, latency_ms=latency, attempts=attempts, error=msg)
        latency = round((time.monotonic() - start) * 1000, 3)
        if result.total_tokens:
            ledger.adjust_last(result.total_tokens)
        usage.append(
            {
                "id": item_id,
                "prompt_tokens": result.prompt_tokens,
                "output_tokens": result.output_tokens,
                "thought_tokens": result.thought_tokens,
                "finish_reason": result.finish_reason,
                "attempts": attempts,
            }
        )
        if not result.text:
            why_empty = f"empty response (finish_reason={result.finish_reason or 'unknown'})"
            return GenOutput(text=None, latency_ms=latency, attempts=attempts, error=why_empty)
        truncated = (result.finish_reason or "").upper()
        error = (
            f"finish_reason={result.finish_reason}"
            if ("MAX_TOKENS" in truncated or truncated == "LENGTH")
            else None
        )
        return GenOutput(text=result.text, latency_ms=latency, attempts=attempts, error=error)
