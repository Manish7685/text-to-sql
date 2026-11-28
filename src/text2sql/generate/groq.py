"""Groq free-plan baseline (SQL-2, step 5) - no SDK, standard library HTTP only.

Endpoint (official docs, checked 2026-11-26): ``POST https://api.groq.com/openai/v1/chat/completions``.
Groq's free plan needs no payment method ("To upgrade from the Free tier to the Developer
tier, you'll need to provide a valid payment method"), so free usage cannot be billed unless the
owner upgrades the organisation. The free-plan *limits* are only shown in the owner's console,
so this generator refuses to run unless they were entered in the config (``verified``).

Decoding: ``temperature=0`` (Groq converts 0 to 1e-8, i.e. effectively greedy), ``seed`` (best
effort; "Determinism is not guaranteed"), ``n=1``, ``max_completion_tokens`` = the shared limit.

Error classes (Groq docs: 429 "Too many requests", ``retry-after`` "in seconds", set on 429):

* 429 mentioning a per-day limit (RPD/TPD)   -> daily quota (stop; resume after the window)
* 429 otherwise, 5xx, 498, network errors    -> transient (backoff, honouring retry-after)
* 402, or billing/payment wording (non-429)  -> billing risk (stop immediately)
* 400/401/403/404                            -> configuration error (stop)
* 413 (request too large)                    -> this request failed

Live limit check: every response carries the account's real limits in headers
(``x-ratelimit-limit-requests`` = requests per day, ``x-ratelimit-limit-tokens`` = tokens per
minute, per Groq's rate-limit docs). If the configured daily budget or TPM is above them, the
run stops; if the provider reports zero remaining daily requests, the ledger is blocked.

The key comes only from env ``GROQ_API_KEY`` (Colab Secret; ``Settings.groq_api_key``), is
sent only in the Authorization header, and is scrubbed from any error text.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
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
from text2sql.generate.runner import GenOutput, PromptItem
from text2sql.runtime import Settings

BASE_URL = "https://api.groq.com/openai/v1"
TRANSIENT_CODES = frozenset({429, 498, 500, 502, 503, 504})
# Groq docs: "x-ratelimit-*-requests: Always refers to Requests Per Day (RPD)";
# "x-ratelimit-*-tokens: Always refers to Tokens Per Minute (TPM)".
LIVE_HEADERS = {
    "x-ratelimit-limit-requests": "rpd_limit",
    "x-ratelimit-remaining-requests": "rpd_remaining",
    "x-ratelimit-limit-tokens": "tpm_limit",
    "x-ratelimit-remaining-tokens": "tpm_remaining",
}
FATAL_CODES = frozenset({400, 401, 403, 404})

# (status, headers, body) for a POST; injectable so tests never touch the network.
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]]


def urllib_transport(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https URL
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, e.read()


def classify(status: int, headers: dict[str, str], body: bytes) -> ApiFailure:
    text = body.decode("utf-8", errors="replace")[:1000]
    retry_after = None
    if "retry-after" in headers:
        try:
            retry_after = float(headers["retry-after"])
        except ValueError:
            retry_after = None
    low = text.lower()
    if status == 402:
        return ApiFailure("billing", text, status)
    # 429 before the billing check: Groq's rate-limit messages carry an upgrade link to
    # /settings/billing, which is an upsell, not a sign of paid usage.
    if status == 429 and ("per day" in low or "(rpd)" in low or "(tpd)" in low):
        return ApiFailure("daily_quota", text, status)
    if status == 429:
        return ApiFailure("transient", text, status, retry_after=retry_after)
    if looks_like_billing(text):
        return ApiFailure("billing", text, status)
    if status in TRANSIENT_CODES:
        return ApiFailure("transient", text, status, retry_after=retry_after)
    if status in FATAL_CODES:
        return ApiFailure("fatal", text, status)
    return ApiFailure("permanent", text, status)


@dataclass
class GroqGenerator:
    """Generator for :func:`text2sql.generate.runner.run_generation` (one request per prompt)."""

    api_key: str = field(repr=False)
    model: str
    ledger: QuotaLedger
    pacer: Pacer
    temperature: float = 0.0
    max_output_tokens: int = 256
    seed: int | None = 1234
    extra: dict[str, Any] = field(default_factory=dict)  # provider params, e.g. reasoning
    max_retries: int = 4
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0
    timeout_s: float = 60.0
    transport: Transport = urllib_transport
    sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=lambda: random.Random(0))  # noqa: S311 - jitter
    name: str = "groq"
    usage: list[dict[str, Any]] = field(default_factory=list)
    live_limits: dict[str, int] = field(default_factory=dict)  # from the latest response

    def payload(self, messages: Sequence[dict[str, str]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_completion_tokens": self.max_output_tokens,
            "n": 1,
            "stream": False,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        body.update(self.extra)
        return body

    def settings_record(self) -> dict[str, Any]:
        return {
            "provider": "groq",
            "endpoint": f"{BASE_URL}/chat/completions",
            "model": self.model,
            "temperature": self.temperature,
            "temperature_note": "Groq converts temperature 0 to 1e-8",
            "max_completion_tokens": self.max_output_tokens,
            "n": 1,
            "seed": self.seed,
            "seed_note": "best effort; Groq: determinism is not guaranteed",
            "extra": self.extra,
            "max_retries": self.max_retries,
            "daily_budget": self.ledger.daily_budget,
            "daily_token_budget": self.ledger.daily_token_budget,
            "quota_window": self.ledger.window,
            "max_rpm": self.pacer.max_rpm,
            "max_tpm": self.pacer.max_tpm,
            "live_limit_check": "stop if config exceeds x-ratelimit-limit-* headers",
        }

    def _scrub(self, text: str) -> str:
        return text.replace(self.api_key, "[REDACTED]") if self.api_key else text

    def _check_live_limits(self, headers: dict[str, str]) -> None:
        live: dict[str, int] = {}
        for key, name in LIVE_HEADERS.items():
            try:
                live[name] = int(float(headers[key]))
            except (KeyError, ValueError):
                continue
        if not live:
            return
        self.live_limits = live
        rpd, tpm = live.get("rpd_limit"), live.get("tpm_limit")
        if rpd is not None and self.ledger.daily_budget > rpd:
            raise ApiFailure(
                "fatal",
                f"configured daily budget {self.ledger.daily_budget} "
                f"exceeds the account's live RPD limit {rpd}",
            )
        if tpm is not None and self.pacer.max_tpm > tpm:
            raise ApiFailure(
                "fatal",
                f"configured max_tpm {self.pacer.max_tpm} exceeds "
                f"the account's live TPM limit {tpm}",
            )
        if live.get("rpd_remaining") == 0:
            self.ledger.mark_exhausted()  # the provider's own daily count is used up

    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        return [self._one(item) for item in batch]

    def _one(self, item: PromptItem) -> GenOutput:
        body = json.dumps(self.payload(item.messages)).encode("utf-8")
        est = estimate_tokens(body.decode("utf-8")) + self.max_output_tokens
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "text2sql-eval",
        }

        def send() -> CallResult:
            try:
                status, resp_headers, raw = self.transport(
                    f"{BASE_URL}/chat/completions", headers, body, self.timeout_s
                )
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                raise ApiFailure("transient", f"network error: {e}") from None
            self._check_live_limits(resp_headers)
            if status != 200:
                raise classify(status, resp_headers, raw)
            data = json.loads(raw.decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            return CallResult(
                text=(choice.get("message") or {}).get("content"),
                finish_reason=choice.get("finish_reason"),
                prompt_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                thought_tokens=details.get("reasoning_tokens"),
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


def key_status(settings: Settings | None = None) -> str:
    s = settings or Settings()
    ok = s.groq_api_key is not None and bool(s.groq_api_key.get_secret_value())
    return "available" if ok else "missing"


def api_key(settings: Settings) -> str:
    if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value():
        raise ProviderConfigError("GROQ_API_KEY is not set (Groq key unavailable)")
    return settings.groq_api_key.get_secret_value()


def list_models(key: str) -> list[str]:
    """Model IDs visible to this key (GET /models; not a generation request)."""
    req = urllib.request.Request(  # noqa: S310 - fixed https URL
        f"{BASE_URL}/models", headers={"Authorization": f"Bearer {key}"}, method="GET"
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
    return sorted(m["id"] for m in data.get("data", []))
