"""Zero-spend safeguards: ledger windows and token budgets, the shared quota loop, Groq client,
billing-risk stops, verified-limit validation and the locked Groq baseline. No network."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from text2sql.config import GeminiEngine, GroqEngine, ProviderLimits
from text2sql.generate import gemini, groq
from text2sql.generate.api_base import (
    ApiFailure,
    BillingRisk,
    CallResult,
    ProviderConfigError,
    Retry,
    quota_aware_call,
)
from text2sql.generate.quota import Pacer, QuotaLedger
from text2sql.generate.runner import (
    FatalGenerationError,
    GenOutput,
    PromptItem,
    QuotaExhausted,
    run_generation,
)
from text2sql.runtime import Settings

KEY = "gsk_FAKE_test_key_0123456789"
T0 = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self, t: datetime = T0) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


class Mono:
    def __init__(self) -> None:
        self.t, self.slept = 0.0, []  # type: float, list[float]

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


# ----------------------------------------------------------------------------- ledger
def test_rolling_window_and_token_budget(tmp_path: Path) -> None:
    clock = Clock()
    led = QuotaLedger(
        tmp_path / "q.json", 3, daily_token_budget=1000, window="rolling_24h", clock=clock
    )
    led.record(400)
    led.adjust_last(450)  # provider-reported usage replaces the estimate
    assert led.tokens_today == 450 and led.check(500) is None
    assert "token budget" in (led.check(600) or "")
    clock.t = T0 + timedelta(hours=23)
    led.record(10)
    led.record(10)
    assert "request budget" in (led.check(1) or "")
    clock.t = T0 + timedelta(hours=24, minutes=1)  # first request left the rolling window
    assert led.used_today == 2 and led.check(1) is None
    led.mark_exhausted()
    again = QuotaLedger(
        tmp_path / "q.json", 3, daily_token_budget=1000, window="rolling_24h", clock=clock
    )
    assert again.exhausted and again.remaining_today == 0 and "exhausted" in (again.check(1) or "")
    clock.t += timedelta(hours=24, seconds=1)
    assert not again.exhausted


def test_old_events_are_pruned(tmp_path: Path) -> None:
    clock = Clock()
    led = QuotaLedger(tmp_path / "q.json", 50, clock=clock)
    led.record(1)
    clock.t = T0 + timedelta(days=9)
    led.record(1)
    assert len(json.loads((tmp_path / "q.json").read_text(encoding="utf-8"))["events"]) == 1


# ----------------------------------------------------------------------------- quota loop
def _call(
    tmp_path: Path,
    outcomes: list[Any],
    budget: int = 20,
    tokens: int | None = None,
    max_retries: int = 3,
) -> tuple[GenOutput, QuotaLedger, Mono, list[dict[str, Any]]]:
    led = QuotaLedger(tmp_path / "q.json", budget, daily_token_budget=tokens, clock=Clock())
    mono = Mono()
    script = list(outcomes)
    usage: list[dict[str, Any]] = []

    def send() -> CallResult:
        nxt = script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt  # type: ignore[no-any-return]

    out = quota_aware_call(
        "dev-0000",
        send,
        ledger=led,
        pacer=Pacer(10, 100_000, clock=mono, sleep=mono.sleep),
        est_tokens=500,
        retry=Retry(max_retries, 1.0, 30.0),
        sleep=mono.sleep,
        rng=random.Random(0),  # noqa: S311 - test jitter, not cryptography
        scrub=lambda t: t.replace(KEY, "[REDACTED]"),
        usage=usage,
    )
    return out, led, mono, usage


def test_success_adjusts_tokens_and_logs_usage(tmp_path: Path) -> None:
    out, led, _, usage = _call(tmp_path, [CallResult("```sql\nSELECT 1\n```", "stop", 300, 20)])
    assert out.text and out.attempts == 1 and led.tokens_today == 320
    assert usage[0]["prompt_tokens"] == 300 and usage[0]["finish_reason"] == "stop"


def test_transient_retry_honours_retry_after_and_counts_quota(tmp_path: Path) -> None:
    out, led, mono, _ = _call(
        tmp_path,
        [
            ApiFailure("transient", "slow", 429, retry_after=7.0),
            CallResult("```sql\nSELECT 1\n```"),
        ],
    )
    assert out.text and out.attempts == 2 and led.used_today == 2
    assert any(s >= 7.0 for s in mono.slept)


def test_retries_are_limited(tmp_path: Path) -> None:
    out, led, _, _ = _call(tmp_path, [ApiFailure("transient", "x", 503)] * 3, max_retries=2)
    assert out.text is None and out.attempts == 3 and led.used_today == 3


@pytest.mark.parametrize(
    ("failure", "exc"),
    [
        (ApiFailure("billing", f"payment required for {KEY}", 402), BillingRisk),
        (ApiFailure("fatal", "model not found", 404), ProviderConfigError),
        (ApiFailure("daily_quota", "RPD reached", 429), QuotaExhausted),
    ],
)
def test_stopping_failures(tmp_path: Path, failure: ApiFailure, exc: type[Exception]) -> None:
    with pytest.raises(exc) as e:
        _call(tmp_path, [failure])
    assert KEY not in str(e.value)


def test_daily_quota_blocks_ledger_and_budgets_stop_before_sending(tmp_path: Path) -> None:
    with pytest.raises(QuotaExhausted):
        _call(tmp_path, [ApiFailure("daily_quota", "x", 429)])
    led = QuotaLedger(tmp_path / "q.json", 20, clock=Clock())
    assert led.exhausted
    with pytest.raises(QuotaExhausted, match="token budget"):
        _call(tmp_path / "b", [CallResult("never sent")], tokens=100)
    with pytest.raises(QuotaExhausted, match="request budget"):
        _call(tmp_path / "c", [CallResult("never sent")], budget=0)


def test_permanent_empty_and_truncated(tmp_path: Path) -> None:
    out, _, _, _ = _call(tmp_path, [ApiFailure("permanent", "too long", 413)])
    assert out.text is None and out.attempts == 1 and "413" in (out.error or "")
    empty, _, _, _ = _call(tmp_path / "b", [CallResult(None, "stop")])
    assert empty.text is None and "empty response" in (empty.error or "")
    cut, _, _, _ = _call(tmp_path / "c", [CallResult("```sql\nSELECT", "length")])
    assert cut.text and "length" in (cut.error or "")


def test_runner_stops_on_fatal_errors_without_recording(tmp_path: Path) -> None:
    class Fatal:
        name = "fatal"

        def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
            raise BillingRisk("stopped: possible paid usage")

    items = [PromptItem(f"dev-{i}", []) for i in range(3)]
    with pytest.raises(FatalGenerationError):
        run_generation(items, Fatal(), tmp_path / "p.jsonl")
    assert not (tmp_path / "p.jsonl").exists() or (tmp_path / "p.jsonl").read_text() == ""


# ----------------------------------------------------------------------------- Gemini classify
class SdkError(Exception):
    def __init__(self, code: int, msg: str, details: Any = None) -> None:
        super().__init__(msg)
        self.code, self.details = code, details


def test_gemini_rate_limit_wording_is_not_mistaken_for_billing() -> None:
    msg = "You exceeded your current quota, please check your plan and billing details."
    per_min = SdkError(
        429,
        msg,
        {
            "error": {
                "details": [
                    {
                        "violations": [
                            {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}
                        ]
                    }
                ]
            }
        },
    )
    per_day = SdkError(
        429,
        msg,
        {
            "error": {
                "details": [
                    {
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ]
                    }
                ]
            }
        },
    )
    assert gemini.classify(per_min).kind == "transient"
    assert gemini.classify(per_day).kind == "daily_quota"
    assert gemini.classify(SdkError(403, "Billing account required")).kind == "billing"
    assert gemini.classify(SdkError(404, "not found")).kind == "fatal"
    assert gemini.classify(SdkError(500, "internal")).kind == "transient"
    assert gemini.classify(ValueError("odd")).kind == "permanent"


# ----------------------------------------------------------------------------- Groq
class FakeTransport:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def __call__(
        self, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        self.requests.append({"url": url, "headers": headers, "body": json.loads(body)})
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt  # type: ignore[no-any-return]


def _ok(
    text: str = "```sql\nSELECT 1\n```", reasoning: int | None = None
) -> tuple[int, dict[str, str], bytes]:
    usage: dict[str, Any] = {"prompt_tokens": 800, "completion_tokens": 12}
    if reasoning is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": usage}
    return 200, {}, json.dumps(body).encode()


def _err(
    status: int, message: str, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, str], bytes]:
    return status, headers or {}, json.dumps({"error": {"message": message}}).encode()


def _groq(
    tmp_path: Path, responses: list[Any], **kw: Any
) -> tuple[groq.GroqGenerator, FakeTransport, Mono]:
    t, mono = FakeTransport(responses), Mono()
    gen = groq.GroqGenerator(
        api_key=KEY,
        model="qwen/qwen3.8-27b",
        ledger=QuotaLedger(
            tmp_path / "groq.json",
            50,
            daily_token_budget=100_000,
            window="rolling_24h",
            clock=Clock(),
        ),
        pacer=Pacer(6, 5000, clock=mono, sleep=mono.sleep),
        transport=t,
        sleep=mono.sleep,
        **kw,
    )
    return gen, t, mono


ITEM = PromptItem(
    "dev-0001", [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
)


def test_groq_request_shape_and_success(tmp_path: Path) -> None:
    gen, t, _ = _groq(tmp_path, [_ok(reasoning=5)], extra={"reasoning_effort": "low"})
    [out] = gen.generate([ITEM])
    req = t.requests[0]
    assert req["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert req["body"]["temperature"] == 0.0 and req["body"]["max_completion_tokens"] == 256
    assert req["body"]["seed"] == 1234 and req["body"]["n"] == 1 and not req["body"]["stream"]
    assert req["body"]["reasoning_effort"] == "low" and req["body"]["messages"] == ITEM.messages
    assert req["headers"]["Authorization"] == f"Bearer {KEY}"
    assert out.text and gen.usage[0]["thought_tokens"] == 5 and gen.ledger.tokens_today == 817
    rec = gen.settings_record()
    assert KEY not in json.dumps(rec) and rec["quota_window"] == "rolling_24h"
    assert KEY not in repr(gen)


def test_groq_rate_limits_daily_quota_and_upsell_text(tmp_path: Path) -> None:
    upsell = (
        "Rate limit reached for model on tokens per minute (TPM): Limit 6000. "
        "Need more tokens? Upgrade at https://console.groq.com/settings/billing"
    )
    gen, _, mono = _groq(tmp_path, [_err(429, upsell, {"retry-after": "9"}), _ok()])
    [out] = gen.generate([ITEM])
    assert out.text and out.attempts == 2 and any(s >= 9 for s in mono.slept)
    daily = "Rate limit reached on requests per day (RPD): Limit 1000, Used 1000"
    gen2, _, _ = _groq(tmp_path / "b", [_err(429, daily)])
    with pytest.raises(QuotaExhausted):
        gen2.generate([ITEM])
    assert gen2.ledger.exhausted


@pytest.mark.parametrize(
    ("resp", "exc"),
    [
        (_err(402, "Payment required"), BillingRisk),
        (_err(400, "Your organization has exceeded its spend limit"), BillingRisk),
        (_err(401, f"Invalid API Key {KEY}"), ProviderConfigError),
        (_err(404, "model not found"), ProviderConfigError),
    ],
)
def test_groq_stopping_errors(tmp_path: Path, resp: Any, exc: type[Exception]) -> None:
    gen, _, _ = _groq(tmp_path, [resp])
    with pytest.raises(exc) as e:
        gen.generate([ITEM])
    assert KEY not in str(e.value)


def test_groq_network_and_too_large(tmp_path: Path) -> None:
    import urllib.error

    gen, _, _ = _groq(tmp_path, [urllib.error.URLError("dns"), TimeoutError(), _ok()])
    [out] = gen.generate([ITEM])
    assert out.text and out.attempts == 3
    gen2, _, _ = _groq(tmp_path / "b", [_err(413, "Request too large")])
    [big] = gen2.generate([ITEM])
    assert big.text is None and "413" in (big.error or "")
    assert groq.classify(500, {"retry-after": "x"}, b"oops").retry_after is None


def test_groq_key_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert groq.key_status(Settings(_env_file=None)) == "missing"
    with pytest.raises(ProviderConfigError, match="unavailable"):
        groq.api_key(Settings(_env_file=None))
    s = Settings(_env_file=None, groq_api_key=SecretStr(KEY))
    assert groq.key_status(s) == "available" and groq.api_key(s) == KEY and KEY not in repr(s)


# ----------------------------------------------------------------------------- config limits
def _limits(**kw: Any) -> ProviderLimits:
    base = {
        "rpm": 30,
        "tpm": 6000,
        "rpd": 1000,
        "tpd": 100_000,
        "checked_on": "2026-11-26",
        "source": "console",
    }
    return ProviderLimits.model_validate(base | kw)


def test_application_limits_must_stay_below_verified() -> None:
    ok = GroqEngine(
        verified=_limits(),
        daily_request_budget=500,
        max_rpm=20,
        max_tpm=4000,
        daily_token_budget=80_000,
    )
    assert ok.verified is not None
    bad: list[dict[str, Any]] = [
        {"max_rpm": 30},  # must be strictly below
        {"daily_request_budget": 1001},
        {"max_tpm": 5000},  # > 80% of 6000
        {"daily_token_budget": 90_000},  # > 80% of 100k
        {"daily_token_budget": None},  # TPD verified -> a token budget is mandatory
    ]
    for override in bad:
        args: dict[str, Any] = {
            "verified": _limits(),
            "daily_request_budget": 500,
            "max_rpm": 20,
            "max_tpm": 4000,
            "daily_token_budget": 80_000,
        } | override
        with pytest.raises(ValueError):
            GroqEngine.model_validate(args)
    with pytest.raises(ValueError):
        ProviderLimits.model_validate(
            {"rpm": 1, "tpm": 1, "rpd": 1, "checked_on": "today", "source": "x"}
        )
    assert GroqEngine().verified is None  # locked by default
    g = GeminiEngine()
    assert g.verified is not None and g.verified.rpd == 20 and g.daily_request_budget == 20


def test_experiment_identity_ignores_quota_settings() -> None:
    assert GeminiEngine(max_rpm=5).identity() == GeminiEngine(max_rpm=12).identity()
    assert GroqEngine(daily_request_budget=10).identity() == GroqEngine().identity()
    assert GroqEngine(temperature=0.5).identity() != GroqEngine().identity()


def test_locked_groq_baseline_refuses_before_any_request(tmp_path: Path) -> None:
    from text2sql.generate import __main__ as gen_cli

    plan = SimpleNamespace(spec=SimpleNamespace(engine=GroqEngine()), cfg=None)
    with pytest.raises(SystemExit, match="not verified"):
        gen_cli.build_generator(plan, tmp_path / "run")  # type: ignore[arg-type]
    assert not tmp_path.joinpath("run").exists()


# --------------------------------------------------------------- Groq model + live limits
def test_deprecated_groq_models_are_rejected() -> None:
    from text2sql.config import GROQ_DEPRECATED_MODELS

    for model in ("llama-3.3-70b-versatile", "qwen/qwen3.6-27b", "qwen/qwen3-32b"):
        assert model in GROQ_DEPRECATED_MODELS
        with pytest.raises(ValueError, match="shut down"):
            GroqEngine(model=model)
    assert GroqEngine().model == "qwen/qwen3.8-27b"
    GroqEngine(model="openai/gpt-oss-120b")  # current production model is accepted


def test_groq_key_is_read_from_groq_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    s = Settings(_env_file=None)
    assert groq.key_status(s) == "available" and groq.api_key(s) == KEY
    assert KEY not in repr(s) and KEY not in str(s.model_dump())


def _ok_with_headers(headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    status, _, body = _ok()
    return status, headers, body


def test_live_limits_are_recorded_and_checked(tmp_path: Path) -> None:
    fine = {
        "x-ratelimit-limit-requests": "1000",
        "x-ratelimit-remaining-requests": "999",
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-tokens": "7000",
    }
    gen, _, _ = _groq(tmp_path, [_ok_with_headers(fine)], extra={"reasoning_effort": "none"})
    [out] = gen.generate([ITEM])
    assert out.text and gen.live_limits == {
        "rpd_limit": 1000,
        "rpd_remaining": 999,
        "tpm_limit": 8000,
        "tpm_remaining": 7000,
    }
    assert gen.settings_record()["live_limit_check"]


@pytest.mark.parametrize(
    ("headers", "match"),
    [
        ({"x-ratelimit-limit-requests": "40"}, "live RPD limit 40"),  # ledger budget is 50
        ({"x-ratelimit-limit-tokens": "4000"}, "live TPM limit 4000"),  # pacer max_tpm is 5000
    ],
)
def test_config_above_live_limits_stops_the_run(
    tmp_path: Path, headers: dict[str, str], match: str
) -> None:
    gen, _, _ = _groq(tmp_path, [_ok_with_headers(headers)])
    with pytest.raises(ProviderConfigError, match=match):
        gen.generate([ITEM])


def test_zero_remaining_daily_requests_blocks_the_ledger(tmp_path: Path) -> None:
    last = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "0"}
    gen, t, _ = _groq(tmp_path, [_ok_with_headers(last), _ok()])
    [out] = gen.generate([ITEM])
    assert out.text and gen.ledger.exhausted
    with pytest.raises(QuotaExhausted):
        gen.generate([ITEM])
    assert len(t.requests) == 1  # the second prompt was never sent


# --------------------------------------------------------------- provider limit discovery
def test_gemini_daily_quota_message_reports_the_providers_limit(tmp_path: Path) -> None:
    daily = SdkError(
        429,
        "RESOURCE_EXHAUSTED",
        {
            "error": {
                "details": [
                    {
                        "violations": [
                            {
                                "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                "quotaValue": "15",
                            }
                        ]
                    }
                ]
            }
        },
    )
    assert gemini.provider_quota_value(daily) == 15
    failure = gemini.classify(daily)
    assert failure.kind == "daily_quota" and "quotaValue) = 15" in failure.message
    assert gemini.provider_quota_value(SdkError(500, "x")) is None


def test_quota_stop_reason_is_kept_in_the_run_summary(tmp_path: Path) -> None:
    class Stops:
        name = "stops"

        def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
            raise QuotaExhausted("provider daily limit (quotaValue) = 15; 429 ...")

    s = run_generation([PromptItem("dev-0", [])], Stops(), tmp_path / "p.jsonl")
    assert s.stopped == "quota_exhausted" and "quotaValue) = 15" in (s.stop_detail or "")


def test_limits_basis_defaults_to_owner_console() -> None:
    lim = ProviderLimits(rpm=1, tpm=1, rpd=1, checked_on="2026-11-27", source="x")
    assert lim.basis == "owner_console"
    assumed = ProviderLimits(
        basis="assumed", rpm=1, tpm=1, rpd=1, checked_on="2026-11-27", source="y"
    )
    assert assumed.basis == "assumed"
    with pytest.raises(ValueError):
        ProviderLimits.model_validate(
            {
                "basis": "guess",
                "rpm": 1,
                "tpm": 1,
                "rpd": 1,
                "checked_on": "2026-11-27",
                "source": "z",
            }
        )


def test_latency_excludes_pacing_and_backoff(tmp_path: Path) -> None:
    """Our own rate-limit waits must not be reported as model latency."""
    led = QuotaLedger(tmp_path / "q.json", 20, clock=Clock())
    mono = Mono()
    pacer = Pacer(1, 100_000, clock=mono, sleep=mono.sleep)
    pacer.wait(10)  # the window is now full: the next request must wait ~60 s (fake clock)

    def send() -> CallResult:
        return CallResult("```sql\nSELECT 1\n```")

    out = quota_aware_call(
        "dev-0000",
        send,
        ledger=led,
        pacer=pacer,
        est_tokens=10,
        retry=Retry(),
        sleep=mono.sleep,
        rng=random.Random(0),  # noqa: S311 - test jitter
        scrub=lambda t: t,
        usage=[],
    )
    assert sum(mono.slept) > 59.0  # the pacer really waited
    assert out.latency_ms is not None and out.latency_ms < 1_000  # but latency excludes it
