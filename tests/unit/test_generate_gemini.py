"""Quota ledger, pacer and the Gemini client with a fake SDK client (no network, no key)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from text2sql.generate.api_base import ProviderConfigError
from text2sql.generate.gemini import (
    GeminiConfigError,
    GeminiGenerator,
    is_daily_quota,
    key_status,
    make_client,
    retry_delay_s,
    to_gemini,
    verify_model,
)
from text2sql.generate.quota import Pacer, QuotaLedger, estimate_tokens, quota_day
from text2sql.generate.runner import PromptItem, QuotaExhausted
from text2sql.runtime import Settings

KEY = "AIzaFAKE-test-key-0123456789"


# ----------------------------------------------------------------------------- quota
def test_quota_day_is_pacific() -> None:
    assert quota_day(datetime(2026, 11, 26, 7, 59, tzinfo=UTC)) == "2026-11-25"  # 23:59 PST
    assert quota_day(datetime(2026, 11, 26, 8, 0, tzinfo=UTC)) == "2026-11-26"  # 00:00 PST


def test_ledger_persists_and_rolls_over_daily(tmp_path: Path) -> None:
    now = [datetime(2026, 11, 26, 12, 0, tzinfo=UTC)]
    path = tmp_path / "quota.json"
    led = QuotaLedger(path, daily_budget=3, clock=lambda: now[0])
    led.record(100)
    led.record(50)
    again = QuotaLedger(path, daily_budget=3, clock=lambda: now[0])  # a new Colab session
    assert again.used_today == 2 and again.remaining_today == 1
    again.mark_exhausted()
    assert again.remaining_today == 0
    now[0] = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
    assert again.remaining_today == 3  # next quota day
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [e[1] for e in data["events"]] == [100, 50] and data["window"] == "pacific_day"
    assert data["exhausted_until"].startswith("2026-11-27T08:00")  # next Pacific midnight
    with pytest.raises(ValueError):
        QuotaLedger(path, daily_budget=-1)


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def test_pacer_limits_requests_and_tokens_per_minute() -> None:
    c = FakeClock()
    p = Pacer(max_rpm=2, max_tpm=1000, clock=c, sleep=c.sleep)
    assert p.wait(100) == 0.0 and p.wait(100) == 0.0
    assert p.wait(100) > 59.0  # third request waits for the window
    c2 = FakeClock()
    p2 = Pacer(max_rpm=100, max_tpm=1000, clock=c2, sleep=c2.sleep)
    p2.wait(800)
    assert p2.wait(300) > 59.0  # token budget, not request count
    with pytest.raises(ValueError):
        p2.wait(5000)
    assert estimate_tokens("x" * 300) == 101


# ----------------------------------------------------------------------------- helpers
class APIError(Exception):
    def __init__(self, code: int, msg: str = "", details: Any = None) -> None:
        super().__init__(f"{code} {msg}")
        self.code, self.details = code, details


def _resp(text: str | None, finish: str = "FinishReason.STOP") -> Any:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=finish)],
        usage_metadata=SimpleNamespace(
            prompt_token_count=900, candidates_token_count=20, thoughts_token_count=0
        ),
    )


class FakeClient:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, **kw: Any) -> Any:
        self.calls.append(kw)
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def get(self, model: str) -> Any:
        return SimpleNamespace(
            name=f"models/{model}",
            display_name="Flash Lite",
            input_token_limit=1_000_000,
            output_token_limit=65_536,
        )


def _gen(
    tmp_path: Path, script: list[Any], budget: int = 20, **kw: Any
) -> tuple[GeminiGenerator, FakeClient]:
    client = FakeClient(script)
    c = FakeClock()
    gen = GeminiGenerator(
        client=client,
        model="gemini-3.5-flash-lite",
        ledger=QuotaLedger(tmp_path / "quota.json", budget),
        pacer=Pacer(max_rpm=12, max_tpm=200_000, clock=c, sleep=c.sleep),
        sleep=c.sleep,
        secret=KEY,
        **kw,
    )
    return gen, client


ITEM = PromptItem(
    "dev-0000",
    [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "shot q"},
        {"role": "assistant", "content": "```sql\nSELECT 1\n```"},
        {"role": "user", "content": "real q"},
    ],
)


def test_messages_map_to_gemini_format() -> None:
    system, contents = to_gemini(ITEM.messages)
    assert system == "sys" and [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[2]["parts"] == [{"text": "real q"}]


def test_success_records_usage_settings_and_quota(tmp_path: Path) -> None:
    gen, client = _gen(
        tmp_path, [_resp("```sql\nSELECT 2\n```")], thinking={"thinking_level": "MINIMAL"}
    )
    [out] = gen.generate([ITEM])
    assert out.text == "```sql\nSELECT 2\n```" and out.attempts == 1 and out.error is None
    cfg = client.calls[0]["config"]
    assert cfg["temperature"] == 0.0 and cfg["max_output_tokens"] == 256 and cfg["seed"] == 1234
    assert (
        cfg["thinking_config"] == {"thinking_level": "MINIMAL"}
        and cfg["system_instruction"] == "sys"
    )
    assert gen.ledger.used_today == 1 and gen.usage[0]["prompt_tokens"] == 900
    record = gen.settings_record()
    assert (
        KEY not in json.dumps(record) and record["daily_budget"] == 20 and record["max_rpm"] == 12
    )


def test_transient_errors_back_off_with_server_hint(tmp_path: Path) -> None:
    per_minute = APIError(
        429,
        "RESOURCE_EXHAUSTED",
        {
            "error": {
                "details": [
                    {
                        "violations": [
                            {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}
                        ]
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "33s"},
                ]
            }
        },
    )
    gen, _ = _gen(
        tmp_path, [APIError(503, "UNAVAILABLE"), per_minute, _resp("```sql\nSELECT 1\n```")]
    )
    [out] = gen.generate([ITEM])
    assert out.text and out.attempts == 3 and gen.ledger.used_today == 3  # retries use quota
    assert retry_delay_s(per_minute) == 33.0 and not is_daily_quota(per_minute)


def test_daily_quota_stops_the_run_and_marks_the_day(tmp_path: Path) -> None:
    daily = APIError(
        429,
        "RESOURCE_EXHAUSTED",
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
    gen, _ = _gen(tmp_path, [daily])
    assert is_daily_quota(daily)
    with pytest.raises(QuotaExhausted, match="daily quota"):
        gen.generate([ITEM])
    assert gen.ledger.remaining_today == 0


def test_budget_exhausted_before_calling(tmp_path: Path) -> None:
    gen, client = _gen(tmp_path, [_resp("x")], budget=0)
    with pytest.raises(QuotaExhausted, match="daily request budget"):
        gen.generate([ITEM])
    assert client.calls == []


def test_config_errors_stop_and_retries_run_out(tmp_path: Path) -> None:
    gen, _ = _gen(tmp_path, [APIError(404, f"models/x not found for key {KEY}")])
    with pytest.raises(ProviderConfigError) as e:
        gen.generate([ITEM])
    assert KEY not in str(e.value) and "[REDACTED]" in str(e.value)
    gen2, _ = _gen(tmp_path / "b", [APIError(500, "INTERNAL")] * 3, max_retries=2)
    [out] = gen2.generate([ITEM])
    assert out.text is None and out.attempts == 3 and "500" in (out.error or "")
    gen3, _ = _gen(tmp_path / "c", [ValueError("weird")])
    [out3] = gen3.generate([ITEM])
    assert out3.text is None and out3.attempts == 1  # unknown errors are not retried


def test_truncated_and_empty_responses(tmp_path: Path) -> None:
    gen, _ = _gen(tmp_path, [_resp("```sql\nSELECT", "FinishReason.MAX_TOKENS"), _resp(None)])
    first, second = gen.generate([ITEM, ITEM])
    assert first.text and "MAX_TOKENS" in (first.error or "")
    assert second.text is None and "empty response" in (second.error or "")


def test_key_handling_never_exposes_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("T2S_GEMINI_API_KEY", raising=False)
    assert key_status(Settings(_env_file=None)) == "missing"
    with pytest.raises(GeminiConfigError, match="unavailable"):
        make_client(Settings(_env_file=None))
    present = Settings(_env_file=None, gemini_api_key=SecretStr(KEY))
    assert key_status(present) == "available" and KEY not in repr(present)
    assert (
        verify_model(FakeClient([]), "gemini-3.5-flash-lite")["name"]
        == "models/gemini-3.5-flash-lite"
    )
