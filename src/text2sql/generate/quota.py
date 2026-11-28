"""Free-tier quota accounting for API baselines (SQL-2). Spending limit: zero.

* :class:`QuotaLedger` - a small JSON file on Drive recording every request *attempt* (retries
  consume quota too) with its token count. It survives Colab runtime resets, so daily budgets
  hold across sessions. Two counting windows:

  - ``pacific_day``: Gemini documents that "Requests per day (RPD) quotas reset at midnight
    Pacific time", so usage is summed per Pacific calendar date.
  - ``rolling_24h``: for providers whose reset rule is not documented (Groq). A cap on every
    rolling 24-hour window also caps every calendar day, so it is never less safe.

* :class:`Pacer` - spaces requests to stay under per-minute request and token limits.

Neither stores the API key or any request content.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from text2sql.artifacts import write_json_atomic

PACIFIC = ZoneInfo("America/Los_Angeles")
Window = Literal["pacific_day", "rolling_24h"]
_KEEP = timedelta(days=8)


def quota_day(now: datetime) -> str:
    """The Gemini quota day (Pacific calendar date) for an aware datetime."""
    return now.astimezone(PACIFIC).date().isoformat()


def _next_pacific_midnight(now: datetime) -> datetime:
    local = now.astimezone(PACIFIC)
    midnight = datetime(local.year, local.month, local.day, tzinfo=PACIFIC) + timedelta(days=1)
    return midnight.astimezone(UTC)


class QuotaLedger:
    """Request and token usage per quota window, persisted atomically after every change."""

    def __init__(
        self,
        path: Path,
        daily_budget: int,
        *,
        daily_token_budget: int | None = None,
        window: Window = "pacific_day",
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if daily_budget < 0:
            raise ValueError("daily_budget must be >= 0")
        self.path = path
        self.daily_budget = daily_budget
        self.daily_token_budget = daily_token_budget
        self.window = window
        self._clock = clock or (lambda: datetime.now(UTC))
        self._events: list[list[object]] = []  # [iso timestamp, tokens]
        self._exhausted_until: str | None = None
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            self._events = [list(e) for e in data.get("events", [])]
            self._exhausted_until = data.get("exhausted_until")

    # ------------------------------------------------------------------ window sums
    def _in_window(self, ts: datetime, now: datetime) -> bool:
        if self.window == "pacific_day":
            return quota_day(ts) == quota_day(now)
        return now - ts < timedelta(hours=24)

    def _usage(self) -> tuple[int, int]:
        now = self._clock()
        reqs = toks = 0
        for ts, tokens in self._events:
            if self._in_window(datetime.fromisoformat(str(ts)), now):
                reqs += 1
                toks += int(str(tokens))
        return reqs, toks

    @property
    def used_today(self) -> int:
        return self._usage()[0]

    @property
    def tokens_today(self) -> int:
        return self._usage()[1]

    @property
    def exhausted(self) -> bool:
        if self._exhausted_until is None:
            return False
        return self._clock() < datetime.fromisoformat(self._exhausted_until)

    @property
    def remaining_today(self) -> int:
        if self.exhausted:
            return 0
        return max(0, self.daily_budget - self.used_today)

    def check(self, tokens: int) -> str | None:
        """Why one more request of ``tokens`` would break a daily budget (None = it fits)."""
        if self.exhausted:
            return f"provider reported the daily quota exhausted (until {self._exhausted_until})"
        reqs, toks = self._usage()
        if reqs >= self.daily_budget:
            return f"daily request budget of {self.daily_budget} used ({self.window})"
        if self.daily_token_budget is not None and toks + tokens > self.daily_token_budget:
            return f"daily token budget of {self.daily_token_budget} would be exceeded"
        return None

    # ------------------------------------------------------------------ updates
    def record(self, tokens: int = 0) -> None:
        now = self._clock()
        self._events = [e for e in self._events if now - datetime.fromisoformat(str(e[0])) < _KEEP]
        self._events.append([now.isoformat(), max(0, tokens)])
        self._save()

    def adjust_last(self, tokens: int) -> None:
        """Replace the estimate of the latest request with the provider-reported count."""
        if self._events and tokens > 0:
            self._events[-1][1] = tokens
            self._save()

    def mark_exhausted(self) -> None:
        """The provider said the daily quota is used up: block until the window resets."""
        now = self._clock()
        until = (
            _next_pacific_midnight(now)
            if self.window == "pacific_day"
            else now + timedelta(hours=24)
        )
        self._exhausted_until = until.isoformat()
        self._save()

    def _save(self) -> None:
        write_json_atomic(
            self.path,
            {
                "window": self.window,
                "daily_budget": self.daily_budget,
                "daily_token_budget": self.daily_token_budget,
                "exhausted_until": self._exhausted_until,
                "events": self._events,
            },
        )


@dataclass
class Pacer:
    """Keeps requests and estimated tokens under per-minute limits (sliding 60 s window)."""

    max_rpm: int
    max_tpm: int
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _events: deque[tuple[float, int]] = field(default_factory=deque)

    def wait(self, tokens: int) -> float:
        """Block until one more request of ``tokens`` fits; returns seconds slept."""
        if tokens > self.max_tpm:
            raise ValueError(f"a single request of ~{tokens} tokens exceeds the TPM limit")
        slept = 0.0
        while True:
            now = self.clock()
            while self._events and now - self._events[0][0] >= 60.0:
                self._events.popleft()
            used = sum(t for _, t in self._events)
            if len(self._events) < self.max_rpm and used + tokens <= self.max_tpm:
                self._events.append((now, tokens))
                return slept
            delay = 60.0 - (now - self._events[0][0]) + 0.05
            self.sleep(delay)
            slept += delay


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (~3 characters per token for schema-heavy SQL prompts)."""
    return len(text) // 3 + 1
