"""Mixed-model Gemini pool: config validation, rotation, quota exhaustion, recording, report."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from text2sql.config import (
    BaselinesConfig,
    GeminiPoolEngine,
    GeminiPoolMember,
    ProviderLimits,
    load_config,
)
from text2sql.eval.records import Prediction, read_jsonl
from text2sql.generate.gemini import GeminiGenerator, GeminiPoolGenerator
from text2sql.generate.quota import Pacer, QuotaLedger
from text2sql.generate.runner import PromptItem, QuotaExhausted, run_generation

REPO = Path(__file__).resolve().parents[2]
OWNER = {"rpm": 15, "tpm": 250_000, "rpd": 20, "checked_on": "2026-11-26", "source": "console"}
ENFORCED = {"basis": "provider_enforced", "checked_on": "2026-11-28", "source": "unpublished"}


def _member(model: str, verified: dict[str, Any], budget: int) -> dict[str, Any]:
    return {"model": model, "verified": verified, "daily_request_budget": budget}


# ----------------------------------------------------------------------------- config
def test_pool_config_validation() -> None:
    pool = GeminiPoolEngine.model_validate(
        {
            "members": [
                _member("gemini-3.5-flash-lite", OWNER, 20),
                _member("gemini-3.6-flash", ENFORCED, 200),
            ]
        }
    )
    assert pool.identity()["models"] == ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
    with pytest.raises(ValueError, match="unique"):
        GeminiPoolEngine.model_validate({"members": [_member("a", OWNER, 20)] * 2})
    with pytest.raises(ValueError):
        GeminiPoolEngine.model_validate({"members": [_member("a", OWNER, 20)]})  # >= 2 models
    with pytest.raises(ValueError, match="limits record"):
        GeminiPoolEngine.model_validate(
            {"members": [_member("a", OWNER, 20), {"model": "b", "daily_request_budget": 5}]}
        )
    with pytest.raises(ValueError):
        GeminiPoolMember.model_validate(_member("a", OWNER, 21))  # above owner-verified RPD
    with pytest.raises(ValueError):
        GeminiPoolMember.model_validate(_member("a", ENFORCED, 251))  # above hard ceiling
    assert ProviderLimits.model_validate(ENFORCED).rpd is None  # no guessed numbers
    with pytest.raises(ValueError, match="needs rpm"):
        ProviderLimits.model_validate(
            {"basis": "assumed", "checked_on": "2026-11-28", "source": "x"}
        )


def test_committed_pool_baseline() -> None:
    cfg = load_config(REPO / "configs" / "sql2_baselines.yaml", BaselinesConfig)
    spec = cfg.get("gemini_pool_few_shot")
    assert isinstance(spec.engine, GeminiPoolEngine)
    models = [m.model for m in spec.engine.members]
    assert models[0] == "gemini-3.5-flash-lite" and "gemini-2.5-flash" not in models
    first = spec.engine.members[0]
    assert first.verified is not None and first.verified.basis == "owner_console"
    assert first.daily_request_budget == 20  # the owner-approved Flash-Lite maximum is kept
    assert all(
        m.verified is not None and m.verified.basis == "provider_enforced"
        for m in spec.engine.members[1:]
    )
    assert spec.subset_size == cfg.get("gemini_few_shot").subset_size == 200


# ----------------------------------------------------------------------------- rotation
class SdkError(Exception):
    def __init__(self, code: int, msg: str, details: Any = None) -> None:
        super().__init__(msg)
        self.code, self.details = code, details


DAILY = SdkError(
    429,
    "RESOURCE_EXHAUSTED",
    {
        "error": {
            "details": [
                {
                    "violations": [
                        {
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaValue": "20",
                        }
                    ]
                }
            ]
        }
    },
)


class Client:
    def __init__(self, script: dict[str, list[Any]]) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.models = self
        self.calls: list[str] = []

    def generate_content(self, model: str, **_: Any) -> Any:
        self.calls.append(model)
        nxt = self.script[model].pop(0) if self.script[model] else None
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(
            text=f"```sql\nSELECT '{model}'\n```", candidates=[], usage_metadata=None
        )


class Mono:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _pool(tmp_path: Path, client: Client, budgets: dict[str, int]) -> GeminiPoolGenerator:
    mono = Mono()
    clock = lambda: datetime(2026, 11, 28, 12, tzinfo=UTC)  # noqa: E731
    return GeminiPoolGenerator(
        [
            GeminiGenerator(
                client=client,
                model=m,
                ledger=QuotaLedger(tmp_path / f"quota_{m}.json", b, clock=clock),
                pacer=Pacer(12, 200_000, clock=mono, sleep=mono.sleep),
                sleep=mono.sleep,
            )
            for m, b in budgets.items()
        ]
    )


def _items(n: int) -> list[PromptItem]:
    return [PromptItem(f"dev-{i:04d}", [{"role": "user", "content": "q"}]) for i in range(n)]


def test_rotation_uses_each_model_until_its_quota_and_records_it(tmp_path: Path) -> None:
    client = Client({"lite": [], "flash": [None, DAILY], "pro": []})
    pool = _pool(tmp_path, client, {"lite": 2, "flash": 10, "pro": 10})
    out = tmp_path / "run" / "predictions.jsonl"
    s = run_generation(_items(5), pool, out, batch_size=1)
    preds = read_jsonl(out, Prediction)
    assert [p.model for p in preds] == ["lite", "lite", "flash", "pro", "pro"]
    assert s.completed == 5 and s.stopped == "done"
    assert client.calls == ["lite", "lite", "flash", "flash", "pro", "pro"]  # flash hit daily 429
    assert pool.members[1].ledger.exhausted  # Google's daily quota blocks that model's ledger
    assert {u["model"] for u in pool.usage} == {"lite", "flash", "pro"}
    rec = pool.settings_record()
    assert "MIXED-MODEL" in rec["label"] and len(rec["pool"]) == 3


def test_all_models_exhausted_stops_cleanly_and_resumes(tmp_path: Path) -> None:
    client = Client({"a": [], "b": []})
    pool = _pool(tmp_path, client, {"a": 1, "b": 1})
    out = tmp_path / "p.jsonl"
    s = run_generation(_items(4), pool, out, batch_size=1)
    assert s.stopped == "quota_exhausted" and s.completed == 2
    assert "every model in the Gemini pool" in (s.stop_detail or "")
    with pytest.raises(QuotaExhausted):
        pool.generate(_items(1))


# ----------------------------------------------------------------------------- harness + report
def test_answering_model_flows_into_items_and_report(tmp_path: Path, mini_spider: Path) -> None:
    from text2sql.data.spider import load_examples
    from text2sql.eval.harness import evaluate_item
    from text2sql.eval.official import SpiderEvaluator
    from text2sql.eval.report import to_markdown

    ev = SpiderEvaluator(mini_spider / "tables.json")
    ex = load_examples(mini_spider, "dev.json")[0]
    item = evaluate_item(
        ex,
        Prediction(
            id=ex.id,
            raw_output="x",
            model="gemini-3.6-flash",
            pred_sql="SELECT avg(grade) FROM student",
        ),
        mini_spider,
        ev,
    )
    assert item.model == "gemini-3.6-flash" and item.ex
    report = {
        "split": "test",
        "value_placeholder": True,
        "metric_note": "n",
        "full_split": [],
        "subset": {
            "label": "subset",
            "n": 1,
            "paired": [],
            "rows": [
                {
                    "run": "pool",
                    "model": "m",
                    "n": 1,
                    "ex_single_db": 1.0,
                    "ex_ci95": None,
                    "em": 1.0,
                    "valid_sql_rate": 1.0,
                    "execution_success_rate": 1.0,
                    "empty_result_rate": 0.0,
                    "no_sql_rate": 0.0,
                    "generation_error_rate": 0.0,
                    "by_difficulty": {d: {"ex": 1.0} for d in ("easy", "medium", "hard", "extra")},
                    "answered_by": {"gemini-3.6-flash": 1},
                }
            ],
        },
    }
    assert "MIXED-MODEL pool" in to_markdown(report)


# ----------------------------------------------------------------------------- CLI preflight
def test_pool_preflight_checks_every_model_and_refuses_call(
    tmp_path: Path,
    mini_spider: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from text2sql.config import DataConfig
    from text2sql.data.spider import build_manifest
    from text2sql.generate import __main__ as gen_cli
    from text2sql.generate import gemini

    class Meta:
        def __init__(self) -> None:
            self.models = self

        def get(self, model: str) -> Any:
            if model == "gone":
                raise SdkError(404, "not found")
            return SimpleNamespace(
                name=model, display_name="d", input_token_limit=1, output_token_limit=1
            )

    monkeypatch.setattr(gemini, "make_client", lambda settings: (Meta(), "k"))
    monkeypatch.setattr(gemini, "key_status", lambda settings=None: "available")
    cfg_data = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(build_manifest(mini_spider, cfg_data, "h").model_dump_json(), "utf-8")
    cfg = tmp_path / "b.yaml"
    cfg.write_text(
        "baselines:\n  - name: pool\n    shots: 0\n    engine:\n      kind: gemini_pool\n"
        "      members:\n"
        "        - {model: ok, verified: {basis: provider_enforced, checked_on: '2026-11-28',"
        " source: s}, daily_request_budget: 5}\n"
        "        - {model: gone, verified: {basis: provider_enforced, checked_on: '2026-11-28',"
        " source: s}, daily_request_budget: 5}\n",
        "utf-8",
    )
    common = [
        "--config",
        str(cfg),
        "--spider-root",
        str(mini_spider),
        "--manifest",
        str(manifest),
        "--baseline",
        "pool",
    ]
    gen_cli.main(["preflight", *common])
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["models"]["ok"]["name"] == "ok" and "error" in report["models"]["gone"]
    assert report["all_models_available"] is False
    with pytest.raises(SystemExit, match="no --call for the pool"):
        gen_cli.main(["preflight", *common, "--call", "--out", str(tmp_path)])
    gen_cli.main(["limits", *common, "--out", str(tmp_path)])
    usage = json.loads(capsys.readouterr().out)["usage"]
    assert set(usage) == {"ok", "gone"} and usage["ok"]["requests_remaining"] == 5
