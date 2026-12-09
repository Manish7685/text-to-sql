"""SQL-5 step 2: the FastAPI serving layer, with a fake model (no GGUF, no llama.cpp).

Covers the contract, error envelope, request IDs, CORS, body limit, benchmark provenance,
model locking/switching/timeouts, path traversal and hostile SQL through ``/v1/execute``.
The real-model check is ``test_real_gguf_end_to_end`` (opt-in, see its docstring).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from text2sql.api import models as m
from text2sql.api.app import ApiSettings, Services, build_catalog, build_services, create_app
from text2sql.api.schemas import validate_schema_ddl
from text2sql.config import LlamaCppEngine
from text2sql.data.schema import serialize_schema
from text2sql.data.spider import load_tables
from text2sql.generate.runner import GenOutput, PromptItem
from text2sql.prompting import build_messages, prompt_version

SHA = "ab" * 32
GOOD = "```sql\nSELECT count(*) FROM store\n```"


# ------------------------------------------------------------------------------- fakes
class FakeLlm:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeGen:
    """Returns ``text``; optionally blocks on ``gate`` or sleeps, to exercise locking."""

    def __init__(self, text: str | None = GOOD, *, error: str | None = None) -> None:
        self.text, self.error = text, error
        self.items: list[PromptItem] = []
        self.gate: threading.Event | None = None
        self.started = threading.Event()
        self.sleep_s = 0.0
        self.llm = FakeLlm()

    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]:
        self.items.extend(batch)
        self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        if self.sleep_s:
            time.sleep(self.sleep_s)
        timing = {"prompt_tokens": 42, "gen_tokens": 9, "stop": "eos", "ttft_ms": 3.0}
        return [GenOutput(text=self.text, latency_ms=5.0, error=self.error, timing=timing)]


class FakeLoader:
    def __init__(self, gen: FakeGen | None = None) -> None:
        self.gen = gen or FakeGen()
        self.loaded: list[str] = []
        self.made: list[FakeGen] = []
        self.fail: Exception | None = None

    def __call__(self, entry: m.ModelEntry) -> FakeGen:
        if self.fail is not None:
            raise self.fail
        self.loaded.append(entry.name)
        g = self.gen if not self.made else FakeGen()
        self.made.append(g)
        return g


def _engine(quant: str = "q8_0", source: str = "base", sha: str | None = SHA) -> LlamaCppEngine:
    return LlamaCppEngine(
        source=source,
        quant=quant,
        gguf=f"sql5/gguf/{source}-{quant}.gguf",
        gguf_sha256=sha,
        tokenizer="sql5/hf/tok",
    )


def _registry(tmp: Path) -> dict[str, m.ModelEntry]:
    return {
        "base_q8_0": m.ModelEntry("base_q8_0", _engine(), tmp / "secret-a.gguf", 10),
        "sft_q4_k_m": m.ModelEntry(
            "sft_q4_k_m", _engine("q4_k_m", "sft", "cd" * 32), tmp / "secret-b.gguf", 5
        ),
        "base_f16": m.ModelEntry("base_f16", _engine("f16", sha=None), tmp / "missing.gguf", None),
    }


def _api_cfg(**kw: Any) -> m.ApiConfig:
    base: dict[str, Any] = {
        "stage": "sql5-api",
        "gen_config": "configs/sql5_gguf.yaml",
        "default_model": "base_q8_0",
        "models": ["base_q8_0", "sft_q4_k_m", "base_f16"],
    }
    return m.ApiConfig(**(base | kw))


def _settings(**kw: Any) -> ApiSettings:
    return ApiSettings(_env_file=None, **kw)


@pytest.fixture
def setup(tmp_path: Path, mini_spider: Path) -> dict[str, Any]:
    loader = FakeLoader()
    manager = m.ModelManager(_registry(tmp_path), loader, lock_timeout_s=0.3)
    services = Services(
        api_cfg=_api_cfg(),
        manager=manager,
        databases=build_catalog(mini_spider, ["shop", "zoo", "school", "not_there"]),
        n_test=4,
        runs_root=tmp_path / "runs",
        default_model="base_q8_0",
    )
    return {"loader": loader, "manager": manager, "services": services, "spider": mini_spider}


def _client(setup: dict[str, Any], **settings: Any) -> TestClient:
    app = create_app(_settings(**settings), setup["services"])
    return TestClient(app, raise_server_exceptions=False)


def _assert_error(r: Any, status: int, code: str) -> dict[str, Any]:
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["request_id"] == r.headers["x-request-id"]
    return dict(body["error"])


# ------------------------------------------------------------------- health / readiness
def test_health_works_without_a_loaded_model(setup: dict[str, Any]) -> None:
    r = _client(setup).get("/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "v1", "loaded_model": None}
    assert setup["loader"].loaded == []  # liveness never loads a model


def test_ready_reports_default_model_and_databases(setup: dict[str, Any]) -> None:
    r = _client(setup).get("/v1/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True and body["databases"] == 3 and body["busy"] is False


def test_ready_is_503_when_default_model_file_is_missing(setup: dict[str, Any]) -> None:
    setup["services"].default_model = "base_f16"
    r = _client(setup).get("/v1/ready")
    assert r.status_code == 503
    assert r.json()["ready"] is False and "base_f16" in r.json()["reasons"][0]


# ------------------------------------------------------------------------- databases
def test_databases_are_the_allowlisted_existing_ones(setup: dict[str, Any]) -> None:
    r = _client(setup).get("/v1/databases")
    assert [d["db_id"] for d in r.json()["databases"]] == ["school", "shop", "zoo"]


def test_schema_matches_the_prompt_ddl(setup: dict[str, Any]) -> None:
    r = _client(setup).get("/v1/databases/shop/schema")
    assert r.status_code == 200
    body = r.json()
    tables = load_tables(setup["spider"])
    assert body["ddl"] == serialize_schema(tables["shop"])
    sale = next(t for t in body["tables"] if t["name"] == "sale")
    assert sale["foreign_keys"] == [
        {"column": "store_id", "ref_table": "store", "ref_column": "store_id"}
    ]
    assert [c["primary_key"] for c in sale["columns"]] == [True, False, False]


@pytest.mark.parametrize(
    "path",
    [
        "/v1/databases/nope/schema",
        "/v1/databases/..%2F..%2Fsecret/schema",
        "/v1/databases/..%5Cshop/schema",
        "/v1/databases/shop%00/schema",
    ],
)
def test_schema_rejects_unknown_and_traversal_ids(setup: dict[str, Any], path: str) -> None:
    r = _client(setup).get(path)
    assert r.status_code in (404, 422)
    assert r.json()["error"]["code"] in ("unknown_database", "invalid_request", "not_found")


@pytest.mark.parametrize("db_id", ["../shop", "shop/../zoo", "..\\shop", "C:shop", "shop.sqlite"])
def test_execute_and_generate_reject_path_like_db_ids(setup: dict[str, Any], db_id: str) -> None:
    c = _client(setup)
    _assert_error(c.post("/v1/execute", json={"sql": "SELECT 1", "db_id": db_id}), 422,
                  "invalid_request")  # fmt: skip
    _assert_error(c.post("/v1/generate", json={"question": "q", "db_id": db_id}), 422,
                  "invalid_request")  # fmt: skip
    assert setup["loader"].loaded == []


# --------------------------------------------------------------------------- generate
def test_generate_uses_the_benchmark_prompt(setup: dict[str, Any]) -> None:
    r = _client(setup).post("/v1/generate", json={"question": "How many stores?", "db_id": "shop"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok" and body["sql"] == "SELECT count(*) FROM store"
    assert body["format_ok"] is True and body["model"] == "base_q8_0"
    assert body["request_id"] == r.headers["x-request-id"]
    assert body["timing"]["prompt_tokens"] == 42 and body["timing"]["load_ms"] is not None
    ddl = serialize_schema(load_tables(setup["spider"])["shop"])
    (item,) = setup["loader"].gen.items
    assert item.messages == build_messages(ddl, "How many stores?")


def test_generate_with_client_schema(setup: dict[str, Any]) -> None:
    ddl = "CREATE TABLE t (a INTEGER PRIMARY KEY, b TEXT);\nCREATE TABLE u (c INTEGER);"
    r = _client(setup).post("/v1/generate", json={"question": "q?", "schema_ddl": ddl})
    assert r.status_code == 200
    assert setup["loader"].gen.items[0].messages == build_messages(ddl, "q?")


@pytest.mark.parametrize(
    "ddl",
    [
        "DROP TABLE store",
        "CREATE TABLE t (a INT); INSERT INTO t VALUES (1)",
        "CREATE TABLE t AS SELECT 1",
        "CREATE VIEW v AS SELECT 1",
        "ATTACH DATABASE 'x.db' AS x",
        "CREATE TABLE (",
    ],
)
def test_client_schema_must_be_create_table_only(setup: dict[str, Any], ddl: str) -> None:
    r = _client(setup).post("/v1/generate", json={"question": "q", "schema_ddl": ddl})
    _assert_error(r, 422, "invalid_request")
    assert setup["loader"].loaded == []


def test_client_schema_size_limits() -> None:
    many = "\n".join(f"CREATE TABLE t{i} (a INT);" for i in range(101))
    with pytest.raises(ValueError, match="more than 100"):
        validate_schema_ddl(many)


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "q"},  # neither schema source
        {"question": "q", "db_id": "shop", "schema_ddl": "CREATE TABLE t (a INT)"},  # both
        {"question": "   ", "db_id": "shop"},
        {"question": "x" * 1001, "db_id": "shop"},
        {"question": "q", "db_id": "shop", "extra": 1},
        {"question": "q", "db_id": "shop", "model": "../m"},
    ],
)
def test_generate_validation_errors_do_not_echo_input(
    setup: dict[str, Any], payload: dict[str, Any]
) -> None:
    r = _client(setup).post("/v1/generate", json=payload)
    err = _assert_error(r, 422, "invalid_request")
    assert "x" * 50 not in err["message"]


def test_unknown_and_unavailable_models(setup: dict[str, Any]) -> None:
    c = _client(setup)
    q = {"question": "q", "db_id": "shop"}
    _assert_error(c.post("/v1/generate", json=q | {"model": "nope"}), 404, "unknown_model")
    _assert_error(c.post("/v1/generate", json=q | {"model": "base_f16"}), 503, "model_unavailable")
    _assert_error(c.post("/v1/generate", json={"question": "q", "db_id": "x1"}), 404,
                  "unknown_database")  # fmt: skip
    assert setup["loader"].loaded == []


def test_no_sql_output_is_reported_not_an_error(setup: dict[str, Any]) -> None:
    setup["loader"].gen.text = "Let's walk through the question..."
    r = _client(setup).post("/v1/generate", json={"question": "q", "db_id": "shop"})
    assert r.status_code == 200
    assert r.json()["status"] == "no_sql" and r.json()["sql"] is None


def test_prompt_too_long_and_generation_failure(setup: dict[str, Any]) -> None:
    gen = setup["loader"].gen
    gen.text, gen.error = None, "prompt of 5000 tokens > max_input_tokens"
    c = _client(setup)
    _assert_error(c.post("/v1/generate", json={"question": "q", "db_id": "shop"}), 422,
                  "prompt_too_long")  # fmt: skip
    gen.error = "llama exploded"
    _assert_error(c.post("/v1/generate", json={"question": "q", "db_id": "shop"}), 500,
                  "generation_failed")  # fmt: skip


def test_insufficient_memory_leaves_no_model_loaded(setup: dict[str, Any]) -> None:
    setup["loader"].fail = m.InsufficientMemory("2.0 GiB free")
    r = _client(setup).post("/v1/generate", json={"question": "q", "db_id": "shop"})
    _assert_error(r, 503, "insufficient_memory")
    assert setup["manager"].loaded is None


# ----------------------------------------------------------------- lifecycle / locking
def test_switching_models_unloads_the_previous_one(setup: dict[str, Any]) -> None:
    c = _client(setup)
    q = {"question": "q", "db_id": "shop"}
    assert c.post("/v1/generate", json=q).status_code == 200
    first = setup["loader"].made[0]
    assert c.post("/v1/generate", json=q).json()["timing"]["load_ms"] is None  # reused
    assert c.post("/v1/generate", json=q | {"model": "sft_q4_k_m"}).status_code == 200
    assert setup["loader"].loaded == ["base_q8_0", "sft_q4_k_m"]
    assert first.llm.closed is True
    assert c.get("/v1/health").json()["loaded_model"] == "sft_q4_k_m"


def test_busy_while_generating_and_event_loop_stays_free(setup: dict[str, Any]) -> None:
    gen = setup["loader"].gen
    gen.gate = threading.Event()
    c = _client(setup)
    results: dict[str, Any] = {}
    t = threading.Thread(
        target=lambda: results.update(
            first=c.post("/v1/generate", json={"question": "q", "db_id": "shop"})
        )
    )
    t.start()
    assert gen.started.wait(5)
    start = time.perf_counter()
    assert c.get("/v1/health").status_code == 200  # served while a generation runs
    assert time.perf_counter() - start < 1.0
    assert c.get("/v1/ready").json()["busy"] is True
    second = c.post("/v1/generate", json={"question": "q2", "db_id": "shop"})
    _assert_error(second, 503, "busy")
    gen.gate.set()
    t.join(10)
    assert results["first"].status_code == 200


def test_model_cannot_be_unloaded_while_in_use(setup: dict[str, Any]) -> None:
    manager: m.ModelManager = setup["manager"]
    gen = setup["loader"].gen
    gen.gate = threading.Event()
    t = threading.Thread(target=manager.generate, args=("base_q8_0", PromptItem("x", [])))
    t.start()
    assert gen.started.wait(5)
    with pytest.raises(m.Busy):
        manager.unload()
    assert manager.loaded == "base_q8_0" and gen.llm.closed is False
    gen.gate.set()
    t.join(10)
    manager.unload()
    assert manager.loaded is None and gen.llm.closed is True


def test_generation_timeout_returns_504_and_worker_finishes(setup: dict[str, Any]) -> None:
    gen = setup["loader"].gen
    gen.sleep_s = 0.8
    c = _client(setup, generation_timeout_s=0.2)
    r = c.post("/v1/generate", json={"question": "q", "db_id": "shop"})
    _assert_error(r, 504, "generation_timeout")
    deadline = time.time() + 5
    while setup["manager"].busy and time.time() < deadline:
        time.sleep(0.05)
    gen.sleep_s = 0.0
    assert c.post("/v1/generate", json={"question": "q", "db_id": "shop"}).status_code == 200


# ---------------------------------------------------------------------------- execute
def test_execute_returns_rows(setup: dict[str, Any]) -> None:
    r = _client(setup).post(
        "/v1/execute", json={"sql": "SELECT city FROM store ORDER BY city", "db_id": "shop"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["columns"] == ["city"] and body["rows"] == [["Lima"], ["Oslo"]]
    assert body["row_count"] == 2 and body["truncated"] is False


def test_execute_row_cap_and_binary_values(setup: dict[str, Any]) -> None:
    setup["services"].api_cfg = _api_cfg(row_cap=1)
    c = _client(setup)
    r = c.post("/v1/execute", json={"sql": "SELECT * FROM sale", "db_id": "shop"})
    assert r.json()["truncated"] is True and r.json()["row_count"] == 1
    r = c.post("/v1/execute", json={"sql": "SELECT X'00ff'", "db_id": "shop"})
    assert r.json()["rows"] == [["0x00ff"]]


HOSTILE = [
    ("DROP TABLE store", "sql_rejected"),
    ("DELETE FROM store", "sql_rejected"),
    ("INSERT INTO store VALUES (9, 'X')", "sql_rejected"),
    ("UPDATE store SET city = 'X'", "sql_rejected"),
    ("SELECT 1; DROP TABLE store", "sql_rejected"),
    ("ATTACH DATABASE 'evil.db' AS evil", "sql_rejected"),
    ("PRAGMA writable_schema = 1", "sql_rejected"),
    ("VACUUM INTO 'copy.db'", "sql_rejected"),
    ("SELECT load_extension('evil')", "sql_denied"),
    ("SELECT readfile('C:/Windows/win.ini')", None),  # denied or unknown function
    ("CREATE TABLE x (a INT)", "sql_rejected"),
    ("SELEC city FROM store", None),
]


@pytest.mark.parametrize(("sql", "code"), HOSTILE)
def test_hostile_sql_is_refused_and_db_unchanged(
    setup: dict[str, Any], sql: str, code: str | None
) -> None:
    db = setup["services"].databases["shop"].path
    before = db.read_bytes()
    r = _client(setup).post("/v1/execute", json={"sql": sql, "db_id": "shop"})
    assert r.status_code == 400, r.text
    if code is not None:
        assert r.json()["error"]["code"] == code
    assert db.read_bytes() == before
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM store").fetchone() == (2,)


def test_runaway_query_times_out(setup: dict[str, Any]) -> None:
    setup["services"].api_cfg = _api_cfg(exec_timeout_s=0.2)
    sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
    r = _client(setup).post("/v1/execute", json={"sql": sql, "db_id": "shop"})
    _assert_error(r, 504, "sql_timeout")


def test_missing_database_file_does_not_leak_its_path(setup: dict[str, Any]) -> None:
    db = setup["services"].databases["zoo"].path
    db.unlink()
    r = _client(setup).post("/v1/execute", json={"sql": "SELECT 1", "db_id": "zoo"})
    err = _assert_error(r, 500, "database_unavailable")
    assert str(db.parent) not in err["message"] and "sqlite" not in err["message"]


# ------------------------------------------------------- envelope / ids / cors / limits
def test_request_id_is_kept_when_safe_and_replaced_when_not(setup: dict[str, Any]) -> None:
    c = _client(setup)
    assert c.get("/v1/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == (
        "abc-123"
    )
    rid = c.get("/v1/health", headers={"X-Request-ID": "bad id <script>"}).headers["x-request-id"]
    assert rid != "bad id <script>" and len(rid) == 32
    r = c.get("/v1/nope", headers={"X-Request-ID": "e-1"})
    assert _assert_error(r, 404, "not_found")["request_id"] == "e-1"
    _assert_error(c.get("/v1/generate"), 405, "method_not_allowed")


def test_body_size_limit(setup: dict[str, Any]) -> None:
    c = _client(setup, max_body_bytes=1024)
    r = c.post("/v1/generate", json={"question": "q", "db_id": "shop", "x": "y" * 5000})
    _assert_error(r, 413, "payload_too_large")
    assert setup["loader"].loaded == []


def test_cors_allows_only_the_vite_origin(setup: dict[str, Any]) -> None:
    c = _client(setup)
    pre = {"Access-Control-Request-Method": "POST"}
    ok = c.options("/v1/generate", headers={"Origin": "http://localhost:5173"} | pre)
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = c.options("/v1/generate", headers={"Origin": "http://evil.example"} | pre)
    assert "access-control-allow-origin" not in bad.headers


OPENAPI_DOC = Path(__file__).resolve().parents[2] / "docs" / "openapi.json"


def test_published_openapi_doc_matches_the_app(setup: dict[str, Any]) -> None:
    """docs/openapi.json is the app's own schema. Regenerate with T2S_WRITE_OPENAPI=1."""
    spec = create_app(_settings(), setup["services"]).openapi()
    text = json.dumps(spec, indent=2, ensure_ascii=False) + "\n"
    if os.environ.get("T2S_WRITE_OPENAPI") == "1":
        OPENAPI_DOC.write_text(text, encoding="utf-8", newline="\n")
    assert OPENAPI_DOC.read_text(encoding="utf-8") == text, "run with T2S_WRITE_OPENAPI=1"


def test_logs_have_ids_and_no_payload_by_default(
    setup: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="text2sql.api")
    q = {"question": "secret question text", "db_id": "shop"}
    _client(setup).post("/v1/generate", json=q, headers={"X-Request-ID": "log-1"})
    rec = next(r for r in caplog.records if getattr(r, "fields", {}).get("request_id") == "log-1")
    f = rec.fields  # type: ignore[attr-defined]
    assert f["status"] == 200 and f["model"] == "base_q8_0" and f["latency_ms"] >= 0
    assert "secret question text" not in json.dumps(f)
    caplog.clear()
    _client(setup, log_payloads=True).post("/v1/generate", json=q, headers={"X-Request-ID": "l2"})
    rec = next(r for r in caplog.records if getattr(r, "fields", {}).get("request_id") == "l2")
    assert rec.fields["payload"]["question"] == "secret question text"  # type: ignore[attr-defined]


# ----------------------------------------------------------------- benchmark provenance
def _run(
    root: Path, name: str, *, sha: str = SHA, n: int = 4, ids: list[str] | None = None,
    done: bool = True, scored: bool = True, preds: int = 4,
) -> None:  # fmt: skip
    d = root / f"{name}-{len(list(root.glob(f'{name}-*'))):010d}"
    d.mkdir(parents=True)
    meta = {"split": "test", "prompt_version": prompt_version(()), "n_examples": n,
            "example_ids": ids, "generation": {"gguf_sha256": sha}}  # fmt: skip
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    rec = {"raw_output": GOOD, "error": None, "timing": {"peak_rss_mib": 2048.0}}
    lines = [
        json.dumps(rec | {"id": f"q{i}", "gen_latency_ms": 1000 * (i + 1)}) for i in range(preds)
    ]
    (d / "predictions.jsonl").write_text("\n".join(lines) + "\n{torn", encoding="utf-8")
    if scored:
        bench = {"ex_single_db": 0.63, "ex_ci95": [0.5, 0.7], "em": 0.37}
        (d / "metrics.json").write_text(json.dumps({"benchmark": bench}), encoding="utf-8")
    if done:
        (d / "DONE.json").write_text("{}", encoding="utf-8")


def test_models_distinguish_full_partial_pilot_and_none(
    setup: dict[str, Any], tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    _run(runs, "base_q8_0")  # full
    _run(runs, "base_q8_0", ids=["q0", "q1"], n=2)  # pilot of the same file
    _run(runs, "base_q8_0", sha="ff" * 32)  # another file: ignored
    _run(runs, "sft_q4_k_m", sha="cd" * 32, done=False, scored=False, preds=2)  # partial
    _run(runs, "sft_q4_k_m", sha="cd" * 32, ids=["q0", "q1"], n=2)  # pilot
    r = _client(setup).get("/v1/models")
    assert r.status_code == 200
    assert str(tmp_path) not in r.text and "secret-a" not in r.text  # no local paths
    by = {x["name"]: x for x in r.json()["models"]}
    full = by["base_q8_0"]["benchmark"]
    assert full["status"] == "full" and full["ex"] == 0.63 and full["n_completed"] == 4
    assert full["median_latency_s"] == 2.5 and full["peak_rss_gib"] == 2.0
    part = by["sft_q4_k_m"]["benchmark"]
    assert part["status"] == "partial" and part["n_completed"] == 2 and part["ex"] is None
    assert part["pilot"] == {"n": 2, "ex": 0.63, "em": 0.37}
    assert "no full-run metrics" in part["note"]
    assert by["base_f16"]["benchmark"]["status"] == "none"
    assert by["base_f16"]["available"] is False and by["base_q8_0"]["default"] is True
    assert by["base_q8_0"]["file_name"] == "base-q8_0.gguf"


def test_pilot_only_and_other_prompt_versions(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _run(runs, "x", ids=["q0"], n=1)
    b = m.benchmark_status(runs, "x", SHA, 4)
    assert b.status == "pilot" and b.ex is None and "not a full benchmark" in b.note
    meta = next(runs.glob("x-*/meta.json"))
    data = json.loads(meta.read_text(encoding="utf-8")) | {"prompt_version": "other"}
    meta.write_text(json.dumps(data), encoding="utf-8")
    assert m.benchmark_status(runs, "x", SHA, 4).status == "none"
    assert m.benchmark_status(runs, "x", None, 4).status == "none"


# ------------------------------------------------------------------------ wiring / loader
def _manifest(db_ids: list[str]) -> dict[str, Any]:
    split = {"ids": ["dev-0000"], "db_ids": db_ids, "n_questions": 1, "n_databases": len(db_ids)}
    return {"dataset": "spider", "source_page": "", "drive_file_id": "", "licence": "",
            "zip_sha256": "", "config_hash": "", "seed": 1, "file_sha256": {},
            "database_sha256": {}, "splits": {"train": split, "val": split, "test": split},
            "excluded": []}  # fmt: skip


def test_build_services_from_the_real_configs(tmp_path: Path, mini_spider: Path) -> None:
    gguf = tmp_path / "art" / "sql5" / "gguf"
    gguf.mkdir(parents=True)
    (gguf / "sft-q4_k_m.gguf").write_bytes(b"x" * 10)
    files = {"sft-q4_k_m.gguf": {"sha256": SHA}}
    (gguf / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps(_manifest(["shop", "zoo"])), encoding="utf-8")
    st = _settings(artifact_root=tmp_path / "art", spider_root=mini_spider, data_manifest=man)
    svc = build_services(st, loader=FakeLoader())
    assert svc.default_model == "sft_q4_k_m" and sorted(svc.databases) == ["shop", "zoo"]
    q4 = svc.manager.registry["sft_q4_k_m"]
    assert q4.available and q4.engine.gguf_sha256 == SHA and q4.size_bytes == 10
    assert not svc.manager.registry["base_q8_0"].available
    assert build_services(st.model_copy(update={"default_model": "sft_q4_k_m"})).default_model == (
        "sft_q4_k_m"
    )
    with pytest.raises(ValueError, match="not served"):
        build_services(st.model_copy(update={"default_model": "nope"}))
    no_root = build_services(st.model_copy(update={"artifact_root": None}))
    with pytest.raises(m.ModelError):
        no_root.manager._loader(q4)


def test_llamacpp_loader_maps_gates_and_disables_ac_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from text2sql.bench.host import GateError
    from text2sql.generate import llamacpp

    seen: dict[str, Any] = {}

    def fake_load(engine: LlamaCppEngine, root: Path, **kw: Any) -> str:
        seen["ac"] = engine.require_ac_power
        raise GateError("1.0 GiB RAM free")

    monkeypatch.setattr(llamacpp.LlamaCppGenerator, "load", staticmethod(fake_load))
    load = m.llamacpp_loader(tmp_path, 256, 1234)
    entry = m.ModelEntry("base_q8_0", _engine(), tmp_path / "a.gguf", 1)
    with pytest.raises(m.InsufficientMemory):
        load(entry)
    assert seen["ac"] is False

    def missing(engine: LlamaCppEngine, root: Path, **kw: Any) -> str:
        raise FileNotFoundError(root / "secret" / "path.gguf")

    monkeypatch.setattr(llamacpp.LlamaCppGenerator, "load", staticmethod(missing))
    with pytest.raises(m.ModelUnavailable) as info:
        load(entry)
    assert "secret" not in str(info.value)


# ------------------------------------------------------------------- real GGUF (opt-in)
@pytest.mark.gguf
def test_real_gguf_end_to_end() -> None:
    """Opt-in: ``T2S_RUN_GGUF_TEST=1`` with ``T2S_ARTIFACT_ROOT`` and the real Spider data.
    Loads the default model (base Q8_0) through the API, generates for one real test question
    and executes the SQL. Refuses unless 3.5 GiB of RAM is free (model ~2.2 GiB + headroom)."""
    if os.environ.get("T2S_RUN_GGUF_TEST") != "1":
        pytest.skip("set T2S_RUN_GGUF_TEST=1 to run the real-model test")
    import psutil

    free = psutil.virtual_memory().available / 2**30
    if free < 3.5:
        pytest.skip(f"only {free:.2f} GiB RAM free; need 3.5")
    client = TestClient(create_app(ApiSettings()), raise_server_exceptions=False)
    assert client.get("/v1/ready").status_code == 200
    q = {"question": "How many singers do we have?", "db_id": "concert_singer"}
    r = client.post("/v1/generate", json=q)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok" and body["timing"]["stop"] == "eos"
    ex = client.post("/v1/execute", json={"sql": body["sql"], "db_id": "concert_singer"})
    assert ex.status_code == 200, ex.text
    print("\nREAL GGUF:", json.dumps({"sql": body["sql"], "rows": ex.json()["rows"],
                                      "timing": body["timing"]}))  # fmt: skip
