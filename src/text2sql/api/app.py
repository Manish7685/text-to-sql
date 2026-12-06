"""FastAPI app: ``/v1/{health,ready,models,databases,generate,execute}`` (SQL-5 step 2).

Design points (docs/design/SQL-1_design.md §3-§4, owner decisions 2026-12-06):

* **Same prompts as the benchmark.** ``/v1/generate`` builds the zero-shot chat messages with
  :func:`text2sql.prompting.build_messages` and the database's schema from
  :func:`text2sql.data.schema.serialize_schema`, and the model is loaded from the step-1 GGUF
  config, so decoding settings are identical to the benchmark's.
* **Never blocks the event loop.** Generation (CPU-bound, seconds) runs in a worker thread; the
  endpoint waits for it with a deadline (``generation_timeout`` → 504). llama.cpp cannot be
  interrupted mid-generation, so after a timeout the worker finishes in the background (still
  holding the model lock) and its result is discarded. ``/v1/health`` stays responsive.
* **Read-only SQL only.** ``/v1/execute`` calls the existing four-layer executor; nothing here
  bypasses it. ``db_id`` is looked up in an allowlist built at start-up (the test-split
  databases); user input is never turned into a filesystem path.
* **One error shape.** Every error is ``{"error": {"code", "message", "request_id"}}``.
* **Request IDs and logs.** Each request gets an ``X-Request-ID`` (a safe client value is kept),
  and one JSON log line: request ID, method, path, status, model, latency. Questions and SQL
  are not logged unless ``T2S_LOG_PAYLOADS=true``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from text2sql.api import schemas as s
from text2sql.api.models import (
    ApiConfig,
    Busy,
    GenerationFailed,
    InsufficientMemory,
    Loader,
    ModelManager,
    ModelUnavailable,
    UnknownModel,
    benchmark_status,
    build_registry,
    llamacpp_loader,
)
from text2sql.config import BaselinesConfig, load_config
from text2sql.data.schema import serialize_schema
from text2sql.data.spider import Manifest, TableSchema, db_path, load_tables
from text2sql.generate.runner import PromptItem
from text2sql.prompting import build_messages
from text2sql.sql.executor import execute_read_only
from text2sql.sql.extract import extract_sql

log = logging.getLogger("text2sql.api")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class ApiSettings(BaseSettings):
    """Environment settings (prefix ``T2S_``). Paths are resolved against the working
    directory; ``artifact_root`` (GGUF files, benchmark runs) lives outside the repository."""

    model_config = SettingsConfigDict(env_prefix="T2S_", env_file=".env", extra="ignore")

    artifact_root: Path | None = None
    spider_root: Path = Path("data/raw/spider_data")
    data_manifest: Path = Path("data/manifest.json")
    api_config: Path = Path("configs/sql5_api.yaml")
    default_model: str | None = None
    lock_timeout_s: float = Field(15.0, gt=0)
    generation_timeout_s: float = Field(120.0, gt=0)
    max_body_bytes: int = Field(64 * 1024, ge=1024)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    log_payloads: bool = False


# -------------------------------------------------------------------------------- errors
class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _rid(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def error_response(status: int, code: str, message: str, request_id: str | None) -> JSONResponse:
    body = s.ErrorBody(error=s.ErrorDetail(code=code, message=message, request_id=request_id))
    return JSONResponse(status_code=status, content=body.model_dump())


def _model_error(e: Exception) -> ApiError:
    if isinstance(e, UnknownModel):
        return ApiError(404, "unknown_model", f"unknown model: {e}")
    if isinstance(e, Busy):
        return ApiError(503, "busy", "the model is busy with another request; retry shortly")
    if isinstance(e, InsufficientMemory):
        return ApiError(503, "insufficient_memory", "not enough free RAM to load this model")
    if isinstance(e, ModelUnavailable):
        return ApiError(503, "model_unavailable", "this model's GGUF file is not available")
    return ApiError(500, "generation_failed", "generation failed")


# ---------------------------------------------------------------------------- middleware
class RequestContext:
    """Pure ASGI middleware: request ID, body-size limit, timing and one log line per request.

    The body is read (up to ``max_body_bytes``) before the app sees it, so an oversized request
    gets 413 without being parsed, whatever its ``Content-Length`` claims.
    """

    def __init__(self, app: Any, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        given = headers.get("x-request-id", "")
        rid = given if _REQUEST_ID.match(given) else uuid.uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = rid
        start = time.perf_counter()
        status = 500

        async def send_with_id(message: MutableMapping[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", rid.encode())]
            await send(message)

        try:
            body = b""
            too_big = False
            declared = headers.get("content-length", "")
            if declared.isdigit() and int(declared) > self.max_body_bytes:
                too_big = True
            else:
                more = True
                while more:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    body += message.get("body", b"")
                    more = bool(message.get("more_body", False))
                    if len(body) > self.max_body_bytes:
                        too_big = True
                        break
            if too_big:
                resp = error_response(
                    413,
                    "payload_too_large",
                    f"request body larger than {self.max_body_bytes} bytes",
                    rid,
                )
                await resp(scope, receive, send_with_id)
                return
            sent = False

            async def replay() -> MutableMapping[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, send_with_id)
        finally:
            fields: dict[str, Any] = {
                "request_id": rid,
                "method": scope.get("method"),
                "path": scope.get("path"),
                "status": status,
                "model": state.get("model"),
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            }
            if "payload" in state:
                fields["payload"] = state["payload"]
            log.info("request", extra={"fields": fields})


# ------------------------------------------------------------------------------ services
@dataclass(frozen=True)
class Database:
    schema: TableSchema
    path: Path  # resolved at start-up from the allowlist, never from request input
    ddl: str


@dataclass
class Services:
    api_cfg: ApiConfig
    manager: ModelManager
    databases: dict[str, Database]
    n_test: int
    runs_root: Path | None
    default_model: str


def build_catalog(spider_root: Path, allowed: list[str]) -> dict[str, Database]:
    tables = load_tables(spider_root)
    out: dict[str, Database] = {}
    for db_id in sorted(set(allowed)):
        path = db_path(spider_root, db_id)
        if db_id in tables and path.is_file():
            out[db_id] = Database(tables[db_id], path, serialize_schema(tables[db_id]))
    return out


def build_services(settings: ApiSettings, loader: Loader | None = None) -> Services:
    api_cfg = load_config(settings.api_config, ApiConfig)
    gen_cfg = load_config(Path(api_cfg.gen_config), BaselinesConfig)
    manifest = Manifest.model_validate_json(settings.data_manifest.read_text(encoding="utf-8"))
    test = manifest.splits["test"]
    root = settings.artifact_root
    registry = build_registry(api_cfg, gen_cfg, root if root is not None else Path("_missing_"))
    if loader is None:
        if root is None:

            def loader(_entry: Any) -> Any:
                raise ModelUnavailable("T2S_ARTIFACT_ROOT is not set")

        else:
            loader = llamacpp_loader(root, gen_cfg.max_new_tokens, gen_cfg.seed)
    default = settings.default_model or api_cfg.default_model
    if default not in registry:
        raise ValueError(f"default model {default!r} is not served (models: {list(registry)})")
    return Services(
        api_cfg=api_cfg,
        manager=ModelManager(registry, loader, lock_timeout_s=settings.lock_timeout_s),
        databases=build_catalog(settings.spider_root, test.db_ids),
        n_test=test.n_questions,
        runs_root=(root / gen_cfg.runs_dir) if root is not None else None,
        default_model=default,
    )


def _json_safe(v: Any) -> Any:
    if isinstance(v, bytes):
        return "0x" + v.hex()
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


def _table_info(schema: TableSchema) -> list[s.TableInfo]:
    cols = schema.column_names_original
    pk: set[int] = set()
    for p in schema.primary_keys:
        pk.update(p if isinstance(p, tuple) else (p,))
    tables = []
    for t, name in enumerate(schema.table_names_original):
        own = [i for i, (owner, _) in enumerate(cols) if owner == t]
        fks = [
            s.ForeignKey(
                column=cols[src][1],
                ref_table=schema.table_names_original[cols[ref][0]],
                ref_column=cols[ref][1],
            )
            for src, ref in schema.foreign_keys
            if src in own
        ]
        tables.append(
            s.TableInfo(
                name=name,
                columns=[
                    s.ColumnInfo(name=cols[i][1], type=schema.column_types[i], primary_key=i in pk)
                    for i in own
                ],
                foreign_keys=fks,
            )
        )
    return tables


# ----------------------------------------------------------------------------------- app
def create_app(settings: ApiSettings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or ApiSettings()
    svc = services or build_services(settings)
    app = FastAPI(
        title="text2sql API",
        version=s.API_VERSION,
        description="Text-to-SQL with local GGUF models and a read-only SQLite executor.",
    )
    app.state.services = svc

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestContext, max_body_bytes=settings.max_body_bytes)

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, e: ApiError) -> JSONResponse:
        return error_response(e.status, e.code, e.message, _rid(request))

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, e: RequestValidationError) -> JSONResponse:
        # Field locations and messages only: the rejected input itself is never echoed back.
        parts = []
        for err in e.errors()[:5]:
            loc = ".".join(str(x) for x in err.get("loc", ()) if x != "body")
            parts.append(f"{loc}: {err.get('msg', 'invalid')}" if loc else err.get("msg", ""))
        return error_response(422, "invalid_request", "; ".join(parts), _rid(request))

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, e: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(e.status_code, "http_error")
        return error_response(e.status_code, code, str(e.detail), _rid(request))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, e: Exception) -> JSONResponse:
        log.exception("unhandled error", extra={"fields": {"request_id": _rid(request)}})
        return error_response(500, "internal_error", "internal server error", _rid(request))

    def database(db_id: str) -> Database:
        try:
            return svc.databases[db_id]
        except KeyError:
            raise ApiError(404, "unknown_database", f"unknown database: {db_id}") from None

    # ------------------------------------------------------------------------- routes
    @app.get("/v1/health", response_model=s.Health)
    def health() -> s.Health:
        return s.Health(loaded_model=svc.manager.loaded)

    @app.get("/v1/ready", response_model=s.Ready, responses={503: {"model": s.Ready}})
    def ready() -> JSONResponse:
        entry = svc.manager.registry[svc.default_model]
        reasons = []
        if not entry.available:
            reasons.append(f"default model {svc.default_model} GGUF not available")
        if not svc.databases:
            reasons.append("no databases found")
        body = s.Ready(
            ready=not reasons,
            default_model=svc.default_model,
            default_model_available=entry.available,
            databases=len(svc.databases),
            loaded_model=svc.manager.loaded,
            busy=svc.manager.busy,
            reasons=reasons,
        )
        return JSONResponse(status_code=200 if body.ready else 503, content=body.model_dump())

    @app.get("/v1/models", response_model=s.ModelList)
    def models() -> s.ModelList:
        out = []
        for name, e in svc.manager.registry.items():
            bench = (
                benchmark_status(svc.runs_root, name, e.engine.gguf_sha256, svc.n_test)
                if svc.runs_root is not None
                else s.Benchmark(status="none", n_total=svc.n_test, note="No artifact root.")
            )
            out.append(
                s.ModelInfo(
                    name=name,
                    source=e.engine.source,
                    quant=e.engine.quant,
                    file_name=Path(e.engine.gguf).name,
                    size_bytes=e.size_bytes,
                    sha256=e.engine.gguf_sha256,
                    available=e.available,
                    loaded=svc.manager.loaded == name,
                    default=name == svc.default_model,
                    min_free_gib=e.engine.min_free_gib,
                    benchmark=bench,
                )
            )
        return s.ModelList(
            default_model=svc.default_model, loaded_model=svc.manager.loaded, models=out
        )

    @app.get("/v1/databases", response_model=s.DatabaseList)
    def databases() -> s.DatabaseList:
        return s.DatabaseList(
            databases=[
                s.DatabaseInfo(db_id=k, n_tables=len(d.schema.table_names_original))
                for k, d in svc.databases.items()
            ]
        )

    @app.get("/v1/databases/{db_id}/schema", response_model=s.SchemaInfo)
    def schema(db_id: str = PathParam(pattern=s.IDENT)) -> s.SchemaInfo:
        d = database(db_id)
        return s.SchemaInfo(db_id=db_id, tables=_table_info(d.schema), ddl=d.ddl)

    @app.post("/v1/generate", response_model=s.GenerateResponse)
    async def generate(req: s.GenerateRequest, request: Request) -> s.GenerateResponse:
        rid = _rid(request) or uuid.uuid4().hex
        name = req.model or svc.default_model
        try:
            svc.manager.entry(name)
        except UnknownModel as e:
            raise _model_error(e) from None
        request.state.model = name
        ddl = database(req.db_id).ddl if req.db_id is not None else str(req.schema_ddl)
        if settings.log_payloads:
            request.state.payload = {"question": req.question, "db_id": req.db_id}
        item = PromptItem(rid, build_messages(ddl, req.question))
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(None, svc.manager.generate, name, item)
        done, _ = await asyncio.wait({fut}, timeout=settings.generation_timeout_s)
        if not done:
            # The worker cannot be interrupted; let it finish and drop its result quietly.
            fut.add_done_callback(lambda f: f.cancelled() or f.exception())
            raise ApiError(504, "generation_timeout", "generation took too long")
        try:
            result = fut.result()
        except (UnknownModel, Busy, InsufficientMemory, ModelUnavailable, GenerationFailed) as e:
            raise _model_error(e) from None
        out = result.output
        if out.text is None:
            if out.error and "max_input_tokens" in out.error:
                raise ApiError(422, "prompt_too_long", "question plus schema is too long")
            raise ApiError(500, "generation_failed", "generation failed")
        ex = extract_sql(out.text)
        t = out.timing or {}
        return s.GenerateResponse(
            request_id=rid,
            model=name,
            status="ok" if ex.sql else "no_sql",
            sql=ex.sql,
            format_ok=ex.format_ok,
            raw_output=out.text,
            timing=s.Timing(
                prompt_tokens=t.get("prompt_tokens"),
                gen_tokens=t.get("gen_tokens"),
                stop=t.get("stop"),
                ttft_ms=t.get("ttft_ms"),
                latency_ms=out.latency_ms,
                prompt_tok_s=t.get("prompt_tok_s"),
                decode_tok_s=t.get("decode_tok_s"),
                load_ms=result.load_ms,
            ),
        )

    @app.post("/v1/execute", response_model=s.ExecuteResponse)
    def execute(req: s.ExecuteRequest, request: Request) -> s.ExecuteResponse:
        d = database(req.db_id)
        if settings.log_payloads:
            request.state.payload = {"sql": req.sql, "db_id": req.db_id}
        cfg = svc.api_cfg
        r = execute_read_only(d.path, req.sql, timeout_s=cfg.exec_timeout_s, row_cap=cfg.row_cap)
        if not r.ok:
            if r.error_kind == "timeout":
                raise ApiError(504, "sql_timeout", f"query exceeded {cfg.exec_timeout_s:g}s")
            if r.error_kind == "missing_db":  # server misconfiguration; never reveal the path
                raise ApiError(500, "database_unavailable", "database file is unavailable")
            code = {
                "rejected": "sql_rejected",
                "syntax": "sql_syntax_error",
                "denied": "sql_denied",
            }.get(str(r.error_kind), "sql_execution_error")
            raise ApiError(400, code, str(r.error))
        rows = [[_json_safe(v) for v in row] for row in r.rows]
        return s.ExecuteResponse(
            request_id=_rid(request) or "",
            db_id=req.db_id,
            columns=list(r.columns),
            rows=rows,
            row_count=len(rows),
            truncated=r.truncated,
            elapsed_ms=round(r.elapsed_ms, 3),
        )

    return app


def main() -> None:  # pragma: no cover - thin CLI wrapper, exercised manually
    import argparse

    import uvicorn

    from text2sql.runtime import configure_logging

    p = argparse.ArgumentParser(prog="text2sql.api")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    configure_logging()
    uvicorn.run(create_app(), host=a.host, port=a.port, log_config=None, access_log=False)


if __name__ == "__main__":  # pragma: no cover
    main()
