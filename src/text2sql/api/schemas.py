"""Versioned request/response contract of the API (``/v1``; contract I1 for COP).

Every error body has the same shape (:class:`ErrorBody`), whatever the cause, so clients handle
errors in one place. Inputs are validated here, before any model or database is touched:
identifiers are restricted to a safe character set (they are dictionary keys, never paths), and
free text has length limits. A client-supplied schema must be plain ``CREATE TABLE`` statements.
"""

from __future__ import annotations

from typing import Any, Literal

import sqlglot
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlglot import exp
from sqlglot.errors import ParseError

API_VERSION = "v1"
IDENT = r"^[A-Za-z0-9_]{1,64}$"  # db_id and model names: dictionary keys only, never paths
MAX_QUESTION_CHARS = 1_000
MAX_SCHEMA_CHARS = 20_000
MAX_SCHEMA_TABLES = 100
MAX_SQL_CHARS = 10_000


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------- errors
class ErrorDetail(Strict):
    code: str
    message: str
    request_id: str | None = None


class ErrorBody(Strict):
    error: ErrorDetail


# ------------------------------------------------------------------------------- requests
def _not_blank(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("must not be blank")
    return v


def validate_schema_ddl(ddl: str) -> str:
    """Accept only ``CREATE TABLE`` statements (at most :data:`MAX_SCHEMA_TABLES`)."""
    try:
        statements = [s for s in sqlglot.parse(ddl, read="sqlite") if s is not None]
    except ParseError as e:
        raise ValueError("schema_ddl is not valid SQL DDL") from e
    if not statements:
        raise ValueError("schema_ddl has no CREATE TABLE statement")
    if len(statements) > MAX_SCHEMA_TABLES:
        raise ValueError(f"schema_ddl has more than {MAX_SCHEMA_TABLES} tables")
    for s in statements:
        if not (isinstance(s, exp.Create) and str(s.args.get("kind", "")).upper() == "TABLE"):
            raise ValueError("schema_ddl may contain only CREATE TABLE statements")
        if s.expression is not None:  # CREATE TABLE ... AS SELECT
            raise ValueError("schema_ddl may not contain CREATE TABLE ... AS SELECT")
    return ddl


class GenerateRequest(Strict):
    """A question about one of the served databases (``db_id``) or about a schema supplied by
    the client (``schema_ddl``, used by COP). Exactly one of the two."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    db_id: str | None = Field(None, pattern=IDENT)
    schema_ddl: str | None = Field(None, min_length=1, max_length=MAX_SCHEMA_CHARS)
    model: str | None = Field(None, pattern=IDENT)

    _question = field_validator("question")(_not_blank)

    @field_validator("schema_ddl")
    @classmethod
    def _ddl(cls, v: str | None) -> str | None:
        return None if v is None else validate_schema_ddl(v)

    @model_validator(mode="after")
    def _one_schema_source(self) -> GenerateRequest:
        if (self.db_id is None) == (self.schema_ddl is None):
            raise ValueError("give exactly one of db_id or schema_ddl")
        return self


class ExecuteRequest(Strict):
    sql: str = Field(min_length=1, max_length=MAX_SQL_CHARS)
    db_id: str = Field(pattern=IDENT)

    _sql = field_validator("sql")(_not_blank)


# ------------------------------------------------------------------------------ responses
class Health(Strict):
    status: Literal["ok"] = "ok"
    version: str = API_VERSION
    loaded_model: str | None


class Ready(Strict):
    ready: bool
    default_model: str
    default_model_available: bool
    databases: int
    loaded_model: str | None
    busy: bool
    reasons: list[str]


class PilotResult(Strict):
    n: int
    ex: float
    em: float


class Benchmark(Strict):
    """``full``: all test questions generated and scored. ``partial``: a full run was started but
    has not finished (no metrics are shown). ``pilot``: only the 50-question pilot exists.
    ``none``: no benchmark run for this file."""

    status: Literal["full", "partial", "pilot", "none"]
    n_total: int
    n_completed: int | None = None
    ex: float | None = None
    ex_ci95: list[float] | None = None
    em: float | None = None
    median_latency_s: float | None = None
    peak_rss_gib: float | None = None
    pilot: PilotResult | None = None
    note: str


class ModelInfo(Strict):
    name: str
    source: Literal["base", "sft"]
    quant: str
    file_name: str
    size_bytes: int | None
    sha256: str | None
    available: bool
    loaded: bool
    default: bool
    min_free_gib: float
    benchmark: Benchmark


class ModelList(Strict):
    default_model: str
    loaded_model: str | None
    models: list[ModelInfo]


class DatabaseInfo(Strict):
    db_id: str
    n_tables: int


class DatabaseList(Strict):
    databases: list[DatabaseInfo]


class ColumnInfo(Strict):
    name: str
    type: str
    primary_key: bool


class ForeignKey(Strict):
    column: str
    ref_table: str
    ref_column: str


class TableInfo(Strict):
    name: str
    columns: list[ColumnInfo]
    foreign_keys: list[ForeignKey]


class SchemaInfo(Strict):
    db_id: str
    tables: list[TableInfo]
    ddl: str  # exactly the schema text the model sees


class Timing(Strict):
    prompt_tokens: int | None = None
    gen_tokens: int | None = None
    stop: str | None = None
    ttft_ms: float | None = None
    latency_ms: float | None = None
    prompt_tok_s: float | None = None
    decode_tok_s: float | None = None
    load_ms: float | None = None  # model load time if this request loaded the model


class GenerateResponse(Strict):
    request_id: str
    model: str
    status: Literal["ok", "no_sql"]
    sql: str | None
    format_ok: bool
    raw_output: str
    timing: Timing


class ExecuteResponse(Strict):
    request_id: str
    db_id: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    elapsed_ms: float
