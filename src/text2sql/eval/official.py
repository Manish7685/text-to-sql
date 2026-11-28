"""Adapter for the official Spider evaluator (vendored, byte-identical, in ``spider_official/``).

Source: https://github.com/taoyds/test-suite-sql-eval at commit ``e97acc5`` (Apache-2.0). The
files are loaded from disk unchanged; this module is the only place that touches them.

What is used from upstream, and how:

* **Exact-set match (EM)** - ``process_sql.get_sql`` + ``Evaluator.eval_exact_match`` with the
  foreign-key map from ``tables.json``, exactly as ``evaluation.evaluate`` does for
  ``--etype match`` (values ignored, ``DISABLE_VALUE``/``DISABLE_DISTINCT`` as upstream). A
  prediction that cannot be parsed scores 0, as upstream (it is compared as an empty query).
* **Difficulty** - ``Evaluator.eval_hardness`` (easy / medium / hard / extra).
* **Execution match** - upstream's preprocessing (``value``->``1``, ``postprocess``,
  ``remove_distinct``, ``replace_cur_year``) and its denotation comparison ``result_eq`` (bag of
  rows, column order permutable, row order only when the gold query has ``order by``). The SQL
  itself is **not** run by upstream's ``exec_on_db``, which opens a writable connection with no
  authorizer; the harness runs it through :mod:`text2sql.sql.executor` instead.

Two deliberate adaptations, both here and not in the vendored files:

1. ``process_sql`` tokenizes with ``nltk.word_tokenize(..., preserve_line=True)``. Upstream's
   default first runs Punkt sentence splitting, which needs a separate ``punkt_tab`` download;
   ``preserve_line`` skips it. On all 11,840 Spider SQL strings (train, others, dev, test) the two
   give identical tokens (checked 2026-11-25, nltk 3.9.2), and it keeps runs download-free.
2. The vendored modules use flat imports (``from process_sql import ...``). They are registered
   under those bare names only while they load, then the names are removed again, so another
   installed package called ``parse`` is never shadowed.
"""

from __future__ import annotations

import copy
import functools
import importlib.util
import sys
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from nltk import word_tokenize

OFFICIAL_DIR = Path(__file__).parent / "spider_official"
UPSTREAM_REPO = "https://github.com/taoyds/test-suite-sql-eval"
UPSTREAM_COMMIT = "e97acc546ecbee8fa27fa8dbf025ef61493a876c"
# git blob SHA-1 of each vendored file at UPSTREAM_COMMIT (``git hash-object``), checked by tests.
VENDORED_BLOBS = {
    "evaluation.py": "fae509c6c3afe60635e0ae9971c2204be7637005",
    "process_sql.py": "fd93ea287dd80f7518c995767917a4cc1012d626",
    "exec_eval.py": "9bc34ba75eff4446223248fefb99fc429b7d23e7",
    "parse.py": "5271f5f86c9de2e0171cad8c690d7a885752f7e0",
    "LICENSE": "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64",
}
_LOAD_ORDER = ("process_sql", "parse", "exec_eval", "evaluation")
_PKG = "text2sql.eval.spider_official"
_lock = threading.Lock()
Difficulty = str  # "easy" | "medium" | "hard" | "extra"

# The empty SQL upstream substitutes for an unparsable prediction (evaluation.evaluate).
_EMPTY_SQL: dict[str, Any] = {
    "except": None,
    "from": {"conds": [], "table_units": []},
    "groupBy": [],
    "having": [],
    "intersect": None,
    "limit": None,
    "orderBy": [],
    "select": [False, []],
    "union": None,
    "where": [],
}


@dataclass(frozen=True)
class Official:
    process_sql: ModuleType
    exec_eval: ModuleType
    evaluation: ModuleType


@functools.cache
def load() -> Official:
    """Load the vendored modules once (thread-safe), with the tokenizer adaptation applied."""
    with _lock:
        saved = {name: sys.modules.get(name) for name in _LOAD_ORDER}
        modules: dict[str, ModuleType] = {}
        try:
            for name in _LOAD_ORDER:
                spec = importlib.util.spec_from_file_location(
                    f"{_PKG}.{name}", OFFICIAL_DIR / f"{name}.py"
                )
                if spec is None or spec.loader is None:
                    raise ImportError(f"cannot load vendored {name}.py from {OFFICIAL_DIR}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module  # what the vendored flat imports look up
                sys.modules[f"{_PKG}.{name}"] = module
                with warnings.catch_warnings():
                    # Upstream regexes like "\d" are not raw strings: SyntaxWarning on 3.12+,
                    # harmless; the files stay byte-identical, so the warning is silenced here.
                    warnings.simplefilter("ignore", SyntaxWarning)
                    spec.loader.exec_module(module)
                modules[name] = module
        finally:
            for name, previous in saved.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous
    process_sql = modules["process_sql"]
    process_sql.word_tokenize = functools.partial(word_tokenize, preserve_line=True)  # type: ignore[attr-defined]
    return Official(process_sql, modules["exec_eval"], modules["evaluation"])


@dataclass(frozen=True)
class ExactMatch:
    exact: bool
    parsed: bool  # False if upstream could not parse the prediction (it then scores 0)
    partial_f1: dict[str, float]  # upstream's per-component F1 (select, where, group, ...)


class SpiderEvaluator:
    """Exact match, difficulty and execution preprocessing for one Spider copy.

    ``tables_json`` is the official ``tables.json`` (foreign-key maps, as upstream). Schemas are
    read from each database with upstream's ``get_schema``; only existing files are ever passed
    to it, so it can never create a database.
    """

    def __init__(self, tables_json: Path, *, value_placeholder: bool = True) -> None:
        """``value_placeholder`` keeps upstream's ``pred.replace("value", "1")`` (default, as the
        official script). It exists for systems that emit the literal placeholder ``value``, and
        it also corrupts real column names such as ``market_value``. No Spider dev gold query
        contains "value", so test scores are unaffected; train/val gold checks need it off."""
        self._o = load()
        self.value_placeholder = value_placeholder
        self._kmaps = self._o.evaluation.build_foreign_key_map_from_json(str(tables_json))
        self._schemas: dict[str, Any] = {}

    def _placeholder(self, pred_sql: str) -> str:
        return pred_sql.replace("value", "1") if self.value_placeholder else pred_sql

    def _schema(self, db_path: Path) -> Any:
        key = str(db_path)
        if key not in self._schemas:
            if not db_path.is_file():
                raise FileNotFoundError(db_path)
            self._schemas[key] = self._o.process_sql.Schema(self._o.process_sql.get_schema(key))
        return self._schemas[key]

    def parse(self, sql: str, db_path: Path) -> dict[str, Any]:
        """Upstream's parsed SQL dict (raises on SQL upstream cannot parse)."""
        return self._o.process_sql.get_sql(self._schema(db_path), sql)  # type: ignore[no-any-return]

    def difficulty(self, gold_sql: str, db_path: Path) -> Difficulty:
        sql = self.parse(gold_sql, db_path)
        return self._o.evaluation.Evaluator().eval_hardness(sql)  # type: ignore[no-any-return]

    def exact_match(self, pred_sql: str, gold_sql: str, db_id: str, db_path: Path) -> ExactMatch:
        """``--etype match`` for one example, following ``evaluation.evaluate`` line by line."""
        ev = self._o.evaluation
        pred_sql = self._placeholder(pred_sql)
        schema = self._schema(db_path)
        g_sql = self._o.process_sql.get_sql(schema, gold_sql)
        parsed = True
        try:
            p_sql = self._o.process_sql.get_sql(schema, pred_sql)
        except Exception:  # upstream: any parse failure -> compare against an empty query
            parsed = False
            p_sql = copy.deepcopy(_EMPTY_SQL)
        kmap = self._kmaps[db_id]
        g_valid = ev.build_valid_col_units(g_sql["from"]["table_units"], schema)
        g_sql = ev.rebuild_sql_col(g_valid, ev.rebuild_sql_val(g_sql), kmap)
        p_valid = ev.build_valid_col_units(p_sql["from"]["table_units"], schema)
        p_sql = ev.rebuild_sql_col(p_valid, ev.rebuild_sql_val(p_sql), kmap)
        evaluator = ev.Evaluator()
        exact = bool(evaluator.eval_exact_match(p_sql, g_sql))
        partial = {k: float(v["f1"]) for k, v in evaluator.partial_scores.items()}
        return ExactMatch(exact=exact, parsed=parsed, partial_f1=partial)

    # ------------------------------------------------------------------ execution match
    def execution_inputs(self, pred_sql: str, gold_sql: str) -> tuple[str, str, bool]:
        """Upstream's preprocessing before execution: (pred, gold, order_matters).

        Mirrors ``evaluation.evaluate`` (``value``->``1``) and ``exec_eval.eval_exec_match`` with
        its defaults (``keep_distinct=False``, so DISTINCT is removed from both queries) and
        ``exec_on_db_`` (``replace_cur_year``).
        """
        x = self._o.exec_eval
        p, g = x.postprocess(self._placeholder(pred_sql)), x.postprocess(gold_sql)
        p, g = x.remove_distinct(p), x.remove_distinct(g)
        order_matters = "order by" in g.lower()
        return x.replace_cur_year(p), x.replace_cur_year(g), order_matters

    def results_equal(
        self,
        gold_rows: list[tuple[Any, ...]],
        pred_rows: list[tuple[Any, ...]],
        order_matters: bool,
    ) -> bool:
        """Upstream's denotation comparison ``exec_eval.result_eq``."""
        return bool(self._o.exec_eval.result_eq(gold_rows, pred_rows, order_matters=order_matters))
