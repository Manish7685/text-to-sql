"""Vendored official Spider evaluator: integrity, isolated loading, EM, difficulty, EX helpers."""

from __future__ import annotations

import functools
import hashlib
import sys
from pathlib import Path

import pytest

from text2sql.data.spider import db_path
from text2sql.eval import official
from text2sql.eval.official import OFFICIAL_DIR, VENDORED_BLOBS, SpiderEvaluator


def _git_blob_sha(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def test_vendored_files_are_byte_identical_to_upstream() -> None:
    for name, blob in VENDORED_BLOBS.items():
        assert _git_blob_sha(OFFICIAL_DIR / name) == blob, name
    assert official.UPSTREAM_COMMIT.startswith("e97acc5")


def test_loading_never_shadows_other_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    monkeypatch.setitem(sys.modules, "parse", sentinel)  # e.g. the PyPI package "parse"
    official.load.cache_clear()
    try:
        o = official.load()
        assert sys.modules["parse"] is sentinel
        assert all(n not in sys.modules for n in ("process_sql", "exec_eval", "evaluation"))
        assert hasattr(o.evaluation, "Evaluator") and hasattr(o.exec_eval, "result_eq")
    finally:
        official.load.cache_clear()


def test_tokenizer_runs_without_punkt_data() -> None:
    tok = official.load().process_sql.word_tokenize
    assert isinstance(tok, functools.partial) and tok.keywords == {"preserve_line": True}
    assert official.load().process_sql.tokenize("SELECT count(*) FROM t WHERE a >= 'x'") == [
        "select",
        "count",
        "(",
        "*",
        ")",
        "from",
        "t",
        "where",
        "a",
        ">=",
        '"x"',
    ]


@pytest.fixture
def ev(mini_spider: Path) -> SpiderEvaluator:
    return SpiderEvaluator(mini_spider / "tables.json")


def _em(ev: SpiderEvaluator, root: Path, pred: str, gold: str, db: str = "shop") -> bool:
    return ev.exact_match(pred, gold, db, db_path(root, db)).exact


def test_exact_match_follows_official_semantics(ev: SpiderEvaluator, mini_spider: Path) -> None:
    gold = "SELECT T1.city FROM store AS T1 JOIN sale AS T2 ON T1.store_id = T2.store_id"
    assert _em(ev, mini_spider, gold, gold)
    renamed = "SELECT a.city FROM store AS a JOIN sale AS b ON a.store_id = b.store_id"
    assert _em(ev, mini_spider, renamed, gold)  # aliases do not matter
    assert _em(ev, mini_spider, "select CITY from STORE", "SELECT city FROM store")  # case
    # Values are ignored by the official EM (DISABLE_VALUE): a known limitation of EM.
    assert _em(
        ev,
        mini_spider,
        "SELECT city FROM store WHERE store_id = 2",
        "SELECT city FROM store WHERE store_id = 1",
    )
    wrong = ev.exact_match(
        "SELECT store_id FROM store", "SELECT city FROM store", "shop", db_path(mini_spider, "shop")
    )
    assert not wrong.exact and wrong.parsed and wrong.partial_f1["select"] == 0.0


def test_unparsable_prediction_scores_zero(ev: SpiderEvaluator, mini_spider: Path) -> None:
    r = ev.exact_match(
        "SELECT FROM WHERE", "SELECT city FROM store", "shop", db_path(mini_spider, "shop")
    )
    assert not r.exact and not r.parsed


def test_difficulty_levels(ev: SpiderEvaluator, mini_spider: Path) -> None:
    shop = db_path(mini_spider, "shop")
    assert ev.difficulty("SELECT count(*) FROM store", shop) == "easy"
    join_group = (
        "SELECT T1.city, sum(T2.amount) FROM store AS T1 JOIN sale AS T2 "
        "ON T1.store_id = T2.store_id GROUP BY T1.city"
    )
    assert ev.difficulty(join_group, shop) == "medium"
    nested = (
        "SELECT city FROM store WHERE store_id IN (SELECT store_id FROM sale) "
        "INTERSECT SELECT city FROM store WHERE city LIKE 'O%' ORDER BY city LIMIT 1"
    )
    assert ev.difficulty(nested, shop) == "extra"


def test_execution_inputs_mirror_upstream(mini_spider: Path) -> None:
    ev = SpiderEvaluator(mini_spider / "tables.json")
    p, _g, order = ev.execution_inputs(
        "SELECT DISTINCT city FROM store WHERE x > = 1", "SELECT city FROM store ORDER BY city"
    )
    assert "distinct" not in p.lower() and ">=" in p and order is True
    assert (
        ev.execution_inputs("SELECT market_value FROM t", "SELECT 1")[0] == "SELECT market_1 FROM t"
    )
    off = SpiderEvaluator(mini_spider / "tables.json", value_placeholder=False)
    assert (
        off.execution_inputs("SELECT market_value FROM t", "SELECT 1")[0]
        == "SELECT market_value FROM t"
    )
    assert off.exact_match(
        "SELECT city FROM store", "SELECT city FROM store", "shop", db_path(mini_spider, "shop")
    ).exact


def test_results_equal_is_the_official_denotation_rule(ev: SpiderEvaluator) -> None:
    gold = [(1, "a"), (2, "b")]
    assert ev.results_equal(gold, [("b", 2), ("a", 1)], order_matters=False)  # columns + rows
    assert not ev.results_equal(gold, [(2, "b"), (1, "a")], order_matters=True)
    assert not ev.results_equal(gold, [(1, "a")], order_matters=False)
    assert not ev.results_equal([(1,), (1,)], [(1,), (2,)], order_matters=False)  # bag semantics
    assert ev.results_equal([], [], order_matters=False)


def test_schema_reading_leaves_database_unchanged(ev: SpiderEvaluator, mini_spider: Path) -> None:
    shop = db_path(mini_spider, "shop")
    before = hashlib.sha256(shop.read_bytes()).hexdigest()
    ev.difficulty("SELECT count(*) FROM store", shop)
    assert hashlib.sha256(shop.read_bytes()).hexdigest() == before
    with pytest.raises(FileNotFoundError):
        ev.difficulty("SELECT 1", mini_spider / "database" / "nope" / "nope.sqlite")
    assert not (mini_spider / "database" / "nope").exists()
