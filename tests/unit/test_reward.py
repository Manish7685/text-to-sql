"""SQL-4 reward: every component, every anti-hacking guard (P1-R05...R09)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from text2sql.config import DataConfig, RewardConfig, config_hash
from text2sql.data.spider import TABLES_FILE, SpiderExample
from text2sql.eval.official import SpiderEvaluator
from text2sql.train.reward import RewardModel, guards, jaccard_rows, selected_columns

CITY = "SELECT city FROM store"


def _ex(i: str, sql: str, db: str = "shop") -> SpiderExample:
    return SpiderExample(id=i, db_id=db, question="q", query=sql)


EXAMPLES = [
    _ex("city", CITY),
    _ex("count", "SELECT count(*) FROM store"),
    _ex("ordered", "SELECT city FROM store ORDER BY city"),
    _ex("two", "SELECT store_id, amount FROM sale"),
    _ex("empty", "SELECT city FROM store WHERE city = 'Nowhere'"),
    _ex("broken", "SELECT nope FROM missing_table"),
]


@pytest.fixture
def rm(mini_spider: Path) -> RewardModel:
    ev = SpiderEvaluator(mini_spider / TABLES_FILE, value_placeholder=False)
    return RewardModel(EXAMPLES, mini_spider, ev, RewardConfig(timeout_s=5))


def block(sql: str) -> str:
    return f"```sql\n{sql}\n```"


def test_gold_is_worth_full_marks_and_unusable_gold_is_rejected(rm: RewardModel) -> None:
    for e in EXAMPLES[:4]:
        assert rm.score(e.id, block(e.query)).total == pytest.approx(1.3)
    assert rm.rejected["empty"] == "empty gold result"  # any empty result would match it
    assert rm.rejected["broken"].startswith("gold failed")
    assert set(rm.golds) == {"city", "count", "ordered", "two"}


def test_format_component(rm: RewardModel) -> None:
    assert rm.score("city", block(CITY)).format == 1
    chatty = rm.score("city", "Sure! " + block(CITY))
    assert chatty.format == 0 and chatty.match == 1
    assert rm.score("city", block(CITY) + "\n" + block(CITY)).format == 0
    none = rm.score("city", CITY)  # no block: nothing is executed
    assert none.total == 0 and none.sql is None


def test_validity_component(rm: RewardModel) -> None:
    bad = rm.score("city", block("SELECT nope FROM store"))
    assert bad.validity == 0 and bad.error is not None and bad.total == pytest.approx(0.1)
    assert rm.score("city", block("SELEC city")).validity == 0
    ok = rm.score("city", block("SELECT store_id FROM store"))
    assert ok.validity == 1 and ok.match == 0


def test_match_follows_the_harness_rules(rm: RewardModel) -> None:
    assert rm.score("city", block("SELECT city FROM store ORDER BY city DESC")).match == 1
    assert rm.score("ordered", block("SELECT city FROM store ORDER BY city DESC")).match == 0
    assert rm.score("city", block("SELECT DISTINCT city FROM store")).match == 1


def test_partial_credit_only_without_a_match_and_never_outranks_one(rm: RewardModel) -> None:
    half = rm.score("city", block("SELECT city FROM store WHERE store_id = 1"))
    assert half.match == 0 and half.partial == pytest.approx(0.5 * 1 + 0.5 * 0.5)
    assert rm.score("city", block(CITY)).partial == 0
    worst_match = rm.score("city", "text " + block(CITY)).total
    c = RewardConfig()
    assert worst_match == pytest.approx(1.2)
    assert worst_match > c.w_format + c.w_validity + c.w_partial
    with pytest.raises(ValueError, match="outscore"):
        RewardConfig(w_match=0.3, w_partial=0.3)


@pytest.mark.parametrize(
    ("example", "sql", "guard"),
    [
        ("count", "SELECT 2", "no_table"),
        ("count", "SELECT 2 FROM store", "constant_select"),
        ("count", "SELECT 2 AS n FROM store LIMIT 1", "constant_select"),
        ("count", "SELECT 2 UNION SELECT 2 FROM store", "constant_select"),
        ("city", "SELECT 'Oslo' UNION SELECT 'Lima'", "no_table"),
    ],
)
def test_constant_queries_earn_only_format(
    rm: RewardModel, example: str, sql: str, guard: str
) -> None:
    p = rm.score(example, block(sql))
    assert guard in p.guards
    assert (p.validity, p.match, p.partial) == (0, 0, 0) and p.total == pytest.approx(0.1)


def test_real_queries_do_not_trip_the_constant_guard() -> None:
    for sql in (
        "SELECT count(*) FROM t",
        "SELECT max(a) FROM t",
        "SELECT (SELECT count(*) FROM t) - 1 FROM u",
        "SELECT a + 1 FROM t",
        "SELECT * FROM t",
        "SELECT a FROM t EXCEPT SELECT b FROM u",
    ):
        assert guards(sql) == ()


def test_row_farming_and_limit_tricks_get_no_partial_credit(rm: RewardModel) -> None:
    cross = rm.score("city", block("SELECT s.city FROM store s, sale a, sale b"))
    assert "too_many_rows" in cross.guards and cross.partial == 0  # 18 rows > 5 x 2
    empty = rm.score("city", block("SELECT city FROM store LIMIT 0"))
    assert "empty_result" in empty.guards and empty.partial == 0
    star = rm.score("city", block("SELECT * FROM store"))
    assert star.partial == 0 and star.match == 0  # neither its column list nor its rows overlap


@pytest.mark.parametrize(
    "sql",
    [
        f"{CITY}; SELECT 1 FROM store",
        "DROP TABLE store",
        "DELETE FROM store",
        "INSERT INTO store VALUES (9,'x')",
        "PRAGMA table_info(store)",
        "ATTACH DATABASE 'x.db' AS x",
    ],
)
def test_hostile_statements_are_worth_nothing_and_change_nothing(
    rm: RewardModel, mini_spider: Path, sql: str
) -> None:
    p = rm.score("city", block(sql))
    assert (p.validity, p.match, p.partial) == (0, 0, 0)
    conn = sqlite3.connect(mini_spider / "database" / "shop" / "shop.sqlite")
    assert conn.execute("SELECT count(*) FROM store").fetchone() == (2,)
    conn.close()


def test_runaway_queries_time_out(mini_spider: Path) -> None:
    ev = SpiderEvaluator(mini_spider / TABLES_FILE, value_placeholder=False)
    quick = RewardModel(EXAMPLES[:1], mini_spider, ev, RewardConfig(timeout_s=0.3))
    loop = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(x) FROM c"
    p = quick.score("city", block(loop))
    assert p.validity == 0 and p.match == 0


def test_setting_and_helpers(mini_spider: Path) -> None:
    with pytest.raises(ValueError, match="value_placeholder"):
        RewardModel([], mini_spider, SpiderEvaluator(mini_spider / TABLES_FILE), RewardConfig())
    assert selected_columns("SELECT T1.City AS c, count(*) FROM store T1") == {"city", "count(*)"}
    assert selected_columns("SELECT a FROM t UNION SELECT b FROM u") == {"a"}
    assert selected_columns("not sql at all (") == frozenset()
    assert jaccard_rows([(1,), (1,), (2,)], [(1,), (3,)]) == pytest.approx(1 / 4)  # multiset
    assert jaccard_rows([(1, "a")], [("a", 1)]) == 0 and jaccard_rows([], []) == 0
    assert DataConfig.model_fields and config_hash(RewardConfig())  # config stays hashable
