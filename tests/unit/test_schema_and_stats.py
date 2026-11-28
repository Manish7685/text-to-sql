"""Schema serializer and dataset statistics on the miniature Spider."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from text2sql.data.schema import quote_identifier, serialize_schema
from text2sql.data.spider import load_examples, load_tables
from text2sql.data.stats import CONSTRUCTS, split_stats, sql_constructs


def test_serializer_is_deterministic_with_keys(mini_spider: Path) -> None:
    shop = load_tables(mini_spider)["shop"]
    text = serialize_schema(shop)
    assert text == serialize_schema(shop)
    assert text.index("CREATE TABLE store") < text.index("CREATE TABLE sale")  # tables.json order
    assert "  PRIMARY KEY (store_id)" in text
    assert "  FOREIGN KEY (store_id) REFERENCES store(store_id)" in text
    assert "amount NUMBER" in text


def test_serializer_composite_key_quoting_and_types(mini_spider: Path) -> None:
    tables = load_tables(mini_spider)
    assert "PRIMARY KEY (student_id, course_id)" in serialize_schema(tables["school"])
    zoo = serialize_schema(tables["zoo"])
    assert '  "From",\n  PRIMARY KEY (animal_id)' in zoo  # keyword quoted; "others" has no type


def test_serializer_output_is_valid_sqlite(mini_spider: Path) -> None:
    for schema in load_tables(mini_spider).values():
        conn = sqlite3.connect(":memory:")
        conn.executescript(serialize_schema(schema))
        conn.close()


def test_table_subset_drops_dangling_foreign_keys(mini_spider: Path) -> None:
    shop = load_tables(mini_spider)["shop"]
    only_sale = serialize_schema(shop, tables=[1])
    assert "CREATE TABLE store" not in only_sale and "FOREIGN KEY" not in only_sale


@pytest.mark.parametrize(
    ("name", "quoted"),
    [("city", "city"), ("Date", "Date"), ("text", "text"), ("From", '"From"'),
     ("Home Town", '"Home Town"'), ("18_49_Rating", '"18_49_Rating"'), ('a"b', '"a""b"')],
)  # fmt: skip
def test_quote_identifier_only_when_sqlite_needs_it(name: str, quoted: str) -> None:
    assert quote_identifier(name) == quoted


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT count(*) FROM t", {"aggregate"}),
        ("SELECT a FROM t JOIN u ON t.x = u.x WHERE b > 1", {"join", "where"}),
        ("SELECT a, count(*) FROM t GROUP BY a HAVING count(*) > 1 ORDER BY a LIMIT 3",
         {"group_by", "having", "order_by", "limit", "aggregate"}),
        ("SELECT DISTINCT a FROM t WHERE b LIKE '%x%'", {"distinct", "where", "like"}),
        ("SELECT a FROM t WHERE b IN (SELECT b FROM u)", {"where", "nested_select"}),
        ("SELECT a FROM t UNION SELECT a FROM u", {"set_operation"}),
        ("SELECT 'order by' FROM t", set()),
        ("SELEC broken", set()),  # parses as an alias, no constructs
        ("SELECT ((", set()),  # parse error
    ],
)  # fmt: skip
def test_sql_constructs(sql: str, expected: set[str]) -> None:
    assert sql_constructs(sql) == expected


def test_split_stats(mini_spider: Path) -> None:
    examples = load_examples(mini_spider, "train_spider.json")
    s = split_stats(examples, load_tables(mini_spider))
    assert s["n_questions"] == 5 and s["n_databases"] == 2
    assert s["questions_per_database"] == {"min": 2.0, "median": 2.5, "mean": 2.5, "max": 3.0}
    assert set(s["construct_share"]) == set(CONSTRUCTS)
    assert s["construct_share"]["join"] == 0.2 and s["construct_share"]["group_by"] == 0.2
    assert s["tables_per_database"]["max"] == 2.0  # shop
    assert split_stats([], {})["n_questions"] == 0
