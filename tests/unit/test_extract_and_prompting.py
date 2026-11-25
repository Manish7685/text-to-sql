from __future__ import annotations

from text2sql.prompting import SYSTEM_PROMPT, build_messages, pad_schema
from text2sql.sql.extract import extract_sql


def test_single_block_is_well_formatted() -> None:
    ex = extract_sql("```sql\nSELECT 1;\n```")
    assert ex.format_ok and ex.sql == "SELECT 1" and ex.n_blocks == 1


def test_text_outside_block_breaks_format_but_keeps_sql() -> None:
    ex = extract_sql("Here you go:\n```sql\nSELECT 1\n```")
    assert not ex.format_ok and ex.sql == "SELECT 1"


def test_two_blocks_break_format_first_is_used() -> None:
    ex = extract_sql("```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```")
    assert not ex.format_ok and ex.sql == "SELECT 1" and ex.n_blocks == 2


def test_no_block_or_empty_block() -> None:
    assert extract_sql("SELECT 1").sql is None
    assert extract_sql("```sql\n\n```").sql is None


def test_messages_shape() -> None:
    msgs = build_messages("CREATE TABLE t (a INT);", "How many?", "SELECT COUNT(*) FROM t")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert "Question: How many?" in msgs[1]["content"]
    assert msgs[2]["content"] == "```sql\nSELECT COUNT(*) FROM t\n```"
    assert len(build_messages("s", "q")) == 2


def test_pad_schema_reaches_target_and_cycles_with_suffix() -> None:
    def words(text: str) -> int:
        return len(text.split())

    distractors = ["CREATE TABLE a (x INT);", "CREATE TABLE b (y INT);"]
    out = pad_schema("CREATE TABLE base (z INT);", distractors, words, 30)
    assert words(out) >= 30
    assert "CREATE TABLE a_1 (x INT);" in out  # second round is renamed
    assert pad_schema("one two three", distractors, words, 2) == "one two three"
