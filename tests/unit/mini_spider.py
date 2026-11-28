"""A miniature Spider (same file layout, three tiny databases) for CPU tests (no download)."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

# db_id -> (DDL, rows). Two "train" databases and one "dev" database, like Spider's split.
_DBS = {
    "shop": (
        "CREATE TABLE store (store_id INTEGER PRIMARY KEY, city TEXT);"
        "CREATE TABLE sale (sale_id INTEGER PRIMARY KEY, store_id INTEGER, amount REAL,"
        " FOREIGN KEY (store_id) REFERENCES store(store_id));"
        "INSERT INTO store VALUES (1,'Oslo'),(2,'Lima');"
        "INSERT INTO sale VALUES (1,1,10.0),(2,1,5.0),(3,2,7.5);"
    ),
    "zoo": (
        'CREATE TABLE animal (animal_id INTEGER PRIMARY KEY, name TEXT, "From" TEXT);'
        "INSERT INTO animal VALUES (1,'Ada','Peru'),(2,'Bo','Chad');"
    ),
    "school": (
        "CREATE TABLE student (student_id INTEGER, course_id INTEGER, grade INTEGER,"
        " PRIMARY KEY (student_id, course_id));"
        "INSERT INTO student VALUES (1,1,90),(1,2,80),(2,1,70);"
    ),
}

TABLES = [
    {
        "db_id": "shop",
        "table_names": ["store", "sale"],
        "table_names_original": ["store", "sale"],
        "column_names": [[-1, "*"], [0, "store id"], [0, "city"], [1, "sale id"], [1, "store id"],
                         [1, "amount"]],
        "column_names_original": [[-1, "*"], [0, "store_id"], [0, "city"], [1, "sale_id"],
                                  [1, "store_id"], [1, "amount"]],
        "column_types": ["text", "number", "text", "number", "number", "number"],
        "primary_keys": [1, 3],
        "foreign_keys": [[4, 1]],
    },
    {
        "db_id": "zoo",
        "table_names": ["animal"],
        "table_names_original": ["animal"],
        "column_names": [[-1, "*"], [0, "animal id"], [0, "name"], [0, "from"]],
        "column_names_original": [[-1, "*"], [0, "animal_id"], [0, "name"], [0, "From"]],
        "column_types": ["text", "number", "text", "others"],
        "primary_keys": [1],
        "foreign_keys": [],
    },
    {
        "db_id": "school",
        "table_names": ["student"],
        "table_names_original": ["student"],
        "column_names": [[-1, "*"], [0, "student id"], [0, "course id"], [0, "grade"]],
        "column_names_original": [[-1, "*"], [0, "student_id"], [0, "course_id"], [0, "grade"]],
        "column_types": ["text", "number", "number", "number"],
        "primary_keys": [[1, 2]],
        "foreign_keys": [],
    },
]  # fmt: skip


def _example(db: str, question: str, query: str) -> dict[str, object]:
    return {"db_id": db, "question": question, "query": query, "query_toks": query.split(),
            "query_toks_no_value": [], "question_toks": question.split(), "sql": {}}  # fmt: skip


TRAIN = [
    _example("shop", "How many stores are there?", "SELECT count(*) FROM store"),
    _example("shop", "Total sales per city?",
             "SELECT T1.city, sum(T2.amount) FROM store AS T1 JOIN sale AS T2 "
             "ON T1.store_id = T2.store_id GROUP BY T1.city"),
    _example("shop", "Broken gold", "SELECT nope FROM missing_table"),
    _example("zoo", "Names of animals?", "SELECT name FROM animal"),
    _example("zoo", "Name of animal 1?", "SELECT name FROM animal WHERE animal_id = 1"),
]  # fmt: skip
DEV = [
    _example("school", "Average grade?", "SELECT avg(grade) FROM student"),
    _example("school", "Students with grade above 75?",
             "SELECT student_id FROM student WHERE grade > 75 ORDER BY student_id"),
]  # fmt: skip


def build_spider(root: Path, train: list[dict[str, object]] | None = None,
                 dev: list[dict[str, object]] | None = None) -> Path:  # fmt: skip
    """Write a miniature ``spider_data`` directory and return its path."""
    data = root / "spider_data"
    for db, script in _DBS.items():
        d = data / "database" / db
        d.mkdir(parents=True)
        conn = sqlite3.connect(d / f"{db}.sqlite")
        conn.executescript(script)
        conn.commit()
        conn.close()
    (data / "tables.json").write_text(json.dumps(TABLES), encoding="utf-8")
    (data / "train_spider.json").write_text(json.dumps(TRAIN if train is None else train), "utf-8")
    (data / "dev.json").write_text(json.dumps(DEV if dev is None else dev), encoding="utf-8")
    (data / "README.txt").write_text("miniature Spider for tests\n", encoding="utf-8")
    return data


def zip_spider(data: Path, zip_path: Path) -> Path:
    """Zip like the official file, including macOS junk and a path-traversal entry."""
    with zipfile.ZipFile(zip_path, "w") as z:
        for p in sorted(data.rglob("*")):
            if p.is_file():
                z.write(p, Path("spider_data") / p.relative_to(data))
        z.writestr("__MACOSX/spider_data/._dev.json", b"junk")
        z.writestr("spider_data/.DS_Store", b"junk")
        z.writestr("spider_data/../evil.txt", b"must never be written")
    return zip_path
