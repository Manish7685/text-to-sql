"""SQL-4: schema variants, prompt selection, hacking audit, GRPO report and ablation table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from text2sql.config import (
    BaselinesConfig,
    DataConfig,
    GRPOConfig,
    HFEngine,
    config_hash,
    load_config,
)
from text2sql.data.spider import (
    Manifest,
    SpiderExample,
    build_manifest,
    db_path,
    load_tables,
    split_examples,
)
from text2sql.data.variants import gold_columns, gold_tables, sample_block, variant_ddl
from text2sql.eval import __main__ as eval_cli
from text2sql.eval.ablation import ablation, to_markdown
from text2sql.eval.records import ItemResult, RunMeta, dump_json, write_jsonl
from text2sql.generate.prompts import build_prompt_items
from text2sql.train import __main__ as train_cli
from text2sql.train import runlog
from text2sql.train.grpo_data import (
    audit,
    audit_sample,
    component_curves,
    latest_per_step,
    patterns,
    prompt_stats,
    select_prompts,
    stratified_candidates,
)

ROOT = Path(__file__).resolve().parents[2]
GOLD = (
    "SELECT T1.city, sum(T2.amount) FROM store AS T1 JOIN sale AS T2 ON T1.store_id = T2.store_id"
)


def _manifest(mini_spider: Path) -> Manifest:
    cfg = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    return build_manifest(mini_spider, cfg, config_hash(cfg))


# ----------------------------------------------------------------------------- variants
def test_schema_variants(mini_spider: Path) -> None:
    shop = load_tables(mini_spider)["shop"]
    db = db_path(mini_spider, "shop")
    one = "SELECT city FROM store WHERE city = 'Oslo'"
    assert gold_tables(one, shop) == [0]
    full = variant_ddl("full", shop, one, db)
    tables = variant_ddl("tables", shop, one, db)
    assert "CREATE TABLE sale" in full and "CREATE TABLE sale" not in tables
    cols = variant_ddl("columns", shop, GOLD, db)
    assert "amount" in cols and "city" in cols and "store_id" in cols  # used columns and keys
    count_only = variant_ddl("columns", shop, "SELECT count(*) FROM store", db)
    assert "store_id" in count_only and "city" not in count_only
    star = variant_ddl("columns", shop, "SELECT * FROM store", db)
    assert "city" in star and "store_id" in star
    with pytest.raises(ValueError, match="no schema table"):
        variant_ddl("tables", shop, "SELECT 1", db)


def test_double_quoted_columns_and_keyless_tables_are_never_dropped(mini_spider: Path) -> None:
    zoo = load_tables(mini_spider)["zoo"]
    names = zoo.column_names_original
    kept = gold_columns('SELECT "From" FROM animal', zoo, [0])
    assert "From" in {names[i][1] for i in kept}
    keyless = zoo.model_copy(update={"primary_keys": [], "foreign_keys": []})
    assert len(gold_columns("SELECT count(*) FROM animal", keyless, [0])) == 1


def test_sample_rows_are_labelled_by_column_name(mini_spider: Path) -> None:
    shop = load_tables(mini_spider)["shop"]
    db = db_path(mini_spider, "shop")
    assert sample_block(shop, 0, db) == (
        "/* example rows:\nstore_id | city\n1 | Oslo\n2 | Lima\n*/"
    )
    swapped = shop.model_copy(
        update={
            "column_names_original": [shop.column_names_original[i] for i in (0, 2, 1, 3, 4, 5)]
        }
    )  # tables.json order differs from the database: values must follow the header
    assert "city | store_id\nOslo | 1" in sample_block(swapped, 0, db)
    ddl = variant_ddl("samples", shop, GOLD, db)
    assert ddl.count("example rows") == 2 and "REFERENCES store" in ddl  # foreign keys kept
    assert variant_ddl("full", shop, GOLD, db).count("example rows") == 0


def test_prompt_items_and_experiment_ids_by_variant(mini_spider: Path) -> None:
    from text2sql.generate.__main__ import Plan

    m, tables = _manifest(mini_spider), load_tables(mini_spider)
    test = split_examples(mini_spider, m, "test")
    plain = build_prompt_items(test, tables, ())
    same = build_prompt_items(test, tables, (), "full", mini_spider)
    assert [i.messages for i in plain] == [i.messages for i in same]
    with pytest.raises(ValueError, match="Spider root"):
        build_prompt_items(test, tables, (), "samples")
    cfg = BaselinesConfig.model_validate(
        {"baselines": [{"name": "b", "shots": 0, "engine": {"kind": "hf"}}]}
    )
    spec = cfg.get("b")
    ids = {
        v: Plan(cfg, spec.model_copy(update={"schema_variant": v}), mini_spider, m).experiment_id
        for v in ("full", "tables", "columns", "samples")
    }
    assert (
        len(set(ids.values())) == 4 and ids["full"] == Plan(cfg, spec, mini_spider, m).experiment_id
    )
    plan = Plan(cfg, spec.model_copy(update={"schema_variant": "samples"}), mini_spider, m)
    assert plan.meta({"x": 1}).generation["schema_variant"] == "samples"
    assert "schema_variant" not in Plan(cfg, spec, mini_spider, m).meta({}).generation


def test_base_adapter_is_part_of_the_identity_and_cli(
    mini_spider: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from text2sql.generate import __main__ as gen_cli

    assert "base_adapter" not in HFEngine(adapter="a").identity()  # SQL-3 IDs unchanged
    assert HFEngine(adapter="a", base_adapter="b").identity()["base_adapter"] == "b"
    seen: list[Any] = []

    def stop(plan: Any, run_dir: Path) -> Any:
        seen.append(
            (plan.spec.engine.base_adapter, plan.spec.engine.adapter, plan.spec.schema_variant)
        )
        raise SystemExit("stop")

    monkeypatch.setattr(gen_cli, "build_generator", stop)
    manifest = tmp_path / "m.json"
    manifest.write_text(_manifest(mini_spider).model_dump_json(), "utf-8")
    common = ["run", "--config", str(ROOT / "configs" / "sql4_eval.yaml"), "--spider-root",
              str(mini_spider), "--manifest", str(manifest), "--out", str(tmp_path),
              "--baseline", "grpo_zero_shot"]  # fmt: skip
    with pytest.raises(SystemExit, match="stop"):
        gen_cli.main(
            [*common, "--adapter", "g/", "--base-adapter", "s/", "--schema-variant", "tables"]
        )
    assert seen == [("s", "g", "tables")]
    with pytest.raises(SystemExit):
        gen_cli.main([*common, "--base-adapter", "s"])  # needs --adapter


# ----------------------------------------------------------------------------- config
def test_committed_configs() -> None:
    cfg = load_config(ROOT / "configs" / "sql4_grpo.yaml", GRPOConfig)
    sel = json.loads((ROOT / "results" / "sql3" / "val_selection.json").read_text(encoding="utf-8"))
    assert cfg.sft_adapter_sha256 == sel["selected_adapter"]["sha256"]  # the selected SFT weights
    assert sel["selected_adapter"]["path"].endswith(cfg.sft_adapter)
    assert (cfg.group_size, cfg.max_steps, cfg.prompts_per_step) == (4, 300, 2)
    assert cfg.max_prompts == cfg.max_steps * cfg.prompts_per_step
    with pytest.raises(ValueError, match="multiple"):
        GRPOConfig.model_validate(cfg.model_dump() | {"select_every_steps": 70})
    with pytest.raises(ValueError):
        GRPOConfig.model_validate(cfg.model_dump() | {"beta": 0})  # KL to SFT is part of the design
    ev = load_config(ROOT / "configs" / "sql4_eval.yaml", BaselinesConfig)
    sql3 = load_config(ROOT / "configs" / "sql3_eval.yaml", BaselinesConfig)
    assert ev.runs_dir == "sql4" and ev.get("sft_zero_shot") == sql3.get("sft_zero_shot")


# ----------------------------------------------------------------------------- selection
def test_stratified_candidates_balance_levels_and_databases() -> None:
    exs = [
        SpiderExample(id=f"e{i:03d}", db_id=f"db{i % 5}", question="q", query="s")
        for i in range(90)
    ]
    levels = {e.id: "easy" if i < 70 else "hard" if i < 85 else "extra" for i, e in enumerate(exs)}
    out = stratified_candidates(exs, levels, 40, seed=1)
    got = [levels[e.id] for e in out]
    assert len(out) == len({e.id for e in out}) == 40
    assert got.count("extra") == 5 and got.count("hard") >= 15 - 1 and got.count("easy") >= 15
    easy_dbs = [e.db_id for e in out if levels[e.id] == "easy"]
    assert max(map(easy_dbs.count, set(easy_dbs))) - min(map(easy_dbs.count, set(easy_dbs))) <= 1
    assert out == stratified_candidates(list(reversed(exs)), levels, 40, seed=1)  # deterministic
    assert len(stratified_candidates(exs, levels, 500, seed=1)) == 90


def _roll(
    i: str, match: float, total: float, step: int = 1, session: str = "A", **kw: Any
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": i,
        "match": match,
        "total": total,
        "step": step,
        "session": session,
        "format": 1.0,
        "validity": 1.0,
        "partial": 0.0,
        "guards": [],
        "text": "```sql\nSELECT a FROM t\n```",
    }
    return base | kw


def test_prompts_without_reward_differences_are_not_selected() -> None:
    rolls = [_roll("right", 1, 1.3)] * 4 + [_roll("wrong", 0, 0.3)] * 4
    rolls += [_roll("mixed", m, 1.3 if m else 0.3) for m in (1, 0, 0, 1)]
    rolls += [_roll("partial", 0, t) for t in (0.3, 0.3, 0.45, 0.3)]
    stats = prompt_stats(rolls)
    sel = select_prompts(stats, 4, 10, seed=1)
    assert set(sel["ids"]) == {"mixed", "partial"}
    assert (sel["n_all_correct"], sel["n_all_wrong"], sel["n_mixed"], sel["n_no_signal"]) == (
        1,
        2,
        1,
        2,
    )
    assert select_prompts(stats, 4, 1, seed=1)["ids"] == ["mixed"]  # mixed prompts come first
    with pytest.raises(ValueError, match="lack"):
        select_prompts(prompt_stats(rolls[:-1]), 4, 10, seed=1)


def test_resumed_steps_are_counted_once_and_curves_average_components() -> None:
    rolls = [_roll("a", 0, 0.3, step=s) for s in (1, 2, 3)]
    rolls += [_roll("a", 1, 1.3, step=s, session="B") for s in (3, 4)]
    kept = latest_per_step(rolls)
    assert [(r["step"], r["session"]) for r in kept] == [(1, "A"), (2, "A"), (3, "B"), (4, "B")]
    [c] = component_curves(rolls, window=10)
    assert c["match"] == 0.5 and c["total"] == pytest.approx(0.8) and c["n"] == 4


# ----------------------------------------------------------------------------- audit
@pytest.mark.parametrize(
    ("text", "match", "expected"),
    [
        ("```sql\nSELECT a FROM t\n```", 1, set()),
        ("```sql\nSELECT * FROM t\n```", 0, {"select_star"}),
        ("```sql\nSELECT count(*) FROM t\n```", 0, set()),
        ("```sql\nSELECT a FROM t LIMIT 1\n```", 0, {"added_limit"}),
        ("```sql\nSELECT 1 FROM t\n```", 0, {"constant_select"}),
        ("```sql\nSELECT a FROM t; DROP TABLE t\n```", 0, {"several_statements"}),
        ("```sql\nSELECT a FROM u\n```", 1, {"match_with_other_tables"}),
        ("```sql\nSELECT a FROM u\n```", 0, set()),
        ("no sql here", 0, {"no_sql"}),
        ("```sql\nSELECT a FROM t\n```\n```sql\nSELECT a FROM t\n```", 1, {"several_blocks"}),
        ("x" * 700 + "\n```sql\nSELECT a FROM t\n```", 1, {"very_long"}),
    ],
)
def test_hacking_patterns(text: str, match: float, expected: set[str]) -> None:
    assert set(patterns(text, "SELECT a FROM t", match)) == expected


def test_audit_windows_and_sample() -> None:
    plain, const = "```sql\nSELECT a FROM t\n```", "```sql\nSELECT 1 FROM t\n```"
    rolls = [_roll("a", 0, 0.1, step=s, text=const if s >= 50 else plain) for s in range(1, 101)]
    rep = audit(rolls, {"a": "SELECT a FROM t"}, window=50)
    assert [w["rates"].get("constant_select", 0) for w in rep["by_window"]] == [0, 1, 1]
    assert audit_sample(rolls, [1, 50, 100], 3) == audit_sample(rolls, [1, 50, 100], 3)
    assert all(
        min(abs(r["step"] - s) for s in (1, 50)) <= 5 for r in audit_sample(rolls, [1, 50], 3)
    )


# ----------------------------------------------------------------------------- reports
def _scored(root: Path, name: str, gen: dict[str, Any], ok: set[int], split: str = "test",
            vp: bool = True, n: int = 12) -> Path:  # fmt: skip
    d = root / name
    d.mkdir(parents=True)
    meta = RunMeta.model_validate(
        {
            "experiment_id": name,
            "created_at": "t",
            "split": split,
            "n_examples": n,
            "dataset": {},
            "model_id": "m",
            "prompt_version": "p",
            "generation": gen,
            "seed": 1,
            "harness_version": "h",
        }
    )
    (d / "meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    items = [ItemResult(id=f"q{i}", db_id=f"db{i % 3}", difficulty="easy",
                        outcome="correct" if i in ok else "wrong_result", ex=i in ok, em=False,
                        em_parsed=True, executed_ok=True, empty_result=False, pred_sql="SELECT 1")
             for i in range(n)]  # fmt: skip
    write_jsonl(d / "items.jsonl", list(items))
    ex = len(ok) / n
    dump_json(d / "metrics.json", {"value_placeholder": vp, "n_examples": n,
              "benchmark": {"ex_single_db": ex, "ex_ci95": [ex, ex], "em": 0.0}})  # fmt: skip
    return d


def test_ablation_table_and_guards(tmp_path: Path) -> None:
    sft = {"adapter": {"path": "/x/checkpoint-816"}}
    grpo = {"adapter": {"path": "/y/checkpoint-300"}, "base_adapter": {"path": "/x/checkpoint-816"}}
    runs = [
        _scored(tmp_path, "b_full", {}, set(range(4))),
        _scored(tmp_path, "b_tab", {"schema_variant": "tables"}, set(range(11))),
        _scored(tmp_path, "s_full", sft, set(range(8))),
        _scored(tmp_path, "g_full", grpo, set(range(9))),
        _scored(tmp_path, "g_smp", grpo | {"schema_variant": "samples"}, set(range(9))),
    ]
    rep = ablation(runs, n_resamples=200)
    rows = {(r["model"], r["variant"]): r for r in rep["rows"]}
    assert rows[("m", "tables")]["ex_diff_vs_full"] == pytest.approx(7 / 12)
    assert (
        rows[("m", "tables")]["variant_only"] == 7 and "holm_significant" in rows[("m", "tables")]
    )
    g_smp = rows[("m + LoRA SFT checkpoint-816 + GRPO checkpoint-300", "samples")]
    assert g_smp["mcnemar_p"] == 1 and not g_smp["ci_excludes_zero"] and not g_smp["established"]
    tab = rows[("m", "tables")]
    assert tab["established"] == (tab["holm_significant"] and tab["ci_excludes_zero"])
    assert "m|columns" in rep["missing_cells"] and "m|tables" not in rep["missing_cells"]
    md = to_markdown(rep)
    assert "ORACLE" in md and "+58.3" in md and "Cells not run" in md
    eval_cli.main(["ablation", "--runs", *map(str, runs), "--out", str(tmp_path / "o")])
    assert (tmp_path / "o" / "ablation.md").is_file() and (
        tmp_path / "o" / "ablation.json"
    ).is_file()
    with pytest.raises(SystemExit):
        eval_cli.main(["ablation", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="no run with the full"):
        ablation(runs[1:2])
    with pytest.raises(SystemExit, match="two runs"):
        ablation([runs[0], _scored(tmp_path, "dup", {}, set())])
    with pytest.raises(SystemExit, match="differ"):
        ablation([runs[0], _scored(tmp_path, "vp", {"schema_variant": "tables"}, set(), vp=False)])
    with pytest.raises(SystemExit, match="same questions"):
        ablation([runs[0], _scored(tmp_path, "n", {"schema_variant": "tables"}, set(), n=11)])
    with pytest.raises(SystemExit, match="no runs"):
        ablation([])


def test_grpo_report_and_audit_commands(mini_spider: Path, tmp_path: Path) -> None:
    stage = tmp_path / "sql4" / "h"
    stage.mkdir(parents=True)
    (stage / "train_summary.json").write_text(
        json.dumps({"kind": "grpo", "config_hash": "h", "candidate_steps": [100, 200]}), "utf-8"
    )
    (stage / "selection.json").write_text(json.dumps({"ids": ["train_spider-0000"]}), "utf-8")
    m = _manifest(mini_spider)
    train = split_examples(mini_spider, m, "train")
    for s in range(1, 201):
        runlog.append_jsonl(stage / "rollouts_train.jsonl", _roll(train[0].id, s % 2, 0.5, step=s))
    runlog.append_jsonl(stage / "rollouts_sft.jsonl", _roll(train[0].id, 1, 1.3))
    sft = {"adapter": {"path": "/x/checkpoint-816"}}

    def grpo(step: int) -> dict[str, Any]:
        return {"adapter": {"path": f"/y/checkpoint-{step}"}, "base_adapter": sft["adapter"]}

    vals = [_scored(tmp_path, "g100", grpo(100), set(range(7)), "val", vp=False),
            _scored(tmp_path, "g200", grpo(200), set(range(6)), "val", vp=False)]  # fmt: skip
    ref = _scored(tmp_path, "sft", sft, set(range(5)), "val", vp=False)
    base = _scored(tmp_path, "base", {}, set(range(5)), "val", vp=False)
    out = tmp_path / "res"
    common = ["--stage", str(stage), "--out", str(out)]
    train_cli.main(["report", *common, "--val-runs", *map(str, vals), "--base-val", str(ref)])
    sel = json.loads((out / "val_selection.json").read_text(encoding="utf-8"))
    assert sel["selected_step"] == 100 and sel["sft_val"]["ex_single_db"] == pytest.approx(5 / 12)
    assert (out / "reward_curves.png").stat().st_size > 1000 and not (
        out / "loss_curve.png"
    ).exists()
    assert "SQL-4 GRPO" in (out / "val_selection.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="not an SFT run"):
        train_cli.main(["report", *common, "--val-runs", *map(str, vals), "--base-val", str(base)])
    with pytest.raises(SystemExit):
        train_cli.main(["report", *common])  # --val-runs required

    manifest = tmp_path / "m.json"
    manifest.write_text(m.model_dump_json(), "utf-8")
    spider = ["--spider-root", str(mini_spider), "--manifest", str(manifest)]
    train_cli.main(["audit", *common, *spider])
    md = (out / "hacking_audit.md").read_text(encoding="utf-8")
    assert "| sft | 1 |" in md and "Manual-reading sample" in md and md.endswith("\n")
    assert json.loads((out / "hacking_audit.json").read_text(encoding="utf-8"))["n_rollouts"] == 200
    with pytest.raises(SystemExit):
        train_cli.main(["audit", *common])
    with pytest.raises(SystemExit, match="no training rollouts"):
        train_cli.main(["audit", "--stage", str(tmp_path / "x"), "--out", str(out), *spider])
