"""SQL-3 SFT: training rows, step arithmetic, selection, run logs, adapter-aware generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from text2sql.config import (
    BASE_MODEL_REVISION,
    BaselinesConfig,
    DataConfig,
    HFEngine,
    SFTConfig,
    config_hash,
    load_config,
)
from text2sql.data.spider import (
    Manifest,
    SpiderExample,
    build_manifest,
    load_tables,
    split_examples,
)
from text2sql.eval.records import RunMeta
from text2sql.generate.hf import adapter_record
from text2sql.generate.prompts import build_prompt_items
from text2sql.train import runlog
from text2sql.train.sft_data import (
    build_sft_rows,
    candidate_steps,
    choose_best,
    fingerprint,
    length_report,
    normalize_sql,
    sft_row,
    steps_per_epoch,
    token_lengths,
)

ROOT = Path(__file__).resolve().parents[2]


def _manifest(mini_spider: Path) -> Manifest:
    cfg = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    return build_manifest(mini_spider, cfg, config_hash(cfg))


# ----------------------------------------------------------------------------- SQL normalisation
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SELECT  a ,  b FROM t", "SELECT a , b FROM t"),
        ("SELECT a\n  FROM t\tWHERE x  =  1 ;", "SELECT a FROM t WHERE x = 1"),
        ("SELECT a FROM t WHERE n = 'two  spaces'", "SELECT a FROM t WHERE n = 'two  spaces'"),
        ('SELECT a FROM t WHERE n  =  "Big   Apple"', 'SELECT a FROM t WHERE n = "Big   Apple"'),
        ("SELECT a FROM t WHERE n = 'it''s  ok'  ", "SELECT a FROM t WHERE n = 'it''s  ok'"),
        ("SELECT `my  col` ,  [x  y] FROM t;;", "SELECT `my  col` , [x  y] FROM t"),
    ],
)
def test_normalize_sql_keeps_quoted_text(raw: str, expected: str) -> None:
    assert normalize_sql(raw) == expected
    assert normalize_sql(expected) == expected  # idempotent


# ----------------------------------------------------------------------------- rows
def test_sft_prompt_is_exactly_the_zero_shot_inference_prompt(mini_spider: Path) -> None:
    m = _manifest(mini_spider)
    tables = load_tables(mini_spider)
    train = split_examples(mini_spider, m, "train")
    rows = build_sft_rows(train, tables, m)
    inference = build_prompt_items(train, tables, shots=())  # what generate/eval send
    assert [r["prompt"] for r in rows] == [it.messages for it in inference]
    assert [r["id"] for r in rows] == [e.id for e in train]
    for r, e in zip(rows, train, strict=True):
        assert r["completion"] == [
            {"role": "assistant", "content": f"```sql\n{normalize_sql(e.query)}\n```"}
        ]
        assert all(msg["role"] != "assistant" for msg in r["prompt"])


def test_build_rows_rejects_held_out_or_foreign_examples(mini_spider: Path) -> None:
    m = _manifest(mini_spider)
    tables = load_tables(mini_spider)
    test_ex = split_examples(mini_spider, m, "test")
    with pytest.raises(ValueError, match="held-out"):
        build_sft_rows(test_ex[:1], tables, m)
    train = split_examples(mini_spider, m, "train")
    stranger = SpiderExample(id="x-1", db_id=train[0].db_id, question="q", query="SELECT 1")
    with pytest.raises(ValueError, match="not in the manifest"):
        build_sft_rows([stranger], tables, m)


def test_fingerprint_is_deterministic_and_sensitive() -> None:
    row = sft_row(SpiderExample(id="a", db_id="d", question="q?", query="SELECT 1"), "CREATE ...")
    assert fingerprint([row]) == fingerprint([dict(row)])
    other = dict(row, id="b")
    assert fingerprint([row]) != fingerprint([other])
    assert fingerprint([row, other]) != fingerprint([other, row])  # order matters


def test_length_report_and_step_arithmetic() -> None:
    rep = length_report([10, 20, 30, 40, 5000], max_seq_length=3072)
    assert (rep["min"], rep["p50"], rep["max"], rep["n_over"]) == (10, 30, 5000, 1)
    assert length_report([7], 8)["n_over"] == 0
    with pytest.raises(ValueError):
        length_report([], 8)
    assert steps_per_epoch(6514, 2, 8) == 408  # 3,257 micro-batches -> 408 optimizer steps
    assert steps_per_epoch(16, 2, 8) == 1 and steps_per_epoch(17, 2, 8) == 2
    assert candidate_steps(816, 204) == [204, 408, 612, 816]
    assert candidate_steps(850, 204) == [204, 408, 612, 816, 850]
    assert candidate_steps(100, 204) == [100]


class _Tok:
    """Like Transformers 5: tokenize=True returns a dict, so len() of it is 2."""

    def apply_chat_template(self, messages: Any, tokenize: bool = True) -> Any:
        text = " ".join(m["content"] for m in messages)
        return {"input_ids": text.split(), "attention_mask": []} if tokenize else text

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[str]]:
        return {"input_ids": text.split()}


class _BrokenTok(_Tok):
    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[str]]:
        return {"input_ids": ["x"]}


def test_token_lengths_count_tokens_not_dict_keys() -> None:
    row = sft_row(SpiderExample(id="a", db_id="d", question="w " * 50, query="SELECT 1"), "DDL")
    [n] = token_lengths(_Tok(), [row])
    assert n > 50
    assert length_report([n], max_seq_length=20)["n_over"] == 1  # the guard really fires
    with pytest.raises(ValueError, match="implausible"):
        token_lengths(_BrokenTok(), [row])


def test_choose_best_prefers_higher_ex_then_earlier_step() -> None:
    assert choose_best({204: 0.70, 408: 0.74, 612: 0.73}) == 408
    assert choose_best({204: 0.74, 408: 0.74, 816: 0.70}) == 204  # tie -> less training
    with pytest.raises(ValueError):
        choose_best({})


# ----------------------------------------------------------------------------- config
def test_committed_sft_config() -> None:
    cfg = load_config(ROOT / "configs" / "sql3_sft.yaml", SFTConfig)
    assert cfg.model_revision == BASE_MODEL_REVISION and cfg.load_in_4bit is True
    assert (cfg.lora.r, cfg.lora.alpha, cfg.effective_batch_size) == (16, 32, 16)
    assert cfg.select_every_steps % cfg.save_steps == 0 and cfg.report_to == ("mlflow",)
    with pytest.raises(ValueError, match="multiple"):
        SFTConfig(save_steps=100, select_every_steps=150)
    with pytest.raises(ValueError):
        SFTConfig.model_validate({"load_in_4bit": False})  # QLoRA is the requirement
    with pytest.raises(ValueError):
        SFTConfig.model_validate({"model_revision": "main"})  # must be an exact commit


def test_committed_eval_config_matches_sql2_decoding() -> None:
    ev = load_config(ROOT / "configs" / "sql3_eval.yaml", BaselinesConfig)
    sql2 = load_config(ROOT / "configs" / "sql2_baselines.yaml", BaselinesConfig)
    assert ev.runs_dir == "sql3" and ev.stage == "sql3-eval"
    assert (ev.max_new_tokens, ev.seed) == (sql2.max_new_tokens, sql2.seed)
    sft, base = ev.get("sft_zero_shot"), ev.get("base_zero_shot")
    for spec in (sft, base):
        assert isinstance(spec.engine, HFEngine) and spec.shots == 0
        assert spec.engine.batch_size == sql2.get("base_zero_shot").engine.batch_size  # type: ignore[union-attr]
        assert spec.engine.revision == BASE_MODEL_REVISION and spec.engine.adapter is None


def test_hf_identity_adds_adapter_only_when_set() -> None:
    plain = HFEngine()
    assert "adapter" not in plain.identity()  # SQL-2 experiment IDs unchanged
    tuned = HFEngine(adapter="sql3/h/checkpoints/checkpoint-204")
    assert tuned.identity()["adapter"] == "sql3/h/checkpoints/checkpoint-204"


# ----------------------------------------------------------------------------- adapters
def test_adapter_record_hashes_weights_and_requires_both_files(tmp_path: Path) -> None:
    a = tmp_path / "checkpoint-204"
    a.mkdir()
    with pytest.raises(FileNotFoundError, match=r"adapter_model\.safetensors"):
        adapter_record(a)
    (a / "adapter_model.safetensors").write_bytes(b"weights")
    (a / "adapter_config.json").write_text("{}", encoding="utf-8")
    rec = adapter_record(a)
    import hashlib

    assert rec == {"path": str(a), "sha256": hashlib.sha256(b"weights").hexdigest()}


def test_generate_cli_split_and_adapter_overrides(
    mini_spider: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from text2sql.generate import __main__ as gen_cli
    from text2sql.generate.runner import GenOutput

    class Fake:
        name = "fake"

        def generate(self, batch: Any) -> list[GenOutput]:
            return [GenOutput(text="```sql\nSELECT 1\n```") for _ in batch]

    seen: list[Any] = []

    def fake_build(plan: Any, run_dir: Path) -> tuple[Fake, dict[str, Any]]:
        seen.append((plan.spec.engine.adapter, plan.cfg.split, run_dir))
        return Fake(), {"adapter": plan.spec.engine.adapter}

    manifest = tmp_path / "manifest.json"
    manifest.write_text(_manifest(mini_spider).model_dump_json(), "utf-8")
    cfg = tmp_path / "e.yaml"
    cfg.write_text(
        "stage: sql3-eval\nruns_dir: sql3\nsplit: val\nbaselines:\n"
        "  - {name: sft_zero_shot, shots: 0, engine: {kind: hf}}\n"
        "  - {name: api, shots: 0, engine: {kind: groq}}\n",
        "utf-8",
    )
    monkeypatch.setattr(gen_cli, "build_generator", fake_build)
    out = tmp_path / "o"
    common = ["--config", str(cfg), "--spider-root", str(mini_spider), "--manifest", str(manifest)]
    base = ["run", *common, "--baseline", "sft_zero_shot", "--out", str(out)]
    gen_cli.main([*base, "--adapter", "sql3/h/checkpoints/checkpoint-2/"])
    gen_cli.main([*base, "--adapter", "sql3/h/checkpoints/checkpoint-4", "--split", "test"])
    gen_cli.main(base)
    assert [s[:2] for s in seen] == [
        ("sql3/h/checkpoints/checkpoint-2", "val"),
        ("sql3/h/checkpoints/checkpoint-4", "test"),
        (None, "val"),
    ]
    dirs = sorted(p.name for p in (out / "sql3").iterdir())
    assert len(dirs) == 3 and all(d.startswith("sft_zero_shot-") for d in dirs)
    assert not (out / "sql2").exists()  # run folders follow runs_dir
    splits = {RunMeta.model_validate_json((out / "sql3" / d / "meta.json").read_text()).split
              for d in dirs}  # fmt: skip
    assert splits == {"val", "test"}
    with pytest.raises(SystemExit):
        gen_cli.main(["run", *common, "--baseline", "api", "--out", str(out), "--adapter", "x"])


# ----------------------------------------------------------------------------- run logs
def test_runlog_jsonl_tolerates_a_cut_line(tmp_path: Path) -> None:
    f = tmp_path / "log.jsonl"
    runlog.append_jsonl(f, {"step": 1, "loss": 1.0})
    with f.open("a", encoding="utf-8") as h:
        h.write('{"step": 2, "lo')  # disconnect mid-write
    assert runlog.read_jsonl(f) == [{"loss": 1.0, "step": 1}]
    g = tmp_path / "odd.jsonl"
    runlog.append_jsonl(g, {"step": 3, "odd": Path("x")})  # never crash training over a log
    assert runlog.read_jsonl(g) == [{"odd": "x", "step": 3}]
    assert runlog.read_jsonl(tmp_path / "missing.jsonl") == []
    assert runlog.missing_required(["packing", "foo"], ["packing", "seed"]) == ["packing"]


def _log() -> list[dict[str, Any]]:
    first = [{"session": "A", "step": s, "loss": 1.0 - s / 1000} for s in range(5, 350, 5)]
    second = [
        {"session": "B", "step": s, "loss": 1.0 - s / 1000 + 0.001} for s in range(310, 820, 5)
    ]
    return first + second + [{"session": "B", "step": 816, "train_runtime": 1.0}]


def test_loss_overlap_detects_matching_and_diverging_resumes() -> None:
    ok = runlog.loss_overlap(_log(), "A", "B", after_step=306)
    assert ok["steps_compared"] == list(range(310, 350, 5)) and ok["ok"]
    assert ok["max_abs_diff"] == pytest.approx(0.001)
    bad_log = [dict(e, loss=e["loss"] + 0.3) if e.get("session") == "B" and "loss" in e else e
               for e in _log()]  # fmt: skip
    assert not runlog.loss_overlap(bad_log, "A", "B", after_step=306)["ok"]
    none = runlog.loss_overlap(_log(), "A", "C", after_step=306)
    assert none["steps_compared"] == [] and not none["ok"]


def test_loss_curve_final_loss_and_peak_vram() -> None:
    curve = dict(runlog.loss_curve(_log()))
    assert curve[310] == pytest.approx(1.0 - 0.31 + 0.001)  # the resumed session wins
    assert runlog.final_logged(_log(), "loss") == pytest.approx(1.0 - 0.815 + 0.001)
    assert runlog.final_logged([], "loss") is None
    vram = runlog.peak_vram(
        [{"peak_allocated_gib": 4.0, "peak_reserved_gib": 5.5, "gpu_total_gib": 14.7},
         {"peak_allocated_gib": 4.2, "peak_reserved_gib": 6.0, "gpu_total_gib": 14.7}]
    )  # fmt: skip
    assert vram == {"peak_allocated_gib": 4.2, "peak_reserved_gib": 6.0, "gpu_total_gib": 14.7,
                    "under_limit": True}  # fmt: skip
    assert runlog.peak_vram([])["under_limit"] is False


# ----------------------------------------------------------------------------- report
def _val_run(root: Path, name: str, step: int | None, ex: float, **kw: Any) -> Path:
    run = root / name
    run.mkdir(parents=True)
    adapter = (
        {"path": f"/d/sql3/h/checkpoints/checkpoint-{step}", "sha256": "0" * 64} if step else None
    )
    meta = RunMeta(experiment_id=name, created_at="t", split=kw.get("split", "val"),
                   n_examples=kw.get("n", 483), dataset={}, model_id="m", prompt_version="p",
                   generation={"adapter": adapter}, seed=1, harness_version="h")  # fmt: skip
    (run / "meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    if kw.get("scored", True):
        bench = {"ex_single_db": ex, "ex_ci95": [ex - 0.05, ex + 0.05], "em": ex - 0.2}
        metrics = {
            "n_examples": kw.get("n", 483),
            "value_placeholder": kw.get("vp", False),
            "benchmark": bench,
        }
        (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run


def _stage(root: Path) -> Path:
    stage = root / "sql3" / "h"
    stage.mkdir(parents=True)
    (stage / "train_summary.json").write_text(
        json.dumps({"config_hash": "h", "candidate_steps": [204, 408, 612, 816]}), "utf-8"
    )
    (stage / "resume_check.json").write_text('{"ok": true}', "utf-8")
    for e in _log():
        runlog.append_jsonl(stage / "train_log.jsonl", e)
    return stage


def test_report_selects_best_val_checkpoint_and_writes_artifacts(tmp_path: Path) -> None:
    from text2sql.train import __main__ as train_cli

    stage = _stage(tmp_path)
    runs = [_val_run(tmp_path, f"sft-{s}", s, ex)
            for s, ex in [(204, 0.70), (408, 0.76), (612, 0.76), (816, 0.74)]]  # fmt: skip
    base = _val_run(tmp_path, "base", None, 0.60)
    out = tmp_path / "results"
    train_cli.main(["report", "--stage", str(stage), "--val-runs", *map(str, runs),
                    "--base-val", str(base), "--out", str(out)])  # fmt: skip
    sel = json.loads((out / "val_selection.json").read_text(encoding="utf-8"))
    assert sel["selected_step"] == 408  # tie with 612 -> earlier
    assert sel["selected_adapter"]["path"].endswith("checkpoint-408")
    assert sel["base_zero_shot_val"]["ex_single_db"] == 0.60 and sel["config_hash"] == "h"
    md = (out / "val_selection.md").read_text(encoding="utf-8")
    assert "checkpoint-408 (selected)" in md and "base model, zero-shot" in md
    assert (out / "loss_curve.png").stat().st_size > 1000
    assert (out / "train_summary.json").is_file() and (out / "resume_check.json").is_file()
    assert not (out / "data_report.json").exists()  # copied only if present


def test_report_refuses_unsound_selection_inputs(tmp_path: Path) -> None:
    from text2sql.train.__main__ import report

    stage = _stage(tmp_path)
    good = [_val_run(tmp_path, f"g{s}", s, 0.7) for s in (204, 408, 612, 816)]
    out = tmp_path / "o"
    with pytest.raises(SystemExit, match="without a val run"):
        report(stage, good[:3], None, out)
    with pytest.raises(SystemExit, match="two val runs"):
        report(stage, [*good, _val_run(tmp_path, "dup", 204, 0.8)], None, out)
    with pytest.raises(SystemExit, match="must use val"):
        report(stage, [*good[:3], _val_run(tmp_path, "t", 816, 0.9, split="test")], None, out)
    with pytest.raises(SystemExit, match="no-value-placeholder"):
        report(stage, [*good[:3], _val_run(tmp_path, "vp", 816, 0.9, vp=True)], None, out)
    with pytest.raises(SystemExit, match="not scored"):
        report(stage, [*good[:3], _val_run(tmp_path, "u", 816, 0.9, scored=False)], None, out)
    with pytest.raises(SystemExit, match="different sizes"):
        report(stage, [*good[:3], _val_run(tmp_path, "n", 816, 0.9, n=100)], None, out)
    with pytest.raises(SystemExit, match="no adapter"):
        report(stage, [*good[:3], _val_run(tmp_path, "b", None, 0.9)], None, out)
    with pytest.raises(SystemExit, match="not a base-model run"):
        report(stage, good, good[0], out)
    with pytest.raises(SystemExit, match="not finished"):
        report(tmp_path / "nowhere", good, None, out)
