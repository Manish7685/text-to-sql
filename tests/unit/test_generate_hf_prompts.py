"""HF generator with fake model/tokenizer (no download), prompts, shots, subsets, config, CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from text2sql.config import BaselinesConfig, DataConfig, config_hash, load_config
from text2sql.data.spider import build_manifest, load_examples, load_tables
from text2sql.eval.official import SpiderEvaluator
from text2sql.eval.records import Prediction, RunMeta, read_jsonl
from text2sql.generate import __main__ as gen_cli
from text2sql.generate.hf import HFGenerator
from text2sql.generate.prompts import (
    build_prompt_items,
    check_shots,
    referenced_tables,
    select_shots,
    select_subset,
)
from text2sql.generate.runner import GenOutput, PromptItem
from text2sql.prompting import Shot, build_messages, prompt_version

REPO = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- HF fakes
class T:
    """A tiny stand-in for a 2-D tensor: rows of token ids."""

    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows
        self.shape = (len(rows), max((len(r) for r in rows), default=0))

    def to(self, _device: Any) -> T:
        return self

    def __getitem__(self, key: tuple[slice, slice]) -> T:
        return T([r[key[1]] for r in self.rows[key[0]]])


class FakeTokenizer:
    pad_token_id, eos_token_id, padding_side = 0, 1, "left"

    def apply_chat_template(self, messages: list[dict[str, str]], **_: Any) -> str:
        return "|".join(m["content"] for m in messages)

    def __call__(self, texts: list[str], **kw: Any) -> dict[str, Any]:
        ids = [[2] * len(t) for t in texts]
        if kw.get("return_tensors") == "pt":
            width = max(len(r) for r in ids)
            return {"input_ids": T([[0] * (width - len(r)) + r for r in ids])}
        return {"input_ids": ids}

    def batch_decode(self, rows: T, skip_special_tokens: bool = True) -> list[str]:
        return [f"```sql\nSELECT {len(r)}\n```" for r in rows.rows]


class FakeModel:
    device, dtype = "cuda:0", "torch.float16"
    config = SimpleNamespace(_commit_hash="abc123")

    def __init__(self, oom_above: int | None = None, error: Exception | None = None) -> None:
        self.oom_above, self.error = oom_above, error
        self.calls: list[int] = []

    def generate(self, input_ids: T, generation_config: Any) -> T:
        self.calls.append(input_ids.shape[0])
        if self.error is not None:
            raise self.error
        if self.oom_above is not None and input_ids.shape[0] > self.oom_above:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return T([[*r, 7, 7, 7] for r in input_ids.rows])


GREEDY = SimpleNamespace(do_sample=False, num_beams=1, max_new_tokens=256, repetition_penalty=1.0)


def _hf(model: FakeModel, **kw: Any) -> HFGenerator:
    return HFGenerator(
        model=model, tokenizer=FakeTokenizer(), model_id="Qwen/x", _gen_config=GREEDY, **kw
    )


def _items(n: int) -> list[PromptItem]:
    return [PromptItem(f"id{i}", [{"role": "user", "content": "q" * (i + 1)}]) for i in range(n)]


def test_hf_batched_greedy_decodes_only_new_tokens() -> None:
    outs = _hf(FakeModel()).generate(_items(3))
    assert [o.text for o in outs] == ["```sql\nSELECT 3\n```"] * 3  # 3 new tokens each
    assert all(o.latency_ms is not None and o.error is None for o in outs)
    rec = _hf(FakeModel()).settings_record()
    assert rec["do_sample"] is False and rec["num_beams"] == 1 and rec["max_new_tokens"] == 256
    assert rec["model_revision"] is None and rec["padding_side"] == "left"  # set by load()


def test_hf_oom_halves_the_batch_and_isolates_single_failures() -> None:
    model = FakeModel(oom_above=1)
    gen = _hf(model)
    outs = gen.generate(_items(4))
    assert all(o.text for o in outs) and model.calls == [4, 2, 1, 1, 2, 1, 1]
    assert gen.oom_events == 3
    always = _hf(FakeModel(oom_above=0))
    [single] = always.generate(_items(1))
    assert single.text is None and "out of memory" in (single.error or "")


def test_hf_overlong_prompt_fails_alone_and_other_errors_propagate() -> None:
    outs = _hf(FakeModel(), max_input_tokens=2).generate(_items(3))  # lengths 1, 2, 3
    assert [o.text is not None for o in outs] == [True, True, False]
    assert "max_input_tokens" in (outs[2].error or "")
    with pytest.raises(ValueError, match="bad"):
        _hf(FakeModel(error=ValueError("bad"))).generate(_items(1))


# ----------------------------------------------------------------------------- prompts
def test_zero_shot_unchanged_and_shots_are_prior_turns() -> None:
    assert build_messages("S", "Q", shots=()) == build_messages("S", "Q")
    shot = Shot(id="train_spider-0001", db_id="d", schema_ddl="SD", question="SQ", sql="SELECT 1")
    msgs = build_messages("S", "Q", shots=[shot])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[2]["content"] == "```sql\nSELECT 1\n```" and "Question: Q" in msgs[3]["content"]
    assert prompt_version() != prompt_version([shot]) and prompt_version([shot]).startswith(
        "p-1shot-"
    )


def test_referenced_tables(mini_spider: Path) -> None:
    shop = load_tables(mini_spider)["shop"]
    assert referenced_tables("SELECT city FROM store", shop) == [0]
    assert referenced_tables("SELECT * FROM SALE JOIN store", shop) == [0, 1]
    assert referenced_tables("SELEC (", shop) == []


def _train(mini_spider: Path) -> list[Any]:
    return [
        e for e in load_examples(mini_spider, "train_spider.json") if e.id != "train_spider-0002"
    ]


def test_select_shots_one_per_level_distinct_dbs(mini_spider: Path) -> None:
    ev = SpiderEvaluator(mini_spider / "tables.json")
    tables = load_tables(mini_spider)
    shots = select_shots(_train(mini_spider), tables, mini_spider, ev, k=2, seed=7)
    assert len(shots) == 2 and len({s.db_id for s in shots}) == 2
    assert shots == select_shots(_train(mini_spider), tables, mini_spider, ev, k=2, seed=7)
    assert select_shots(_train(mini_spider), tables, mini_spider, ev, k=0) == []
    with pytest.raises(ValueError, match="difficulty"):
        select_shots(_train(mini_spider), tables, mini_spider, ev, k=3)  # no "hard" example


def test_check_shots_rejects_leakage(mini_spider: Path) -> None:
    cfg = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    m = build_manifest(mini_spider, cfg, config_hash(cfg))
    train_id = m.splits["train"].ids[0]
    train_db = m.splits["train"].db_ids[0]
    check_shots([Shot(train_id, train_db, "s", "q", "SELECT 1")], m)
    with pytest.raises(ValueError, match="not in the train split"):
        check_shots([Shot("dev-0000", "school", "s", "q", "SELECT 1")], m)
    with pytest.raises(ValueError, match="held-out database"):
        check_shots([Shot(train_id, "school", "s", "q", "SELECT 1")], m)


def test_select_subset_is_stratified_seeded_and_ordered() -> None:
    from text2sql.data.spider import SpiderExample

    exs = [SpiderExample(id=f"dev-{i:04d}", db_id="d", question="q", query="s") for i in range(100)]
    levels = {e.id: ("easy" if i < 60 else "hard") for i, e in enumerate(exs)}
    sub = select_subset(exs, levels, 10, seed=3)
    assert len(sub) == 10 and sum(levels[e.id] == "easy" for e in sub) == 6
    assert sub == select_subset(exs, levels, 10, seed=3)
    assert [e.id for e in sub] == sorted(e.id for e in sub)  # original order kept
    assert select_subset(exs, levels, 500, seed=3) == exs
    odd = select_subset(exs, {e.id: ["a", "b", "c"][i % 3] for i, e in enumerate(exs)}, 10, 1)
    assert len(odd) == 10  # rounding drift corrected


def test_build_prompt_items_full_schema_per_question(mini_spider: Path) -> None:
    tables = load_tables(mini_spider)
    items = build_prompt_items(load_examples(mini_spider, "dev.json"), tables, ())
    assert [i.id for i in items] == ["dev-0000", "dev-0001"]
    assert "CREATE TABLE student" in items[0].messages[1]["content"]


# ----------------------------------------------------------------------------- config
def test_committed_baselines_config_and_quota_bounds() -> None:
    cfg = load_config(REPO / "configs" / "sql2_baselines.yaml", BaselinesConfig)
    assert [b.name for b in cfg.baselines] == [
        "base_zero_shot", "base_few_shot", "gemini_few_shot", "gemini31_lite_few_shot",
        "gemini_pool_few_shot",
        "groq_qwen27b_few_shot",
    ]  # fmt: skip
    g_spec = cfg.get("gemini_few_shot")
    g = g_spec.engine
    assert g.kind == "gemini" and g.daily_request_budget == 20 and g.max_rpm < 15
    assert cfg.get("gemini_few_shot").subset_size == 200
    q = cfg.get("groq_qwen27b_few_shot")
    assert q.engine.kind == "groq" and q.subset_size == 200
    v = q.engine.verified
    assert v is not None and (v.rpm, v.rpd, v.tpm, v.tpd) == (30, 1000, 8000, 200_000)
    assert v.rpm is not None and v.rpd is not None
    assert q.engine.max_rpm < v.rpm and q.engine.daily_request_budget <= v.rpd
    assert q.engine.model == "qwen/qwen3.8-27b"
    assert q.engine.extra == {"reasoning_effort": "none", "reasoning_format": "hidden"}
    assert q.shots == g_spec.shots and q.subset_size == g_spec.subset_size  # same design
    assert cfg.max_new_tokens == 256 and cfg.split == "test"
    with pytest.raises(KeyError):
        cfg.get("nope")
    base = {"baselines": [{"name": "g", "shots": 3, "engine": {"kind": "gemini"}}]}
    for bad in ({"daily_request_budget": 21}, {"max_rpm": 15}, {"max_tpm": 250_001}):
        with pytest.raises(ValueError):
            BaselinesConfig.model_validate(
                {"baselines": [{"name": "g", "shots": 3, "engine": {"kind": "gemini", **bad}}]}
            )
    BaselinesConfig.model_validate(base)
    dup = {"baselines": base["baselines"] * 2}
    with pytest.raises(ValueError, match="unique"):
        BaselinesConfig.model_validate(dup)


# ----------------------------------------------------------------------------- CLI
class FakeGen:
    name = "fake"

    def generate(self, batch: Any) -> list[GenOutput]:
        return [GenOutput(text="```sql\nSELECT avg(grade) FROM student\n```") for _ in batch]


def test_cli_run_meta_resume_and_done(
    mini_spider: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_data = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(build_manifest(mini_spider, cfg_data, "h").model_dump_json(), "utf-8")
    cfg = tmp_path / "b.yaml"
    cfg.write_text(
        "baselines:\n  - {name: base_zero_shot, shots: 0, engine: {kind: hf}}\n"
        "  - {name: sub, shots: 0, subset_size: 1, engine: {kind: hf}}\n",
        "utf-8",
    )
    monkeypatch.setattr(gen_cli, "build_generator", lambda plan, run_dir: (FakeGen(), {"x": 1}))
    common = ["--config", str(cfg), "--spider-root", str(mini_spider), "--manifest", str(manifest)]
    gen_cli.main(["run", *common, "--baseline", "base_zero_shot", "--out", str(tmp_path / "o")])
    [run_dir] = (tmp_path / "o" / "sql2").iterdir()
    meta = RunMeta.model_validate_json((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta.experiment_id == run_dir.name and meta.n_examples == 2 and meta.example_ids is None
    assert meta.generation == {"x": 1, "shots": []} and (run_dir / "DONE.json").is_file()
    assert len(read_jsonl(run_dir / "predictions.jsonl", Prediction)) == 2
    gen_cli.main(["run", *common, "--baseline", "base_zero_shot", "--out", str(tmp_path / "o")])
    assert len(read_jsonl(run_dir / "predictions.jsonl", Prediction)) == 2  # skipped: done

    gen_cli.main(["run", *common, "--baseline", "sub", "--out", str(tmp_path / "o")])
    sub_dir = next(d for d in (tmp_path / "o" / "sql2").iterdir() if d.name.startswith("sub-"))
    sub_meta = RunMeta.model_validate_json((sub_dir / "meta.json").read_text(encoding="utf-8"))
    assert sub_meta.n_examples == 1 and sub_meta.example_ids is not None
    (sub_dir / "DONE.json").unlink()
    meta_d = json.loads((sub_dir / "meta.json").read_text(encoding="utf-8"))
    meta_d["experiment_id"] = "other"
    (sub_dir / "meta.json").write_text(json.dumps(meta_d), encoding="utf-8")
    with pytest.raises(SystemExit, match="different run"):
        gen_cli.main(["run", *common, "--baseline", "sub", "--out", str(tmp_path / "o")])

    gen_cli.main(["shots", *common, "--baseline", "base_zero_shot", "--out", str(tmp_path / "o")])
    assert any((tmp_path / "o" / "sql2").glob("shots_p-0shot-*.json"))
    with pytest.raises(SystemExit):
        gen_cli.main(["run", *common, "--baseline", "base_zero_shot"])  # --out required


def test_cli_preflight_without_key(
    mini_spider: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("T2S_GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env file here
    cfg_data = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(build_manifest(mini_spider, cfg_data, "h").model_dump_json(), "utf-8")
    cfg = tmp_path / "b.yaml"
    cfg.write_text(
        "baselines:\n  - {name: g, shots: 0, engine: {kind: gemini}}\n"
        "  - {name: h, shots: 0, engine: {kind: hf}}\n",
        "utf-8",
    )
    common = ["--config", str(cfg), "--spider-root", str(mini_spider), "--manifest", str(manifest)]
    gen_cli.main(["preflight", *common, "--baseline", "g"])
    assert json.loads(capsys.readouterr().out.strip())["key"] == "missing"
    with pytest.raises(SystemExit, match="Gemini"):
        gen_cli.main(["preflight", *common, "--baseline", "h"])


def _mini_setup(mini_spider: Path, tmp_path: Path, yaml_text: str) -> list[str]:
    cfg_data = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(build_manifest(mini_spider, cfg_data, "h").model_dump_json(), "utf-8")
    cfg = tmp_path / "b.yaml"
    cfg.write_text(yaml_text, "utf-8")
    return ["--config", str(cfg), "--spider-root", str(mini_spider), "--manifest", str(manifest)]


def test_cli_few_shot_plan_uses_checked_train_shots(mini_spider: Path, tmp_path: Path) -> None:
    common = _mini_setup(
        mini_spider, tmp_path, "baselines:\n  - {name: fs, shots: 1, engine: {kind: hf}}\n"
    )
    cfg = load_config(Path(common[1]), BaselinesConfig)
    from text2sql.data.spider import Manifest

    m = Manifest.model_validate_json(Path(common[5]).read_text(encoding="utf-8"))
    plan = gen_cli.Plan(cfg, cfg.get("fs"), mini_spider, m)
    assert len(plan.shots) == 1 and plan.prompt_version.startswith("p-1shot-")
    assert all(len(i.messages) == 4 for i in plan.items)  # system + 1 shot pair + question
    assert plan.shots[0].id in m.splits["train"].ids
    meta = plan.meta({"k": "v"})
    assert meta.generation["shots"] == [s.id for s in plan.shots] and meta.hardware["versions"]


def test_cli_preflight_call_counts_the_request(
    mini_spider: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from text2sql.generate import gemini

    class Client:
        def __init__(self) -> None:
            self.models = self

        def get(self, model: str) -> Any:
            return SimpleNamespace(
                name=model, display_name="d", input_token_limit=1, output_token_limit=1
            )

        def generate_content(self, **_: Any) -> Any:
            return SimpleNamespace(
                text="OK",
                usage_metadata=SimpleNamespace(thoughts_token_count=0, candidates_token_count=1),
            )

    monkeypatch.setattr(gemini, "make_client", lambda settings: (Client(), "k"))
    monkeypatch.setattr(gemini, "key_status", lambda settings=None: "available")
    common = _mini_setup(
        mini_spider, tmp_path, "baselines:\n  - {name: g, shots: 0, engine: {kind: gemini}}\n"
    )
    out = tmp_path / "o"
    with pytest.raises(SystemExit, match="needs --out"):
        gen_cli.main(["preflight", *common, "--baseline", "g", "--call"])
    gen_cli.main(["preflight", *common, "--baseline", "g", "--call", "--out", str(out)])
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["call"]["text"] == "OK" and report["call"]["requests_used_today"] == 1
    assert (out / "sql2" / "quota_gemini_gemini-3.5-flash-lite.json").is_file()
    assert not (out / "sql2" / "_preflight" / "predictions.jsonl").exists()


def test_resolve_revision_pins_an_exact_commit() -> None:
    from text2sql.generate.hf import resolve_revision

    sha = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
    calls: list[str] = []

    class Api:
        def model_info(self, model_id: str, revision: str) -> Any:
            calls.append(revision)
            return SimpleNamespace(sha=sha)

    assert resolve_revision("Qwen/x", None, api=Api()) == sha and calls == ["main"]
    assert resolve_revision("Qwen/x", "v1", api=Api()) == sha and calls[-1] == "v1"
    assert resolve_revision("Qwen/x", sha, api=Api()) == sha and len(calls) == 2  # no lookup

    class Empty:
        def model_info(self, model_id: str, revision: str) -> Any:
            return SimpleNamespace(sha=None)

    with pytest.raises(RuntimeError, match="could not resolve"):
        resolve_revision("Qwen/x", None, api=Empty())
    rec = HFGenerator(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        model_id="Qwen/x",
        resolved_revision=sha,
        _gen_config=GREEDY,
    ).settings_record()
    assert rec["model_revision"] == sha


def test_second_gemini_model_shares_the_design_with_assumed_limits() -> None:
    cfg = load_config(REPO / "configs" / "sql2_baselines.yaml", BaselinesConfig)
    ref, second = cfg.get("gemini_few_shot"), cfg.get("gemini31_lite_few_shot")
    assert second.engine.kind == "gemini" and second.engine.model == "gemini-3.1-flash-lite"
    assert (second.shots, second.subset_size) == (ref.shots, ref.subset_size)
    assert second.engine.identity()["temperature"] == ref.engine.identity()["temperature"]
    from text2sql.config import GeminiEngine

    assert isinstance(second.engine, GeminiEngine) and isinstance(ref.engine, GeminiEngine)
    v = second.engine.verified
    assert v is not None and v.basis == "assumed" and "assumed" in v.source
    assert v.rpm is not None and v.rpd is not None
    assert second.engine.daily_request_budget <= v.rpd and second.engine.max_rpm < v.rpm
    assert ref.engine.verified is not None and ref.engine.verified.basis == "owner_console"
