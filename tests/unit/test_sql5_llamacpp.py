"""SQL-5 llama.cpp engine with fake llama/tokenizer/psutil (no model, no llama_cpp import):
prompt and token parity, greedy settings, stops, timings, gates, runner and CLI integration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from text2sql.bench import host
from text2sql.config import DataConfig, LlamaCppEngine
from text2sql.data.spider import build_manifest
from text2sql.eval.records import ItemResult, Prediction, RunMeta, read_jsonl
from text2sql.generate import __main__ as gen_cli
from text2sql.generate.hf import HFGenerator, prompt_token_ids, render_prompt
from text2sql.generate.llamacpp import LlamaCppGenerator, sha256_file
from text2sql.generate.runner import PromptItem, run_generation

EOS, ENDOFTEXT, SQL = 2, 1, 100
ITEM = PromptItem(
    "dev-0001", [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
)


class Tok:
    """Fake Hugging Face tokenizer: one ID per character, a few special IDs."""

    eos_token_id, pad_token_id = EOS, ENDOFTEXT
    all_special_ids: ClassVar[list[int]] = [ENDOFTEXT, EOS]

    def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> str:
        assert kw == {"tokenize": False, "add_generation_prompt": True}
        return "<im>" + "|".join(m["content"] for m in messages) + "<assistant>"

    def __call__(self, texts: list[str], add_special_tokens: bool = True) -> dict[str, Any]:
        assert add_special_tokens is False
        return {"input_ids": [[10 + ord(c) % 50 for c in t] for t in texts]}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        words = {SQL: "```sql\nSELECT 1\n```", 7: " x"}
        keep = [i for i in ids if not (skip_special_tokens and i in self.all_special_ids)]
        return "".join(words.get(i, f"<{i}>") for i in keep)

    def __len__(self) -> int:
        return 150


class Llama:
    """Fake llama_cpp.Llama: yields a scripted token stream and records how it was called."""

    def __init__(self, script: list[int] | None = None, tokenize_shift: int = 0, **kw: Any):
        self.script = script if script is not None else [SQL, EOS, 9, 9]
        self.shift, self.kw = tokenize_shift, kw
        self.resets, self.calls = 0, []  # type: ignore[var-annotated]

    def tokenize(self, text: bytes, add_bos: bool, special: bool) -> list[int]:
        assert add_bos is False and special is True
        return [10 + ord(c) % 50 + self.shift for c in text.decode("utf-8")]

    def reset(self) -> None:
        self.resets += 1

    def n_vocab(self) -> int:
        return 151_936

    def generate(self, tokens: list[int], **kw: Any) -> Iterator[int]:
        self.calls.append((list(tokens), kw))
        while True:
            yield from self.script


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 0.1
        return self.t


def fake_ps(free_gib: float = 12.0, plugged: bool | None = True) -> Any:
    battery = None if plugged is None else SimpleNamespace(power_plugged=plugged)
    return SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(available=free_gib * 2**30, total=16 * 2**30),
        sensors_battery=lambda: battery,
        Process=lambda: SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=500 * 2**20, peak_wset=900 * 2**20)
        ),
        cpu_count=lambda logical=True: 18 if logical else 14,
    )


def gen(llm: Llama | None = None, max_new: int = 256) -> LlamaCppGenerator:
    return LlamaCppGenerator(
        llm=llm or Llama(), tokenizer=Tok(), max_new_tokens=max_new, ps=fake_ps(), clock=Clock()
    )


# ----------------------------------------------------------------------------- parity
def test_prompt_ids_come_from_the_hf_tokenizer_and_decoding_is_greedy() -> None:
    llm = Llama()
    g = gen(llm)
    [out] = g.generate([ITEM])
    text = render_prompt(Tok(), ITEM)
    assert text == HFGenerator(model=None, tokenizer=Tok(), model_id="m").render(ITEM)
    [(ids, kw)] = llm.calls
    assert (
        ids
        == prompt_token_ids(Tok(), text)
        == Tok()([text], add_special_tokens=False)["input_ids"][0]
    )
    assert kw == {
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "temp": 0.0,
        "repeat_penalty": 1.0,
        "reset": False,
    }
    assert llm.resets == 1  # cache cleared before the question, no prefix reuse
    assert out.text == "```sql\nSELECT 1\n```"  # EOS generated, skipped when decoding
    t = out.timing
    assert t is not None and t["stop"] == "eos" and t["gen_tokens"] == 2
    assert t["prompt_tokens"] == len(ids) and t["gguf_tokenizer_match"] is True
    # Clock ticks 0.1 per call: start 0.1, first token 0.2, end 0.3.
    assert t["ttft_ms"] == pytest.approx(100.0) and t["total_ms"] == pytest.approx(200.0)
    assert t["decode_tok_s"] == pytest.approx(10.0)
    assert t["prompt_tok_s"] == pytest.approx(len(ids) / 0.1, rel=1e-3)
    assert t["peak_rss_mib"] == 900.0 and t["ac_power"] is True
    assert out.latency_ms == t["total_ms"]
    assert g.stop_ids == frozenset({EOS})


def test_only_eos_stops_other_special_tokens_are_counted() -> None:
    [out] = gen(Llama(script=[7, ENDOFTEXT, 7]), max_new=5).generate([ITEM])
    t = out.timing
    assert t is not None and t["stop"] == "max_new_tokens" and t["gen_tokens"] == 5
    assert t["other_special_tokens"] == 2  # <|endoftext|> twice, no stop (as in HF)
    assert out.text == " x x x"  # 7,1,7,7,1 -> the two specials are skipped


def test_single_token_output_has_no_decode_speed() -> None:
    [out] = gen(Llama(script=[EOS])).generate([ITEM])
    assert out.timing is not None and out.timing["decode_tok_s"] is None and out.text == ""


def test_overlong_prompt_and_tokenizer_mismatch() -> None:
    g = gen()
    g.max_input_tokens = 3
    [out] = g.generate([ITEM])
    assert out.text is None and out.error is not None
    assert out.error.endswith("tokens > max_input_tokens")
    [out] = gen(Llama(tokenize_shift=1)).generate([ITEM])
    assert out.timing is not None and out.timing["gguf_tokenizer_match"] is False


# ----------------------------------------------------------------------------- load
def engine(tmp_path: Path, **kw: Any) -> LlamaCppEngine:
    f = tmp_path / "sql5" / "gguf" / "sft-q4_k_m.gguf"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"GGUF fake weights")
    data: dict[str, Any] = {
        "source": "sft",
        "quant": "q4_k_m",
        "gguf": "sql5/gguf/sft-q4_k_m.gguf",
        "gguf_sha256": sha256_file(f),
        "tokenizer": "sql5/hf/tok",
        "min_free_gib": 2.5,
    }
    return LlamaCppEngine.model_validate(data | kw)


def load(tmp_path: Path, eng: LlamaCppEngine, ps: Any = None) -> LlamaCppGenerator:
    made: list[Llama] = []

    def llama_cls(**kw: Any) -> Llama:
        made.append(Llama(**kw))
        return made[-1]

    g = LlamaCppGenerator.load(
        eng,
        tmp_path,
        max_new_tokens=256,
        seed=1234,
        llama_cls=llama_cls,
        tokenizer_loader=lambda p: Tok(),
        ps=ps or fake_ps(),
        system_info=lambda: "AVX2 = 1",
    )
    assert made and made[0].kw["n_gpu_layers"] == 0
    return g


def test_load_verifies_hash_and_records_engine_and_host(tmp_path: Path) -> None:
    eng = engine(tmp_path)
    g = load(tmp_path, eng)
    kw = g.llm.kw
    assert kw["n_ctx"] == 4352 and kw["n_threads"] == kw["n_threads_batch"] == 8
    assert kw["seed"] == 1234 and kw["use_mmap"] is True and kw["verbose"] is False
    assert g.info["gguf_sha256"] == eng.gguf_sha256 and g.info["quant"] == "q4_k_m"
    assert g.host["cores_logical"] == 18 and g.host["llama_system_info"] == "AVX2 = 1"
    assert g.host["gpu_used"] is False and "python" in g.host["versions"]
    assert g.session_info["ac_power"] is True and "load_seconds" in g.session_info
    rec = g.settings_record(eng)
    assert rec["provider"] == "llama.cpp" and rec["temperature"] == 0.0
    assert rec["repeat_penalty"] == 1.0 and rec["stop_token_ids"] == [EOS]


def test_load_refuses_unsafe_or_wrong_inputs(tmp_path: Path) -> None:
    eng = engine(tmp_path)
    with pytest.raises(host.GateError, match="battery"):
        load(tmp_path, eng, fake_ps(plugged=False))
    with pytest.raises(host.GateError, match=r"2\.5 GiB required"):
        load(tmp_path, eng, fake_ps(free_gib=1.0))
    with pytest.raises(ValueError, match="SHA-256"):
        load(tmp_path, eng.model_copy(update={"gguf_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="manifest"):
        load(tmp_path, eng.model_copy(update={"gguf_sha256": None}))
    with pytest.raises(ValueError, match="n_ctx"):
        load(tmp_path, eng.model_copy(update={"n_ctx": 1024}))
    with pytest.raises(FileNotFoundError):
        load(tmp_path, eng.model_copy(update={"gguf": "sql5/gguf/missing.gguf"}))
    # No battery (desktop) passes the power gate; the AC gate can also be switched off.
    load(tmp_path, eng, fake_ps(plugged=None))
    load(tmp_path, eng.model_copy(update={"require_ac_power": False}), fake_ps(plugged=False))


def test_identity_has_the_file_hash_but_not_the_safety_gates(tmp_path: Path) -> None:
    eng = engine(tmp_path)
    ident = eng.identity()
    assert ident["gguf_sha256"] == eng.gguf_sha256 and "min_free_gib" not in ident
    assert eng.model_copy(update={"min_free_gib": 9}).identity() == ident
    assert eng.model_copy(update={"gguf_sha256": "f" * 64}).identity() != ident


# ----------------------------------------------------------------------------- runner
def test_runner_writes_timing_on_the_prediction_line_and_resumes(tmp_path: Path) -> None:
    items = [PromptItem(f"dev-{i}", ITEM.messages) for i in range(3)]
    out = tmp_path / "predictions.jsonl"
    g = gen()
    s = run_generation(items, g, out, batch_size=1, limit=2)
    assert s.completed == 2 and s.stopped == "limit_reached"
    lines = out.read_text(encoding="utf-8").splitlines()
    assert all('"timing":' in ln for ln in lines)
    with out.open("a", encoding="utf-8") as f:
        f.write('{"id": "dev-2", "raw_')  # crash in the middle of the third line
    s = run_generation(items, g, out, batch_size=1)
    preds = read_jsonl(out, Prediction)
    assert s.attempted == 1 and [p.id for p in preds] == ["dev-0", "dev-1", "dev-2"]
    assert all(p.timing and p.timing["stop"] == "eos" for p in preds)


def test_prediction_without_timing_serialises_as_before() -> None:
    line = Prediction(id="a", raw_output="x").model_dump_json()
    assert "timing" not in line
    assert json.loads(line) == {
        "id": "a",
        "raw_output": "x",
        "pred_sql": None,
        "format_ok": False,
        "gen_latency_ms": None,
        "attempts": 1,
        "error": None,
        "model": None,
    }
    assert Prediction.model_validate_json(line).timing is None


# ----------------------------------------------------------------------------- CLI
def test_cli_run_with_llamacpp_engine(
    mini_spider: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_data = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(build_manifest(mini_spider, cfg_data, "h").model_dump_json(), "utf-8")
    out = tmp_path / "artifacts"
    eng = engine(out)
    gguf_file = out / eng.gguf
    cfg = tmp_path / "g.yaml"
    cfg.write_text(
        "stage: sql5-gguf-eval\nruns_dir: sql5\nbaselines:\n"
        "  - {name: sft_q4_k_m, shots: 0, engine: {kind: llamacpp, source: sft, quant: q4_k_m,"
        " gguf: sql5/gguf/sft-q4_k_m.gguf, tokenizer: sql5/hf/tok, min_free_gib: 0}}\n",
        "utf-8",
    )
    common = ["--config", str(cfg), "--spider-root", str(mini_spider), "--manifest", str(manifest)]
    with pytest.raises(ValueError, match="manifest"):  # GGUF not in a manifest yet
        gen_cli.main(["run", *common, "--baseline", "sft_q4_k_m", "--out", str(out)])

    (gguf_file.parent / "manifest.json").write_text(
        json.dumps({"files": {gguf_file.name: {"sha256": eng.gguf_sha256}}}), "utf-8"
    )
    assert gen_cli.gguf_sha_from_manifest(out, eng.gguf) == eng.gguf_sha256
    assert gen_cli.gguf_sha_from_manifest(out, "sql5/gguf/other.gguf") is None
    original = LlamaCppGenerator.load.__func__  # type: ignore[attr-defined]

    def fake_load(cls: Any, /, engine: LlamaCppEngine, root: Path, **kw: Any) -> LlamaCppGenerator:
        g: LlamaCppGenerator = original(
            cls,
            engine,
            root,
            llama_cls=lambda **k: Llama(**k),
            tokenizer_loader=lambda p: Tok(),
            ps=fake_ps(),
            system_info=lambda: "AVX2 = 1",
            **kw,
        )
        return g

    monkeypatch.setattr(LlamaCppGenerator, "load", classmethod(fake_load))
    gen_cli.main(["run", *common, "--baseline", "sft_q4_k_m", "--out", str(out)])
    [run_dir] = (out / "sql5").glob("sft_q4_k_m-*")
    meta = RunMeta.model_validate_json((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta.model_id.endswith("(SFT merged, GGUF Q4_K_M)") and meta.model_revision is None
    assert meta.generation["provider"] == "llama.cpp"
    assert meta.generation["gguf_sha256"] == eng.gguf_sha256
    assert meta.hardware["host"]["cores_physical"] == 14 and (run_dir / "DONE.json").is_file()
    preds = read_jsonl(run_dir / "predictions.jsonl", Prediction)
    assert preds and all(p.timing for p in preds) and all(p.pred_sql == "SELECT 1" for p in preds)
    log = json.loads((run_dir / "generation_log.jsonl").read_text(encoding="utf-8"))
    assert log["session"]["ac_power"] is True

    # The unchanged SQL-2 scorer reads the run (timing on each line, host in meta.json).
    from text2sql.eval import __main__ as eval_cli

    eval_cli.main(
        [
            "evaluate",
            "--spider-root",
            str(mini_spider),
            "--manifest",
            str(manifest),
            "--run",
            str(run_dir),
        ]
    )
    items = read_jsonl(run_dir / "items.jsonl", ItemResult)
    assert len(items) == len(preds) and all(i.outcome == "wrong_result" for i in items)

    # The pilot (seeded subset) of the same file is its own experiment, apart from the full run.
    gen_cli.main(
        ["run", *common, "--baseline", "sft_q4_k_m", "--out", str(out), "--subset-size", "1"]
    )
    pilot = set((out / "sql5").glob("sft_q4_k_m-*")) - {run_dir}
    [pilot_dir] = pilot
    pilot_meta = RunMeta.model_validate_json((pilot_dir / "meta.json").read_text("utf-8"))
    assert pilot_meta.example_ids is not None and len(pilot_meta.example_ids) == 1
    assert len(read_jsonl(run_dir / "predictions.jsonl", Prediction)) == len(preds)  # untouched

    # A different file (new hash) is a different experiment, so timings are never mixed.
    gguf_file.write_bytes(b"rebuilt")
    new_sha = hashlib.sha256(b"rebuilt").hexdigest()
    (gguf_file.parent / "manifest.json").write_text(
        json.dumps({"files": {gguf_file.name: {"sha256": new_sha}}}), "utf-8"
    )
    gen_cli.main(
        ["run", *common, "--baseline", "sft_q4_k_m", "--out", str(out), "--subset-size", "1"]
    )
    dirs = sorted((out / "sql5").glob("sft_q4_k_m-*"))
    assert len(dirs) == 3
    with pytest.raises(SystemExit, match="preflight is for API"):
        gen_cli.main(["preflight", *common, "--baseline", "sft_q4_k_m"])
