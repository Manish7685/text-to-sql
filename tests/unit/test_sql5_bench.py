"""SQL-5 bench package with fakes: RAM/power gates, merge/convert/quantize/manifest, the KV-cache
experiment (resume, pairing, identical-output check), the trade-off report and the CLI."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_sql5_llamacpp import ITEM, Tok, fake_ps

from text2sql.bench import __main__ as bench_cli
from text2sql.bench import gguf, host
from text2sql.bench import kv as kvmod
from text2sql.bench.report import benchmark_report, timing_summary, to_markdown, write_report
from text2sql.config import DataConfig, GgufBuildConfig
from text2sql.data.spider import build_manifest
from text2sql.eval.records import (
    ItemResult,
    Prediction,
    RunMeta,
    dump_json,
    read_jsonl,
    write_jsonl,
)
from text2sql.generate.llamacpp import sha256_file
from text2sql.generate.runner import PromptItem


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def no_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    """Code paths called without a ps argument get the fake (CI has no psutil)."""
    ps = fake_ps()
    monkeypatch.setattr(host, "_psutil", lambda p=None: p if p is not None else ps)


# ----------------------------------------------------------------------------- host
def test_ram_and_power_gates() -> None:
    assert host.free_ram_gib(fake_ps(free_gib=9.5)) == 9.5
    assert host.require_free_ram(8.0, "merge", fake_ps(free_gib=9.5)) == 9.5
    with pytest.raises(host.GateError, match=r"merge: 7\.90 GiB RAM free, 8\.0 GiB required"):
        host.require_free_ram(8.0, "merge", fake_ps(free_gib=7.9))
    assert host.on_ac_power(fake_ps(plugged=None)) is None
    host.require_ac_power("x", fake_ps(plugged=None))
    with pytest.raises(host.GateError, match="battery"):
        host.require_ac_power("x", fake_ps(plugged=False))
    assert host.memory_mib(fake_ps()) == {"rss_mib": 500.0, "peak_rss_mib": 900.0}
    info = host.host_info(fake_ps())
    assert info["ram_total_gib"] == 16.0 and info["cpu"] and "llama_system_info" not in info
    assert issubclass(host.GateError, SystemExit)


# ----------------------------------------------------------------------------- build
HF_CONFIG = {
    "model_type": "qwen2",
    "num_hidden_layers": 2,
    "hidden_size": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 16,
}
GOOD_HEADER = {
    "architecture": "qwen2",
    "block_count": 2,
    "embedding_length": 8,
    "head_count": 4,
    "head_count_kv": 2,
    "n_vocab": 16,
    "eos_token_id": 9,
    "add_bos_token": False,
    "n_tensors": 3,
}


def build_cfg(root: Path) -> GgufBuildConfig:
    base = root / "sql5/hf/base"
    base.mkdir(parents=True)
    (base / "model.safetensors").write_bytes(b"base")
    for name in (*gguf.TOKENIZER_FILES, "generation_config.json"):
        (base / name).write_text("{}", encoding="utf-8")
    (base / "config.json").write_text(json.dumps(HF_CONFIG), encoding="utf-8")
    (base / "tokenizer_config.json").write_text('{"eos_token": "<|im_end|>"}', encoding="utf-8")
    added = [{"id": 8, "content": "<|endoftext|>"}, {"id": 9, "content": "<|im_end|>"}]
    (base / "tokenizer.json").write_text(json.dumps({"added_tokens": added}), encoding="utf-8")
    adapter = root / "sql5/adapters/sft"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"lora")
    ad = {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]}
    (adapter / "adapter_config.json").write_text(json.dumps(ad), encoding="utf-8")
    (root / "tools").mkdir()
    (root / "tools/convert_hf_to_gguf.py").write_text("# converter", encoding="utf-8")
    return GgufBuildConfig(
        base_revision="r" * 40,
        base_dir="sql5/hf/base",
        base_weights_sha256=sha(b"base"),
        adapter_dir="sql5/adapters/sft",
        adapter_sha256=sha(b"lora"),
        merged_dir="sql5/merged/sft",
        gguf_dir="sql5/gguf",
        convert_python="envs/convert/python.exe",
        convert_script="tools/convert_hf_to_gguf.py",
        llama_cpp_commit="c" * 40,
    )


class FakeMerge:
    def __init__(self, loaded: int = 4) -> None:
        self.calls, self.loaded = 0, loaded  # 2 layers x 2 target modules

    def merge(self, base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
        self.calls += 1
        (out_dir / "model.safetensors").write_bytes(b"merged")
        (out_dir / "config.json").write_text(json.dumps(HF_CONFIG), encoding="utf-8")
        return {"dtype": "float16", "lora_b_modules": 4, "lora_b_nonzero": self.loaded}


def test_merge_checks_hashes_and_ram_then_writes_a_verified_folder(tmp_path: Path) -> None:
    cfg = build_cfg(tmp_path)
    with pytest.raises(host.GateError):
        gguf.merge_sft(cfg, tmp_path, FakeMerge(), fake_ps(free_gib=7.0))
    assert not (tmp_path / cfg.merged_dir).exists()
    with pytest.raises(ValueError, match="SFT adapter"):
        gguf.merge_sft(cfg.model_copy(update={"adapter_sha256": "0" * 64}), tmp_path, FakeMerge())
    backend = FakeMerge()
    merged = gguf.merge_sft(cfg, tmp_path, backend, fake_ps())
    manifest = json.loads((merged / gguf.MERGE_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["adapter_sha256"] == cfg.adapter_sha256 and manifest["merge"]["dtype"]
    assert manifest["files"]["model.safetensors"] == sha(b"merged")
    assert (merged / "tokenizer.json").is_file() and gguf.merged_is_complete(merged)
    assert not merged.with_name(merged.name + ".part").exists()
    assert manifest["lora"]["target_modules"] == ["q_proj", "v_proj"]
    assert manifest["adapter_config_sha256"] and "config.json" in manifest["base_files_sha256"]
    gguf.merge_sft(cfg, tmp_path, backend, fake_ps())
    assert backend.calls == 1  # second call skipped
    (merged / "model.safetensors").write_bytes(b"corrupt")
    assert not gguf.merged_is_complete(merged)
    with pytest.raises(SystemExit, match="inspect it first"):  # never deleted automatically
        gguf.merge_sft(cfg, tmp_path, backend, fake_ps())


def test_merge_refuses_an_adapter_that_did_not_load(tmp_path: Path) -> None:
    cfg = build_cfg(tmp_path)
    with pytest.raises(RuntimeError, match="adapter not fully loaded: 3 non-zero"):
        gguf.merge_sft(cfg, tmp_path, FakeMerge(loaded=3), fake_ps())
    merged = tmp_path / cfg.merged_dir
    assert not merged.exists() and merged.with_name(merged.name + ".part").exists()
    gguf.merge_sft(cfg, tmp_path, FakeMerge(), fake_ps())  # a retry replaces the .part folder
    assert gguf.merged_is_complete(merged) and not merged.with_name(merged.name + ".part").exists()


def fake_run(
    calls: list[list[str]],
    code: int = 0,
    head: str = "c" * 40,
    changes: str = "",
    header: dict[str, Any] | None = None,
) -> Callable[..., Any]:
    """git, the converter env (versions, GGUF header) and the converter itself."""

    def run(cmd: list[str], check: bool, **kw: Any) -> Any:
        if cmd[0] == "git":
            out = head if "rev-parse" in cmd else changes
            return SimpleNamespace(returncode=0, stdout=out + "\n", stderr="")
        if cmd[1:3] == ["-I", "-c"] and cmd[3] == gguf.VERSIONS_SRC:
            return SimpleNamespace(returncode=0, stdout='{"transformers": "4.57.6"}', stderr="")
        if cmd[1:3] == ["-I", "-c"]:  # header of cmd[-1]
            name = Path(cmd[-1]).name
            ftype = next((v for k, v in gguf.FILE_TYPES.items() if f"-{k}." in name), 0)
            meta = {**GOOD_HEADER, "file_type": ftype, **(header or {})}
            return SimpleNamespace(returncode=0, stdout=json.dumps(meta), stderr="")
        calls.append(cmd)
        if code == 0:
            Path(cmd[-1]).write_bytes(b"GGUF f16 " + cmd[2].encode())
        return SimpleNamespace(returncode=code)

    return run


def test_convert_records_hash_and_provenance_and_resumes(tmp_path: Path) -> None:
    cfg = build_cfg(tmp_path)
    calls: list[list[str]] = []
    with pytest.raises(SystemExit, match="run merge first"):
        gguf.convert(cfg, tmp_path, "sft", fake_run(calls), fake_ps())
    with pytest.raises(RuntimeError, match="exit 1"):
        gguf.convert(cfg, tmp_path, "base", fake_run(calls, code=1), fake_ps())
    out = gguf.convert(cfg, tmp_path, "base", fake_run(calls), fake_ps())
    assert calls[-1][3:6] == ["--outtype", "f16", "--outfile"] and calls[-1][-1].endswith(".part")
    assert calls[-1][1].endswith("convert_hf_to_gguf.py") and out.name == "base-f16.gguf"
    entry = gguf.read_manifest(out.parent)["files"]["base-f16.gguf"]
    assert entry["sha256"] == sha(out.read_bytes()) and entry["quant"] == "f16"
    assert entry["converter"].endswith("c" * 40) and entry["base_weights_sha256"] == sha(b"base")
    n = len(calls)
    gguf.convert(cfg, tmp_path, "base", fake_run(calls), fake_ps())
    assert len(calls) == n  # skipped
    gguf.merge_sft(cfg, tmp_path, FakeMerge(), fake_ps())
    sft = gguf.convert(cfg, tmp_path, "sft", fake_run(calls), fake_ps())
    assert "merge_manifest_sha256" in gguf.read_manifest(sft.parent)["files"][sft.name]
    detail = entry["converter_detail"]
    assert detail["commit"] == "c" * 40 and detail["convert_env"]["transformers"] == "4.57.6"
    assert entry["gguf_metadata"]["file_type"] == 1 and entry["gguf_metadata"]["eos_token_id"] == 9


def test_convert_refuses_wrong_checkout_and_bad_header(tmp_path: Path) -> None:
    cfg = build_cfg(tmp_path)
    calls: list[list[str]] = []
    with pytest.raises(SystemExit, match="expected " + "c" * 40):
        gguf.convert(cfg, tmp_path, "base", fake_run(calls, head="d" * 40), fake_ps())
    with pytest.raises(SystemExit, match="local changes"):
        gguf.convert(cfg, tmp_path, "base", fake_run(calls, changes=" M x.py"), fake_ps())
    assert calls == []  # the converter never ran
    out = tmp_path / cfg.gguf_dir / "base-f16.gguf"
    with pytest.raises(RuntimeError, match="'eos_token_id': \\(151643, 9\\)"):
        gguf.convert(
            cfg, tmp_path, "base", fake_run(calls, header={"eos_token_id": 151643}), fake_ps()
        )
    assert not out.exists() and not gguf.read_manifest(out.parent)["files"]  # not accepted
    with pytest.raises(RuntimeError, match="n_tensors"):
        gguf.convert(cfg, tmp_path, "base", fake_run(calls, header={"n_tensors": 0}), fake_ps())
    gguf.convert(cfg, tmp_path, "base", fake_run(calls), fake_ps())
    with pytest.raises(RuntimeError, match="'file_type': \\(1, 15\\)"):
        bad = fake_run(calls, header={"file_type": 1})
        gguf.quantize(cfg, tmp_path, "base", "q4_k_m", FakeLib(), fake_ps(), run=bad)
    assert not (out.parent / "base-q4_k_m.gguf").exists()


class FakeLib:
    def __init__(self, rc: int = 0) -> None:
        self.rc, self.params = rc, SimpleNamespace(ftype=0, nthread=0)

    def llama_model_quantize_default_params(self) -> Any:
        return self.params

    def llama_model_quantize(self, src: bytes, dst: bytes, params: Any) -> int:
        if self.rc == 0:
            Path(dst.decode()).write_bytes(b"quantized " + Path(src.decode()).read_bytes())
        return self.rc


def test_quantize_uses_the_right_ftype_and_records_its_source(tmp_path: Path) -> None:
    cfg = build_cfg(tmp_path)
    with pytest.raises(SystemExit, match="run convert first"):
        gguf.quantize(cfg, tmp_path, "base", "q4_k_m", FakeLib(), fake_ps())
    f16 = gguf.convert(cfg, tmp_path, "base", fake_run([]), fake_ps())
    with pytest.raises(RuntimeError, match="code 1"):
        gguf.quantize(cfg, tmp_path, "base", "q4_k_m", FakeLib(rc=1), fake_ps())
    with pytest.raises(host.GateError):
        gguf.quantize(cfg, tmp_path, "base", "q4_k_m", FakeLib(), fake_ps(free_gib=1.0))
    lib = FakeLib()
    out = gguf.quantize(cfg, tmp_path, "base", "q4_k_m", lib, fake_ps(), run=fake_run([]))
    assert lib.params.ftype == 15 and lib.params.nthread == 8 and out.name == "base-q4_k_m.gguf"
    entry = gguf.read_manifest(out.parent)["files"][out.name]
    assert entry["from_sha256"] == sha(f16.read_bytes()) and "ftype 15" in entry["quantizer"]
    assert (
        entry["quantize_params"]["ftype"] == 15 and entry["quantize_params"]["imatrix_set"] is False
    )
    assert entry["gguf_metadata"]["file_type"] == 15
    lib8 = FakeLib()
    gguf.quantize(cfg, tmp_path, "base", "q8_0", lib8, fake_ps(), run=fake_run([]))
    assert lib8.params.ftype == 7
    again = FakeLib(rc=1)  # would fail if called: the recorded file is skipped
    gguf.quantize(cfg, tmp_path, "base", "q8_0", again, fake_ps())


def test_verify_copy_reports_ok_missing_and_mismatch(tmp_path: Path) -> None:
    cfg = build_cfg(tmp_path)
    out = gguf.convert(cfg, tmp_path, "base", fake_run([]), fake_ps())
    gguf.quantize(cfg, tmp_path, "base", "q8_0", FakeLib(), fake_ps(), run=fake_run([]))
    backup = tmp_path / "drive"
    backup.mkdir()
    (backup / out.name).write_bytes(out.read_bytes())
    manifest = out.parent / gguf.GGUF_MANIFEST
    assert gguf.verify_copy(manifest, backup) == {
        "base-f16.gguf": "ok",
        "base-q8_0.gguf": "missing",
    }
    (backup / "base-q8_0.gguf").write_bytes(b"truncated")
    assert gguf.verify_copy(manifest, backup)["base-q8_0.gguf"] == "MISMATCH"
    with pytest.raises(SystemExit):
        bench_cli.main(["verify", "--manifest", str(manifest), "--dir", str(backup)])
    (backup / "base-q8_0.gguf").write_bytes((out.parent / "base-q8_0.gguf").read_bytes())
    bench_cli.main(["verify", "--manifest", str(manifest), "--dir", str(backup)])


# ----------------------------------------------------------------------------- KV cache
class FakeKV:
    """Same tokens with and without the cache unless ``differ`` is set."""

    eos_token_id = 2

    def __init__(self, differ: bool = False, clock: Any = None) -> None:
        self.differ, self.calls = differ, []  # type: ignore[var-annotated]

    def generate(
        self, ids: list[int], use_cache: bool, max_new_tokens: int, on_token: Callable[[], None]
    ) -> list[int]:
        self.calls.append(use_cache)
        out = [100, 7, 2] if use_cache or not self.differ else [100, 2]
        for _ in out:
            on_token()
        return out[:max_new_tokens]


def tick() -> Callable[[], float]:
    t = [0.0]

    def clock() -> float:
        t[0] += 0.1
        return t[0]

    return clock


ITEMS = [PromptItem(f"dev-{i}", ITEM.messages) for i in range(3)]
QWEN15 = {"num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2,
          "hidden_size": 1536}  # fmt: skip


def test_kv_runs_alternate_modes_resume_and_check_identical_outputs(tmp_path: Path) -> None:
    out = tmp_path / kvmod.KV_FILE
    backend = FakeKV()
    s = kvmod.run_kv(
        ITEMS, backend, Tok(), out, max_new_tokens=256, limit=3, clock=tick(), ps=fake_ps()
    )
    assert s == {"attempted": 3, "already_done": 0} and backend.calls == [True, False, False]
    assert not kvmod.is_complete(out, [i.id for i in ITEMS])
    with out.open("a", encoding="utf-8") as f:
        f.write('{"id": "dev-1", "use_')  # torn line
    s = kvmod.run_kv(ITEMS, backend, Tok(), out, max_new_tokens=256, clock=tick(), ps=fake_ps())
    assert s == {"attempted": 3, "already_done": 3} and backend.calls[3:] == [True, True, False]
    assert kvmod.is_complete(out, [i.id for i in ITEMS])
    records = read_jsonl(out, kvmod.KVRecord)
    assert (
        len(records) == 6
        and records[0].stop == "eos"
        and records[0].text == "```sql\nSELECT 1\n``` x"
    )
    assert records[0].ttft_ms == pytest.approx(100.0) and records[0].decode_tok_s is not None
    summary = kvmod.summarize_kv(records, [i.id for i in ITEMS], QWEN15)
    assert summary["identical_outputs"] == 3 and summary["differing_ids"] == []
    assert summary["kv_cache_bytes_per_token_fp32"] == 2 * 28 * 2 * 128 * 4 == 57_344
    assert summary["modes"]["cache_on"]["n"] == 3 and summary["slowdown_without_cache"]["median"]
    assert summary["ac_power_all"] is True


def test_kv_reports_differing_outputs_and_max_new_tokens(tmp_path: Path) -> None:
    out = tmp_path / kvmod.KV_FILE
    kvmod.run_kv(
        ITEMS[:2], FakeKV(differ=True), Tok(), out, max_new_tokens=256, clock=tick(), ps=fake_ps()
    )
    records = read_jsonl(out, kvmod.KVRecord)
    summary = kvmod.summarize_kv(records, ["dev-0", "dev-1"], QWEN15)
    assert summary["identical_outputs"] == 0 and summary["differing_ids"] == ["dev-0", "dev-1"]
    rec = kvmod.generate_once(
        FakeKV(),
        Tok(),
        ITEM,
        use_cache=True,
        max_new_tokens=1,
        session="s",
        clock=tick(),
        ps=fake_ps(),
    )
    assert rec.stop == "max_new_tokens" and rec.decode_tok_s is None
    assert kvmod.mode_order(0) == (True, False) and kvmod.mode_order(1) == (False, True)


# ----------------------------------------------------------------------------- report
IDS = [f"dev-{i:04d}" for i in range(10)]


def _item(i: str, ex: bool) -> ItemResult:
    return ItemResult(
        id=i, db_id=f"db{int(i[-1]) % 3}", difficulty="easy", outcome="correct" if ex else
        "wrong_result", ex=ex, em=ex, em_parsed=True, pred_sql="SELECT 1", executed_ok=True,
        empty_result=False, exec_latency_ms=1.0, gen_latency_ms=10.0,
    )  # fmt: skip


def _run(
    root: Path,
    name: str,
    correct: set[str],
    gen: dict[str, Any],
    ids: list[str] = IDS,
    subset: bool = False,
    sql: str = "SELECT 1",
) -> Path:
    d = root / name
    d.mkdir(parents=True)
    meta = RunMeta(
        experiment_id=name, created_at="t", split="test", n_examples=len(ids),
        example_ids=ids if subset else None, dataset={}, model_id="m", prompt_version="p",
        generation=gen, seed=1, harness_version="h",
        hardware={"host": {"cpu": "Intel Core Ultra 5 125H", "cores_physical": 14,
                           "cores_logical": 18, "ram_total_gib": 15.4, "os": "Windows",
                           "versions": {"llama-cpp-python": "0.3.36"}}},
    )  # fmt: skip
    (d / "meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    write_jsonl(d / "items.jsonl", [_item(i, i in correct) for i in ids])
    dump_json(d / "metrics.json", {"value_placeholder": True})
    timed = gen.get("provider") == "llama.cpp"
    preds = [
        Prediction(
            id=i, raw_output=f"```sql\n{sql}\n```", pred_sql=sql, format_ok=True,
            timing={"prompt_tokens": 900, "gen_tokens": 30, "stop": "eos", "ttft_ms": 800.0 + k,
                    "total_ms": 2000.0 + 10 * k, "prompt_tok_s": 1100.0, "decode_tok_s": 25.0,
                    "other_special_tokens": 0, "gguf_tokenizer_match": True, "session": "s1",
                    "ac_power": True, "rss_mib": 1500.0, "peak_rss_mib": 1600.0 + k}
            if timed else None,
        )
        for k, i in enumerate(ids)
    ]  # fmt: skip
    write_jsonl(d / "predictions.jsonl", list(preds))
    return d


def gguf_gen(source: str, quant: str) -> dict[str, Any]:
    return {"provider": "llama.cpp", "source": source, "quant": quant, "gguf_bytes": 2**30,
            "gguf_sha256": "s", "n_threads": 8}  # fmt: skip


def test_report_rows_pairs_markdown_and_plots(tmp_path: Path) -> None:
    runs = [
        _run(tmp_path, "sft_q4", set(IDS[:6]), gguf_gen("sft", "q4_k_m"), sql="SELECT 2"),
        _run(tmp_path, "sft_f16", set(IDS[:8]), gguf_gen("sft", "f16")),
        _run(tmp_path, "sft_q8", set(IDS[:8]), gguf_gen("sft", "q8_0")),
        _run(tmp_path, "base_f16", set(IDS[:5]), gguf_gen("base", "f16")),
    ]
    ref = _run(tmp_path, "hf_sft", set(IDS[:8]), {"adapter": {"path": "x/checkpoint-816"}})
    kv_dir = tmp_path / "kv"
    kvmod.run_kv(
        ITEMS,
        FakeKV(),
        Tok(),
        kv_dir / kvmod.KV_FILE,
        max_new_tokens=256,
        clock=tick(),
        ps=fake_ps(),
    )
    (kv_dir / "config.json").write_text(json.dumps({"example_ids": [i.id for i in ITEMS]}), "utf-8")
    (kv_dir / "model_config.json").write_text(json.dumps(QWEN15), "utf-8")
    report = benchmark_report(runs, {"sft": ref}, kv_dir, n_resamples=200)
    assert [r["label"] for r in report["gguf"]] == [
        "base GGUF F16", "sft GGUF F16", "sft GGUF Q8_0", "sft GGUF Q4_K_M"]  # fmt: skip
    q4 = report["gguf"][3]
    assert q4["ex_single_db"] == 0.6 and q4["timing"]["median_total_ms"] == 2045.0
    assert q4["timing"]["peak_rss_mib"] == 1609.0 and q4["timing"]["gguf_tokenizer_match"] == 10
    assert report["references"][0]["label"] == "sft HF fp16 (Colab T4)"
    assert "timing" not in report["references"][0]
    kinds = [(p["kind"], p["a"], p["b"]) for p in report["paired"]]
    assert kinds == [
        ("engine", "sft HF fp16 (Colab T4)", "sft GGUF F16"),
        ("quantization", "sft GGUF F16", "sft GGUF Q8_0"),
        ("quantization", "sft GGUF F16", "sft GGUF Q4_K_M"),
    ]
    engine_pair, _, q4_pair = report["paired"]
    assert engine_pair["identical_raw_output"] == 10 and q4_pair["identical_pred_sql"] == 0
    assert q4_pair["ex_diff_b_minus_a"] == pytest.approx(-0.2) and q4_pair["a_only"] == 2
    assert "holm_significant" in q4_pair and report["hardware"]["cores_logical"] == 18
    assert report["kv_cache"]["identical_outputs"] == 3
    md = to_markdown(report)
    assert "| sft GGUF Q4_K_M | 1024 | 60.0 |" in md and "## KV cache" in md
    assert "speed not comparable" in md and "Intel Core Ultra 5 125H" in md

    out = tmp_path / "results"
    write_report(runs, out, {"sft": ref}, kv_dir, n_resamples=200)
    for name in (
        "benchmark.json",
        "benchmark.md",
        "accuracy_vs_latency.png",
        "accuracy_vs_memory.png",
    ):
        assert (out / name).is_file()


def test_report_guards_and_pilot(tmp_path: Path) -> None:
    a = _run(tmp_path, "a", set(), gguf_gen("sft", "f16"), ids=IDS[:4], subset=True)
    b = _run(tmp_path, "b", set(), gguf_gen("sft", "q8_0"), ids=IDS[:5], subset=True)
    with pytest.raises(SystemExit, match="same questions"):
        benchmark_report([a, b])
    hf = _run(tmp_path, "hf", set(), {})
    with pytest.raises(SystemExit, match="--reference"):
        benchmark_report([a, hf])
    with pytest.raises(SystemExit, match="no GGUF"):
        benchmark_report([])
    short = _run(tmp_path, "short", set(), {}, ids=IDS[5:])
    with pytest.raises(SystemExit, match="lacks 4"):
        benchmark_report([a], {"sft": short})
    out = tmp_path / "pilot"
    report = write_report([a], out, {"sft": hf}, n_resamples=100)  # full reference restricted
    assert report["subset"] and report["references"][0]["n"] == 4
    assert (out / "benchmark_pilot.md").read_text(encoding="utf-8").count("Pilot subset") == 1
    assert not (out / "accuracy_vs_latency.png").exists()
    assert timing_summary([])["median_total_ms"] is None


# ----------------------------------------------------------------------------- CLI
def test_cli_ram_build_report_and_argument_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_psutil: None,
) -> None:
    bench_cli.main(["ram"])
    assert json.loads(capsys.readouterr().out)["ram_free_gib"] == 12.0
    called: list[tuple[str, ...]] = []

    def record(*args: Any) -> Path:
        called.append(tuple(a for a in args if isinstance(a, str)))
        return tmp_path

    monkeypatch.setattr(gguf, "merge_sft", lambda b, r: record("merge"))
    monkeypatch.setattr(gguf, "convert", lambda b, r, s: record("convert", s))
    monkeypatch.setattr(gguf, "quantize", lambda b, r, s, q: record("quantize", s, q))
    cfg = ["--config", "configs/sql5_bench.yaml", "--out", str(tmp_path)]
    bench_cli.main(["build", *cfg, "--step", "merge"])
    bench_cli.main(["build", *cfg, "--step", "convert", "--source", "base"])
    bench_cli.main(["build", *cfg, "--step", "quantize", "--source", "sft", "--quant", "q4_k_m"])
    assert called == [("merge",), ("convert", "base"), ("quantize", "sft", "q4_k_m")]
    with pytest.raises(SystemExit, match="needs --quant"):
        bench_cli.main(["build", *cfg, "--step", "quantize"])
    for bad in (["build", *cfg], ["verify"], ["report"], ["kv", *cfg], ["build"]):
        with pytest.raises(SystemExit):
            bench_cli.main(bad)
    with pytest.raises(SystemExit, match="base=RUN_DIR"):
        bench_cli._references(["gemini=x"])
    run = _run(tmp_path, "r", set(IDS[:3]), gguf_gen("base", "f16"))
    ref = _run(tmp_path, "hf", set(IDS[:3]), {})
    bench_cli.main(
        ["report", "--runs", str(run), "--reference", f"base={ref}", "--out", str(tmp_path / "res")]
    )
    assert json.loads((tmp_path / "res" / "benchmark.json").read_text(encoding="utf-8"))["paired"]


def test_cli_kv_gates_runs_and_resumes(
    mini_spider: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_psutil: None
) -> None:
    cfg_data = DataConfig.model_validate({"zip_sha256": "a" * 64, "val_target_questions": 2})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(build_manifest(mini_spider, cfg_data, "h").model_dump_json(), "utf-8")
    root = tmp_path / "artifacts"
    gen_cfg = tmp_path / "g.yaml"
    gen_cfg.write_text(
        "stage: sql5-gguf-eval\nruns_dir: sql5\nbaselines:\n"
        "  - {name: sft_f16, shots: 0, engine: {kind: llamacpp, source: sft, quant: f16,"
        " gguf: g.gguf, tokenizer: tok}}\n",
        "utf-8",
    )
    args = [
        *("kv", "--config", "configs/sql5_bench.yaml", "--gen-config", str(gen_cfg)),
        *("--spider-root", str(mini_spider), "--manifest", str(manifest), "--out", str(root)),
    ]
    with pytest.raises(SystemExit, match="merged SFT model missing"):
        bench_cli.main(args)
    merged = root / "sql5/merged/sft_checkpoint-816"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text(json.dumps(QWEN15), "utf-8")
    write = {"config.json": sha256_file(merged / "config.json")}
    (merged / gguf.MERGE_MANIFEST).write_text(json.dumps({"files": write}), "utf-8")
    monkeypatch.setattr(
        host, "_psutil", lambda p=None: p if p is not None else fake_ps(free_gib=8.0)
    )
    with pytest.raises(host.GateError, match=r"9\.0 GiB required"):
        bench_cli.main(args)
    monkeypatch.setattr(host, "_psutil", lambda p=None: p if p is not None else fake_ps())
    backend = FakeKV()
    backend.tokenizer = Tok()  # type: ignore[attr-defined]
    monkeypatch.setattr(kvmod.TorchKVBackend, "load", classmethod(lambda cls, m, t, n: backend))
    bench_cli.main([*args, "--limit", "1"])
    [stage] = (root / "sql5/kv").iterdir()
    assert not (stage / "DONE.json").exists() and len(backend.calls) == 1
    bench_cli.main(args)
    assert (stage / "DONE.json").is_file() and (stage / "model_config.json").is_file()
    key = json.loads((stage / "config.json").read_text(encoding="utf-8"))
    assert key["kv"]["dtype"] == "float32" and len(backend.calls) == 2 * len(key["example_ids"])
    bench_cli.main(args)  # done: skipped
    assert len(backend.calls) == 2 * len(key["example_ids"])
