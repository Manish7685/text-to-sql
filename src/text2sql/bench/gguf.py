"""Build the six GGUF files (P1-R11): {base, SFT} x {F16, Q8_0, Q4_K_M}, on the laptop CPU.

1. **Merge** (SFT only): the base weights in fp16, ``PeftModel.from_pretrained(...)
   .merge_and_unload()``, cast to fp16, saved as safetensors with the tokenizer. This is the
   Colab evaluation's merge (``HFGenerator.load``), on the CPU instead of a T4.
2. **Convert**: llama.cpp's ``convert_hf_to_gguf.py --outtype f16``, run in its own environment
   (it pins transformers 4.57.6), at the llama.cpp commit bundled in llama-cpp-python.
3. **Quantize**: ``llama_model_quantize`` from the llama-cpp-python bindings (the wheel ships no
   ``llama-quantize`` program), F16 -> Q8_0 and Q4_K_M.

Every step writes to a ``.part`` file or folder and renames it only on success, then records the
output's SHA-256 in ``manifest.json`` (GGUF folder) or ``merge_manifest.json`` (merged folder).
A step whose output is already recorded with a matching hash is skipped, so the build resumes.
Each step checks free RAM first (owner rule: no merge below 8 GB free).

Checks before a ``.part`` output is accepted: the merge must have loaded every LoRA module of the
adapter (PEFT only warns on missing keys, which would silently give back the base model); the
converter checkout must be at the pinned commit with no local changes; every GGUF's header
(read with the checkout's ``gguf-py``) must match the HF config (architecture, layers, heads,
vocabulary, EOS token) and the requested file type.
"""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from text2sql.artifacts import write_json_atomic
from text2sql.bench import host
from text2sql.config import GgufBuildConfig
from text2sql.generate.hf import ADAPTER_WEIGHTS
from text2sql.generate.llamacpp import sha256_file

Source = Literal["base", "sft"]
QUANT_FTYPES = {"q8_0": 7, "q4_k_m": 15}  # LLAMA_FTYPE_MOSTLY_Q8_0, LLAMA_FTYPE_MOSTLY_Q4_K_M
FILE_TYPES = {"f16": 1, **QUANT_FTYPES}  # general.file_type in the GGUF header
QUANT_PARAMS = (
    "output_tensor_type",
    "token_embedding_type",
    "allow_requantize",
    "quantize_output_tensor",
    "only_copy",
    "pure",
    "keep_split",
    "dry_run",
)  # recorded as the bindings set them (library defaults)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
MERGE_MANIFEST = "merge_manifest.json"
GGUF_MANIFEST = "manifest.json"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def gguf_name(source: Source, quant: str) -> str:
    return f"{source}-{quant}.gguf"


def check_hash(path: Path, expected: str, what: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{what} {path.name}: SHA-256 {actual} != expected {expected}")


# ----------------------------------------------------------------------------- merge
class MergeBackend(Protocol):
    def merge(self, base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
        """Merge the adapter into the fp16 base and save it (safetensors) into ``out_dir``."""
        ...


class TorchMergeBackend:
    """The real merge (needs the ``sql5-cpu`` group): fp16 on the CPU, as in Colab."""

    def merge(self, base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.float16)
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
        lora_b = [p for n, p in peft_model.named_parameters() if ".lora_B." in n]
        nonzero = sum(1 for p in lora_b if bool(p.detach().abs().max() > 0))  # B starts at 0
        model = peft_model.merge_and_unload().to(torch.float16)
        model.save_pretrained(str(out_dir))  # transformers 5 always writes safetensors
        return {
            "dtype": "float16",
            "device": "cpu",
            "method": "PeftModel.merge_and_unload",
            "lora_b_modules": len(lora_b),
            "lora_b_nonzero": nonzero,
        }


def expected_lora_modules(base_dir: Path, adapter_dir: Path) -> tuple[int, dict[str, Any]]:
    """LoRA modules the adapter must have loaded: layers x target modules (and its settings)."""
    base = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    ad = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if ad.get("layers_to_transform") or ad.get("modules_to_save"):
        raise SystemExit("adapter uses layers_to_transform/modules_to_save: update the check")
    settings = {k: ad.get(k) for k in ("peft_type", "r", "lora_alpha", "use_rslora", "use_dora")}
    settings["target_modules"] = sorted(ad["target_modules"])
    return int(base["num_hidden_layers"]) * len(ad["target_modules"]), settings


def _hashes(folder: Path, names: tuple[str, ...]) -> dict[str, str]:
    return {n: sha256_file(folder / n) for n in names if (folder / n).is_file()}


def merged_is_complete(merged: Path) -> bool:
    """True if the merged folder's manifest exists and every listed file has its hash."""
    manifest = merged / MERGE_MANIFEST
    if not manifest.is_file():
        return False
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    return all(
        (merged / name).is_file() and sha256_file(merged / name) == sha
        for name, sha in files.items()
    )


def merge_sft(
    cfg: GgufBuildConfig, root: Path, backend: MergeBackend | None = None, ps: Any = None
) -> Path:
    """Merge the SFT adapter into the base (skipped if already done and verified)."""
    merged = root / cfg.merged_dir
    if merged_is_complete(merged):
        print(f"skip (done): {merged}", flush=True)
        return merged
    base, adapter = root / cfg.base_dir, root / cfg.adapter_dir
    check_hash(base / "model.safetensors", cfg.base_weights_sha256, "base weights")
    check_hash(adapter / ADAPTER_WEIGHTS, cfg.adapter_sha256, "SFT adapter")
    if merged.exists():  # not verified above: never delete it automatically
        raise SystemExit(f"{merged} exists but does not match its manifest; inspect it first")
    expected_lora, lora_settings = expected_lora_modules(base, adapter)
    host.require_ac_power("merge", ps)
    host.require_free_ram(cfg.min_free_gib_merge, "merge", ps)
    part = merged.with_name(merged.name + ".part")
    if part.exists():
        shutil.rmtree(part)  # a crashed earlier attempt; never a finished output
    part.mkdir(parents=True)
    info = (backend or TorchMergeBackend()).merge(base, adapter, part)
    if not info.get("lora_b_modules") == info.get("lora_b_nonzero") == expected_lora:
        raise RuntimeError(  # the .part folder stays unfinished and is never used
            f"adapter not fully loaded: {info.get('lora_b_nonzero')} non-zero LoRA B of "
            f"{info.get('lora_b_modules')} modules, expected {expected_lora}"
        )
    for name in (*TOKENIZER_FILES, "generation_config.json"):
        if (base / name).is_file() and not (part / name).is_file():
            shutil.copy2(base / name, part / name)
    files = {
        f.name: sha256_file(f) for f in sorted(part.iterdir()) if f.is_file()
    }  # before the manifest itself exists
    write_json_atomic(
        part / MERGE_MANIFEST,
        {
            "created_at": now(),
            "base_model_id": cfg.base_model_id,
            "base_revision": cfg.base_revision,
            "base_weights_sha256": cfg.base_weights_sha256,
            "base_files_sha256": _hashes(
                base, ("config.json", "generation_config.json", *TOKENIZER_FILES)
            ),
            "adapter_dir": cfg.adapter_dir,
            "adapter_sha256": cfg.adapter_sha256,
            "adapter_config_sha256": sha256_file(adapter / "adapter_config.json"),
            "lora": lora_settings,
            "merge": info,
            "versions": host.versions(),
            "peak_memory": host.memory_mib(ps),
            "files": files,
        },
    )
    part.replace(merged)
    return merged


# ----------------------------------------------------------------------------- manifest
def read_manifest(gguf_dir: Path) -> dict[str, Any]:
    path = gguf_dir / GGUF_MANIFEST
    if path.is_file():
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data
    return {"files": {}}


def record_gguf(gguf_dir: Path, file: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Hash ``file`` and add it to the manifest (atomic rewrite)."""
    manifest = read_manifest(gguf_dir)
    manifest["files"][file.name] = {
        "sha256": sha256_file(file),
        "bytes": file.stat().st_size,
        "created_at": now(),
        **entry,
    }
    write_json_atomic(gguf_dir / GGUF_MANIFEST, manifest)
    return dict(manifest["files"][file.name])


def is_recorded(gguf_dir: Path, file: Path) -> bool:
    entry = read_manifest(gguf_dir)["files"].get(file.name)
    return bool(entry) and file.is_file() and sha256_file(file) == entry["sha256"]


def verify_copy(manifest_path: Path, folder: Path) -> dict[str, str]:
    """Compare every file of a GGUF manifest with its copy in ``folder`` (Drive backup check)."""
    files = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    result: dict[str, str] = {}
    for name, entry in files.items():
        copy = folder / name
        if not copy.is_file():
            result[name] = "missing"
        else:
            result[name] = "ok" if sha256_file(copy) == entry["sha256"] else "MISMATCH"
    return result


# ----------------------------------------------------------------------------- convert
Runner = Callable[..., Any]

# Run in the converter environment with the checkout's gguf-py: the header facts we check/record.
INSPECT_SRC = """
import json, sys
sys.path.insert(0, sys.argv[1])
from gguf import GGUFReader
r = GGUFReader(sys.argv[2])
def get(k):
    f = r.fields.get(k)
    return None if f is None else f.contents()
arch = get("general.architecture")
toks = r.fields.get("tokenizer.ggml.tokens")
print(json.dumps({
    "architecture": arch, "name": get("general.name"), "file_type": get("general.file_type"),
    "n_tensors": len(r.tensors), "block_count": get(f"{arch}.block_count"),
    "embedding_length": get(f"{arch}.embedding_length"),
    "head_count": get(f"{arch}.attention.head_count"),
    "head_count_kv": get(f"{arch}.attention.head_count_kv"),
    "context_length": get(f"{arch}.context_length"),
    "n_vocab": None if toks is None else len(toks.data),
    "tokenizer_model": get("tokenizer.ggml.model"), "tokenizer_pre": get("tokenizer.ggml.pre"),
    "eos_token_id": get("tokenizer.ggml.eos_token_id"),
    "add_bos_token": get("tokenizer.ggml.add_bos_token"),
}))
"""
VERSIONS_SRC = (
    "import json, sys, numpy, torch, transformers; print(json.dumps({'python': "
    "sys.version.split()[0], 'torch': torch.__version__, 'transformers': "
    "transformers.__version__, 'numpy': numpy.__version__}))"
)


def _output(run: Runner, cmd: list[str], what: str) -> str:
    proc = run(cmd, check=False, capture_output=True, text=True)  # fixed argv, no shell
    if proc.returncode != 0:
        raise RuntimeError(f"{what} failed (exit {proc.returncode}): {str(proc.stderr)[-500:]}")
    return str(proc.stdout).strip()


def converter_provenance(cfg: GgufBuildConfig, root: Path, run: Runner) -> dict[str, Any]:
    """Refuse a converter checkout that is not the pinned commit or has local changes."""
    script = root / cfg.convert_script
    repo = str(script.parent)
    head = _output(run, ["git", "-C", repo, "rev-parse", "HEAD"], "git rev-parse")
    if head != cfg.llama_cpp_commit:
        raise SystemExit(f"llama.cpp checkout at {head}, expected {cfg.llama_cpp_commit}")
    changes = _output(
        run, ["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], "git status"
    )
    if changes:
        raise SystemExit(f"llama.cpp checkout has local changes:\n{changes}")
    env = json.loads(
        _output(run, [str(root / cfg.convert_python), "-I", "-c", VERSIONS_SRC], "converter env")
    )
    return {"commit": head, "convert_script_sha256": sha256_file(script), "convert_env": env}


def expected_gguf(model_dir: Path, quant: str) -> dict[str, Any]:
    """Header values a GGUF built from ``model_dir`` must have."""
    c = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    eos = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))["eos_token"]
    eos = eos["content"] if isinstance(eos, dict) else eos
    added = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))["added_tokens"]
    return {
        "architecture": c["model_type"],
        "file_type": FILE_TYPES[quant],
        "block_count": c["num_hidden_layers"],
        "embedding_length": c["hidden_size"],
        "head_count": c["num_attention_heads"],
        "head_count_kv": c.get("num_key_value_heads", c["num_attention_heads"]),
        "n_vocab": c["vocab_size"],
        "eos_token_id": next(t["id"] for t in added if t["content"] == eos),
        "add_bos_token": False,  # the HF runs add no BOS either (IDs are passed anyway)
    }


def check_gguf(
    cfg: GgufBuildConfig, root: Path, path: Path, model_dir: Path, quant: str, run: Runner
) -> dict[str, Any]:
    """Read ``path``'s header and compare it with the HF config; return it for the manifest."""
    gguf_py = (root / cfg.convert_script).parent / "gguf-py"
    cmd = [str(root / cfg.convert_python), "-I", "-c", INSPECT_SRC, str(gguf_py), str(path)]
    meta: dict[str, Any] = json.loads(_output(run, cmd, "GGUF header check"))
    wrong = {
        k: (meta.get(k), v) for k, v in expected_gguf(model_dir, quant).items() if meta.get(k) != v
    }
    if not meta.get("n_tensors"):
        wrong["n_tensors"] = (meta.get("n_tensors"), "> 0")
    if wrong:
        raise RuntimeError(f"{path.name}: GGUF header differs (got, expected): {wrong}")
    return meta


def convert_command(cfg: GgufBuildConfig, root: Path, model_dir: Path, out: Path) -> list[str]:
    return [
        str(root / cfg.convert_python),
        str(root / cfg.convert_script),
        str(model_dir),
        "--outtype",
        "f16",
        "--outfile",
        str(out),
    ]


def convert(
    cfg: GgufBuildConfig,
    root: Path,
    source: Source,
    run: Runner = subprocess.run,
    ps: Any = None,
) -> Path:
    """HF folder -> F16 GGUF with llama.cpp's converter (skipped if already recorded)."""
    gguf_dir = root / cfg.gguf_dir
    out = gguf_dir / gguf_name(source, "f16")
    if is_recorded(gguf_dir, out):
        print(f"skip (done): {out}", flush=True)
        return out
    if source == "base":
        model_dir = root / cfg.base_dir
        check_hash(model_dir / "model.safetensors", cfg.base_weights_sha256, "base weights")
        provenance: dict[str, Any] = {"base_weights_sha256": cfg.base_weights_sha256}
    else:
        model_dir = root / cfg.merged_dir
        if not merged_is_complete(model_dir):
            raise SystemExit(f"{model_dir}: merged model missing or incomplete (run merge first)")
        merge_manifest = model_dir / MERGE_MANIFEST
        provenance = {
            "adapter_sha256": cfg.adapter_sha256,
            "merge_manifest_sha256": sha256_file(merge_manifest),
        }
    converter = converter_provenance(cfg, root, run)
    host.require_ac_power("convert", ps)
    host.require_free_ram(cfg.min_free_gib_convert, "convert", ps)
    gguf_dir.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.unlink(missing_ok=True)
    cmd = convert_command(cfg, root, model_dir, part)
    proc = run(cmd, check=False)  # fixed argv, no shell
    if proc.returncode != 0 or not part.is_file():
        raise RuntimeError(f"convert_hf_to_gguf.py failed (exit {proc.returncode})")
    meta = check_gguf(cfg, root, part, model_dir, "f16", run)  # before the rename
    part.replace(out)
    record_gguf(
        gguf_dir,
        out,
        {
            "source": source,
            "quant": "f16",
            "base_model_id": cfg.base_model_id,
            "base_revision": cfg.base_revision,
            "converter": f"llama.cpp convert_hf_to_gguf.py @ {cfg.llama_cpp_commit}",
            "converter_detail": {**converter, "args": ["--outtype", "f16"]},
            "gguf_metadata": meta,
            **provenance,
        },
    )
    return out


# ----------------------------------------------------------------------------- quantize
def quantize(
    cfg: GgufBuildConfig,
    root: Path,
    source: Source,
    quant: Literal["q8_0", "q4_k_m"],
    lib: Any = None,
    ps: Any = None,
    run: Runner = subprocess.run,
) -> Path:
    """F16 GGUF -> ``quant`` with ``llama_model_quantize`` (skipped if already recorded).

    Library defaults otherwise (no importance matrix, output tensor quantized as Q4_K_M/Q8_0
    normally do); every parameter is recorded in the manifest.
    """
    gguf_dir = root / cfg.gguf_dir
    src, out = gguf_dir / gguf_name(source, "f16"), gguf_dir / gguf_name(source, quant)
    if is_recorded(gguf_dir, out):
        print(f"skip (done): {out}", flush=True)
        return out
    if not is_recorded(gguf_dir, src):
        raise SystemExit(f"{src}: F16 GGUF missing or not in the manifest (run convert first)")
    host.require_ac_power("quantize", ps)
    host.require_free_ram(cfg.min_free_gib_quantize, "quantize", ps)
    if lib is None:
        import llama_cpp

        lib = llama_cpp
    params = lib.llama_model_quantize_default_params()
    params.ftype = QUANT_FTYPES[quant]
    params.nthread = cfg.quantize_threads
    part = out.with_name(out.name + ".part")
    part.unlink(missing_ok=True)
    ref = ctypes.byref(params) if isinstance(params, ctypes.Structure) else params
    rc = lib.llama_model_quantize(str(src).encode("utf-8"), str(part).encode("utf-8"), ref)
    if rc != 0 or not part.is_file():
        raise RuntimeError(f"llama_model_quantize {source}-{quant} failed (code {rc})")
    model_dir = root / (cfg.base_dir if source == "base" else cfg.merged_dir)
    meta = check_gguf(cfg, root, part, model_dir, quant, run)  # before the rename
    part.replace(out)
    src_sha = read_manifest(gguf_dir)["files"][src.name]["sha256"]
    record_gguf(
        gguf_dir,
        out,
        {
            "source": source,
            "quant": quant,
            "from": src.name,
            "from_sha256": src_sha,
            "quantizer": f"llama-cpp-python {host.versions().get('llama-cpp-python', '?')} "
            f"llama_model_quantize (llama.cpp @ {cfg.llama_cpp_commit}), ftype "
            f"{QUANT_FTYPES[quant]}",
            "quantize_params": {
                "ftype": params.ftype,
                "nthread": params.nthread,
                **{k: _plain(getattr(params, k, None)) for k in QUANT_PARAMS},
                "imatrix_set": bool(getattr(params, "imatrix", None)),  # NULL = no imatrix
            },
            "gguf_metadata": meta,
        },
    )
    return out


def _plain(value: Any) -> Any:
    """ctypes bools/ints -> JSON values."""
    return value if value is None or isinstance(value, bool | int | float | str) else str(value)
