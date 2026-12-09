"""``python -m text2sql.bench`` - SQL-5 step 1 on the laptop CPU.

    python -m text2sql.bench ram
    python -m text2sql.bench build  --config configs/sql5_bench.yaml --out ROOT --step merge
    python -m text2sql.bench build  ... --step convert --source base|sft
    python -m text2sql.bench build  ... --step quantize --source base|sft --quant q8_0|q4_k_m
    python -m text2sql.bench verify --manifest ROOT/sql5/gguf/manifest.json --dir BACKUP_DIR
    python -m text2sql.bench kv     --config configs/sql5_bench.yaml \
        --gen-config configs/sql5_gguf.yaml --spider-root DIR --manifest data/manifest.json \
        --out ROOT [--limit N]
    python -m text2sql.bench report --runs RUN... [--reference base=RUN --reference sft=RUN] \
        [--kv KV_DIR] --out results/sql5
    python -m text2sql.bench fetch  --out ROOT [--repo Manish1806/spider-text-to-sql]

``ROOT`` is the artifact root outside the repository (``C:/Users/<you>/text2sql-artifacts``).
GGUF benchmark runs themselves use ``python -m text2sql.generate run --config
configs/sql5_gguf.yaml ...`` (the same resumable runner as SQL-2..4), then ``python -m
text2sql.eval evaluate``. Every memory-heavy command checks free RAM and mains power first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

from text2sql.artifacts import StageDir, write_json_atomic
from text2sql.bench import gguf, host
from text2sql.config import BaselinesConfig, KVCacheConfig, Sql5Config, StrictModel, load_config
from text2sql.generate.llamacpp import sha256_file


class KVRun(StrictModel):
    """Everything that defines a KV-cache run (its folder is named by this hash)."""

    kv: KVCacheConfig
    seed: int
    merged_manifest_sha256: str
    prompt_version: str
    dataset_manifest_hash: str
    example_ids: list[str]


def cmd_ram() -> None:
    print(
        json.dumps(
            {
                "ram_free_gib": host.free_ram_gib(),
                "ac_power": host.on_ac_power(),
                **{k: v for k, v in host.host_info().items() if k != "versions"},
            },
            indent=2,
        ),
        flush=True,
    )


def cmd_build(cfg: Sql5Config, root: Path, step: str, source: str, quant: str | None) -> None:
    b = cfg.build
    if step == "merge":
        print(gguf.merge_sft(b, root), flush=True)
    elif step == "convert":
        print(gguf.convert(b, root, "sft" if source == "sft" else "base"), flush=True)
    else:
        if quant not in ("q8_0", "q4_k_m"):
            raise SystemExit("--step quantize needs --quant q8_0 or q4_k_m")
        q: Literal["q8_0", "q4_k_m"] = "q8_0" if quant == "q8_0" else "q4_k_m"
        print(gguf.quantize(b, root, "sft" if source == "sft" else "base", q), flush=True)


def cmd_kv(
    cfg: Sql5Config,
    gen_cfg: BaselinesConfig,
    spider_root: Path,
    manifest_path: Path,
    root: Path,
    limit: int | None,
) -> None:
    from text2sql.bench import kv as kvmod
    from text2sql.data.spider import Manifest
    from text2sql.generate.__main__ import Plan
    from text2sql.runtime import seed_everything

    k = cfg.kv
    merged = root / k.model_dir
    if not gguf.merged_is_complete(merged):
        raise SystemExit(f"{merged}: merged SFT model missing or incomplete (build --step merge)")
    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    spec = gen_cfg.get(k.prompts_from).model_copy(update={"subset_size": k.n_questions})
    plan = Plan(gen_cfg, spec, spider_root, manifest)
    key = KVRun(
        kv=k,
        seed=cfg.seed,
        merged_manifest_sha256=sha256_file(merged / gguf.MERGE_MANIFEST),
        prompt_version=plan.prompt_version,
        dataset_manifest_hash=manifest.config_hash,
        example_ids=[it.id for it in plan.items],
    )
    stage = StageDir(root, "sql5/kv", key)
    if stage.is_complete():
        print(f"skip (done): {stage.path}", flush=True)
        return
    if k.require_ac_power:
        host.require_ac_power("KV-cache experiment", None)
    host.require_free_ram(k.min_free_gib, "KV-cache experiment")
    out = stage.ensure()
    write_json_atomic(
        out / "model_config.json", json.loads((merged / "config.json").read_text(encoding="utf-8"))
    )
    seed_everything(cfg.seed)
    backend = kvmod.TorchKVBackend.load(merged, root / k.tokenizer_dir, k.threads)
    with (out / "sessions.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"host": host.host_info(), **host.memory_mib()}) + "\n")
    summary = kvmod.run_kv(
        plan.items,
        backend,
        backend.tokenizer,
        out / kvmod.KV_FILE,
        max_new_tokens=k.max_new_tokens,
        limit=limit,
        progress=lambda msg: print(msg, flush=True),
    )
    if kvmod.is_complete(out / kvmod.KV_FILE, key.example_ids):
        stage.mark_complete(summary)
    print(json.dumps({"stage": str(out), **summary}), flush=True)


def _references(values: list[str]) -> dict[str, Path]:
    refs: dict[str, Path] = {}
    for v in values:
        name, sep, path = v.partition("=")
        if not sep or name not in ("base", "sft"):
            raise SystemExit(f"--reference must be base=RUN_DIR or sft=RUN_DIR, got {v!r}")
        refs[name] = Path(path)
    return refs


def cmd_fetch(api_config: Path, root: Path, repo: str | None) -> dict[str, str]:
    """Fetch the API's default model (D1) from the release into ``root`` (SQL-6 step 5)."""
    from text2sql.api.models import ApiConfig
    from text2sql.bench.fetch import RELEASE_REPO, fetch_release
    from text2sql.config import LlamaCppEngine

    api = load_config(api_config, ApiConfig)
    engine = load_config(Path(api.gen_config), BaselinesConfig).get(api.default_model).engine
    if not isinstance(engine, LlamaCppEngine):
        raise SystemExit(f"{api.default_model} is not a GGUF model")
    return fetch_release(root, engine, repo=repo or RELEASE_REPO)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="text2sql.bench")
    p.add_argument("command", choices=["ram", "build", "verify", "kv", "report", "fetch"])
    p.add_argument("--config", type=Path, help="configs/sql5_bench.yaml")
    p.add_argument("--out", type=Path, help="artifact root (build, kv) or results dir (report)")
    p.add_argument("--step", choices=["merge", "convert", "quantize"])
    p.add_argument("--source", choices=["base", "sft"], default="sft")
    p.add_argument("--quant", choices=["q8_0", "q4_k_m"])
    p.add_argument("--manifest", type=Path, help="verify: GGUF manifest; kv: dataset manifest")
    p.add_argument("--dir", type=Path, help="verify: folder holding the copies")
    p.add_argument("--gen-config", type=Path, help="kv: configs/sql5_gguf.yaml (prompts)")
    p.add_argument("--spider-root", type=Path)
    p.add_argument("--limit", type=int, help="kv: at most N generations in this call")
    p.add_argument("--runs", type=Path, nargs="*", default=[])
    p.add_argument("--reference", action="append", default=[], help="base=RUN or sft=RUN")
    p.add_argument("--kv", type=Path, help="report: KV-cache stage folder")
    p.add_argument("--repo", help="fetch: release repository (default: the SQL-6 release)")
    p.add_argument("--api-config", type=Path, default=Path("configs/sql5_api.yaml"))
    a = p.parse_args(argv)
    if a.command == "ram":
        cmd_ram()
        return
    if a.command == "verify":
        if a.manifest is None or a.dir is None:
            p.error("verify needs --manifest and --dir")
        result = gguf.verify_copy(a.manifest, a.dir)
        print(json.dumps(result, indent=2), flush=True)
        if any(v != "ok" for v in result.values()):
            raise SystemExit(1)
        return
    if a.command == "fetch":
        if a.out is None:
            p.error("fetch needs --out")
        print(json.dumps(cmd_fetch(a.api_config, a.out, a.repo), indent=2), flush=True)
        return
    if a.command == "report":
        if a.out is None:
            p.error("report needs --out")
        from text2sql.bench.report import write_report

        write_report(a.runs, a.out, _references(a.reference), a.kv)
        return
    if a.config is None or a.out is None:
        p.error(f"{a.command} needs --config and --out")
    cfg = load_config(a.config, Sql5Config)
    if a.command == "build":
        if a.step is None:
            p.error("build needs --step")
        cmd_build(cfg, a.out, a.step, a.source, a.quant)
    else:
        if a.gen_config is None or a.spider_root is None or a.manifest is None:
            p.error("kv needs --gen-config, --spider-root and --manifest")
        gen_cfg = load_config(a.gen_config, BaselinesConfig)
        cmd_kv(cfg, gen_cfg, a.spider_root, a.manifest, a.out, a.limit)


if __name__ == "__main__":
    main()
