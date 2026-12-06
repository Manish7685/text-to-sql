"""Model registry, benchmark provenance and the lock-protected model manager (SQL-5 step 2).

**Lifecycle.** At most one GGUF model is in memory (about 2-3.5 GiB each on a 16 GB laptop). One
:class:`threading.Lock` protects loading, unloading, switching and generation, so a model can
never be unloaded or replaced while a request is generating with it, and llama.cpp (not safe for
concurrent use of one model object) only ever runs one prompt at a time. A request that cannot
get the lock within ``lock_timeout_s`` fails with :class:`Busy` instead of queueing forever.

**Benchmark provenance.** ``/v1/models`` reports, per file, what the step-1 benchmark measured.
A run counts only if its ``meta.json`` names the same GGUF hash, the test split and the current
prompt version. Status precedence: ``full`` (every test question generated, ``DONE.json`` and
``metrics.json`` present) > ``partial`` (a full run started but not finished: progress only, no
metrics) > ``pilot`` (the 50-question subset only) > ``none``.
"""

from __future__ import annotations

import gc
import json
import statistics
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from text2sql.api.schemas import Benchmark, PilotResult
from text2sql.config import BaselinesConfig, LlamaCppEngine, StrictModel
from text2sql.generate.runner import GenOutput, PromptItem
from text2sql.prompting import prompt_version


# ---------------------------------------------------------------------------------- config
class ApiConfig(StrictModel):
    stage: Literal["sql5-api"]
    gen_config: str
    default_model: str
    models: list[str]
    exec_timeout_s: float = 5.0
    row_cap: int = 1000


# ---------------------------------------------------------------------------------- errors
class ModelError(Exception):
    """Base class; the API maps each subclass to one error code."""


class UnknownModel(ModelError):
    pass


class ModelUnavailable(ModelError):
    """The GGUF file or its manifest hash is missing (nothing was loaded)."""


class InsufficientMemory(ModelError):
    """The free-RAM gate refused to load the model."""


class Busy(ModelError):
    """Another request holds the model lock."""


class GenerationFailed(ModelError):
    pass


# --------------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class ModelEntry:
    name: str
    engine: LlamaCppEngine  # gguf_sha256 filled from the GGUF manifest when it exists
    path: Path  # never sent to clients
    size_bytes: int | None

    @property
    def available(self) -> bool:
        return self.size_bytes is not None and self.engine.gguf_sha256 is not None


def manifest_sha(artifact_root: Path, gguf: str) -> str | None:
    """The recorded SHA-256 of ``gguf`` from ``manifest.json`` next to it (None if not built)."""
    path = artifact_root / gguf
    manifest = path.parent / "manifest.json"
    if not manifest.is_file():
        return None
    entry = json.loads(manifest.read_text(encoding="utf-8")).get("files", {}).get(path.name)
    return str(entry["sha256"]) if entry else None


def build_registry(
    api_cfg: ApiConfig, gen_cfg: BaselinesConfig, artifact_root: Path
) -> dict[str, ModelEntry]:
    entries: dict[str, ModelEntry] = {}
    for name in api_cfg.models:
        spec = gen_cfg.get(name)
        if not isinstance(spec.engine, LlamaCppEngine) or spec.shots != 0:
            raise ValueError(f"{name}: the API serves zero-shot llama.cpp baselines only")
        engine = spec.engine
        if engine.gguf_sha256 is None:
            engine = engine.model_copy(
                update={"gguf_sha256": manifest_sha(artifact_root, engine.gguf)}
            )
        path = artifact_root / engine.gguf
        size = path.stat().st_size if path.is_file() else None
        entries[name] = ModelEntry(name=name, engine=engine, path=path, size_bytes=size)
    if api_cfg.default_model not in entries:
        raise ValueError(f"default model {api_cfg.default_model!r} is not in models")
    return entries


# ------------------------------------------------------------------------------- benchmark
def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _prediction_stats(run_dir: Path) -> tuple[int, float | None, float | None]:
    """Distinct completed IDs, median wall latency (s) and peak RSS (GiB) of a run."""
    ids: set[str] = set()
    latency: list[float] = []
    peak = 0.0
    path = run_dir / "predictions.jsonl"
    if not path.is_file():
        return 0, None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # a torn final line from an interrupted write
        if rec.get("error") is not None or rec.get("raw_output") is None:
            continue
        ids.add(rec["id"])
        if rec.get("gen_latency_ms") is not None:
            latency.append(float(rec["gen_latency_ms"]) / 1000)
        peak = max(peak, float((rec.get("timing") or {}).get("peak_rss_mib") or 0.0))
    median = round(statistics.median(latency), 2) if latency else None
    return len(ids), median, (round(peak / 1024, 2) if peak else None)


def benchmark_status(
    runs_root: Path, name: str, gguf_sha256: str | None, n_total: int
) -> Benchmark:
    full: tuple[dict[str, Any], Path] | None = None
    partial: Path | None = None
    pilot: PilotResult | None = None
    current_prompt = prompt_version(())
    for meta_path in sorted(runs_root.glob(f"{name}-*/meta.json")):
        meta = _read_json(meta_path)
        if meta is None or gguf_sha256 is None:
            continue
        if (meta.get("generation") or {}).get("gguf_sha256") != gguf_sha256:
            continue
        if meta.get("split") != "test" or meta.get("prompt_version") != current_prompt:
            continue
        run_dir = meta_path.parent
        metrics = _read_json(run_dir / "metrics.json")
        scored = metrics is not None and isinstance(metrics.get("benchmark"), dict)
        if meta.get("example_ids") is None and meta.get("n_examples") == n_total:
            if (run_dir / "DONE.json").is_file() and scored and metrics is not None:
                full = (metrics["benchmark"], run_dir)
            elif partial is None:
                partial = run_dir
        elif meta.get("example_ids") is not None and scored and metrics is not None:
            b = metrics["benchmark"]
            pilot = PilotResult(n=int(meta["n_examples"]), ex=b["ex_single_db"], em=b["em"])
    if full is not None:
        b, run_dir = full
        done, median, peak = _prediction_stats(run_dir)
        return Benchmark(
            status="full",
            n_total=n_total,
            n_completed=done,
            ex=b["ex_single_db"],
            ex_ci95=[round(x, 4) for x in b["ex_ci95"]],
            em=b["em"],
            median_latency_s=median,
            peak_rss_gib=peak,
            pilot=pilot,
            note=f"Full benchmark: all {n_total} test questions, laptop CPU, one at a time.",
        )
    if partial is not None:
        done, _, _ = _prediction_stats(partial)
        return Benchmark(
            status="partial",
            n_total=n_total,
            n_completed=done,
            pilot=pilot,
            note=(
                f"Full benchmark in progress ({done}/{n_total}); no full-run metrics yet. "
                "Pilot figures, if shown, cover a 50-question subset only."
            ),
        )
    if pilot is not None:
        return Benchmark(
            status="pilot",
            n_total=n_total,
            pilot=pilot,
            note=f"Pilot only ({pilot.n} questions); not a full benchmark result.",
        )
    return Benchmark(status="none", n_total=n_total, note="No benchmark run for this file.")


# ---------------------------------------------------------------------------------- manager
class TextGenerator(Protocol):
    def generate(self, batch: Sequence[PromptItem]) -> list[GenOutput]: ...


Loader = Callable[[ModelEntry], TextGenerator]


def llamacpp_loader(artifact_root: Path, max_new_tokens: int, seed: int) -> Loader:
    """Load a GGUF exactly as the benchmark does (hash check, free-RAM gate, same tokenizer and
    decoding). Mains power is not required for serving; it only matters for timing studies."""

    def load(entry: ModelEntry) -> TextGenerator:
        from text2sql.bench.host import GateError
        from text2sql.generate.llamacpp import LlamaCppGenerator

        engine = entry.engine.model_copy(update={"require_ac_power": False})
        try:
            return LlamaCppGenerator.load(
                engine, artifact_root, max_new_tokens=max_new_tokens, seed=seed
            )
        except GateError as e:  # SystemExit subclass: must not escape a worker thread
            raise InsufficientMemory(str(e)) from None
        except (FileNotFoundError, ValueError) as e:
            raise ModelUnavailable(f"{entry.name}: {type(e).__name__}") from None

    return load


@dataclass(frozen=True)
class Generation:
    output: GenOutput
    load_ms: float | None


class ModelManager:
    def __init__(
        self,
        registry: dict[str, ModelEntry],
        loader: Loader,
        *,
        lock_timeout_s: float = 15.0,
    ) -> None:
        self.registry = registry
        self._loader = loader
        self._lock = threading.Lock()
        self.lock_timeout_s = lock_timeout_s
        self._name: str | None = None
        self._model: TextGenerator | None = None

    @property
    def loaded(self) -> str | None:
        return self._name

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def entry(self, name: str) -> ModelEntry:
        try:
            return self.registry[name]
        except KeyError:
            raise UnknownModel(name) from None

    def _acquire(self) -> None:
        if not self._lock.acquire(timeout=self.lock_timeout_s):
            raise Busy(f"model busy for more than {self.lock_timeout_s:g}s")

    def _unload_locked(self) -> None:
        model, self._model, self._name = self._model, None, None
        close = getattr(getattr(model, "llm", None), "close", None)
        if callable(close):
            close()
        del model
        gc.collect()

    def _ensure_locked(self, entry: ModelEntry) -> float | None:
        """Load ``entry`` (unloading any other model first). Returns load time or None."""
        if self._name == entry.name and self._model is not None:
            return None
        if not entry.available:
            raise ModelUnavailable(f"{entry.name}: GGUF file or manifest hash missing")
        self._unload_locked()  # free the old model's RAM before the gate checks free memory
        start = time.perf_counter()
        self._model = self._loader(entry)
        self._name = entry.name
        return round((time.perf_counter() - start) * 1000, 1)

    def generate(self, name: str, item: PromptItem) -> Generation:
        """Blocking; call from a worker thread, never on the event loop."""
        entry = self.entry(name)
        self._acquire()
        try:
            load_ms = self._ensure_locked(entry)
            if self._model is None:  # unreachable: _ensure_locked loads or raises
                raise GenerationFailed("no model loaded")
            outputs = self._model.generate([item])
        finally:
            self._lock.release()
        if len(outputs) != 1:
            raise GenerationFailed("generator returned no output")
        return Generation(output=outputs[0], load_ms=load_ms)

    def unload(self) -> None:
        self._acquire()
        try:
            self._unload_locked()
        finally:
            self._lock.release()
