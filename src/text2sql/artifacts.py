"""Stage output directories keyed by config hash, with a completion marker (P1-R37).

Layout: ``<root>/<stage>/<config_hash>/``. A stage is complete only when ``DONE.json`` exists in
that directory; it is written last, atomically, so a run killed half-way (for example a Colab
disconnect) is never mistaken for a finished one. Callers check ``is_complete`` and skip the
stage instead of recomputing it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from text2sql.config import config_hash

DONE_FILE = "DONE.json"


@dataclass(frozen=True)
class StageDir:
    root: Path
    stage: str
    config: BaseModel

    @property
    def hash(self) -> str:
        return config_hash(self.config)

    @property
    def path(self) -> Path:
        return self.root / self.stage / self.hash

    def ensure(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=True)
        config_file = self.path / "config.json"
        if not config_file.exists():
            write_json_atomic(config_file, self.config.model_dump(mode="json"))
        return self.path

    def is_complete(self) -> bool:
        return (self.path / DONE_FILE).is_file()

    def mark_complete(self, summary: dict[str, Any] | None = None) -> None:
        self.ensure()
        record = {
            "stage": self.stage,
            "config_hash": self.hash,
            "completed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "summary": summary or {},
        }
        write_json_atomic(self.path / DONE_FILE, record)


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON via a temp file and rename, so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    tmp.write_text(text, encoding="utf-8", newline="\n")  # LF on every OS (matches git)
    tmp.replace(path)
