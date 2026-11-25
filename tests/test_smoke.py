"""Fresh-clone smoke tests: the package imports, settings load and secrets stay hidden."""

from __future__ import annotations

import importlib

import pytest

import text2sql
from text2sql.runtime import Settings

pytestmark = pytest.mark.smoke


def test_package_imports() -> None:
    assert text2sql.__version__ == "0.1.0"
    for module in ("text2sql.sql.executor", "text2sql.spike.decision", "text2sql.config"):
        importlib.import_module(module)


def test_settings_defaults_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("T2S_GEMINI_API_KEY", raising=False)
    s = Settings(_env_file=None)
    assert s.gemini_model == "gemini-3.5-flash-lite"
    assert s.hf_namespace == "Manish1806"
    assert not s.gemini_available


def test_gemini_key_is_never_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("T2S_GEMINI_API_KEY", "test-value-not-a-key")
    s = Settings(_env_file=None)
    assert s.gemini_available
    assert "test-value-not-a-key" not in repr(s) and "test-value-not-a-key" not in str(s)
    assert "test-value-not-a-key" not in s.model_dump_json()
