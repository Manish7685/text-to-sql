"""Shared fixtures: a miniature Spider for CPU tests (see ``mini_spider.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest
from mini_spider import build_spider, zip_spider


@pytest.fixture
def mini_spider(tmp_path: Path) -> Path:
    return build_spider(tmp_path / "src")


@pytest.fixture
def mini_zip(tmp_path: Path, mini_spider: Path) -> Path:
    return zip_spider(mini_spider, tmp_path / "spider_data.zip")
