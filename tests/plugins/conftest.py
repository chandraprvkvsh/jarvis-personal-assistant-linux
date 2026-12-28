"""Fixtures for the plug-in tests: a private plug-in root in tmp, owner actions through the CLI functions only."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import personal_assistant.plugins as plugins_pkg
from personal_assistant.data.db import connect

HELLO = Path(plugins_pkg.__file__).parent / "examples" / "hello"
FIX = Path(__file__).parent / "fixtures"


def _private_tree(p: Path) -> None:
    for d, _dirs, files in os.walk(p):
        os.chmod(d, 0o700)
        for f in files:
            os.chmod(os.path.join(d, f), 0o600)


@pytest.fixture
def conn() -> Any:
    c = connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def penv(tmp_path: Path) -> Any:
    from personal_assistant.plugins.catalog import PluginCatalog
    from personal_assistant.plugins.state import PluginState

    root = tmp_path / "plugins"
    root.mkdir(mode=0o700)

    def install(src: Path, name: str | None = None) -> Path:
        dst = root / (name or src.name)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        _private_tree(dst)
        return dst

    state = PluginState(tmp_path / "state" / "plugins.json")
    catalog = PluginCatalog(root, state, data_root=tmp_path / "data")
    return SimpleNamespace(root=root, install=install, state=state, catalog=catalog, tmp=tmp_path)


def owner_ready(penv: Any, conn: Any, pid: str, grant: list[str] | None = None) -> None:
    """The user's path: read (show), trust, enable. Through the CLI functions, as `pa plugins` does."""
    from personal_assistant.plugins import cli as pcli

    lines: list[str] = []
    assert pcli.trust(penv.catalog, pid, conn, yes=True, grant=grant, out=lines.append) == 0, lines
    assert pcli.enable(penv.catalog, pid, conn, out=lines.append) == 0, lines
