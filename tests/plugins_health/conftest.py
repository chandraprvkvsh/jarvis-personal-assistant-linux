from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.plugins_health.helpers import HEALTH_DIR

from personal_assistant.data.db import connect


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
def penv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A sandboxed plug-in root: PA_PLUGINS_DIR is a temp dir, never the user's real folder. The plug-in id is
    `health` (ids have letters only), so the source folder `health_import` is installed as `health`."""
    from personal_assistant.plugins.catalog import PluginCatalog
    from personal_assistant.plugins.state import PluginState

    root = tmp_path / "plugins"
    root.mkdir(mode=0o700)
    monkeypatch.setenv("PA_PLUGINS_DIR", str(root))

    def install(src: Path = HEALTH_DIR, name: str = "health") -> Path:
        dst = root / name
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        _private_tree(dst)
        return dst

    state = PluginState(tmp_path / "state" / "plugins.json")
    catalog = PluginCatalog(root, state, data_root=tmp_path / "data")
    return SimpleNamespace(root=root, install=install, state=state, catalog=catalog, tmp=tmp_path)
