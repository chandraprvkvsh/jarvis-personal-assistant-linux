"""Things the wizard talks to, injectable for tests: the model probe, the database, the environment."""

from __future__ import annotations

import importlib.util
import os
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from personal_assistant.model_setup import PROBE_MAX_TOKENS as PROBE_MAX_TOKENS  # noqa: F401 - re-exported: moved there
from personal_assistant.model_setup import HttpProbe as HttpProbe
from personal_assistant.model_setup import ModelProbe as ModelProbe
from personal_assistant.model_setup import ProbeError as ProbeError
from personal_assistant.model_setup import ProbeResult as ProbeResult


def _rw_db() -> sqlite3.Connection:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def _ro_db() -> sqlite3.Connection:
    """Read-only handle so `--check` can never create or migrate the database."""
    from personal_assistant import paths

    p = paths.db_path()
    if not p.exists():
        raise FileNotFoundError("database not created yet")
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def _voice_installed() -> bool:
    """Is the native voice stack present? find_spec only: nothing is imported and no audio device is touched."""
    try:
        return (
            importlib.util.find_spec("personal_assistant.voice.native") is not None
            and importlib.util.find_spec("sounddevice") is not None
            and importlib.util.find_spec("kokoro_onnx") is not None
        )
    except (ImportError, ValueError):
        return False


@dataclass
class Deps:
    env: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))
    probe: Any = field(default_factory=HttpProbe)
    db_factory: Callable[[], sqlite3.Connection] = _rw_db
    ro_db_factory: Callable[[], sqlite3.Connection] = _ro_db
    voice_installed: Callable[[], bool] = _voice_installed


def default_deps() -> Deps:
    return Deps()
