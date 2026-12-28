"""The few files the wizard writes: progress state, llm.env (the existing secret store), config.toml [safety]."""

from __future__ import annotations

import json
import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from personal_assistant import paths
from personal_assistant.model_setup import FileError as FileError  # noqa: E402,F401 - re-exported: moved there
from personal_assistant.model_setup import _atomic_write as _atomic_write
from personal_assistant.model_setup import llm_env_path as llm_env_path
from personal_assistant.model_setup import write_llm_env as write_llm_env

# ---- progress state ----------------------------------------------------------------------------------------------


def state_path() -> Path:
    return paths.state_dir() / "firstrun.json"


def load_state() -> dict[str, Any]:
    try:
        raw = json.loads(state_path().read_text())
        steps = raw.get("steps")
        if isinstance(steps, dict):
            return {"steps": {str(k): str(v) for k, v in steps.items()}}
    except (OSError, ValueError, AttributeError):
        pass
    return {"steps": {}}


def save_state(state: dict[str, Any]) -> None:
    doc = {
        "version": 1,
        "updated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "steps": state.get("steps", {}),
    }
    _atomic_write(state_path(), json.dumps(doc, indent=1))


# ---- llm.env -----------------------------------------------------------------------------------------------------


# ---- config.toml [safety] region ---------------------------------------------------------------------------------


def config_toml() -> Path:
    return paths.config_dir() / "config.toml"


def read_region() -> str | None:
    try:
        table = tomllib.loads(config_toml().read_text()).get("safety")
    except (OSError, ValueError):
        return None
    raw = table.get("region") if isinstance(table, dict) else None
    return raw.strip().upper() if isinstance(raw, str) and raw.strip() else None


def write_region(code: str) -> Path:
    """Add `[safety] region = "XX"`, touching nothing else. Refuses (and writes nothing) when the file is not valid TOML or
    keeps `safety` as an inline table."""
    if not re.fullmatch(r"[A-Z]{2,5}", code):
        raise FileError("not a region code")
    p = config_toml()
    try:
        old = p.read_text() if p.exists() else ""
        mode = (p.stat().st_mode & 0o777) if p.exists() else 0o600
        data = tomllib.loads(old)
    except (OSError, ValueError):
        raise FileError(
            "config.toml is not valid TOML; fix or remove it by hand, then run `pa setup` again"
        ) from None
    line = f'region = "{code}"'
    header = re.search(r"^\[safety\][ \t]*(#.*)?$", old, re.M)
    if "safety" in data and not header:
        raise FileError(
            "config.toml defines `safety` in a form this wizard will not edit; add region by hand"
        )
    if header:
        new = old[: header.end()] + "\n" + line + old[header.end() :]
    else:
        new = (
            old
            + ("" if not old or old.endswith("\n") else "\n")
            + ("\n" if old else "")
            + f"[safety]\n{line}\n"
        )
    try:
        if tomllib.loads(new).get("safety", {}).get("region") != code:
            raise ValueError
    except ValueError:
        raise FileError("could not add the region safely; add it to config.toml by hand") from None
    _atomic_write(p, new, mode)
    return p
