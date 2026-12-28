"""Contract conformance kit for tests: run any plug-in folder against the contract (protocol 1 and 1.1)
exactly as `pa plugins conformance <dir>` does, in a throwaway sandbox. Used by tests/plugins, tests/plugins_runway and
tests/plugins_health; a new plug-in's tests should call `assert_conformant(<its folder>)`.

The checks live in `personal_assistant.plugins.conformance` (so the CLI can run them on an installed console); this
module adds the pytest-facing helpers.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from personal_assistant.plugins.conformance import Report, run_conformance

__all__ = ["assert_conformant", "check", "clean_copy"]


def check(folder: Path, *, timeout_s: float = 5.0) -> Report:
    return run_conformance(Path(folder), timeout_s=timeout_s)


def assert_conformant(folder: Path, *, timeout_s: float = 5.0) -> Report:
    rep = check(folder, timeout_s=timeout_s)
    assert rep.ok, "\n".join(rep.lines())
    return rep


def clean_copy(src: Path, dst: Path) -> Path:
    """The folder as a user installs it (`cp -r` minus any __pycache__ a local import left behind), private modes."""
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for d, _dirs, files in os.walk(dst):
        os.chmod(d, 0o700)
        for f in files:
            p = os.path.join(d, f)
            os.chmod(p, 0o700 if os.access(p, os.X_OK) else 0o600)
    return dst
