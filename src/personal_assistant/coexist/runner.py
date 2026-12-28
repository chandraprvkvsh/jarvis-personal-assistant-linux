"""One swappable command runner for every coexistence probe."""

from __future__ import annotations

import subprocess
from collections.abc import Callable

Runner = Callable[[list[str]], tuple[int, str]]


def default_runner(argv: list[str]) -> tuple[int, str]:
    """Run a fixed argument list (never a shell); (127, "") when the tool is missing or too slow."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=8, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return p.returncode, p.stdout
