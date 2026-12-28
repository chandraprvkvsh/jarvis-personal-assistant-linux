"""Session-wide guard: no test may read or write the user's real assistant folders.

found `host_hash.key` and `console/run/` in the user's real `~/.local/share/personal-assistant/`, written by
test runs that were started without the local-ci sandbox: every test that does not build its own sandbox resolved
`paths.data_dir` (platformdirs: HOME / XDG_DATA_HOME) to the real folder. The root conftest therefore points HOME and
every XDG_* folder at one temp tree before any test runs, and fails the session if the real folders changed anyway
(a hard-coded path, a subprocess started with the real HOME, a captured env).

What counts as "changed": a new or removed entry anywhere under the real folders, or a changed mtime of any entry
except the live database files (`assistant.db`, `-wal`, `-shm`, `-journal`): an assistant the user is running writes
those all day, so their mtime says nothing about the tests (their presence is still compared).
"""

from __future__ import annotations

import os
import pwd
import tempfile
from pathlib import Path

APP = "personal-assistant"
XDG = ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR")
LIVE_DB = ("assistant.db", "assistant.db-wal", "assistant.db-shm", "assistant.db-journal")
MAX_ENTRIES = 5000


def real_home() -> Path:
    """The account's home from the password database: an HOME variable (sandboxed or not) cannot move it."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def real_dirs(home: Path | None = None) -> list[Path]:
    h = home or real_home()
    return [h / ".local" / "share" / APP, h / ".config" / APP, h / ".local" / "state" / APP]


def snapshot(dirs: list[Path]) -> dict[str, float | None]:
    """{path: mtime_ns or None for the live database files}; lstat only, never follows links, never reads a file."""
    out: dict[str, float | None] = {}
    for root in dirs:
        if not root.exists():
            continue
        stack = [root]
        while stack and len(out) < MAX_ENTRIES:
            d = stack.pop()
            try:
                out[str(d)] = None if d.name in LIVE_DB else os.lstat(d).st_mtime_ns
                if d.is_dir() and not d.is_symlink():
                    stack.extend(sorted(d.iterdir()))
            except OSError:
                continue
    return out


def diff(before: dict[str, float | None], after: dict[str, float | None]) -> list[str]:
    lines = [f"new: {p}" for p in sorted(after.keys() - before.keys())]
    lines += [f"removed: {p}" for p in sorted(before.keys() - after.keys())]
    lines += [f"modified: {p}" for p in sorted(before.keys() & after.keys()) if before[p] != after[p]]
    return lines


def sandbox_env(root: Path) -> dict[str, str]:
    """HOME and every XDG folder inside `root` (created, 0700)."""
    env = {"HOME": str(root / "home")}
    for k in XDG:
        env[k] = str(root / k.lower())
    for v in env.values():
        Path(v).mkdir(parents=True, exist_ok=True, mode=0o700)
    return env


def install() -> tuple[Path, dict[str, float | None], dict[str, str | None]]:
    """Point HOME/XDG at a fresh temp tree; returns (tree, snapshot of the real folders, previous env values)."""
    before = snapshot(real_dirs())
    root = Path(tempfile.mkdtemp(prefix="pa-test-home-"))
    old = {k: os.environ.get(k) for k in ("HOME", *XDG)}
    os.environ.update(sandbox_env(root))
    return root, before, old
