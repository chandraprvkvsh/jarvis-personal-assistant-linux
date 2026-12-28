"""Which `momentum daemon` processes of this user run on a given Planner database.

Jarvis can start the Planner's reminder clock in more than one way: jarvis.service (`[service.reminders]` in
services/services.toml), the console supervisor (the `reminders` companion of `planner`), and the user's old systemd
momentum.service. The console and `pa doctor` both look here, so the clock is started once and a real duplicate is named.
The Planner itself also allows only one ticking daemon per database (a file lock): a duplicate stands by, sends nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def momentum_daemons() -> list[dict[str, Any]]:
    """This user's processes (pid, process group, argv, the two environment names that place the data folder)."""
    import os

    out: list[dict[str, Any]] = []
    uid = os.getuid()
    for d in Path("/proc").iterdir() if Path("/proc").is_dir() else []:
        if not d.name.isdigit():
            continue
        try:
            if d.stat().st_uid != uid:
                continue
            argv = [a.decode(errors="replace") for a in (d / "cmdline").read_bytes().split(b"\0") if a]
            if "daemon" not in argv:
                continue
            pgid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[2])
            env = {}
            for item in (d / "environ").read_bytes().split(b"\0"):
                k, _, v = item.decode(errors="replace").partition("=")
                if k in ("XDG_DATA_HOME", "HOME"):
                    env[k] = v
        except (OSError, ValueError, IndexError):
            continue  # gone, or not ours to read
        out.append({"pid": int(d.name), "pgid": pgid, "argv": argv, "env": env})
    return out


def is_momentum(argv: list[str]) -> bool:
    """`momentum daemon ...` or `python -m momentum daemon ...` (a program named momentum, not an editor on a file)."""
    if not argv:
        return False
    if Path(argv[0]).name == "momentum":
        return True
    if not Path(argv[0]).name.startswith("python") or len(argv) < 2:
        return False
    # `python -m momentum daemon`, or the installed console script as the kernel shows it: `python /venv/bin/momentum daemon`
    return argv[1:3] == ["-m", "momentum"] or Path(argv[1]).name == "momentum"


def other_reminder_daemons(
    db: Path, own_pgid: int | None = None, procs: list[dict[str, Any]] | None = None
) -> list[int]:
    """The pids of `momentum daemon` processes on this database, other than the process group `own_pgid` (the
    console's own clock). A daemon's database: --db, else XDG_DATA_HOME, else HOME, as the Planner resolves it."""
    try:
        want = db.resolve()
    except OSError:
        return []
    found = []
    for p in momentum_daemons() if procs is None else procs:
        argv = list(p.get("argv") or [])
        if (
            not is_momentum(argv)
            or "daemon" not in argv
            or (own_pgid is not None and p.get("pgid") == own_pgid)
        ):
            continue
        path: Path | None = None
        for i, a in enumerate(argv):
            if a == "--db" and i + 1 < len(argv):
                path = Path(argv[i + 1])
            elif a.startswith("--db="):
                path = Path(a[5:])
        env = p.get("env") or {}
        if path is None:
            xdg = env.get("XDG_DATA_HOME")
            if xdg and Path(xdg).is_absolute():
                path = Path(xdg) / "momentum" / "app.db"
            elif env.get("HOME"):
                path = Path(env["HOME"]) / ".local" / "share" / "momentum" / "app.db"
        try:
            if path is not None and path.expanduser().resolve() == want:
                found.append(int(p["pid"]))
        except OSError:
            continue
    return found
