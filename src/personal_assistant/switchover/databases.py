"""A copy of the old apps' databases, taken by `apply` after the old units stop and before Jarvis starts.

Jarvis upgrades some of them on its first start and an old app refuses an upgraded file ("newer than this code
supports"), so after a restore the old planner would not start (checked on a copy of real data). The data
folders themselves are only ever read here. `old-data.sh`, run by the user after a restore, puts the copies back and
moves the newer files into the snapshot; it deletes nothing.
"""

from __future__ import annotations

import os
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from personal_assistant.switchover.model import JARVIS_UNIT, Root

SCRIPT = "old-data.sh"
# data folder -> its database and the old units that open it
APPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "momentum": ("app.db", ("momentum.service",)),
    "vitalis": ("app.db", ("vitalis.service",)),
    "business-hub": ("app.db", ("business-hub.service",)),
    "focus-shield": ("app.db", ("focus-shield.service", "focus-shield-web.service")),
    "personal-assistant": ("assistant.db", ("personal-assistant.service",)),
}


def _open(p: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{p.absolute().as_uri()}?mode=ro", uri=True, timeout=10)


def _version(p: Path) -> int:
    with closing(_open(p)) as c:
        return int(c.execute("PRAGMA user_version").fetchone()[0])


def copy_all(root: Root, snap: Path) -> list[dict[str, Any]]:
    """Copy every database that exists. Raises OSError when one cannot be copied: Jarvis must not start then."""
    out: list[dict[str, Any]] = []
    for app, (name, _units) in APPS.items():
        src = root.data / app / name
        if not src.is_file() or src.stat().st_size == 0:
            continue
        dst = root.check_writable(snap / "databases" / app / name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
            with closing(_open(src)) as a, closing(sqlite3.connect(dst)) as b:
                a.backup(b)
                ver = int(b.execute("PRAGMA user_version").fetchone()[0])
        except sqlite3.Error as e:
            raise OSError(f"{src} could not be copied ({e}); Jarvis was not started") from e
        out.append({"app": app, "path": str(src), "copy": str(dst), "version": ver})
    return out


def upgraded(saved: list[dict[str, Any]], root: Root) -> list[str]:
    """One line for each database that is now newer than the copy (its old app may refuse to start)."""
    out = []
    for d in saved:
        app = str(d.get("app"))
        if app not in APPS:
            continue  # a manifest is a file anyone with the account can edit
        try:
            have = _version(root.data / app / APPS[app][0])
        except sqlite3.Error:
            continue
        if have > int(d.get("version") or 0):
            out.append(f"{app}: its data was upgraded ({d['version']} -> {have}); the old app may refuse it")
    return out


def script(root: Root, snap: Path, saved: list[dict[str, Any]], running: set[str]) -> str:
    q = shlex.quote
    out = [
        "#!/bin/sh",
        f"# Written by `pa switchover apply` ({snap.name}). Run it only after a restore, when an old app refuses its data.",
        "# Puts the databases back as they were at the switch-over. What was added since is moved to newer-data/ next to",
        "# this script, not deleted.",
        "set -u",
        'SYSTEMCTL="${SYSTEMCTL:-systemctl}"',
        f"HERE={q(str(snap))}",
        f'if "$SYSTEMCTL" --user is-active {JARVIS_UNIT} >/dev/null 2>&1; then',
        '  echo "Jarvis is running: restore first (pa switchover restore --apply)" >&2; exit 1; fi',
        "FAIL=0",
        "DID=0",
        # a unit counts as stopped only when systemd says so: anything else may still have the database open
        'stopped() { s=$("$SYSTEMCTL" --user is-active "$1" 2>/dev/null);'
        ' case "$s" in inactive|failed|unknown) return 0;; *) return 1;; esac; }',
        # swap APP LIVE COPY: the copy is complete on disk before anything moves; a rerun carries on where it stopped
        "swap() {",
        '  d="$HERE/newer-data/$1"; n="${2##*/}"',
        '  [ -s "$3" ] || { echo "$1: the saved copy $3 is missing; nothing was changed" >&2; return 1; }',
        '  mkdir -p -- "$d" && cp -p -- "$3" "$2.old-data.tmp" || return 1',
        '  if [ -e "$2" ] && [ -e "$d/$n" ]; then',
        '    if cmp -s -- "$2" "$3"; then rm -f -- "$2.old-data.tmp"; : > "$d/.done"; return; fi',
        '    d="$d/later-$(date +%s)-$$"; mkdir -- "$d" || return 1; fi',
        '  for s in "" -wal -shm; do if [ -e "$2$s" ]; then mv -- "$2$s" "$d/" || return 1; fi; done',
        '  sync; mv -- "$2.old-data.tmp" "$2" && sync && : > "$HERE/newer-data/$1/.done"; }',
        # app APP LIVE COPY RESTART UNIT...: RESTART lists the units that ran at the switch-over
        "app() {",
        '  a="$1"; live="$2"; copy="$3"; again="$4"; shift 4',
        '  [ ! -e "$HERE/newer-data/$a/.done" ] || return 0',
        "  DID=1; ok=1",
        '  for u in "$@"; do if ! stopped "$u"; then',
        '    case " $again " in *" $u "*) ;; *) again="$again $u";; esac',
        '    "$SYSTEMCTL" --user stop "$u"; fi; done',
        '  for u in "$@"; do stopped "$u" || { echo "$u is still running: $a was left as it is" >&2; ok=0; }; done',
        '  if [ "$ok" = 0 ]; then FAIL=1; return; fi',
        '  if ! swap "$a" "$live" "$copy"; then',
        '    echo "$a: not finished, its app was not started; run this script again" >&2; FAIL=1; return; fi',
        '  for u in $again; do "$SYSTEMCTL" --user reset-failed "$u" >/dev/null 2>&1',
        '    "$SYSTEMCTL" --user start "$u" || FAIL=1; done; }',
    ]
    for d in saved:
        units = APPS[d["app"]][1]
        again = " ".join(u for u in units if u in running)
        out.append(f"app {q(d['app'])} {q(d['path'])} {q(d['copy'])} {q(again)} {' '.join(units)}")
    out += [
        'if [ "$FAIL" != 0 ]; then echo "finished with problems (see above); nothing was deleted" >&2; exit 1; fi',
        'if [ "$DID" = 0 ]; then echo "already done: the newer files are in $HERE/newer-data"; exit 0; fi',
        'echo "the old data is back; the newer files are in $HERE/newer-data"',
        "",
    ]
    return "\n".join(out)
