"""`pa reminders list|test|snooze|done`.

- list: reminders that fired and are not handled, the next ones, and whether the Planner's reminder clock runs.
- test: by default a SANDBOX test: a throwaway Planner database in a temp folder and the Planner's own daemon, which
  raises one desktop notification about 2 s later through its usual notifier chain. Nothing is written to your data.
  `--real` adds a real one-off reminder to your Planner instead, after a yes/no question.
- snooze <instance_id> [--for 10m|1h|evening|tomorrow], done <instance_id>: through the Planner's own routes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from personal_assistant import paths

TEST_TITLE = "Jarvis reminder test"
SNOOZE_OPTIONS = ("10m", "1h", "evening", "tomorrow")
TEST_DELAY_S = 2.0


def _adapter() -> Any:
    from personal_assistant.adapters.base import source_cfgs
    from personal_assistant.adapters.momentum import MomentumAdapter
    from personal_assistant.config import user_tz

    return MomentumAdapter(source_cfgs()["momentum"], tz=str(user_tz()))


def clock_line(age: float | None) -> str:
    from personal_assistant.announce.ownership import reminder_owner

    if reminder_owner(age) == "app" and age is not None:
        return f"reminder daemon: running (beat {max(0, int(age))} s ago)"
    if age is None:
        return "reminder daemon: not running (never ticked); start it with `pa console up all`"
    return f"reminder daemon: not running (last beat {int(age)} s ago); start it with `pa console up all`"


def restart_line() -> str | None:
    p = paths.console_root() / "run" / "reminders.restarts.json"
    try:
        times = [float(t) for t in json.loads(p.read_text()).get("times", [])]
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    recent = [t for t in times if time.time() - t < 3600]
    return f"automatic restarts in the last hour: {len(recent)} of 3"


def _list(_a: argparse.Namespace) -> int:
    from personal_assistant.adapters.base import SourceUnavailable
    from personal_assistant.console.reminders_api import fired

    mom = _adapter()
    try:
        open_rows = asyncio.run(fired(mom))
        ahead = [
            r
            for r in asyncio.run(mom.reminders())
            if int(r["due_utc"]) > time.time() and r.get("id") is not None
        ]
        age = mom.reminder_clock_age_sync()
    except SourceUnavailable as e:
        print(f"The Planner cannot be read: {e}")
        return 1
    print("Fired, not handled:" if open_rows else "Fired, not handled: none")
    for r in open_rows:
        if r["instance_id"] is None:  # no number to answer it by until the Planner's clock picks it up
            print(f"  {r['title']} (due {r['due_local']}, not picked up by the reminder clock yet)")
        else:
            print(f"  #{r['instance_id']} {r['title']} (due {r['due_local']}, {r['status']})")
    print("Next:" if ahead else "Next: none today or tomorrow")
    for r in ahead[:10]:
        print(f"  #{r['id']} {r['title']} ({r['due_local']})")
    print(clock_line(age))
    if (line := restart_line()) is not None:
        print(line)
    return 0


def _done(a: argparse.Namespace) -> int:
    from personal_assistant.adapters.base import SourceUnavailable

    try:
        res = asyncio.run(_adapter().ack(a.instance_id))
    except SourceUnavailable as e:
        print(f"Not done: {e}")
        return 1
    print("It was already done." if res.get("already") else f"Done: reminder #{a.instance_id}.")
    return 0


def _snooze(a: argparse.Namespace) -> int:
    from personal_assistant.adapters.base import SourceUnavailable

    if a.option not in SNOOZE_OPTIONS:
        print(f"Snooze for how long? One of: {', '.join(SNOOZE_OPTIONS)}.")
        return 2
    try:
        asyncio.run(_adapter().snooze(a.instance_id, a.option))
    except SourceUnavailable as e:
        print(f"Not snoozed: {e}")
        return 1
    print(f"Snoozed reminder #{a.instance_id} ({a.option}).")
    return 0


def _daemon_argv() -> list[str]:
    from personal_assistant.console.registry import load_registry

    reg = load_registry()
    argv = list(reg.get("reminders").argv) if "reminders" in reg.ids() else ["momentum", "daemon"]
    if "--capture" in argv:  # a user/test override may already carry options; the test sets its own
        argv = argv[: argv.index("--capture")]
    return argv


def _sandbox_env(tmp: Path) -> dict[str, str]:
    env = dict(os.environ)
    for name in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        env[name] = str(tmp / name.lower())
    env["HOME"] = str(tmp / "home")
    return env  # XDG_RUNTIME_DIR, DBUS_SESSION_BUS_ADDRESS and DISPLAY stay: the notification must reach your desktop


def sandbox_test(capture: Path | None = None, delay: float = TEST_DELAY_S) -> int:
    """One synthetic reminder through the Planner's real daemon and notifier chain, in a throwaway database."""
    base = _daemon_argv()
    with tempfile.TemporaryDirectory(prefix="pa-reminder-test-") as d:
        tmp = Path(d)
        db = tmp / "app.db"
        env = _sandbox_env(tmp)
        extra = ["--capture", str(capture)] if capture is not None else []

        def run(*more: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(  # noqa: S603 - fixed argument list, no shell
                [*base, "--db", str(db), *more, *extra],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )

        first = run("--max-ticks", "1")  # creates the schema (nothing is due yet)
        if first.returncode != 0 or not db.exists():
            print(f"The Planner's daemon did not start: {(first.stderr or first.stdout).strip()[-300:]}")
            return 1
        conn = sqlite3.connect(db, isolation_level=None)
        try:
            row = conn.execute("SELECT value_json FROM settings WHERE key='current_tz'").fetchone()
            tz = json.loads(row[0]) if row else None
            from zoneinfo import ZoneInfo

            wall = datetime.now(ZoneInfo(tz)) if tz else datetime.now().astimezone()
            zone = tz or "UTC"  # floating: the daemon resolves the wall time in its own current zone
            conn.execute(
                "INSERT INTO reminders(title,fire_local,tz,time_mode,class,active,created_utc) VALUES(?,?,?,?,?,?,?)",
                (
                    TEST_TITLE,
                    wall.strftime("%Y-%m-%dT%H:%M"),
                    zone,
                    "floating",
                    "explicit",
                    1,
                    int(time.time()),
                ),
            )
        finally:
            conn.close()
        print(f"A test reminder fires in about {delay:g} s (throwaway database; nothing is saved).")
        time.sleep(delay)
        second = run("--max-ticks", "2", "--tick-seconds", "1")
        conn = sqlite3.connect(db)
        try:
            sent = conn.execute(
                "SELECT channel, delivered_ok, error FROM notifications WHERE kind IN('reminder','digest') "
                "ORDER BY id DESC LIMIT 1"
            ).fetchone()
        finally:
            conn.close()
    if second.returncode != 0 or sent is None:
        print(f"Nothing was sent. {(second.stderr or '').strip()[-300:]}")
        return 1
    channel, ok, error = sent
    if ok:
        print(f"Sent: one desktop notification through {channel}.")
        return 0
    print(
        f"The desktop notification failed ({channel}): {error or 'no notifier answered'}. Is DBUS_SESSION_BUS_ADDRESS set?"
    )
    return 1


def real_test() -> int:
    from personal_assistant.adapters.base import SourceUnavailable
    from personal_assistant.config import user_tz

    when = datetime.now(user_tz()).strftime("%Y-%m-%dT%H:%M")
    answer = (
        input(f"Add a REAL reminder '{TEST_TITLE}' to your Planner, due now ({when})? [y/N] ").strip().lower()
    )
    if answer not in ("y", "yes"):
        print("Nothing added.")
        return 1
    try:
        asyncio.run(_adapter().add_reminder(TEST_TITLE, when))
    except SourceUnavailable as e:
        print(f"Not added: {e}")
        return 1
    print(
        "Added. It fires within about 30 s if the reminder clock runs (`pa console up all`); see `pa reminders list`."
    )
    return 0


def _test(a: argparse.Namespace) -> int:
    return real_test() if a.real else sandbox_test(a.capture)


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("reminders", help="reminders that fired, a test notification, snooze and done")
    rs = p.add_subparsers(dest="reminders_cmd", required=True)
    rs.add_parser(
        "list", help="fired-and-open reminders, the next ones, and the reminder clock"
    ).set_defaults(func=_list)
    t = rs.add_parser(
        "test", help="one synthetic reminder in about 2 s (sandbox; --real adds a real one, asks first)"
    )
    t.add_argument(
        "--real", action="store_true", help="add a real one-off reminder to your Planner (asks first)"
    )
    t.add_argument(
        "--capture", type=Path, default=None, help=argparse.SUPPRESS
    )  # tests: the Planner's fake notifier
    t.set_defaults(func=_test)
    s = rs.add_parser("snooze", help="snooze a fired reminder (default 10 minutes)")
    s.add_argument("instance_id", type=int)
    s.add_argument("--for", dest="option", default="10m", help="10m, 1h, evening or tomorrow")
    s.set_defaults(func=_snooze)
    d = rs.add_parser("done", help="mark a fired reminder handled")
    d.add_argument("instance_id", type=int)
    d.set_defaults(func=_done)
