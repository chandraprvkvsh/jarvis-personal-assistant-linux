"""`pa proactive status|budget N|digest-time HH:MM|digest on|off|preview`. Owner-only: settings are never a model tool."""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
import sys
import time
from typing import Any

from personal_assistant import paths
from personal_assistant.proactive import view
from personal_assistant.proactive.settings import update_settings


def _db() -> sqlite3.Connection:
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def _env() -> Any:
    """The tool environment for a preview; None (an empty digest) when the runtime cannot be built."""
    try:
        from personal_assistant.app import build_real_runtime

        return build_real_runtime().env
    except Exception:
        return None


def _fail(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 1


def _status(_a: argparse.Namespace) -> int:
    st = view.status(_db())
    s, q = st["settings"], st["quiet_hours"]
    print(
        f"budget: {s['budget_per_day']} per day ({st['used_today']} used today, {st['budget_remaining']} left)"
    )
    dg = st["digest"]
    print(
        f"digest: {'on' if dg['enabled'] else 'off'} at {dg['time']} (today: {dg['today_state'] or 'not yet'})"
    )
    print(f"quiet hours: {q['start']}-{q['end']} (set with the briefing settings)")
    print(f"held for the digest: {st['held_for_digest']}")
    return 0


def _set(**patch: Any) -> int:
    try:
        update_settings(_db(), int(time.time()), **patch)
    except ValueError as e:
        return _fail(" ".join(str(e).split())[:200])
    return 0


def _budget(a: argparse.Namespace) -> int:
    if not 0 <= a.n <= 50:
        return _fail("budget must be between 0 and 50")
    rc = _set(budget_per_day=a.n)
    if rc == 0:
        print(f"budget set to {a.n} per day (reminders and emergencies are never counted)")
    return rc


def _digest_time(a: argparse.Namespace) -> int:
    rc = _set(digest_time=a.hhmm)
    if rc == 0:
        print(f"digest time set to {a.hhmm}")
    return rc


def _digest(a: argparse.Namespace) -> int:
    rc = _set(digest_enabled=a.state == "on")
    if rc == 0:
        print(f"daily digest {a.state}")
    return rc


def _preview(_a: argparse.Namespace) -> int:
    conn = _db()
    d = asyncio.run(view.preview(conn, _env()))
    print(d.speak_text)
    print(f"({d.word_count} words; preview only, nothing was spoken or stored)")
    for section, why in d.skipped:
        print(f"(skipped: {section}, {why.replace('_', ' ')})")
    return 0


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("proactive", help="interruption budget and the one daily digest")
    ps = p.add_subparsers(dest="proactive_cmd", required=True)
    ps.add_parser("status", help="budget, digest and quiet hours").set_defaults(func=_status)
    b = ps.add_parser("budget", help="most unsolicited announcements per day (default 5)")
    b.add_argument("n", type=int)
    b.set_defaults(func=_budget)
    t = ps.add_parser("digest-time", help="when the digest is composed, local HH:MM (default 08:30)")
    t.add_argument("hhmm", metavar="HH:MM")
    t.set_defaults(func=_digest_time)
    d = ps.add_parser("digest", help="turn the daily digest on or off")
    d.add_argument("state", choices=["on", "off"])
    d.set_defaults(func=_digest)
    ps.add_parser("preview", help="show today's digest without speaking it").set_defaults(func=_preview)
