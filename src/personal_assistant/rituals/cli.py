"""`pa rituals ...`: the user's command line for rituals and relationship support (local DB only, no model)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from typing import Any

from personal_assistant.rituals.models import RitualError
from personal_assistant.rituals.service import RitualsService


def _service() -> RitualsService:
    from personal_assistant import paths
    from personal_assistant.data.db import connect
    from personal_assistant.rituals import bind

    svc = RitualsService(connect(paths.db_path()))
    bind(svc)  # the same service for everything this process does (the digest and advice read the bound one)
    return svc


def _fail(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 1


def _guard(fn: Callable[[argparse.Namespace, RitualsService], int]) -> Callable[[argparse.Namespace], int]:
    def run(args: argparse.Namespace) -> int:
        try:
            return fn(args, _service())
        except RitualError as e:
            return _fail(str(e))

    return run


def _due(a: argparse.Namespace, s: RitualsService) -> int:
    ps = s.due_today(respect_quiet=False, mark=False)
    s.record_screened(ps)
    for p in ps:
        print(f"[{p.priority}] {p.kind}: {p.text}")
    if not ps:
        print("Nothing is due today.")
    return 0


def _week(a: argparse.Namespace, s: RitualsService) -> int:
    rev = asyncio.run(s.week.start({}, persist=False))
    print(rev["summary"])
    for q in rev["questions"]:
        ans = rev["answers"].get(q["key"])
        print(f"- {q['text']} [{q['key']}]" + (f"\n    {ans['text']}" if ans else ""))
    return 0


def _answer(a: argparse.Namespace, s: RitualsService) -> int:
    s.week.answer(a.question, a.text, a.category)
    print("saved")
    return 0


def _history(a: argparse.Namespace, s: RitualsService) -> int:
    for h in s.week.history(a.weeks):
        print(f"week of {h['week_start']}")
        for q, ans in h["answers"].items():
            print(f"  {q}: {ans['text']}  ({ans['category']})")
    return 0


def _evening(a: argparse.Namespace, s: RitualsService) -> int:
    act = a.action
    if act in ("on", "off"):
        s.settings.update({"evening_enabled": act == "on"})
        print(f"evening review {act}")
    elif act == "time":
        if not a.value:
            return _fail("give a time, for example: pa rituals evening time 21:00")
        s.settings.update({"evening_time": a.value})
        print(f"evening review time {a.value}")
    elif act == "answer":
        if not a.value or not a.text:
            return _fail('usage: pa rituals evening answer well|open|letgo "your words"')
        s.evening.answer(a.value, a.text, a.category)
        print("saved")
    elif act == "start":
        ev = asyncio.run(s.evening.start({}))
        print(ev["summary"])
        for q in ev["questions"]:
            ans = ev["answers"].get(q["key"])
            print(f"- {q['text']} [{q['key']}]" + (f"\n    {ans['text']}" if ans else ""))
    elif act == "purge":
        if a.days is None or a.days < 1:
            return _fail("usage: pa rituals evening purge --days N (deletes evenings older than N days)")
        print(f"deleted {s.evening.purge(a.days)} answer(s) older than {a.days} days")
    elif act == "history":
        for h in s.evening.history(7):
            print(f"evening of {h['day']}")
            for q, ans in h["answers"].items():
                print(f"  {q}: {ans['text']}  ({ans['category']})")
    else:  # show
        st = s.settings.get()
        print(f"evening review: {'on' if st.evening_enabled else 'off'} at {st.evening_time}")
        for q, ans in s.evening.last()["answers"].items():
            print(f"  {q}: {ans['text']}")
    return 0


def _premortem(a: argparse.Namespace, s: RitualsService) -> int:
    print(f"saved pre-mortem #{s.decisions.add_premortem(a.decision, a.reason, a.check_back, a.category)}")
    return 0


def _decide(a: argparse.Namespace, s: RitualsService) -> int:
    opts = [o.strip() for o in a.options.split(",") if o.strip()]
    print(
        f"saved decision #{s.decisions.add_decision(a.decision, opts, a.confidence, a.check_back, a.category, a.premortem)}"
    )
    return 0


def _review(a: argparse.Namespace, s: RitualsService) -> int:
    s.decisions.review(a.id, a.outcome, a.note)
    print("recorded")
    return 0


def _calibration(a: argparse.Namespace, s: RitualsService) -> int:
    cal = s.decisions.calibration()
    print(cal["message"])
    if cal["enough"]:
        for b in cal["buckets"]:
            if b["n"]:
                print(f"  {b['range']:>6}%: {b['worked']}/{b['n']}")
    return 0


def _recovery(a: argparse.Namespace, s: RitualsService) -> int:
    patch: dict[str, Any] = {"recovery_enabled": a.state == "on"}
    if a.after_hour is not None:
        patch["recovery_after_hour"] = a.after_hour
    if a.max_days is not None:
        patch["recovery_max_days"] = a.max_days
    try:
        s.settings.update(patch)
    except RitualError as e:
        return _fail(f"{e} (pass --after-hour and --max-days)" if a.state == "on" else str(e))
    print(f"recovery nudge {a.state}")
    return 0


def _activity(a: argparse.Namespace, s: RitualsService) -> int:
    if a.from_activitywatch:
        from personal_assistant.rituals.activity import sync_recovery

        r = sync_recovery(s, None, s.now(), a.days)
        print(
            f"ActivityWatch: {r['message']}"
            if r["state"] in ("ok", "empty")
            else f"ActivityWatch: {r['state']}: {r['message']}"
        )
        return 0 if r["state"] in ("ok", "empty") else 1
    if a.day is None or a.last_hour is None or a.count is None:
        return _fail("give DAY LAST_HOUR COUNT, or use --from-activitywatch")
    s.recovery.record_activity(a.day, a.last_hour, a.count)
    print("saved")
    return 0


def _people(a: argparse.Namespace, s: RitualsService) -> int:
    for p in s.rel.people():
        print(p["name"] + "  " + ", ".join(f"{k} {v}" for k, v in p["counts"].items() if v))
    return 0


def _show(a: argparse.Namespace, s: RitualsService) -> int:
    ex = s.rel.export(a.name)
    for k, rows in ex.items():
        if isinstance(rows, list):
            for r in rows:
                print(f"{k}: " + " | ".join(str(v) for kk, v in r.items() if kk not in ("id", "created_utc")))
    return 0


def _date(a: argparse.Namespace, s: RitualsService) -> int:
    s.rel.add_date(a.name, a.kind, a.month, a.day, a.year, a.label)
    print("saved")
    return 0


def _pref(a: argparse.Namespace, s: RitualsService) -> int:
    s.rel.add_pref(a.name, a.kind, a.text)
    print("saved")
    return 0


def _appreciate(a: argparse.Namespace, s: RitualsService) -> int:
    s.rel.add_appreciation(a.text, a.name)
    print("saved")
    return 0


def _moment(a: argparse.Namespace, s: RitualsService) -> int:
    s.rel.log_moment(a.text, a.name)
    print("saved")
    return 0


def _ifthen(a: argparse.Namespace, s: RitualsService) -> int:
    print(f"saved reminder #{s.rel.add_ifthen(a.cue, a.action, a.name, a.cadence_days, a.fade_after)}")
    return 0


def _done(a: argparse.Namespace, s: RitualsService) -> int:
    r = s.rel.done(a.id, s.today())
    print(f"done; next reminder in at least {r['next_gap_days']} days")
    return 0


def _forget(a: argparse.Namespace, s: RitualsService) -> int:
    if not a.yes:
        return _fail("this deletes everything stored about that person; run again with --yes")
    r = s.rel.forget_report(a.name)
    labels = {
        "people": "person entries", "dates": "important dates", "prefs": "likes/dislikes",
        "appreciations": "appreciations", "moments": "connection moments", "ifthen": "if-then reminders",
        "memories": "saved notes (any category)", "message_context": "'what I used' references to those notes",
    }  # fmt: skip
    print("deleted: " + ", ".join(f"{labels[k]} {v}" for k, v in r["deleted"].items() if k in labels))
    print(r["not_covered"])
    return 0


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    r = sub.add_parser(
        "rituals", help="weekly review, decisions, recovery nudge and relationship rituals (local only)"
    )
    rs = r.add_subparsers(dest="rituals_command", required=True)

    def add(
        name: str, fn: Callable[[argparse.Namespace, RitualsService], int], help_: str
    ) -> argparse.ArgumentParser:
        p = rs.add_parser(name, help=help_)
        p.set_defaults(func=_guard(fn))
        return p

    add("due", _due, "what is due today")
    add("week", _week, "this week's summary and questions")
    p = add("answer", _answer, "answer a weekly question")
    p.add_argument("question", choices=["worked", "drained", "commitment"])
    p.add_argument("text")
    p.add_argument("--category", choices=["general", "startup", "relationship", "health"])
    p = add("history", _history, "the last weeks of answers")
    p.add_argument("--weeks", type=int, default=4)
    p = add(
        "evening",
        _evening,
        "evening review: on|off|time HH:MM|start|answer Q TEXT|history|show|purge --days N (off by default)",
    )
    p.add_argument("action", choices=["on", "off", "time", "start", "answer", "history", "show", "purge"])
    p.add_argument("--days", type=int, help="purge: delete evenings older than this many days")
    p.add_argument("value", nargs="?", help="HH:MM for time, or well|open|letgo for answer")
    p.add_argument("text", nargs="?")
    p.add_argument("--category", choices=["general", "startup", "relationship", "health"])
    p = add("premortem", _premortem, "imagine it failed: why?")
    p.add_argument("decision")
    p.add_argument("--reason", action="append", required=True)
    p.add_argument("--check-back", required=True, help="YYYY-MM-DD")
    p.add_argument("--category", choices=["general", "startup", "relationship", "health"])
    p = add("decide", _decide, "record a decision with your confidence")
    p.add_argument("decision")
    p.add_argument("--options", required=True, help="comma separated")
    p.add_argument("--confidence", type=int, required=True, help="1 to 99")
    p.add_argument("--check-back", required=True, help="YYYY-MM-DD")
    p.add_argument("--category", choices=["general", "startup", "relationship", "health"])
    p.add_argument("--premortem", type=int)
    p = add("review", _review, "record how a decision turned out")
    p.add_argument("id", type=int)
    p.add_argument("outcome", choices=["worked", "did_not_work"])
    p.add_argument("--note", default="")
    add("calibration", _calibration, "how your confidence compares with outcomes")
    p = add("recovery", _recovery, "recovery-gap nudge (off until you set thresholds)")
    p.add_argument("state", choices=["on", "off"])
    p.add_argument("--after-hour", type=int)
    p.add_argument("--max-days", type=int)
    p = add("activity", _activity, "record one day's last activity hour and a count")
    p.add_argument("day", nargs="?")
    p.add_argument("last_hour", type=int, nargs="?")
    p.add_argument("count", type=int, nargs="?")
    p.add_argument(
        "--from-activitywatch",
        action="store_true",
        help="read the last days from your local ActivityWatch (opt-in)",
    )
    p.add_argument("--days", type=int, default=14)
    add("people", _people, "the people you keep entries about")
    p = add("show", _show, "everything stored about one person")
    p.add_argument("name")
    p = add("date", _date, "an important date")
    p.add_argument("name")
    p.add_argument("kind", choices=["birthday", "anniversary", "other"])
    p.add_argument("month", type=int)
    p.add_argument("day", type=int)
    p.add_argument("--year", type=int)
    p.add_argument("--label", default="")
    p = add("pref", _pref, "a like or dislike")
    p.add_argument("name")
    p.add_argument("kind", choices=["likes", "dislikes"])
    p.add_argument("text")
    p = add("appreciate", _appreciate, "write an appreciation (stored exactly as you write it)")
    p.add_argument("text")
    p.add_argument("--name")
    p = add("moment", _moment, "log a small connection moment (what you did)")
    p.add_argument("text")
    p.add_argument("--name")
    p = add("ifthen", _ifthen, "when X, remind me to Y (fades as you succeed)")
    p.add_argument("cue")
    p.add_argument("action")
    p.add_argument("--name")
    p.add_argument("--cadence-days", type=int, default=7)
    p.add_argument("--fade-after", type=int, default=3)
    p = add("done", _done, "mark an if-then reminder done")
    p.add_argument("id", type=int)
    p = add("forget", _forget, "delete EVERYTHING stored about one person")
    p.add_argument("name")
    p.add_argument("--yes", action="store_true")
