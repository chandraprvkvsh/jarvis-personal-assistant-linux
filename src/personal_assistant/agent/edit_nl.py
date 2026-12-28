""" "move / rename" a task or reminder, "undo my last health log".

Rules only, no model. Every change is a proposal on an approval card. Only what the apps offer is done: a task's due
date, a reminder's snooze choices, one life-log save. The Planner cannot
rename a task or reminder or set a reminder to an exact new time, and Vitalis has no undo: those are said plainly and
nothing is written. An unknown or ambiguous target is asked about.
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import TYPE_CHECKING, Any

from personal_assistant.agent import fuzzy

if TYPE_CHECKING:
    from personal_assistant.agent.router import Match, Reply

MAX_CHARS = 300
UNDO_HEALTH_S = 24 * 3600
NO_RENAME = "I can't rename a task or reminder: the Planner has no way to change a name. Nothing was changed."
NO_RETIME = (
    "I can't set a reminder to a new exact time or change its name: the Planner only lets me snooze it (10 minutes, "
    "1 hour, this evening, tomorrow) or cancel it. Nothing was changed."
)
DATE_ONLY = "A task takes a due date only, such as tomorrow or a weekday. Nothing was changed."
_MOVE = r"(?:move|reschedule|push|shift|postpone|delay|change)"
_THE = r"(?:(?:the|my|that) )?"
_REMINDER = rf"{_THE}(?:reminder (?:to|about|for|of|on) (.{{2,100}}?)|(.{{2,100}}?) reminder)"
_TASK = rf"{_THE}(?:task (.{{2,100}}?)|(.{{2,100}}?) task)"
_TO = r"(?: (?:back )?(?:to|until|till|for|by) (.{1,60}))?"
_RENAME = re.compile(
    rf"^(?:rename {_THE}(?:(?:task|reminder) .{{1,100}}|.{{1,100}} (?:task|reminder))(?: (?:to|as) .{{1,100}})?"
    rf"|(?:change|edit|update) {_THE}(?:name|title|text|wording) of {_THE}(?:task|reminder|.{{1,100}} (?:task|reminder))\b.{{0,100}})$",
    re.I,
)
_MOVE_REMINDER = re.compile(rf"^{_MOVE} {_REMINDER}{_TO}$", re.I)
_MOVE_TASK = re.compile(
    rf"^(?:move|reschedule|push|shift|postpone) {_TASK}(?: (?:back )?(?:to|until|till|for|on) (.{{1,60}}))$",
    re.I,
)
_UNDO_HEALTH = re.compile(
    r"^(?:please )?(?:undo|revert|delete|remove|take back) (?:the |my |that )?(?:last |latest )?health (?:log|entry|log entry)(?: please)?$",
    re.I,
)
_SNOOZE = (
    (re.compile(r"^(?:tomorrow|tomorrow morning)$", re.I), "tomorrow"),
    (re.compile(r"^(?:this evening|the evening|evening|tonight)$", re.I), "evening"),
    (re.compile(r"^(?:in )?(?:10|ten) (?:min|mins|minutes)$", re.I), "10m"),
    (re.compile(r"^(?:in )?(?:an|one|1) hour$", re.I), "1h"),
)


def _clean(text: str) -> str:
    return " ".join(text.split()).strip(" .!")


def is_reminder_move(text: str) -> bool:
    """One request about one named reminder ("move the dentist reminder to tomorrow"): `match` answers it, not the task
    mover. Two requests in one message, and "move send reminder to friday" (a task's name), stay with that one."""
    t = _clean(text)
    if len(t) > MAX_CHARS or re.search(r"\b(?:and|aur|then)\b|,", t, re.I):
        return False
    named = re.match(rf"^{_MOVE} (?:(?:the|my|that) |reminder )", t, re.I)
    return named is not None and _MOVE_REMINDER.match(t) is not None


def is_undo_health(text: str) -> bool:
    return len(text) <= MAX_CHARS and _UNDO_HEALTH.match(_clean(text)) is not None


def match(text: str, today: date | None = None) -> Match | Reply | None:
    from personal_assistant.agent.router import Match, Reply, parse_date

    t = _clean(text)
    if not t or len(t) > MAX_CHARS or t.endswith("?"):
        return None
    if _UNDO_HEALTH.match(t):
        return Match("daybook.undo", {}, "undo_health", lookup="health_log")
    if _RENAME.match(t):
        return Reply(NO_RENAME)
    if m := _MOVE_REMINDER.match(t):
        q = (m.group(1) or m.group(2)).strip(" '\"")
        when = (m.group(3) or "").strip()
        option = next((o for rx, o in _SNOOZE if rx.match(when)), None)
        if option is None:
            return Reply(NO_RETIME)
        return Match("momentum.snooze_reminder", {"option": option}, "snooze", lookup="reminder_move", query=q,
                     extra={"card": True})  # fmt: skip
    if m := _MOVE_TASK.match(t):
        q = (m.group(1) or m.group(2)).strip(" '\"")
        day = parse_date(re.sub(r"^(?:next|this|on) (?=\w+day$)", "", m.group(3).strip(), flags=re.I), today)
        if day is None:
            return Reply(DATE_ONLY)
        return Match(
            "momentum.set_task_date",
            {"due_date": day},
            "move_task",
            lookup="task_move",
            query=q,
            extra={"soft": True},
        )
    return None


async def resolve(found: Match, env: Any) -> Match | Reply | None:
    """Fill the ids for the lookups above. Anything not exactly one target is a reply, and nothing is queued."""
    from personal_assistant.agent.router import Match, Reply

    if found.lookup in ("reminder_move", "task_move"):
        noun = "reminder" if found.lookup == "reminder_move" else "task"
        mom = getattr(env, "momentum", None)
        if mom is None:
            if noun == "task":
                return None  # no Planner: a soft match, so the usual path answers, with claim_guard behind it
            return Reply(f"Momentum is not connected, so I cannot find that {noun}. Nothing was changed.")
        try:
            items = await (mom.reminders() if noun == "reminder" else mom.tasks(limit=50))
        except Exception as exc:
            return Reply(f"I could not read your {noun}s ({type(exc).__name__}). Nothing was changed.")
        same = [i for i in items if str(i["title"]).casefold() == found.query.casefold()]
        best, top = (
            (same[0], same) if len(same) == 1 else fuzzy.pick(found.query, items, lambda i: str(i["title"]))
        )
        if len(same) > 1:
            return Reply(
                f"{len(same)} {noun}s are called {found.query!r}, so I changed nothing. Do it in the Planner."
            )
        if best is None:
            ranked = fuzzy.rank(found.query, items, lambda i: str(i["title"]))
            if ranked and ranked[0][0] >= 0.3:
                return Reply(
                    f"Which {noun}: " + "; ".join(str(i["title"]) for i in top) + "? Nothing was changed."
                )
            where = " today or tomorrow" if noun == "reminder" else ""
            return Reply(f"I found no {noun} like {found.query!r}{where}. Nothing was changed.")
        extra = {**found.extra, "title": best["title"]}
        if noun == "task":
            return Match(found.tool, {**found.args, "task_id": best["id"]}, found.kind, extra=extra)
        if best.get("repeats"):
            return Reply(
                f"'{best['title']}' repeats, and I can't change a repeating reminder's schedule. To put off only the "
                "next one, say snooze with its name. Nothing was changed."
            )
        ref = (
            {"instance_id": best["id"]}
            if best.get("id") is not None
            else {"reminder_id": best["reminder_id"]}
        )
        return Match(found.tool, {**found.args, **ref}, found.kind, extra=extra)
    conn = getattr(getattr(env, "settings", None), "conn", None)
    if conn is None:
        return Reply("I cannot open my own records here, so nothing was changed.")
    return _health_log(found, env, conn)


def _health_log(found: Match, env: Any, conn: Any) -> Match | Reply:
    """The newest health save the assistant made. Never an older one when the newest cannot be undone."""
    from personal_assistant.agent.router import Match, Reply
    from personal_assistant.tools.base import now_utc

    if getattr(env, "daybook", None) is None:
        return Reply("The life logger is not set up, so I cannot undo a health log. Nothing was changed.")
    row = conn.execute(
        "SELECT tool, status, undo_json, executed_utc FROM actions WHERE status IN ('succeeded','undone') AND tool IN "
        "('daybook.log_health','vitalis.quick_log','vitalis.capture') ORDER BY executed_utc DESC, rowid DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return Reply("I found no health log of mine to undo. Nothing was changed.")
    if row["tool"] != "daybook.log_health":
        return Reply(
            "Your last health log went straight to Vitalis, which has no undo: remove it in Vitalis. Nothing was changed."
        )
    if row["status"] == "undone":
        return Reply("Your last health log is already undone. Nothing was changed.")
    if now_utc() - int(row["executed_utc"] or 0) > UNDO_HEALTH_S:
        return Reply(
            "Your last health log is more than 24 hours old: remove it on the Log page. Nothing was changed."
        )
    try:
        bid = str(json.loads(row["undo_json"])["payload"]["batch_id"])
    except (TypeError, ValueError, KeyError):
        return Reply("I can't undo your last health log from here: use the Log page. Nothing was changed.")
    for done in conn.execute(
        "SELECT args_json FROM actions WHERE tool='daybook.undo' AND status='succeeded'"
    ):
        if bid in str(done["args_json"]):
            return Reply("Your last health log is already undone. Nothing was changed.")
    return Match(found.tool, {"batch_id": bid}, found.kind)
