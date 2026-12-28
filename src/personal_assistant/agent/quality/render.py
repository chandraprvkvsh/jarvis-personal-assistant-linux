"""Answers built from tool results only: titles, dates and counts are copied, never generated.

Style: plain sentences, no markdown, at most about 90 words, one concrete next step, and one short clause naming
what could not be read ("I couldn't reach the planner, so I can't see your tasks."). Dates are said the way people say
them: today, tomorrow, a weekday within the week, "Wed 6 Jan" further out.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from personal_assistant.security.injection import reads_as_instruction

MAX_LIST = 6  # items named in one answer; the rest are counted
OPEN_LIST = 12  # "all my open tasks" asks for the list itself
WEEK_LIST = 8
TITLE_CHARS = 80
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_MARKUP = re.compile(r"[`*_#|<>\[\]]")

SOURCE_NAMES = {
    "rituals.due": "your decision journal",
    "momentum.tasks": "the planner",
    "momentum.reminders": "the planner's reminder list",
    "balance.week": "the planner's Balance",
    "focus_shield.status": "Focus Shield",
    "daybook.today": "the life log",
}
DOWN_WHAT = {
    "rituals.due": "what you decided",
    "momentum.tasks": "your tasks",
    "momentum.reminders": "your reminders",
    "balance.week": "your weekly targets",
    "focus_shield.status": "your focus numbers",
    "daybook.today": "what you logged today",
}


@dataclass
class Facts:
    """What the tools returned. A key missing from `ok` means the tool was not called; False means it failed."""

    today: date
    now: datetime
    tasks: list[dict[str, Any]] = field(default_factory=list)
    reminders: list[dict[str, Any]] = field(default_factory=list)
    balance_rows: list[dict[str, Any]] = field(default_factory=list)
    focus: dict[str, Any] = field(default_factory=dict)
    ok: dict[str, bool] = field(default_factory=dict)
    balance_days: int | None = None
    decisions: list[dict[str, Any]] = field(default_factory=list)  # logged decisions, newest first
    work_start: str = ""  # "09:00" from the user's profile (agent/quality/about_you.py), or ""
    name: str = ""
    done: list[dict[str, Any]] | None = None  # tasks finished today; None: not read
    log: str = ""  # the life log's own line for today (general entries; private ones as a count)


DONE_LIMIT = 20  # the planner's completed_between returns at most this many
TASK_LIMIT = 50  # and momentum.tasks at most this many


def title(t: Mapping[str, Any]) -> str:
    s = " ".join(_CTRL.sub(" ", str(t.get("title") or "")).split())
    s = _MARKUP.sub("", s).strip()
    return (s[: TITLE_CHARS - 1].rstrip() + "\u2026") if len(s) > TITLE_CHARS else s


def quoted(t: Mapping[str, Any]) -> str:
    """The title inside double quotes, for a sentence in which the ASSISTANT suggests doing something: the
    title is the user's own label, shown as a quotation, never as the assistant's wording or instruction."""
    return '"' + title(t).replace('"', "'") + '"'


def due(t: Mapping[str, Any]) -> date | None:
    try:
        return date.fromisoformat(str(t.get("due_date") or "")[:10])
    except ValueError:
        return None


def day_words(d: date, today: date) -> str:
    n = (d - today).days
    if n == 0:
        return "today"
    if n == 1:
        return "tomorrow"
    if n == -1:
        return "yesterday"
    if 1 < n < 7:
        return d.strftime("%A")
    return f"{d.strftime('%a')} {d.day} {d.strftime('%b')}"


def _join(items: Sequence[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _named(items: Sequence[str], noun: str = "more", limit: int = MAX_LIST) -> str:
    shown = list(items[:limit])
    rest = len(items) - len(shown)
    if rest > 0:
        shown.append(f"{rest} {noun}")
    return "; ".join(shown) if rest <= 0 else "; ".join(shown[:-1]) + f"; and {shown[-1]}"


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


# ------------------------------------------------------------------------------------------------ selections
def dated(f: Facts) -> list[tuple[date, dict[str, Any]]]:
    out = [(d, t) for t in f.tasks if (d := due(t)) is not None and title(t)]
    out.sort(key=lambda p: (p[0], str(p[1].get("due_time") or "99:99"), str(p[1].get("priority") or "z")))
    return out


def overdue(f: Facts) -> list[tuple[date, dict[str, Any]]]:
    return [(d, t) for d, t in dated(f) if d < f.today]


def on_day(f: Facts, day: date) -> list[dict[str, Any]]:
    return [t for d, t in dated(f) if d == day]


def within(f: Facts, days: int) -> list[tuple[date, dict[str, Any]]]:
    return [(d, t) for d, t in dated(f) if 0 <= (d - f.today).days <= days]


def undated(f: Facts) -> list[dict[str, Any]]:
    return [t for t in f.tasks if due(t) is None and title(t)]


def ranked(f: Facts) -> list[tuple[dict[str, Any], str]]:
    """Tasks in the order to do them, each with its reason: overdue (oldest first), then by due date, then undated."""
    out: list[tuple[dict[str, Any], str]] = []
    for d, t in overdue(f):
        out.append((t, f"overdue since {day_words(d, f.today)}"))
    for d, t in within(f, 60):
        out.append((t, f"due {day_words(d, f.today)}"))
    for t in undated(f):
        out.append((t, "no date"))
    return out


def pick_next(f: Facts) -> tuple[dict[str, Any], str] | None:
    """The one task to start with, and why: the oldest overdue, else the first due today, else the soonest."""
    r = ranked(f)
    return r[0] if r else None


def reminders_on(f: Facts, day: date | None) -> list[tuple[datetime | None, str, dict[str, Any]]]:
    out = []
    for r in f.reminders:
        raw = str(r.get("due_local") or "")
        try:
            at: datetime | None = datetime.fromisoformat(raw.replace(" ", "T")[:16])
        except ValueError:
            at = None
        if day is not None and (at is None or at.date() != day):
            continue
        name = title(r)
        if name:
            out.append((at, name, r))
    out.sort(key=lambda x: (x[0] or datetime.max, x[1]))
    return out


# ------------------------------------------------------------------------------------------------ sentences
def _clock(at: datetime | None) -> str:
    if at is None:
        return ""
    return at.strftime("%I:%M %p").lstrip("0").replace(":00 ", " ").lower()


def _late_hour(f: Facts) -> bool:
    return f.now.hour >= 22 or f.now.hour < 5


def step_for(f: Facts, t: Mapping[str, Any], why: str) -> str:
    """One concrete next step for task `t` (late at night: rest first, then start at the work-day start)."""
    if reads_as_instruction(title(t)):
        # a title worded as an order to the assistant is the user's data; it is named, never offered as a step
        return f"Next step: look at your task {quoted(t)}: it is worded as an instruction, so I have not acted on it."
    if _late_hour(f):  # after midnight the next working morning is today's, so "tomorrow" would be a day late
        when = "tomorrow" if f.now.hour >= 22 else "this morning"
        start = f" at {f.work_start} {when}" if f.work_start else f" first thing {when}"
        return f"Next step: rest now, and start {quoted(t)}{start}" + (
            f" ({why})." if why != "no date" else "."
        )
    return f"Next step: start {quoted(t)} now" + (f" ({why})." if why != "no date" else ".")


def next_step(f: Facts) -> str:
    p = pick_next(f)
    if p is None:
        return "Next step: add the one thing you most want done this week as a task."
    return step_for(f, *p)


def down_clause(f: Facts, tools: Sequence[str]) -> str:
    bad = [t for t in tools if f.ok.get(t) is False]
    if not bad:
        return ""
    if "momentum.tasks" in bad and "momentum.reminders" in bad:
        return "I couldn't reach the planner, so I can't see your tasks or reminders."
    return " ".join(f"I couldn't reach {SOURCE_NAMES[t]}, so I can't see {DOWN_WHAT[t]}." for t in bad)


def s_overdue(f: Facts, *, quiet: bool = False) -> str:
    late = overdue(f)
    if not late:
        return "" if quiet else "Nothing in your planner is overdue."
    names = [f"{title(t)} (due {day_words(d, f.today)})" for d, t in late]
    return f"{_plural(len(late), 'task')} overdue: {_named(names)}."


def s_day(f: Facts, day: date) -> str:
    items = on_day(f, day)
    when = day_words(day, f.today)
    when_on = when if when in ("today", "tomorrow", "yesterday") else f"on {when}"
    if not items:
        return f"Nothing in your planner is due {when_on}."
    return f"Due {when_on}: {_named([title(t) for t in items])}."


def s_coming(f: Facts, day: date, n: int = 3) -> str:
    """After an empty day: the next few tasks in the following 7 days, so "what's on my plate?" is never a dead end."""
    nxt = [(d, t) for d, t in dated(f) if 0 < (d - day).days <= 7][:n]
    if not nxt:
        return ""
    return "Coming up: " + _named([f"{title(t)} ({day_words(d, f.today)})" for d, t in nxt]) + "."


def s_undated(f: Facts, n: int = 3) -> str:
    """Tasks with no date, so a task just added without one still shows on "what's on my plate?"."""
    u = undated(f)
    return "No date: " + _named([title(t) for t in u], limit=n) + "." if u else ""


def day_step(f: Facts, day: date) -> str:
    """The next step after a one-day lookup: today -> start the first thing; a later day -> book time for its first item."""
    if day <= f.today:
        return next_step(f)
    items = on_day(f, day)
    if not items:
        return next_step(f)
    if f.now.date() > f.today:
        return ""  # after midnight, still closing the day before: no "today" is left to book time in
    when = day_words(day, f.today)
    before = "today" if (day - f.today).days == 1 else f"before {when}"
    return f"Next step: block an hour {before} for {quoted(items[0])}."


def s_week(f: Facts) -> str:
    items = within(f, 7)
    if not items:
        return "Nothing in your planner is due in the next 7 days."
    names = [f"{title(t)} ({day_words(d, f.today)})" for d, t in items]
    return f"{_plural(len(items), 'task')} due in the next 7 days: {_named(names, limit=WEEK_LIST)}."


def s_done(f: Facts) -> str:
    if f.done is None:
        return "I couldn't read which tasks you finished today."
    names = [title(t) for t in f.done if title(t)]
    if not names:
        return "No task is marked done today in your planner."
    more = "at least " if len(f.done) >= DONE_LIMIT else ""
    return f"Done today: {more}{_plural(len(names), 'task')}: {_named(names, limit=WEEK_LIST)}."


def s_left(f: Facts) -> str:
    """Still open and due today or earlier."""
    names = [title(t) for d, t in dated(f) if d <= f.today]
    if not names:
        return "Nothing due today is still open."
    return f"Still open from today or earlier: {_named(names)}."


def s_log(f: Facts) -> str:
    line = " ".join(_CTRL.sub(" ", f.log).split())
    line = line.replace("(shown on screen only)", "(not listed here)")
    return _MARKUP.sub("", line).replace("Today:", "Logged today:", 1)


def s_open(f: Facts) -> str:
    d_ = dated(f)
    u = undated(f)
    total = len(d_) + len(u)
    if not total:
        return "You have no open tasks in the planner."
    names = [f"{title(t)} ({day_words(d, f.today)})" for d, t in d_] + [f"{title(t)} (no date)" for t in u]
    more = "At least " if len(f.tasks) >= TASK_LIMIT else ""
    return f"{more}{_plural(total, 'open task')}: {_named(names, limit=OPEN_LIST)}."


def s_count(f: Facts) -> str:
    late, d_, u = overdue(f), dated(f), undated(f)
    today = on_day(f, f.today)
    total = len(d_) + len(u)
    if not total:
        return "You have no open tasks in the planner."
    later = len(d_) - len(late) - len(today)
    bits = [f"{len(late)} overdue" if late else "", f"{len(today)} due today" if today else "",
            f"{later} due later" if later else "", f"{len(u)} with no date" if u else ""]  # fmt: skip
    return f"You have {_plural(total, 'open task')} in your planner: {_join([b for b in bits if b])}."


def s_fired(f: Facts) -> str:
    """Reminders whose time came today, handled or not. "Came due" is what the Planner's rows prove."""
    rs = reminders_on(f, f.today)
    if not rs:
        return "No planner reminder has come due today."
    # a reminder nobody was told about must not read like one that fired
    state = {"acknowledged": ", done", "snoozed": ", snoozed", "missed": ", missed", "delivered": "",
             "pending": ", not delivered yet", "claimed": ", not delivered yet"}  # fmt: skip
    names = [f"{n} at {_clock(at)}{state.get(str(r.get('status')), ', not delivered')}" for at, n, r in rs]
    return f"Reminders that came due today: {_named(names)}."


def s_reminders(f: Facts, day: date | None, *, only_next: bool = False) -> str:
    if only_next:
        ahead = [x for x in reminders_on(f, None) if x[0] is None or x[0] >= f.now.replace(tzinfo=None)]
        if not ahead:
            return "You have no more planner reminders today or tomorrow."
        at, n, _ = ahead[0]
        when = f" {day_words(at.date(), f.today)} at {_clock(at)}" if at else ""
        return f"Your next planner reminder is {n}{when}."
    if day is not None:
        rs = reminders_on(f, day)
        when = day_words(day, f.today)
        when_on = when if when in ("today", "tomorrow") else f"on {when}"
        if not rs:
            if (day - f.today).days > 1:
                return f"I can only see your planner reminders for today and tomorrow, so I can't tell what is set {when_on}."
            return f"You have no planner reminders {when_on}."
        names = [f"{n} at {_clock(at)}" if at else n for at, n, _ in rs]
        return f"Planner reminders {when_on}: {_named(names)}."
    rs = reminders_on(f, None)
    if not rs:
        return "You have no planner reminders today or tomorrow."
    names = [f"{n} ({day_words(at.date(), f.today)} {_clock(at)})" if at else n for at, n, _ in rs]
    return f"Planner reminders: {_named(names)}."


_SHORT = {
    "deep_work": "deep work",
    "rest": "rest",
    "exercise": "exercise",
    "quality_time": "relationship time",
    "sleep": "sleep on target",
    "outreach": "outreach",
}
_ORDER = ("deep_work", "rest", "outreach", "exercise", "sleep", "quality_time")


def _rows(f: Facts, metrics: Sequence[str] | None) -> list[tuple[str, int, int, bool]]:
    out = []
    for r in f.balance_rows:
        key = str(r.get("metric") or "")
        if metrics and key not in metrics:
            continue
        m = re.match(r"^.*?: (\d+) of (\d+)", str(r.get("sentence") or ""))
        if key in _SHORT and m:
            out.append((key, int(m.group(1)), int(m.group(2)), "reached" in str(r.get("sentence"))))
    out.sort(key=lambda x: _ORDER.index(x[0]) if x[0] in _ORDER else 99)
    return out


def s_balance(f: Facts, metrics: Sequence[str] | None = None) -> str:
    rows = _rows(f, metrics)
    if not rows:
        if metrics and f.balance_rows:
            return "Your planner's Balance doesn't track that yet."
        return "No weekly targets are set in your planner's Balance yet."
    days = f.balance_days
    tail = f", with {_plural(days, 'day')} left" if days else ""
    return (
        "This week in your planner's Balance: "
        + "; ".join(f"{_SHORT[k]} {d} of {t}" for k, d, t, _ in rows)
        + tail
        + "."
    )


def balance_step(f: Facts, metrics: Sequence[str] | None = None) -> str:
    """The furthest-behind target among those shown, as one step."""
    rows = [r for r in _rows(f, metrics) if not r[3] and r[1] < r[2]]
    if not rows:
        return ""
    k = min(rows, key=lambda r: r[1] / max(r[2], 1))[0]
    what = {"deep_work": "a deep work block", "rest": "a rest block", "exercise": "a workout", "quality_time": "time together",
            "sleep": "an early night", "outreach": "an outreach session"}[k]  # fmt: skip
    return f"Next step: put {what} on your calendar today."


def s_focus(f: Facts) -> str:
    """The user's own Focus Shield card, on the user's screen (no model sees it). The relationship target is shown
    under its neutral label (focus_status.neutral: "partner time" or the user's own label), never the raw key."""
    from personal_assistant.agent.focus_status import display, neutral

    st = neutral(f.focus) if isinstance(f.focus, dict) else {}
    bits: list[str] = []
    dist = st.get("distraction") if isinstance(st.get("distraction"), Mapping) else {}
    total = dist.get("total_min") if isinstance(dist, Mapping) else None
    if isinstance(total, int) and not isinstance(total, bool):
        bits.append(f"{total} minutes lost to distractions today")
    over = [str(x)[:40] for x in (dist.get("over_limit") or [])[:4]] if isinstance(dist, Mapping) else []
    if over:
        bits.append("over the limit on " + _join(over))
    for t in (st.get("targets") or [])[:6]:
        if (
            not isinstance(t, Mapping)
            or not isinstance(t.get("done"), int)
            or not isinstance(t.get("target"), int)
        ):
            continue
        label = display(t).replace("_", " ")[:40]
        if t.get("target"):
            bits.append(f"{label} {t['done']} of {t['target']} this week")
    if not bits:
        return "Focus Shield has no numbers for today yet."
    return "Focus Shield: " + "; ".join(bits) + "."


def s_week_state(f: Facts) -> str:
    """'How's my week?': counts and the next three, then the Balance line, in at most ~70 words."""
    items = within(f, 7)
    late = overdue(f)
    if not items and not late:
        head = "Your planner has nothing due in the next 7 days."
    else:
        first = [f"{title(t)} ({day_words(d, f.today)})" for d, t in items[:3]]
        head = f"{_plural(len(items), 'task')} due in the next 7 days"
        head += (", starting with " + _join(first)) if first else ""
        head += f", and {len(late)} overdue." if late else "."
    return head


def s_when_due(f: Facts, query: str) -> str:
    from personal_assistant.agent import fuzzy

    pool = [t for t in f.tasks if title(t)]
    best, top = fuzzy.pick(query, pool, lambda t: title(t))
    if best is None and top:
        return "Which one: " + "; ".join(title(t) for t in top[:3]) + "?"
    if best is None:
        return f"I found no open task like {query[:60]!r} in your planner."
    d = due(best)
    if d is None:
        return f"{title(best)} has no due date."
    n = (d - f.today).days
    span = (
        "today"
        if n == 0
        else (
            f"{n} day{'' if n == 1 else 's'} from now" if n > 0 else f"{-n} day{'' if n == -1 else 's'} ago"
        )
    )
    return f"{title(best)} is due {d.strftime('%A')} {d.day} {d.strftime('%B')}, {span}."


# ---- what was finished, one named task, the logged decisions
_SMALL = frozenset("the a an my our to of for on in at and or with about is are was".split())


def _stems(text: str) -> set[str]:
    words = re.findall(r"[^\W_]+", text.lower())
    return {re.sub(r"(?:ing|ed|es|s|e|al)$", "", w) if len(w) > 4 else w for w in words if w not in _SMALL}


def s_about(f: Facts, query: str) -> str:
    """The open tasks whose title holds every word asked about; a miss is said as a miss."""
    want = _stems(query)
    hits = [t for t in f.tasks if want and want <= _stems(title(t))]
    if not hits:
        return f'I found no open task about "{query[:60]}" in your planner.'
    names = [f"{title(t)} ({day_words(d, f.today) if (d := due(t)) else 'no date'})" for t in hits]
    return f"{_plural(len(names), 'open task')} about that: {_named(names)}."


def s_decisions(f: Facts, query: str = "", day: date | None = None) -> str:
    """Logged decisions as stored: the words, the day, and a confidence or check-back only where one was saved."""
    shown = [d for d in f.decisions if d.get("category") in ("general", "startup")]
    private = len(f.decisions) - len(shown)

    def made(d: Mapping[str, Any]) -> date:
        return datetime.fromtimestamp(int(d["created_utc"]), f.now.tzinfo).date()

    if day is not None:
        shown = [d for d in shown if made(d) == day]
    if query:
        want = _stems(query)
        score = [(len(want & _stems(str(d["decision"]))), d) for d in shown]
        best = max((n for n, _ in score), default=0)
        shown = [d for n, d in score if n == best and n]
        if not shown:
            return f'I found no logged decision about "{query[:60]}".'
    if not shown:
        return "No decision is logged" + (" today." if day is not None else " yet.")
    lines = []
    for d in shown:
        bits = [f"logged {day_words(made(d), f.today)}"]
        if d.get("confidence"):
            bits.append(f"{d['confidence']}% confident")
        if d.get("check_back"):
            bits.append(f"check back {d['check_back']}")
        lines.append(f"{title({'title': d['decision']})} ({', '.join(bits)})")
    tail = f" {_plural(private, 'private one')} not listed here." if private and not query else ""
    return f"{_plural(len(lines), 'logged decision')}: {_named(lines)}.{tail}"
