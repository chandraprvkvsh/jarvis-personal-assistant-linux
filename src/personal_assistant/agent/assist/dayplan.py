"""Planning as PURE functions over `World` + `AssistPrefs`: the day plan, the single next action, the overwhelm shrink and
the week plan. No I/O, no model: the same input always gives the same plan (unit-tested with fake worlds).

Ranking (most urgent first): overdue (longest first), due today, high priority, due soon, then the rest by due date.
A day plan fills the free time inside work hours (around calendar events, Planner time blocks, owner reminders and
lunch) with task blocks, leaving slack (85% of the free time; 70% on a lighter day), puts one deep-work block first
when the week's deep-work target is not met, and says what it left out and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from personal_assistant.agent.assist.prefs import AssistPrefs
from personal_assistant.agent.assist.world import Busy, Task, World

DEFAULT_MIN = 30
MIN_BLOCK, MAX_BLOCK = 15, 120
MAX_BLOCKS = 5
SLACK, SLACK_LOW = 0.85, 0.70


@dataclass(frozen=True)
class Block:
    start: datetime
    end: datetime
    task: Task | None
    label: str
    deep: bool = False

    @property
    def minutes(self) -> int:
        return int((self.end - self.start).total_seconds() // 60)


@dataclass
class DayPlan:
    day: date
    blocks: list[Block] = field(default_factory=list)
    fixed: list[Busy] = field(default_factory=list)  # what was already in the day (events, reminders, blocks)
    dropped: list[tuple[Task, str]] = field(default_factory=list)  # (task, reason)
    defer: list[Task] = field(
        default_factory=list
    )  # due today/overdue but left out: offered a move to the next day
    note: str = ""  # "the workday is over" etc.
    lighter: bool = False


def _at(day: date, hhmm: str, tz: object) -> datetime:
    h, m = hhmm.split(":")
    return datetime.combine(day, time(int(h), int(m)), tz)  # type: ignore[arg-type]


def score(t: Task, today: date) -> tuple[int, int, int, str, int]:
    """Sort key: lower is more urgent."""
    od = t.overdue_days(today)
    if od:
        bucket = 0
    elif t.due == today:
        bucket = 1
    elif t.priority == 1:
        bucket = 2
    elif t.due is not None and (t.due - today).days <= 2:
        bucket = 3
    else:
        bucket = 4
    return (bucket, -od, t.priority, (t.due or date.max).isoformat(), t.id)


def ranked(w: World) -> list[Task]:
    return sorted(w.tasks, key=lambda t: score(t, w.today))


def why(t: Task, today: date) -> str:
    od = t.overdue_days(today)
    if od:
        return f"it is {od} day{'s' if od != 1 else ''} overdue"
    if t.due == today:
        return "it is due today"
    if t.priority == 1:
        return "it is marked high priority"
    if t.due is not None:
        days = (t.due - today).days
        return "it is due tomorrow" if days == 1 else f"it is due {t.due.strftime('%A')}"
    return "it is the oldest open task with nothing more urgent ahead of it"


def duration(t: Task) -> int:
    return max(MIN_BLOCK, min(MAX_BLOCK, t.estimate_min or DEFAULT_MIN))


def _deep_fit(t: Task) -> bool:
    return t.estimate_min is None or t.estimate_min >= 45


def _round_up(dt: datetime, step: int = 15) -> datetime:
    dt = dt.replace(second=0, microsecond=0)
    extra = (-dt.minute) % step
    return dt + timedelta(minutes=extra)


def free_slots(start: datetime, end: datetime, busy: list[Busy]) -> list[tuple[datetime, datetime]]:
    slots = [(start, end)]
    for b in sorted(busy, key=lambda x: x.start):
        nxt: list[tuple[datetime, datetime]] = []
        for s, e in slots:
            if b.end <= s or b.start >= e:
                nxt.append((s, e))
                continue
            if b.start > s:
                nxt.append((s, b.start))
            if b.end < e:
                nxt.append((b.end, e))
        slots = nxt
    return [(s, e) for s, e in slots if (e - s) >= timedelta(minutes=MIN_BLOCK)]


def plan_day(w: World, p: AssistPrefs, day: date | None = None) -> DayPlan:
    day = day or w.today
    tz = w.now.tzinfo
    plan = DayPlan(day=day, lighter=w.energy_low)
    start, end = _at(day, p.work_start, tz), _at(day, p.work_end, tz)
    if day == w.today:
        start = max(start, _round_up(w.now))
    busy = [b for b in w.busy if b.start.date() == day]
    if p.lunch and p.lunch_min:
        ls = _at(day, p.lunch, tz)
        busy.append(Busy(ls, ls + timedelta(minutes=p.lunch_min), "lunch", "lunch"))
    plan.fixed = sorted(
        [b for b in busy if b.kind != "lunch" and start <= b.end and b.start < end], key=lambda b: b.start
    )
    cands = [t for t in ranked(w) if t.due is None or t.due <= day + timedelta(days=7) or t.priority == 1]
    must = [t for t in cands if t.due is not None and t.due <= day]
    if end - start < timedelta(minutes=30):
        plan.note = "late"
        plan.defer = must[:6]
        for t in must[:3]:
            plan.dropped.append((t, "the workday is over"))
        return plan
    slots = free_slots(start, end, busy)
    free = sum(int((e - s).total_seconds() // 60) for s, e in slots)
    budget = int(free * (SLACK_LOW if w.energy_low else SLACK))
    order = list(cands)
    deep_wanted = bool(w.deep_work_left) or any(t.priority == 1 and duration(t) >= 60 for t in order[:1])
    if w.energy_low and order:  # a lighter start: the shortest of the top three first
        top = sorted(order[:3], key=duration)
        order = top + order[3:]
    if deep_wanted and not w.energy_low and order and not _deep_fit(order[0]):
        # the deep block comes first and is real work: "deep work on Renew the domain (90 min)", a ten-minute errand,
        # pushed the deck due tomorrow to the end of the day
        k = next((i for i, t in enumerate(order[:4]) if _deep_fit(t)), None)
        if k is not None:
            order.insert(0, order.pop(k))
    used = 0
    placed: set[int] = set()
    for t in order:
        if len(plan.blocks) >= MAX_BLOCKS:
            break
        mins = duration(t)
        deep = deep_wanted and not plan.blocks and _deep_fit(t)
        if deep:
            mins = max(mins, min(p.focus_min, MAX_BLOCK))
        if used + mins > budget:
            continue
        for i, (s, e) in enumerate(slots):
            if (e - s) >= timedelta(minutes=mins):
                b = Block(s, s + timedelta(minutes=mins), t, t.title, deep)
                plan.blocks.append(b)
                slots[i] = (b.end, e)
                used += mins
                placed.add(t.id)
                break
    plan.blocks.sort(key=lambda b: b.start)
    reason = f"it did not fit before {_clock(end)}"
    for t in cands:
        if t.id in placed:
            continue
        if t.due is not None and t.due <= day:
            plan.dropped.append((t, reason))
            plan.defer.append(t)
        elif t.priority == 1:
            plan.dropped.append((t, "no room left today"))
    return plan


def _clock(dt: datetime) -> str:
    h = dt.hour % 12 or 12
    ap = "am" if dt.hour < 12 else "pm"
    return f"{h}{'' if dt.minute == 0 else f':{dt.minute:02d}'} {ap}"


def clock(dt: datetime) -> str:
    return _clock(dt)


@dataclass(frozen=True)
class Next:
    task: Task | None
    reason: str
    before: Busy | None = None  # the fixed thing coming up soon, if any
    minutes_free: int | None = None


def next_action(w: World, p: AssistPrefs, minutes: int = 0) -> Next:
    """The single best next action, with one reason; `minutes`: one that fits the time the user says they have."""
    now = w.now
    soon = sorted((b for b in w.busy if now <= b.start <= now + timedelta(minutes=45)), key=lambda b: b.start)
    order = ranked(w)
    if not order:
        return Next(None, "nothing is open in the Planner")
    if soon:
        gap = int((soon[0].start - now).total_seconds() // 60)
        fits = [t for t in order[:5] if duration(t) <= gap]
        if fits:
            t = fits[0]
            return Next(t, why(t, w.today), soon[0], gap)
        return Next(None, "something is starting soon", soon[0], gap)
    t = next((x for x in order if duration(x) <= minutes), order[0]) if minutes else order[0]
    return Next(t, why(t, w.today))


@dataclass
class Shrink:
    keep: list[Task]
    moves: list[tuple[Task, date]]  # (task, new due date)


def next_workdays(start: date, n: int) -> list[date]:
    out: list[date] = []
    d = start
    while len(out) < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            out.append(d)
    return out


def shrink(w: World, keep_n: int = 3) -> Shrink:
    """Overwhelm: keep the three most urgent, offer to move the rest that press on today (due today or overdue, or
    due tomorrow) across the next workdays, two a day."""
    order = ranked(w)
    keep = order[:keep_n]
    pressing = [t for t in order[keep_n:] if t.due is not None and t.due <= w.today + timedelta(days=1)]
    days = next_workdays(
        w.today + timedelta(days=1) if pressing else w.today, max(1, (len(pressing) + 1) // 2)
    )
    moves = [(t, days[i // 2]) for i, t in enumerate(pressing)]
    return Shrink(keep, moves)


@dataclass
class WeekPlan:
    start: date
    overdue: list[Task]
    by_day: list[tuple[date, list[Task]]]
    focus: list[Task]  # the week's top three
    spread: list[tuple[Task, date]]  # proposed moves for overdue tasks
    done: int | None
    deep_left: int | None


def week_plan(w: World) -> WeekPlan:
    today = w.today
    end = today + timedelta(days=6)
    overdue = [t for t in ranked(w) if t.overdue_days(today)]
    by: dict[date, list[Task]] = {}
    for t in sorted(w.tasks, key=lambda x: score(x, today)):
        if t.due is not None and today <= t.due <= end:
            by.setdefault(t.due, []).append(t)
    days = next_workdays(today, max(1, len(overdue)))
    load = {d: len(by.get(d, [])) for d in days}
    spread: list[tuple[Task, date]] = []
    for t in overdue:  # lightest day first, earliest on a tie
        d = min(days, key=lambda x: (load[x], x))
        load[d] += 1
        spread.append((t, d))
    return WeekPlan(
        today, overdue, sorted(by.items()), ranked(w)[:3], spread, w.done_this_week, w.deep_work_left
    )
