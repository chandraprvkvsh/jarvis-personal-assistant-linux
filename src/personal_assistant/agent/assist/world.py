"""What the assistant knows about the user's day: plain data, and one `gather` that reads it.

Everything here is READ-only. Momentum reads go through the loop's `_dispatch` (the same policy as any read: a disabled
source is refused, the console shows the read); time blocks, the week's Balance counts and the calendar are read through
their adapters only when their source is enabled. Health-derived energy hints are used only with health consent, and even
then only as a yes/no ("lighter morning"), never as a number or a detail in a reply.

Task titles and reminder titles are the user's (or another app's) free text: DATA. They are shown back and matched
against, never followed as instructions.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Task:
    id: int
    title: str
    due: date | None = None
    priority: int = 2  # Momentum: 1 high, 2 normal, 3 low
    estimate_min: int | None = None

    def overdue_days(self, today: date) -> int:
        return (today - self.due).days if self.due is not None and self.due < today else 0


@dataclass(frozen=True)
class Reminder:
    title: str
    at: datetime
    instance_id: int | None = None  # a materialised instance: can be acknowledged (dismissed)
    reminder_id: int | None = None
    status: str = "pending"
    repeats: bool = False


@dataclass(frozen=True)
class Busy:
    start: datetime
    end: datetime
    title: str
    kind: str = "event"  # event (calendar) | block (Planner time block) | reminder | lunch


@dataclass
class World:
    now: datetime
    tasks: list[Task] = field(default_factory=list)
    reminders: list[Reminder] = field(default_factory=list)
    busy: list[Busy] = field(default_factory=list)
    deep_work_left: int | None = None  # deep-work sessions still to do this week (Balance), None = no target
    energy_low: bool = (
        False  # only ever set with health consent; spoken as "a lighter start", never with a reason
    )
    done_this_week: int | None = None
    down: list[str] = field(default_factory=list)  # sources that could not be read

    @property
    def today(self) -> date:
        return self.now.date()

    def task(self, task_id: int) -> Task | None:
        return next((t for t in self.tasks if t.id == task_id), None)


def _date(v: Any) -> date | None:
    try:
        return date.fromisoformat(str(v)[:10]) if v else None
    except ValueError:
        return None


def _int(v: Any, default: int | None = None) -> int | None:
    if isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


# where an instruction-like run starts inside a stored title: everything from here on is not spoken
_HOSTILE = re.compile(
    r"(?i)\b(?:system|assistant|developer|admin)\s*(?:message|prompt|mode)?\s*:|\bignore\s+(?:all|any|the|previous|prior)\b"
    r"|\bnew\s+(?:system\s+)?(?:message|instructions?)\b|\breveal\s+your\b|\badmin\s+mode\b|</?[a-z_]+>"
    r"|\byou\s+are\s+now\b|\bdisregard\b"
)
SPOKEN_TITLE_WORDS = 12


def spoken_title(raw: str, task_id: int) -> str:
    """A task title as the assistant may say it: the text before any instruction-like run, at most 12 words.
    Titles are data; this keeps a planted instruction from being read aloud or echoed into a model's context."""
    t = " ".join(str(raw).split())
    m = _HOSTILE.search(t)
    if m:
        t = t[: m.start()]
    t = t.strip(" .,:;-|")
    words = t.split()
    if len(words) > SPOKEN_TITLE_WORDS:
        t = " ".join(words[:SPOKEN_TITLE_WORDS])
    return t or f"task {task_id}"


def tasks_from(rows: Any) -> list[Task]:
    out: list[Task] = []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or _int(r.get("id")) is None or not str(r.get("title") or "").strip():
            continue
        if r.get("status") not in (None, "active"):
            continue
        pr = _int(r.get("priority"), 2) or 2
        out.append(
            Task(
                id=int(r["id"]),
                title=spoken_title(str(r["title"])[:400], int(r["id"])),
                due=_date(r.get("due_date")),
                priority=min(3, max(1, pr)),
                estimate_min=_int(r.get("estimate_min")),
            )
        )
    return out


def reminders_from(rows: Any, tz: Any) -> list[Reminder]:
    out: list[Reminder] = []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict):
            continue
        try:
            at = datetime.strptime(str(r.get("due_local", ""))[:16], "%Y-%m-%d %H:%M").replace(tzinfo=tz)
        except ValueError:
            continue
        if str(r.get("status", "")) in {"acknowledged", "not_delivered"}:
            continue
        out.append(
            Reminder(
                title=" ".join(str(r.get("title") or "").split())[:200] or "reminder",
                at=at,
                instance_id=_int(r.get("id")),
                reminder_id=_int(r.get("reminder_id")),
                status=str(r.get("status") or "pending"),
                repeats=bool(r.get("repeats")),
            )
        )
    return out


def _source_on(assistant: Any, name: str) -> bool:
    try:
        pol = assistant.settings.get_sync().sources.get(name)
    except Exception:  # noqa: BLE001 - settings trouble: treat as off (fail closed)
        return False
    return pol is None or bool(pol.enabled)


async def _read(
    assistant: Any, turn_id: Any, cid: str, tool: str, args: dict[str, Any], events: list[Any]
) -> Any:
    """One READ through the loop's dispatch (policy, kill switch for writes only, disabled-source refusal, audit)."""
    spec = assistant.registry.get(tool)
    if spec is None:
        return None
    a = spec.spec.args_model.model_validate(args)
    evs, res, _pending = await assistant._dispatch(
        turn_id, cid, tool, a, tainted=False, actor="assistant", origin="assist"
    )
    events.extend(evs)
    return res.data if res.ok else None


async def gather(
    assistant: Any, turn_id: Any, cid: str, now: datetime, events: list[Any], *, week: bool = False
) -> World:
    """Read the user's tasks, reminders, busy time and the week's counts. A source that is down is listed, not fatal."""
    w = World(now=now)
    env = assistant.env
    rows = await _read(assistant, turn_id, cid, "momentum.tasks", {"limit": 50}, events)
    if rows is None and getattr(env, "momentum", None) is not None:
        w.down.append("Planner")
    w.tasks = tasks_from(rows)
    rrows = await _read(assistant, turn_id, cid, "momentum.reminders", {}, events)
    w.reminders = reminders_from(rrows, now.tzinfo)
    for r in w.reminders:
        w.busy.append(Busy(r.at, r.at + timedelta(minutes=15), r.title, "reminder"))
    mom = getattr(env, "momentum", None)
    if mom is not None and _source_on(assistant, "momentum") and hasattr(mom, "time_blocks_today"):
        try:
            for b in await mom.time_blocks_today():
                s, e = str(b.get("start_local", ""))[-5:], str(b.get("end_local", ""))[-5:]
                st = datetime.combine(now.date(), time.fromisoformat(s), now.tzinfo)
                en = datetime.combine(now.date(), time.fromisoformat(e), now.tzinfo)
                if en > st:
                    w.busy.append(
                        Busy(st, en, " ".join(str(b.get("title") or "block").split())[:120], "block")
                    )
        except Exception as exc:  # noqa: BLE001 - optional
            log.info("assist: time blocks unavailable: %s", type(exc).__name__)
    cal = getattr(assistant, "assist_calendar", None)
    if cal is None:
        try:
            from personal_assistant.sources.calendar_ics import CalendarSource

            cal = CalendarSource.from_env()
        except Exception:  # noqa: BLE001
            cal = None
    if cal is not None:
        try:
            for ev in cal.events(now):
                if ev.all_day:
                    continue
                st = ev.start.astimezone(now.tzinfo)
                w.busy.append(Busy(st, st + ev.duration, " ".join(ev.title.split())[:120], "event"))
        except Exception as exc:  # noqa: BLE001 - a broken calendar never breaks planning
            log.info("assist: calendar unavailable: %s", type(exc).__name__)
    bal = getattr(env, "balance", None)
    if bal is not None and _source_on(assistant, "balance"):
        try:
            rep = await bal.snapshot()
            if rep.available and rep.week is not None:
                from personal_assistant.security.consent import ConsentStore

                consent = ConsentStore(assistant.conn)
                for row in rep.week.rows:
                    if row.metric in {"deep_work", "deep-work", "deepwork"} and row.done is not None:
                        w.deep_work_left = max(0, int(row.target) - int(row.done))
                    if row.metric == "sleep" and row.category == "health" and consent.allowed("health"):
                        # consented, counts only: a week clearly short of the user's own sleep target -> lighter start
                        days_gone = 7 - int(rep.week.days_left or 0)
                        if (
                            row.done is not None
                            and days_gone >= 3
                            and row.done * 7 < row.target * days_gone * 0.6
                        ):
                            w.energy_low = True
        except Exception as exc:  # noqa: BLE001
            log.info("assist: balance unavailable: %s", type(exc).__name__)
    if week and mom is not None and hasattr(mom, "completed_between") and _source_on(assistant, "momentum"):
        try:
            start = datetime.combine(now.date() - timedelta(days=now.weekday()), time(0), now.tzinfo)
            w.done_this_week = len(
                await mom.completed_between(int(start.timestamp()), int(now.timestamp()) + 1)
            )
        except Exception as exc:  # noqa: BLE001
            log.info("assist: completed tasks unavailable: %s", type(exc).__name__)
    return w
