"""Build the weekly-review `sources` mapping from the real adapters (duck-typed; pass only those that are configured).

Only whole-number counts leave this module: no titles, notes or window names are passed on.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, time, timedelta
from typing import Any

Source = Callable[[str], Awaitable[Any]]


def adapter_sources(
    *, momentum: Any = None, focus_shield: Any = None, balance: Any = None, now: datetime | None = None
) -> dict[str, Source]:
    out: dict[str, Source] = {}
    if momentum is not None:

        async def _mom(_q: str) -> Any:
            at = now or datetime.now().astimezone()
            monday = datetime.combine((at - timedelta(days=at.weekday())).date(), time(), tzinfo=at.tzinfo)
            done, tasks, stale = await asyncio.gather(
                momentum.completed_between(int(monday.timestamp()), int(at.timestamp())),
                momentum.tasks(200),
                momentum.stale_tasks(),
            )
            return {"completed_count": len(done), "open_count": len(tasks), "stale_count": len(stale)}

        out["momentum"] = _mom
    if focus_shield is not None:

        async def _fg(_q: str) -> Any:
            return await focus_shield.status()

        out["focus_shield"] = _fg
    if balance is not None:

        async def _bal(_q: str) -> Any:
            return await balance.snapshot()

        out["balance"] = _bal
    return out


# --------------------------------------------------------------------------- the advice pack's "rituals" item source
_ANSWER_LABEL = {
    "worked": "what worked",
    "drained": "what drained you",
    "commitment": "your commitment for the week",
}
ADVICE_WEEKS = 2
ADVICE_DECISIONS = 5


def advice_source(svc: Any) -> Source:
    """Weekly-review summaries and answers, and open decisions, as `[{id, text, category, ts}]` items for the context pack.

    Every item carries ITS OWN category (an answer the user tagged health stays health; the pack then withholds or
    collapses it). It never reads a relationship table (people, dates, preferences, appreciations, moments), the recovery
    activity table or pre-mortem reasons. Read-only: nothing is written or marked."""

    async def fetch(_q: str) -> Any:
        items: list[dict[str, Any]] = []
        for v in svc.week.history(ADVICE_WEEKS):
            week = str(v.get("week_start") or "")
            if v.get("summary"):
                items.append({"id": f"week{v['id']}", "text": f"Weekly review ({week}): {v['summary']}",
                              "category": "general", "ts": None})  # fmt: skip
            for q, a in (v.get("answers") or {}).items():
                if q in _ANSWER_LABEL and a.get("text"):
                    items.append({"id": f"week{v['id']}.{q}",
                                  "text": f"Weekly review ({week}), {_ANSWER_LABEL[q]}: {a['text']}",
                                  "category": str(a.get("category") or ""), "ts": None})  # fmt: skip
        for d in svc.decisions.items(open_only=True, limit=ADVICE_DECISIONS):
            conf = f", {d['confidence']}% sure" if isinstance(d.get("confidence"), int) else ""
            # DEC-06: say when it was logged; DEC-04: a missing detail is named, never left for the model to fill
            day = datetime.fromtimestamp(d["created_utc"], svc.decisions.clock().tzinfo).date()
            when = "today, " if day == svc.decisions.today() else ""
            back = f"check back {d['check_back']}" if d.get("check_back") else "no check-back date given"
            conf = conf or ", no confidence given"
            items.append({"id": f"decision{d['id']}",
                          "text": f"Decision logged {when}{day.isoformat()}: {d['decision']} ({back}{conf})",
                          "category": str(d.get("category") or ""), "ts": None})  # fmt: skip
        return items

    return fetch


# --------------------------------------------------------------------------- the evening review's sources
HANDLED_STATUSES = frozenset({"done", "completed", "acknowledged", "acked", "dismissed", "handled"})


def evening_sources(
    *, momentum: Any = None, focus_shield: Any = None, activity: Any = None, now: datetime | None = None
) -> dict[str, Source]:
    """Counts for the evening summary: tasks finished today and open, reminders handled today, focus counts and (when
    the user opted in) active minutes today from ActivityWatch. Only whole numbers leave this function."""
    out: dict[str, Source] = {}
    if momentum is not None:

        def _bounds() -> tuple[datetime, datetime]:
            at = now or datetime.now().astimezone()
            return datetime.combine(at.date(), time(), tzinfo=at.tzinfo), at

        async def _mom(_q: str) -> Any:
            start, at = _bounds()
            tasks = await momentum.tasks(200)
            out: dict[str, int] = {"open_count": len(tasks)}
            if hasattr(momentum, "completed_between"):  # a planner without it still gives the open count
                done = await momentum.completed_between(int(start.timestamp()), int(at.timestamp()))
                out["completed_count"] = len(done)
            return out

        async def _rem(_q: str) -> Any:
            start, _at = _bounds()
            end = start + timedelta(days=1)
            rows = [
                r for r in await momentum.reminders()
                if isinstance(r, dict) and isinstance(r.get("due_utc"), int | float)
                and start.timestamp() <= r["due_utc"] < end.timestamp()
            ]  # fmt: skip
            return {
                "total": len(rows),
                "handled": sum(str(r.get("status")) in HANDLED_STATUSES for r in rows),
            }

        out["momentum"] = _mom
        out["reminders"] = _rem
    if focus_shield is not None:

        async def _fg(_q: str) -> Any:
            return await focus_shield.status()

        out["focus_shield"] = _fg
    if activity is not None:

        async def _aw(_q: str) -> Any:
            at = now or datetime.now().astimezone()
            days = await asyncio.to_thread(activity.client.activity_days, at, 1)
            today = [d for d in days if d.date == at.date()]
            return {"active_minutes": int(round(today[0].active_minutes))} if today else {}

        out["activitywatch"] = _aw
    return out
