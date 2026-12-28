"""The day looked back on ("how did today go", "evening review"): what got done, what did not, the time used, and one
question for tomorrow. The counterpart of `daybrief`.

Read-only, no model, nothing proposed. Everything comes from the Planner: tasks finished today, open tasks due by today,
today's unhandled reminders, and time blocks (only a block marked done counts as time used). A title about health or a
relationship is named only with the private-details consent, else it is only counted; a reply that names one is tagged
with its category, so guests never hear it. Titles are data: cut at any instruction-like run (`world.spoken_title`).
The three-question review that saves answers is still there: "start evening review", "wrap up my day", the Evening button.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Any

from personal_assistant.agent.app_records import OWNER_ONLY
from personal_assistant.agent.assist import persona
from personal_assistant.agent.assist.world import World, _source_on, spoken_title
from personal_assistant.agent.daybook.readback import hm
from personal_assistant.security import content_category
from personal_assistant.security.consent import BOUND, ConsentStore

log = logging.getLogger(__name__)

_ASKS = re.compile(
    r"^(?:(?:hey |jarvis |so |ok |okay |please )*)"
    r"(?:how did (?:today|my day|the day) go|(?:(?:give me|do) )?(?:my |an |the )?evening review)"
    r"(?: today| please| jarvis)*$"
)
SAID = 3  # titles said in each list; the screen shows up to SHOWN
SHOWN = 10


def asks(text: str) -> bool:
    """ "how did today go", "evening review". "How did today's call go" and "start evening review" are not."""
    return bool(_ASKS.match(" ".join(re.sub(r"[^\w' ]+", " ", text[:200].lower()).split())))


@dataclass
class Review:
    done: list[str] = field(default_factory=list)
    left: list[str] = field(default_factory=list)
    done_private: int = 0  # counted, not named: no consent
    left_private: int = 0
    used_min: int = 0  # time blocks marked done
    planned_min: int = 0  # every block of today
    down: list[str] = field(default_factory=list)
    cats: set[str] = field(default_factory=set)


async def gather(a: Any, w: World) -> Review:
    r = Review()
    try:
        details, allowed = ConsentStore(a.conn).details(), ConsentStore(a.conn).get_all()
    except Exception:  # noqa: BLE001 - unreadable consent: private titles are only counted
        details, allowed = frozenset(), {}

    def name(title: str) -> str | None:
        c = content_category.classify(title)
        if c is not None and (c not in details if c in BOUND else not allowed.get(str(c), False)):
            return None
        r.cats.add(c or "general")
        said = spoken_title(title, 0)
        return "an untitled item" if said == "task 0" else said

    mom = a.env.momentum
    if _source_on(a, "momentum"):
        start = datetime.combine(w.today, time(0), w.now.tzinfo)
        try:
            for t in await mom.completed_between(int(start.timestamp()), int(w.now.timestamp()) + 1):
                said = name(str(t.get("title") or ""))
                if said is None:
                    r.done_private += 1
                else:
                    r.done.append(said)
        except Exception as exc:  # noqa: BLE001 - said in the reply: "nothing done" would be wrong
            log.info("dayreview: finished tasks unavailable: %s", type(exc).__name__)
            r.down.append("finished tasks")
        try:
            for b in await mom.time_blocks_today():
                s, e = (time.fromisoformat(str(b.get(k) or "")[-5:]) for k in ("start_local", "end_local"))
                minutes = (e.hour * 60 + e.minute) - (s.hour * 60 + s.minute)
                if minutes > 0:
                    r.planned_min += minutes
                    r.used_min += minutes if b.get("status") == "done" else 0
        except Exception as exc:  # noqa: BLE001
            log.info("dayreview: time blocks unavailable: %s", type(exc).__name__)
            r.used_min = r.planned_min = 0
            r.down.append("time blocks")
    due = sorted(
        (t for t in w.tasks if t.due and t.due <= w.today), key=lambda t: (t.priority, t.due or w.today)
    )
    missed = [x for x in w.reminders if x.at.date() == w.today and x.at <= w.now]
    for title in [*(t.title for t in due), *(f"reminder: {x.title}" for x in missed)]:
        said = name(title)
        if said is None:
            r.left_private += 1
        else:
            r.left.append(said)
    return r


def _list(head: str, items: list[str], private: int, most: int, none: str) -> str:
    n = len(items) + private
    if not n:
        return none
    said = items[:most]
    rest = len(items) - len(said)
    said += [f"{rest} more"] if rest else []
    said += [f"{private} private"] if private else []
    return f"{head} {n}: {persona._join(said)}."


def _time(r: Review) -> str:
    if "time blocks" in r.down:
        return ""
    if r.used_min:
        return f"Time used: {hm(r.used_min)} of {hm(r.planned_min)} in time blocks."
    if r.planned_min:
        return f"Time used: none of the {hm(r.planned_min)} in time blocks is marked done."
    return "Time used: not known, there were no time blocks today."


def words(r: Review, w: World, most: int) -> str:
    none = "" if "finished tasks" in r.down else "Nothing is marked done today."
    down = f"I couldn't read your {' or '.join(r.down)}." if r.down else ""
    first = next((x for x in r.left if not x.startswith("reminder: ")), None)
    ask = (
        f"What comes first tomorrow: {first}, or something else?"
        if first
        else "What is the one thing to get done tomorrow?"
    )
    return " ".join(
        x for x in (
            _list("Done", r.done, r.done_private, most, none),
            _list("Not done", r.left, r.left_private, most, "Nothing due today is left open."),
            _time(r), down, ask,
        ) if x
    )  # fmt: skip


async def reply(
    a: Any, turn_id: Any, cid: str, w: World, source: str
) -> tuple[list[Any], str, frozenset[str]]:
    """(events, the words "read it again" repeats, their categories). By voice the short form is said and the whole goes
    out as an "[assist.review: ...]" line, which the voice session shows and never speaks (as `daybrief.events`)."""
    from personal_assistant.contracts.events import TextDelta

    r = await gather(a, w)
    shown, said = words(r, w, SHOWN), words(r, w, SAID)
    cats = frozenset({"general", *r.cats, *({OWNER_ONLY} if r.cats & set(BOUND) else set())})
    evs: list[Any] = a._reply_events(turn_id, cid, shown, tainted=True, cats=sorted(cats))
    if source != "voice" or shown == said:
        return evs, shown, cats
    line = shown.replace("[", "(").replace("]", ")")
    return [
        TextDelta(turn_id=turn_id, text=said),
        TextDelta(turn_id=turn_id, text=f"\n[assist.review: {line}]\n"),
        evs[-1],
    ], said, cats  # fmt: skip
