"""Deleting Planner tasks, said in plain words: "delete the previous tasks", "delete all my tasks",
"remove the printer paper task", "purane tasks delete kar do".

Rules only, no model. A match becomes one `momentum.drop_tasks` card that names every task it would delete; the reply
says only how many and which kind. Nothing is deleted before the approval, and an undo puts everything back. "Previous",
"old" and "overdue" mean open tasks whose date has passed: the reply says so, because the words alone do not.

Regexes are linear (anchored, bounded repeats); the router caps the input length.
"""

from __future__ import annotations

import re
from datetime import date
from typing import TYPE_CHECKING, Any

from personal_assistant.agent import fuzzy

if TYPE_CHECKING:
    from personal_assistant.agent.router import Match, Reply

TOOL = "momentum.drop_tasks"
KIND = "delete_tasks"
MAX_CHARS = 200
_LIMIT = 200  # the tool's own limit
_VERB = r"(?:delete|remove|clear|drop|scrap|erase|get rid of)"
_PAST = r"(?:previous|old|older|past|overdue|earlier|late|expired|stale)"
_MANY = re.compile(
    rf"^(?:please )?{_VERB}(?: all| every)?(?: of)?(?: my| the| those| these)?(?: ({_PAST}))?(?: open| pending)? tasks"
    r"(?: (that are|which are|that're) (?:overdue|late|old|past due))?(?: please)?$",
    re.I,
)
_MANY_HI = re.compile(
    r"^(?:mere |meri )?(?:saare |sare |sabhi |sab )?(?:(purane|purani|pichle|pichli) )?(?:saare |sare |sabhi |sab )?tasks?"
    r"(?: ko)? (?:delete|hata|hatao|remove|clear)(?: kar)?(?: ?do| ?dijiye|o)?$",
    re.I,
)
_ONE = re.compile(
    rf"^(?:please )?{_VERB} (?:the |my |that )?(?:task (.{{2,100}})|(.{{2,100}}?) task)(?: please)?$", re.I
)
# "delete the last task": which one is meant is not in the words
_NO_NAME = re.compile(
    r"^(?:it|that|this|them|last|next|first|second|third|new|same|other|one|a|an|the|all|every|each|any|both|list|manager)\b",
    re.I,
)
_LIST = re.compile(
    r"^(?:which (?:ones|tasks|changes)|what (?:did you (?:delete|remove|change|do)|was (?:deleted|removed|changed)|were they)"
    r"|(?:tell me|show me|give me|list) (?:the )?(?:details|list|them|ones)|which (?:tasks )?did you (?:delete|remove|change))$",
    re.I,
)


def _clean(text: str) -> str:
    return " ".join(text.split()).strip(" .!?")


def wants_list(text: str) -> bool:
    """ "Which ones?" right after a short "Deleted 10 tasks." """
    return len(text) <= MAX_CHARS and _LIST.match(_clean(text)) is not None


def match(text: str) -> Match | None:
    from personal_assistant.agent.router import Match

    t = _clean(text)
    if not t or len(t) > MAX_CHARS or text.rstrip().endswith("?"):
        return None
    m, hi = _MANY.match(t), _MANY_HI.match(t)
    if m or hi:
        past = bool(m and (m.group(1) or m.group(2))) or bool(hi and hi.group(1))
        return Match(TOOL, {}, KIND, lookup="tasks_delete", extra={"past": past})
    if (one := _ONE.match(t)) is not None:
        name = (one.group(1) or one.group(2)).strip(" '\"")
        if not _NO_NAME.match(name) and not re.search(r"\breminders?\b", name, re.I):
            return Match(TOOL, {}, KIND, lookup="tasks_delete", query=name)
    return None


async def resolve(found: Match, env: Any, today: date | None = None) -> Match | Reply:
    """The exact tasks, by id and title. Anything unclear is a reply, and nothing is queued."""
    from datetime import datetime

    from personal_assistant.agent.router import Match, Reply
    from personal_assistant.config import user_tz

    mom = getattr(env, "momentum", None)
    if mom is None:
        return Reply("The Planner is not connected, so nothing was deleted.")
    try:
        rows = [t for t in await mom.tasks(limit=_LIMIT) if t.get("id") and t.get("title")]
    except Exception as exc:
        return Reply(f"I could not read your tasks ({type(exc).__name__}). Nothing was deleted.")
    if found.query:
        same = [t for t in rows if str(t["title"]).casefold() == found.query.casefold()]
        best, top = (
            (same[0], same) if len(same) == 1 else fuzzy.pick(found.query, rows, lambda t: str(t["title"]))
        )
        if len(same) > 1:
            return Reply(
                f"{len(same)} tasks have that name, so nothing was deleted. Delete the right one in the Planner."
            )
        if best is None:
            ranked = fuzzy.rank(found.query, rows, lambda t: str(t["title"]))
            if ranked and ranked[0][0] >= 0.3:
                return Reply(
                    "Which task: " + "; ".join(str(t["title"]) for t in top[:3]) + "? Nothing was deleted."
                )
            return Reply(f"I found no open task like {found.query!r}. Nothing was deleted.")
        picked = [best]
        what = f"the task '{best['title']}'"
    else:
        day = (today or datetime.now(user_tz()).date()).isoformat()
        past = bool(found.extra.get("past"))
        picked = [t for t in rows if not past or (t.get("due_date") and str(t["due_date"]) < day)]
        n = len(picked)
        if not n and past and rows:
            return Reply(
                "No open task is past its date, so nothing was deleted. To delete every open task, say delete all my tasks."
            )
        if not n:
            return Reply("You have no open tasks to delete.")
        many = "1 open task" if n == 1 else f"{n} open tasks"
        what = (many + (" whose date has passed" if past else "")) if past or n == 1 else f"all {many}"
    args = {"task_ids": [int(t["id"]) for t in picked], "titles": [str(t["title"])[:200] for t in picked]}
    return Match(TOOL, args, KIND, extra={"what": what})
