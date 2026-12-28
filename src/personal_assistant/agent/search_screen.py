"""Does a web query quote the user's own data? Asked before anything is sent; a match only means "ask for a yes first".

Two local checks: saved memories (here) and Business Hub contacts, businesses and deal amounts (its own /screen route, over
loopback, which answers with the kind of match only). A check that cannot run counts as a match ("unchecked"): the user
is asked, nothing is sent silently.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from personal_assistant.memory import model_view
from personal_assistant.security.consent import UNCLASSIFIED

if TYPE_CHECKING:
    from personal_assistant.agent.loop import Assistant

UNCHECKED = "unchecked"
MAX_TEXTS = 8  # the /screen route's limit
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_PRIVATE = model_view.PRIVATE | {"finance", UNCLASSIFIED}
_COMMON = frozenset(
    "the and for with from that this these those they them their there then than what when where which who whom whose why "
    "how are was were been being has have had does did doing done can could will would should shall may might must not "
    "but into onto about after before over under between during again also very more most much many some any all each "
    "every other another such only just own same too out off our ours your yours his her hers its you she him mine myself "
    "always usually never prefer prefers like likes love loves hate hates dislike want wants need needs use uses work "
    "works working live lives living name goal company startup favourite favorite please search find look web online "
    "internet google latest news best new good top today tomorrow yesterday week month year years day days time times "
    "monday tuesday wednesday thursday friday saturday sunday january february march april june july august september "
    "october november december don't doesn't can't won't isn't aren't i'm i've i'd i'll get gets make makes take takes "
    "user owner one two first last".split()
)


def _content(text: str) -> set[str]:
    return {w for w in (m.group(0).lower() for m in _WORD.finditer(text)) if len(w) >= 3 and w not in _COMMON}


def _telling(text: str) -> set[str]:
    """Names and numbers: one of them alone gives the memory away."""
    return {
        w.lower()
        for w in _WORD.findall(text)
        if len(w) >= 3 and w.lower() not in _COMMON and (w[0].isupper() or w[0].isdigit())
    }


def quotes_memory(query: str, text: str, category: str, allowed: frozenset[str] = frozenset()) -> bool:
    """A shared name or number, two shared content words, or one when the memory is private or not classified yet."""
    words = _content(query) - allowed
    shared = words & _content(text)
    return bool(words & _telling(text)) or len(shared) >= (1 if category in _PRIVATE else 2)


async def _memory(asst: Assistant, queries: Sequence[str], allowed: frozenset[str]) -> list[str | None]:
    try:
        items = await asst.memory.list_items()  # raises when a sealed memory cannot be opened
        cats: dict[int, str] = {}
        for i in range(0, len(items), 500):
            cats |= asst.memory.categories([m.id for m in items[i : i + 500]])
    except Exception:  # noqa: BLE001 - unreadable: not known to be clean
        return [UNCHECKED] * len(queries)
    return [
        "memory"
        if any(quotes_memory(q, m.text, cats.get(m.id, UNCLASSIFIED), allowed) for m in items)
        else None
        for q in queries
    ]


async def _hub(asst: Assistant, queries: Sequence[str], wait_s: float) -> list[str | None]:
    clean: list[str | None] = [None] * len(queries)
    ask = getattr(getattr(asst.env, "business_hub_screen", None), "screen", None)
    if ask is None:
        return clean
    try:
        found: list[list[str]] = await asyncio.wait_for(ask(list(queries)), wait_s)
        if len(found) != len(queries):
            raise ValueError("one answer per text")
        return [kinds[0] if kinds else None for kinds in found]
    except Exception:  # noqa: BLE001 - down, too old or a bad answer
        pol = asst.settings.get_sync().sources.get("business_hub")
        if pol is not None and not pol.enabled:
            return clean  # the user switched Business Hub off
        return [UNCHECKED] * len(queries)


async def reasons(
    asst: Assistant, queries: Sequence[str], *, wait_s: float, allowed: str | None = None
) -> list[str | None]:
    """One entry per query: why it needs a yes, or None. `allowed`: the home city the user set for weather."""
    qs = list(queries)
    if not qs:
        return []
    if len(qs) > MAX_TEXTS:
        return [UNCHECKED] * len(qs)
    ok = frozenset(w.lower() for w in _WORD.findall(allowed or ""))
    mem, hub = await asyncio.gather(_memory(asst, qs, ok), _hub(asst, qs, wait_s))
    return [m or h for m, h in zip(mem, hub, strict=True)]


def first(found: list[Any]) -> str | None:
    return next((str(r) for r in found if r), None)
