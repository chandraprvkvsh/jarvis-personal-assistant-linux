"""A spoken request that takes itself back at the end: "add a task to book flights, actually no, forget it". The voice turn drops it (says "Okay, dropped.", no model call, nothing written).

Only the END of the request counts, after a comma, a full stop or a pause word, so "add a task: cancel that subscription"
and "remind me to never mind the gap" are left alone. Measured mishearing: base.en wrote "actually no, forget it" as
"actually known for getting it" (Kokoro am_ and hm_ voices), so "known for getting it" is accepted after "actually".
"""

from __future__ import annotations

import re

_TAIL = re.compile(
    r"(?:^|[,.;!?]|\.\.\.|\s-)\s*"
    r"(?:(?:actually|oh|wait|hmm|sorry|um|uh)[\s,]+)*"
    r"(?:(?:no|nah|nope)[\s,]+(?:wait[\s,]+)?)?"
    r"(?:forget (?:it|that|about it|about that)|never ?mind|cancel (?:it|that)|scratch that|don'?t (?:do it|bother)"
    r"|drop (?:it|that))"
    r"(?:[\s,]+(?:here|he|please))?[\s.!]*$",
    re.IGNORECASE,
)
_MISHEARD = re.compile(
    r",\s*actually,?\s+known? for ?get(?:ting)? (?:it|that)(?:\s+here)?[\s.!]*$", re.IGNORECASE
)


def takes_itself_back(text: str) -> bool:
    t = " ".join((text or "").split())
    if not t or len(t) > 400:
        return False
    m = _TAIL.search(t)
    if m is not None and m.start() > 0 and t[: m.start()].strip(" ,.;!?-"):
        return True
    return bool(_MISHEARD.search(t))
