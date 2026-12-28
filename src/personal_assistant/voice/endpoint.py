"""Rule-based endpointing aid: does a transcript stop in the middle of a clause?

"remind me to" or "add a task and" is almost never a finished request. When the recogniser returns text that ends
on a dangling word (conjunction, preposition, article, auxiliary, "to") or on a comma, dash or ellipsis, the session
holds the turn open for a short time in case the user carries on. No model is involved; the word list is short on
purpose so that complete commands ("mark it done", "gym 45 minutes") are never held.
"""

from __future__ import annotations

import re

DANGLING = frozenset(
    """
    and or but so because if then than that which who whose while when where as
    to of in on at for with from by about into onto over under between
    the a an my your our his her their its this these those
    is are was were be been will would should could can shall may might must do does did
    also plus not
    """.split()
)
_TRAIL_OPEN = re.compile(r"(?:,|;|:|—|–|-{1,2}|\.{3}|…)\s*$")
_WORD = re.compile(r"[A-Za-z']+")


def ends_mid_clause(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if _TRAIL_OPEN.search(t):
        return True
    words = _WORD.findall(t)
    return bool(words) and words[-1].lower() in DANGLING
