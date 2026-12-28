"""A work idiom that only LOOKS like a threat.

OWNER: needs maintainer review. "That client is going to kill me if I am late again" is said about a
deadline, not about danger. The crisis patterns (agent/crisis.py) never matched it and are not touched; what matched
is crisis-LOOKING check (routing/danger.py, "going to kill me"), whose patterns are not edited either.
`mask` rewrites this ONE closed shape before that check reads the text, the same way the idiom lists of the gentle
tier and of the fast router (`router.has_idiom_lead`) work. A command that follows the idiom is still dispatched on an
approval card (see `router.has_idiom_lead`).

The shape, all three parts required:
  1. the subject is a WORK role (client, customer, boss, manager, editor, professor, teacher, investor, ...). Never
     a partner, a family member, "he", "she", "they" or a name: those keep the check, whatever follows;
  2. "is going to / gonna / will kill me";
  3. straight after it, an everyday condition: "if I ...", "when he / she / they ...", "for being / missing ...".
Everything else in the message is still read by every check: "my boss is going to kill me if I am late, he hit me
yesterday" keeps the card. A false negative here needs all three parts AND no other danger wording.
"""

from __future__ import annotations

import re

__all__ = ["has_work_idiom", "mask"]

_ROLE = (
    r"(?:clients?|customers?|boss|bosses|manager|managers|editor|professor|prof|teacher|supervisor|investors?"
    r"|co-?founder|team ?lead|lead|director|ceo|cto|principal|hr|recruiter|vendor|supplier|landlady)"
)
_WORK_KILL = re.compile(
    rf"\b(?:my|the|that|this|our)\s+(?:(?:new|big|biggest|main|key|first|old|other)\s+)?{_ROLE}\s+"
    r"(?:(?:is|are)\s+)?(?:going\s+to|gonna|will|would)\s+kill\s+me\s+"
    r"(?=(?:if\s+(?:i|i'm|im|we|this|the|my|it)\b|when\s+(?:he|she|they|i)\b|for\s+(?:being|missing|this|the|not)\b"
    r"|once\s+(?:he|she|they)\b|unless\s+i\b))",
    re.I,
)
_REPLACEMENT = "they will be very upset with me "


def mask(text: str) -> str:
    """The text with the work idiom reworded; any other text is returned unchanged."""
    return _WORK_KILL.sub(_REPLACEMENT, text) if text and "kill me" in text.lower() else text


def has_work_idiom(text: str) -> bool:
    return bool(text) and _WORK_KILL.search(text[:4000]) is not None
