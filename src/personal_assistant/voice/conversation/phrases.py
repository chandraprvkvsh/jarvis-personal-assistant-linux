"""Fixed conversation phrases: acknowledgements, sign-offs, "anything else?", "I didn't catch that". All trusted, all
cacheable, never model text. Closing words and reply invitations are recognised here (English and Hinglish)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from personal_assistant.agent.small_turns import GOOD_NIGHT
from personal_assistant.voice.speak.normalise import TrustedText

# The acknowledgement pool (cached once per engine/voice/speed). The first one of a session is "One moment." (the
# phrase used since); after that the picker never repeats the previous one.
ACK_POOL: tuple[str, ...] = ("One moment.", "On it.", "Mm-hm.", "Let me check.", "Sure, one sec.")
SIGN_OFFS: tuple[str, ...] = ("Anytime.", "Okay, talk soon.", "Sure. I'm here if you need me.")
ANYTHING_ELSE = "Anything else?"
NOT_CAUGHT = "I didn't catch that. Could you say it again?"
NOT_CAUGHT_TYPE = "I'm still not catching it. You can type it in the console instead."
NOTHING_INTERRUPTED = "I wasn't in the middle of anything."
PAUSED = "Okay."
SKIPPED = "Skipping."
CONVERSATION_PHRASES: tuple[str, ...] = (
    *ACK_POOL,
    *SIGN_OFFS,
    GOOD_NIGHT,
    ANYTHING_ELSE,
    NOT_CAUGHT,
    NOT_CAUGHT_TYPE,
    PAUSED,
)


class Rotator:
    """Varied, not repetitive: never the same phrase twice in a row; cycles through the pool in a fixed shuffled order
    (deterministic, so tests and transcripts are reproducible)."""

    def __init__(self, pool: Sequence[str], order: Sequence[int] | None = None) -> None:
        self.pool = tuple(pool)
        self.order = tuple(order) if order is not None else _spread(len(self.pool))
        self._i = 0
        self.last: str | None = None
        self.history: list[str] = []

    def next(self) -> str:
        if not self.pool:
            return ""
        for _ in range(len(self.order)):
            p = self.pool[self.order[self._i % len(self.order)]]
            self._i += 1
            if p != self.last or len(self.pool) == 1:
                self.last = p
                self.history = [*self.history[-19:], p]
                return p
        return self.pool[0]


def _spread(n: int) -> tuple[int, ...]:
    """0, then a stride that visits every index (n prime or stride coprime): 0 2 4 1 3 for 5."""
    if n <= 2:
        return tuple(range(n))
    stride = 2 if n % 2 else 1
    return tuple((i * stride) % n for i in range(n))


_CLOSE_EN = (
    r"thanks?(?: you)?(?: so much| a lot)?(?:,? (?:that'?s|thats) (?:all|it|everything))?",
    r"thank you(?: very much)?",
    r"(?:ok(?:ay)?|alright|great|cool|perfect)?,? ?(?:that'?s|thats) (?:all|it|everything)(?: for now)?(?:,? thanks?)?",
    r"(?:ok(?:ay)? )?(?:bye|by|goodbye|good bye|bye bye|see you|see ya|later|good night)(?: (?:jarvis|for now))?",
    r"(?:no,? )?(?:nothing else|that will be all|i'?m (?:good|done|all set)|we'?re done|all done)(?:,? thanks?)?",
    r"stop(?: listening)?",
    r"(?:no|nope),? (?:thanks|thank you|that'?s all|that'?s it)",
)
# _SHUKRIYA, _BAS and _THEEK include how an English STT writes them (measured in scripts/convo_e2e.py: "chukria",
# "shockria", "bass", "theek hi")
_SHUKRIYA = (
    r"(?:shukriya|shukria|shookriya|shookria|chukriya|chukria|chakria|shakria|shockria|shokria|shukriya ji)"
)
_BAS = r"(?:bas|bus|bass)"
_THEEK = r"(?:theek|thik|teek|tik) (?:hai|hi|he|h)"
_CLOSE_HI = (
    _BAS + r"(?: (?:itna|itna hi|ho gaya|hogaya|yahi|kar|karo|thanks?))*",
    r"(?:"
    + _THEEK
    + r"|ok|accha|acha),? (?:"
    + _BAS
    + r"|thanks?|"
    + _SHUKRIYA
    + r"|dhanyavaad|dhanyawad)(?: (?:hai|ho gaya))?",
    _BAS + r",? " + _SHUKRIYA,
    _SHUKRIYA + r"|dhanyavaad|dhanyawad|dhanyavad",
    r"ho gaya|hogaya|ho gaya bas|chalo bye|chalo theek hai|chal bye|alvida",
    r"aur kuch nahi|aur kuchh nahi|kuch nahi(?: chahiye)?|nahi bas",
)
_FILLER = r"(?:(?:ok|okay|great|cool|alright|all right|perfect|awesome|nice|good|theek hai|accha|acha)[, ]+)*"
_CLOSE = re.compile(r"^" + _FILLER + r"(?:" + "|".join((*_CLOSE_EN, *_CLOSE_HI)) + r")$")


def _norm(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^\w\s',]", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t


def is_closing(text: str) -> bool:
    """'thanks', "that's all", 'bye', 'stop', 'bas', 'theek hai bas', 'shukriya' ... as the WHOLE utterance. A sentence
    that merely contains 'thanks' ('thanks, now add milk') is not a closing."""
    t = _norm(text)
    if not t or len(t.split()) > 7:
        return False
    return bool(_CLOSE.match(t)) or bool(_CLOSE.match(t.replace(",", "")))


_CLARIFY = re.compile(
    r"\b(?:did you mean|do you mean|which one|which (?:task|reminder|day|time)|what time|when should|"
    r"should i|shall i|do you want|would you like|want me to|is that right|is that okay|or (?:the )?\w+\?)",
    re.IGNORECASE,
)


def invites_reply(spoken: Sequence[str], *, approval: bool = False, clarify: bool = False) -> bool:
    """The answer asks for something back: a question (last sentence ends with '?'), a pending approval, or a
    clarification. Fixed fillers ('One moment.') are not part of `spoken`."""
    if approval or clarify:
        return True
    last = next((s.strip() for s in reversed(spoken) if s and s.strip()), "")
    if not last:
        return False
    return last.endswith("?") or bool(_CLARIFY.search(last) and "?" in last)


def trusted(text: str) -> TrustedText:
    return TrustedText(text)
