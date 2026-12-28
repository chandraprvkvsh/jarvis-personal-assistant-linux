"""The words that cut Jarvis's speech while it is talking: "stop", "stop talking", "Jarvis, stop".

Heard through open speakers, so the clip may also hold a few of Jarvis's own words: those are taken out first, and a
"stop" that Jarvis is saying itself right now ("say skip to move on, or stop to finish") never counts. Whole utterances
only: "stop the timer" is a request, not this. It stops speech and the answer being made; it approves nothing and it does
not touch the kill switch. Linear patterns; the text is capped."""

from __future__ import annotations

import re

from personal_assistant.voice.pause_words import _NAME, is_pause

MAX_CHARS = 160
_CORE = (
    r"(?:stop(?: (?:it|that|this|now|there|here|talking|speaking|reading|please|talking here))?|(?:please )?be quiet|quiet|silence|shut up"
    r"|(?:that s |thats |that is )?enough|cancel|bas(?: karo| kar| kar do)?|chup(?: karo| ho jao| raho)?|ruko|ruk jao|band karo)"
)
_LEAD = rf"(?:(?:hey|he|ok|okay|please|no|oh|hey there|can you|could you|you can|now|and|just|this is|it s|{_NAME}) ){{0,4}}"
_STOP = re.compile(rf"^{_LEAD}{_CORE}(?: {_CORE}){{0,4}}(?: (?:please|now|{_NAME}|talking|ok|okay)){{0,3}}$")
_WORD = re.compile(r"[a-z]+")


def _words(text: str | None) -> list[str]:
    return _WORD.findall((text or "").lower()[: MAX_CHARS * 20])


def is_stop(text: str | None) -> bool:
    return bool(text) and len(text or "") <= MAX_CHARS and _STOP.match(" ".join(_words(text))) is not None


def heard_stop(text: str | None, speaking: str = "") -> bool:
    """The user said a stop phrase over Jarvis's voice. `speaking`: what Jarvis was saying in the last seconds."""
    if not text or len(text) > MAX_CHARS:
        return False
    own = set(_words(speaking))
    mine = [w for w in _words(text) if w not in own]
    if is_stop(text) or is_pause(text):
        # word for word a stop phrase: only Jarvis's own voice could still be meant, when it is saying all of it
        return bool(mine)
    return is_stop(" ".join(mine))
