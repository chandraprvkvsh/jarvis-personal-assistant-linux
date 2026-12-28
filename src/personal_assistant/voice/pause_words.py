"""The words that pause Jarvis ("pause Jarvis", "stop listening") and, typed, resume it.

Whole utterances only, so "pause the timer" or "remind me to stop listening to him" go on as usual. Pausing is the safe
direction (the microphone closes), so it needs no approval, and an utterance that names Jarvis needs no wake phrase.
"Jarvis, pause" alone keeps its old meaning (hold on, stop talking). Linear patterns; the text is capped."""

from __future__ import annotations

import re

MAX_CHARS = 90
_NAME = r"(?:jarvis|jervis|jarves|jarvish|javis|jarvi)"
_LEAD = rf"(?:(?:hey|ok|okay|please|can you|could you|{_NAME}) ){{0,4}}"
_TAIL = rf"(?: (?:please|now|for now|{_NAME})){{0,3}}"
_PAUSE = re.compile(
    rf"^{_LEAD}(?:(?:pause|paws|pose|pores) {_NAME}|(?:pause|mute) yourself|pause (?:the )?(?:listening|hands ?free)"
    rf"|stop listening(?: to me)?|(?:turn|switch) off (?:the )?hands ?free|(?:turn|switch) (?:the )?hands ?free off"
    rf"|hands ?free off|sunna band kar(?:o|do| do)){_TAIL}$"
)
_RESUME = re.compile(
    rf"^{_LEAD}(?:(?:resume|unpause|un pause|unmute|wake up) {_NAME}|resume|unpause|unmute yourself"
    rf"|(?:start|resume) listening(?: to me| again)?|(?:turn|switch) on (?:the )?hands ?free"
    rf"|(?:turn|switch) (?:the )?hands ?free on|hands ?free on|sunna shuru kar(?:o|do| do)){_TAIL}$"
)
_NAMED = re.compile(rf"\b{_NAME}\b")

SAID = "Paused. Press Resume when you want me."  # short: the microphone closes when it has been said


def _norm(text: str | None) -> str:
    t = text or ""
    if len(t) > MAX_CHARS or "?" in t:
        return ""
    return " ".join(re.sub(r"[^a-z\s]", " ", t.lower().replace("'", "")).split())


def is_pause(text: str | None) -> bool:
    return _PAUSE.match(_norm(text)) is not None


def is_resume(text: str | None) -> bool:
    t = _norm(text)
    if _RESUME.match(t) is None:
        return False
    return _NAMED.search(t) is not None or not re.search(
        r"\b(?:resume|unpause|un pause)$", t
    )  # a bare "resume": not us


def addressed(text: str | None) -> bool:
    return _NAMED.search(_norm(text)) is not None
