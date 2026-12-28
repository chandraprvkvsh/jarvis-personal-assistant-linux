"""Voice speak plan for advice and ritual replies.

The advice layer writes its source-status lines FIRST on screen ("Balance unreachable; this leaves out your weekly
balance.", agent/advise.py DOWN_LINE), and tails such as the privacy count and the health gate's unavailable line. With
the 3-sentence voice cap those lines used up the whole spoken budget and the answer itself was never said.

the same happens on plain model turns, where the model itself opens with "Balance unreachable. Work pipeline
unreachable." (it is told which sources were down); the session now uses the plan for every spoken answer.

`SpeakPlan` wraps `ShortAnswer`: status lines are held back, the answer sentences are spoken first (advice turns: at most
3 sentences / 45 words), then at most ONE short line summarising the held status lines ("Two sources were offline."),
then "There's more on screen." only when the answer itself was cut. A reply made only of status lines (the health gate's
fixed line replaced the whole answer) is spoken as it is, so the turn is never silent. The screen keeps the full text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from personal_assistant.voice.speak.short import ShortAnswer
from personal_assistant.voice.speak.words import cardinal

ADVICE_MAX_SENTENCES = 3
ADVICE_MAX_WORDS = 45
# tools whose reply is a ritual summary (spoken with the advice plan)
RITUAL_TOOLS = frozenset({"ops.weekly_review", "rituals.weekly_review", "rituals.evening"})

# exact shapes written by agent/advise.py and agent/health_gate.py (anchored, bounded: linear)
_DOWN = re.compile(r"^[A-Za-z][A-Za-z ]{0,40} unreachable; this leaves out [^.]{1,80}\.$")
# the same note in the model's own words on a plain (non-advice) turn. The prompt tells the model which sources
# could not be reached "so leave them out and say so" (agent/context_pack.py), and it opens with "Balance unreachable. Work
# pipeline unreachable." or "I couldn't reach the Planner, so this may be missing things." (agent/assist/core.py). Short,
# anchored shapes only: a sentence that explains or instructs ("... is unreachable because ..., so restart it") is an
# answer, not a note. Bounded repeats, one alternative per position: linear.
_NAMES = r"[A-Z][A-Za-z]{0,20}(?: [A-Za-z]{1,20}){0,3}(?:(?:,| and|, and) [A-Za-z]{1,20}(?: [A-Za-z]{1,20}){0,3}){0,3}"
_DOWN_FREE = re.compile(
    rf"^(?:Note: )?(?:(?:The|Your|My) )?({_NAMES}) (?:(?:is|are|was|were) )?(?:currently )?"
    r"(?:unreachable|offline|unavailable|not reachable|not available)(?: right now| at the moment| just now)?"
    r"(?:[;,] (?:so )?(?:this|that|it|I) [^.]{1,80})?\.$"
)
_COULDNT = re.compile(
    rf"^I (?:couldn't|could not|can't|cannot) reach (?:(?:the|your) )?({_NAMES})"
    r"(?: right now| just now)?(?:, so [^.]{1,80})?\.$"
)
_NAME_SPLIT = re.compile(r", and |, | and ")
# what the first words of such a note look like while it is still streaming in (voice/segmenter.py `hold_first`): the
# early first-chunk cut waits for the whole sentence, so the note is never spoken in pieces before it can be recognised
NOTE_OPENER = re.compile(
    r"^\s*(?:note: ?)?(?:(?:the|your|my) )?(?:balance|planner|work|focus|health|saved|notes|profile|life ?log|"
    r"wellbeing|web search|search|momentum|vitalis|founder|i (?:couldn'?t|could not|can'?t|cannot) reach)\b",
    re.IGNORECASE,
)


def _down_count(sentence: str) -> int:
    """How many sources one note names: 1 for the advice layer's fixed line, the listed names for the free shapes."""
    s = sentence.strip()
    if _DOWN.match(s):
        return 1
    m = _DOWN_FREE.match(s) or _COULDNT.match(s)
    return len([x for x in _NAME_SPLIT.split(m.group(1)) if x.strip()]) if m else 0


_PRIVATE = re.compile(r"^I left out (\d{1,4}) private items? because of your privacy settings\.$")
_STALE = "Some of this is more than a week old."
_THIN = re.compile(r"^I only have \d{1,4} (?:days?|items?) of data\.$")


def _health_line() -> str:
    from personal_assistant.agent.health_gate import UNAVAILABLE_LINE

    return UNAVAILABLE_LINE


# a web search answer's closing line (agent/websearch.py sources_line, links already stripped): said after the answer
_SOURCES = re.compile(
    r"^(?:Sources|Searched): \[\d{1,2}\] [A-Za-z0-9.\-]{1,100}(?: · \[\d{1,2}\] [A-Za-z0-9.\-]{1,100}){0,5}\.?$"
)


def is_status_line(sentence: str) -> bool:
    s = sentence.strip()
    return bool(
        _DOWN.match(s)
        or _DOWN_FREE.match(s)
        or _COULDNT.match(s)
        or _PRIVATE.match(s)
        or _THIN.match(s)
        or s == _STALE
        or s == _health_line()
        or _SOURCES.match(s)
    )


def status_summary(lines: Sequence[str]) -> str | None:
    """One short line for the held status lines, or None. Offline sources (and health left out) come first."""
    clean = list(dict.fromkeys(x.strip() for x in lines))  # a note repeated by the model counts once
    down = sum(_down_count(x) for x in clean)
    health = any(x == _health_line() for x in clean)
    if down:
        n = cardinal(down).capitalize()
        head = f"{n} source was offline" if down == 1 else f"{n} sources were offline"
        return head + (", and health is left out." if health else ".")
    if health:
        return "Health is left out: its safety check is offline."
    private = sum(int(m.group(1)) for x in clean if (m := _PRIVATE.match(x)))
    if private:
        return (
            f"{cardinal(private).capitalize()} private item{' was' if private == 1 else 's were'} left out."
        )
    if _STALE in clean:
        return _STALE
    return None


class SpeakPlan:
    """Feed finished sentences; speak the answer first, then `finish()` for the status line and the screen note."""

    def __init__(self, max_sentences: int = ADVICE_MAX_SENTENCES, max_words: int = ADVICE_MAX_WORDS) -> None:
        self.short = ShortAnswer(max_sentences, max_words)
        self.held: list[str] = []
        self.answered = False

    @property
    def trimmed(self) -> bool:
        return self.short.trimmed

    def leave_on_screen(self) -> None:
        """Part of the answer is for the eyes only (voice/speak/screen_only.py): `finish()` says there is more."""
        self.short.trimmed_note = True

    def feed(self, sentence: str, *, ends: bool = True) -> str | None:
        if is_status_line(sentence):
            self.held.append(sentence)
            return None
        out = self.short.feed(sentence, ends=ends)
        if out:
            self.answered = True
        return out

    def finish(self) -> list[str]:
        if not self.answered:
            # nothing but status lines (or nothing at all): say them as the answer, within the same cap
            spoken = [x for x in (self.short.feed(s) for s in self.held) if x]
            note = self.short.finish()
            return [*spoken, *([note] if note else [])]
        out: list[str] = []
        line = status_summary(self.held)
        if line:
            out.append(line)
        out += [x for x in self.held if _SOURCES.match(x.strip())][:1]
        note = self.short.finish()
        if note:
            out.append(note)
        return out
