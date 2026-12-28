"""The fixed crisis card, spoken calmly and in full (plan: Tele-MANAS and 112 are said aloud, digit by digit).

- Short sentences: the card body is split into one utterance per sentence.
- Numbers are spelled as single digits in their printed groups ("14416" -> "one four four one six", "116 123" -> "one
  one six, one two three", a longer helpline number -> its groups) so they are
  never read as a quantity and the pauses fall where the number is printed.
- URLs are never read: a link is for the screen.
- The offer to stay ("I'm here. Do you want me to keep talking?") is always the last thing said.
The sentences are `TrustedText` (fixed text from agent/crisis.py, never model text).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from personal_assistant.voice.speak.normalise import HelpText, TrustedText
from personal_assistant.voice.speak.words import digits

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PAREN = re.compile(r"\([^()]*\)")  # innermost "( ... )": each '(' scans only to the next paren (linear)
_NUMBER = re.compile(
    r"\d+(?:[ -]\d+)*"
)  # a printed number with its group separators; one separator per group (linear)
_SENTENCE = re.compile(r"(?<=[.?!])\s+")
RECAP = "Here are the numbers again."
MIN_HELP_CHARS = 40  # shorter than every fixed helpline line
ON_SCREEN = "The numbers are on screen too."


def say_number(printed: str) -> str:
    """'116 123' -> 'one one six, one two three'; '9-8-8' -> 'nine eight eight'; '14416' -> 'one four four one six'."""
    groups = [g for g in re.split(r"[ -]", printed) if g]
    if len(groups) > 1 and any(len(g) > 1 for g in groups):
        return ", ".join(digits(g) for g in groups)
    return digits(printed)


def _spell_numbers(text: str) -> str:
    return _NUMBER.sub(lambda m: say_number(m.group(0)), text).replace("&", "and")


def help_in(text: str) -> str | None:
    """The fixed helpline line inside `text` (agent/crisis.py `not_checked_line`, agent/support.py `with_help`, the health
    gate's emergency text), or None."""
    if len(text) < MIN_HELP_CHARS:
        return None  # a streamed word: never read the region setting for each of them
    from personal_assistant.agent import crisis, health_gate

    region = crisis.safety_region()
    lines = (
        crisis.not_checked_line(region),
        crisis.help_sentence(region),
        health_gate.localized(health_gate.fixed_text("emergency"), region),
    )
    return next((line for line in lines if line in text), None)


def split_help(text: str) -> tuple[str, list[TrustedText]]:
    """The text without its fixed helpline line, and that line as spoken sentences, digit by digit, outside the
    short-answer limit ([] when it has none)."""
    line = help_in(text)
    if line is None:
        return text, []
    return text.replace(line, "", 1), [HelpText(_spell_numbers(s)) for s in _SENTENCE.split(line) if s]


def crisis_sentences(body: str, lines: Iterable[str], title: str = "") -> list[TrustedText]:
    from personal_assistant.agent.crisis import STAY_OFFER

    text = _URL.sub("", body.strip())
    stay = text.endswith(STAY_OFFER)
    if stay:
        text = text[: -len(STAY_OFFER)].rstrip()
    said = [s for s in (_spell_numbers(p.strip()) for p in _SENTENCE.split(text)) if s] or [title]
    out: list[TrustedText] = [TrustedText(s) for s in said]
    recap: list[TrustedText] = []
    for line in lines:
        if _URL.search(line):
            continue  # a link is for the screen
        label, _, rest = line.partition(":")
        label = _PAREN.sub("", label).strip()
        nums = _NUMBER.findall(rest)
        if not rest.strip() or not nums:
            continue
        head, _, tail = label.partition(" ")
        if head in nums and tail:
            label = tail  # "988 Suicide & Crisis Lifeline: call or text 988": the number is said once, after the name
        # up to two numbers per line ("112 or 999"); each in its printed groups, digit by digit
        extra = " Free, any time." if "free" in line.lower() else ""
        recap.append(
            TrustedText(f"{_spell_numbers(label)}: {' or '.join(say_number(n) for n in nums[:2])}.{extra}")
        )
    if recap:
        out += [TrustedText(RECAP), *recap]
    out.append(TrustedText(ON_SCREEN))
    out += [TrustedText(s) for s in _SENTENCE.split(STAY_OFFER)]  # always last, even for an older card body
    return [HelpText(s) for s in out]
