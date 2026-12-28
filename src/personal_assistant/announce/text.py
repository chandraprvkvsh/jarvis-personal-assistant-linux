"""Templated announcement lines. Text here is built from fixed templates and a few sanitised fields.

The model never writes any of it (a model-written line could be steered by injected content in another app's data).
Health and mental-health content never reaches a template: the probe passes counts and kinds only, and a task, reminder,
block or routine title that reads as health or relationship is left out (`public_title`).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date

from personal_assistant.security.content_category import classify

MAX_LINE_WORDS = 20
FOOTER = "Say more, snooze, or done."
NEUTRAL_HEALTH = "You have a reminder in Vitalis."

_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL = re.compile(
    r"\b[\w.+-]{1,64}@[\w-]{1,253}(?:\.[\w-]{1,63}){1,8}\b"
)  # RFC length bounds: linear (redos-6)
_SECRET = re.compile(
    r"\b(?:sk|pk|ghp|gho|xox[a-z]|AKIA)[-_A-Za-z0-9]{12,}\b|\b[A-Fa-f0-9]{24,}\b|\b[A-Za-z0-9+/_-]{32,}={0,2}"
)
_MD = re.compile(r"[`*_#>\[\]{}|\\<]")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿⬀-⯿️]")


def _builtin_clean(text: str) -> str:
    # FALLBACK: used until builder S's `voice.speak.normalise.normalise_for_speech` is merged (guard below).
    return text


def _load_normaliser() -> Callable[[str], str]:
    try:  # pragma: no cover - depends on builder S's merge
        from personal_assistant.voice.speak.normalise import (  # type: ignore[import-untyped,unused-ignore]
            normalise_for_speech,
        )
        from personal_assistant.voice.speak.stored import stored_wake_phrase

        # the wake phrase comes from the SAVED settings (a blanks its copy during answer windows)
        return lambda t: normalise_for_speech(t, wake_phrase=stored_wake_phrase())
    except ImportError:
        return _builtin_clean


def speakable(text: str, max_words: int = MAX_LINE_WORDS) -> str:
    """Remove markdown, URLs, emails, secret-looking strings, emoji and control characters; cap the length."""
    t = _CTRL.sub(" ", text)
    t = _URL.sub("a link", t)
    t = _EMAIL.sub("an address", t)
    t = _SECRET.sub("", t)
    t = _EMOJI.sub("", t)
    t = _MD.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip(" .,;:-")
    words = t.split()
    if len(words) > max_words:
        t = " ".join(words[:max_words])
    return t


def public_title(title: str, max_words: int = MAX_LINE_WORDS) -> str:
    """`speakable`, but "" for a title about health or a relationship: the caller then uses its line without a title.
    The WHOLE title is checked, not the shortened one."""
    return "" if classify(title) is not None else speakable(title, max_words)


def for_tts(text: str) -> str:
    """Last step before any TTS call: the shared normaliser when available. The crisis card (a digest the safety screen
    replaced) is said like the chat card: sentence by sentence, numbers digit by digit, the offer to stay last."""
    from personal_assistant.proactive.guard import is_card

    if is_card(text):
        from personal_assistant.voice.speak.crisis_line import crisis_sentences

        return " ".join(str(s) for s in crisis_sentences(text, ()))
    return _load_normaliser()(text)


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one}" if n == 1 else f"{n} {many or one + 's'}"


def days_phrase(n: int) -> str:
    return "today" if n <= 0 else "tomorrow" if n == 1 else f"in {n} days"


def reminder(title: str) -> tuple[str, str]:
    t = public_title(title, 10)
    return (f"Reminder: {t}." if t else "You have a reminder."), "You have a reminder."


def checkin(title: str) -> tuple[str, str]:
    t = public_title(title, 8)
    return (f"Time block starting: {t}." if t else "A time block is starting."), "A time block is starting."


def focus_limit(category: str) -> tuple[str, str]:
    c = speakable(category, 4)
    return (
        f"You passed your {c} limit today." if c else "You passed a focus limit today."
    ), "You passed a focus limit today."


def followups(n: int, first: str) -> tuple[str, str, str]:
    generic = f"{plural(n, 'overdue follow-up')} in business hub. Check the screen."
    first_s = public_title(first, 8)
    line = f"{plural(n, 'overdue follow-up')} in business hub." + (f" First: {first_s}." if first_s else "")
    return line, generic, f"{n} overdue. First: {first_s}" if first_s else ""


def deadline(days_left: int, program: str) -> tuple[str, str]:
    when = days_phrase(days_left)
    p = speakable(program, 6)
    generic = f"An application deadline is {when}."
    return (f"{p} application deadline {when}." if p else generic), generic


BRIEFING = "Your daily briefing is ready."
APPROVAL = "An approval is waiting."


def routine(name: str) -> tuple[str, str]:
    n = public_title(name, 8)
    return (f"A routine finished: {n}." if n else "A routine finished."), "A routine finished."


def gym_suggestion(needed: int, days_left: int, weekday: str) -> str:
    return (
        f"You have {plural(needed, 'gym session')} left and {plural(days_left, 'day')}. "
        f"Want me to add a gym task for {weekday} evening?"
    )


def outreach_suggestion(needed: int, days_left: int, weekday: str) -> str:
    return (
        f"You are {needed} outreach sends short with {plural(days_left, 'day')} left. "
        f"Want me to add an outreach task for {weekday}?"
    )


def digest_line(counts: dict[str, int]) -> str:
    """'While you were away: 2 reminders, 1 application deadline.' built from label counts."""
    parts = [plural(n, label) for label, n in counts.items()]
    return "While you were away: " + ", ".join(parts[:4]) + "."


def weekday_name(d: date) -> str:
    return d.strftime("%A")
