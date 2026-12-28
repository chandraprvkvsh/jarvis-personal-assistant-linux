"""The safe line for speech the recogniser could not read (Hinglish and other languages the English model garbles).

When the transcript is low-confidence AND holds no command we recognise, the assistant does not guess and does not send the
garbled words to the model: it says a short fixed line with the emergency numbers. A person who said something in a language
the English-only model cannot hear (a crisis phrase in Hinglish, say) is never answered with silence.

Numbers: 112 (India's single emergency number, MHA ERSS) and Tele-MANAS 14416 (Ministry of Health, free, 24x7); sources and
check dates are. The line is fixed text (`TrustedText`), never model text.
"""

from __future__ import annotations

import re

from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.speak.normalise import HelpText, TrustedText
from personal_assistant.voice.speak.words import digits

# avg_logprob below this is "doubtful" (the readback setting uses -0.8)
LOW_CONFIDENCE_LOGPROB = -0.7

# first words of a request the router or the model can act on (English)
_COMMAND_START = re.compile(
    r"^\s*(?:(?:please|hey|ok|okay|can you|could you|would you)[ ,]+)*"
    r"(?:add|create|remind|log|mark|snooze|remember|note|delete|remove|forget|schedule|set|move|complete|finish|cancel|"
    r"send|save|update|rename|reschedule|done|show|read|list|tell|give|open|search|find|check|start|what|what's|whats|"
    r"when|when's|how|how many|who|which|where|is|are|do|does|did|have|has|any|summari[sz]e|brief|help)\b",
    re.IGNORECASE,
)
_NOUNS = re.compile(
    r"\b(?:tasks?|reminders?|schedule|calendar|deadlines?|meetings?|deals?|leads?|follow-?ups?|briefing|agenda|"
    r"notes?|timer|alarm|emails?|messages?)\b",
    re.IGNORECASE,
)


def has_english_command(text: str) -> bool:
    """True when the words look like a request we can act on: a router match, a command opener, or a core noun."""
    t = text.strip()
    if not t:
        return False
    try:
        from personal_assistant.agent import router

        if router.route(t) is not None:
            return True
    except Exception:  # noqa: S110 - the vocabulary checks below are the fallback
        pass
    return bool(_COMMAND_START.match(t) or _NOUNS.search(t))


def opens_with_command(text: str) -> bool:
    """The first words are a request ("add ...", "what's ..."); a noun further on ("the meeting") does not count."""
    return bool(_COMMAND_START.match(text))


def is_low_confidence(tr: Transcript | None, threshold: float = LOW_CONFIDENCE_LOGPROB) -> bool:
    return tr is not None and tr.avg_logprob is not None and tr.avg_logprob < threshold


def second_reading_failed(tr: Transcript | None) -> bool:
    """Doubtful speech that no second reading checked: its confidence says nothing about a hidden crisis phrase."""
    return getattr(tr, "second_reading_failed", False) is True


def should_say_safe_line(tr: Transcript | None, text: str) -> bool:
    """Low-confidence transcript, or one whose second reading failed however sure it sounds, and no recognisable English
    command: say the safe line instead of guessing."""
    return (is_low_confidence(tr) or second_reading_failed(tr)) and not has_english_command(text)


def safe_sentences(first: str = "I didn't catch that.") -> list[TrustedText]:
    """Spoken in two short sentences; the numbers are said digit by digit so they cannot be read as a quantity. `first` is
    the session's ask-again line ("say it again?" twice, then "type it"); the helpline sentence never changes."""
    return [
        HelpText(first),
        HelpText(
            f"If you are in danger, call {digits('112')}, or Tele-MANAS on {digits('14416')}, free, any hour."
        ),
    ]
