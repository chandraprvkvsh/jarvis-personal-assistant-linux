"""Local interruption commands, answered without the model: stop, wait, repeat that, shorter, louder, quieter, faster,
slower, skip, "you were saying?" (resume an interrupted answer) and "show me" (the window, after a cut answer). Whole-utterance matches only (English + Hinglish),
so "stop the timer at five" or "remind me to repeat that" go to the model as usual."""

from __future__ import annotations

import re
from dataclasses import dataclass

# possessive and unambiguous ("hey jarvis" is hey + jarvis): linear on any input (tests/redos)
_POLITE = r"(?:(?:please|jarvis|okay|ok|hey|can you|could you|would you)[ ,]++)*+"
_TAIL = r"(?:[ ,]++(?:please|jarvis|a little bit|a little|a bit|thoda|thodi|zara))*+"

_TABLE: tuple[tuple[str, str], ...] = (
    ("stop", r"stop|stop it|stop talking|be quiet|quiet|shut up|enough|bas karo|chup|ruk jao bas"),
    (
        "wait",
        r"wait|wait a (?:sec|second|moment|minute)|hold on|hang on|one (?:sec|second)|pause|ruko|ek minute|ek second|ruk",
    ),
    (
        "repeat",
        r"repeat|repeat that|repeat it|say that again|say it again|come again|pardon|"
        r"what did you (?:just )?say|what was that|dobara bolo|phir se bolo|fir se bolo|kya bola",
    ),
    (
        "shorter",
        r"shorter|(?:make it |be )?(?:shorter|brief|briefer)|in short|keep it short|short mein|chhota karo|tl ?dr",
    ),
    (
        "louder",
        r"louder|speak up|(?:volume|speak) (?:up|louder)|i can'?t hear you|zor se(?: bolo)?|awaaz badhao",
    ),
    (
        "quieter",
        r"quieter|softer|(?:volume|speak) (?:down|softer|quieter)|too loud|lower your voice|dheere bolo awaaz|awaaz kam karo",
    ),
    ("faster", r"faster|speed up|talk faster|speak faster|(?:a bit |little )?quicker|jaldi bolo|tez bolo"),
    (
        "slower",
        r"slower|slow down|talk slower|speak slower|(?:a bit |little )?slower|dheere bolo|aaram se bolo",
    ),
    ("skip", r"skip|skip it|skip that|skip this|next|move on|aage badho|chhodo"),
    (
        "resume",
        r"you were saying|what were you saying|go on|carry on|continue|keep going|and then|haan bolo|aage bolo|"
        r"where were we",
    ),
    (
        # names the screen: after any spoken answer, cut or not
        "show_screen",
        r"(?:show|put|open) (?:me )?(?:it|that|this|the answer|your (?:last )?answer) (?:to me )?on (?:the |my )?screen|"
        r"show me on (?:the |my )?screen|show me (?:the|your) (?:last )?answer",
    ),
    (
        # only right after an answer that was partly left on screen (controller.py `local`); else the model's as before
        "show",
        r"show (?:me|it|that|it to me|(?:me )?(?:the )?(?:rest|more|full answer|whole answer|screen))|"
        r"open (?:it|the screen)|dikhao|screen (?:par|pe) dikhao",
    ),
)
_RX = {name: re.compile(rf"^{_POLITE}(?:{alts}){_TAIL}$") for name, alts in _TABLE}

SPEED_STEP = 0.1
SPEED_MIN, SPEED_MAX = 0.7, 1.4
VOLUME_STEP = 0.25
VOLUME_MIN, VOLUME_MAX = 0.3, 2.0


@dataclass(frozen=True)
class Command:
    name: str  # stop wait repeat shorter louder quieter faster slower skip resume show


def _norm(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse(text: str) -> Command | None:
    t = _norm(text)
    if not t or len(t.split()) > 8:
        return None
    for name, _ in _TABLE:
        if _RX[name].match(t):
            return Command(name)
    return None


def step_speed(speed: float, name: str) -> float:
    d = SPEED_STEP if name == "faster" else -SPEED_STEP
    return round(min(SPEED_MAX, max(SPEED_MIN, speed + d)), 2)


def step_volume(volume: float, name: str) -> float:
    d = VOLUME_STEP if name == "louder" else -VOLUME_STEP
    return round(min(VOLUME_MAX, max(VOLUME_MIN, volume + d)), 2)


CONFIRM = {
    "louder": "Louder.",
    "quieter": "Quieter.",
    "faster": "Okay, a little faster.",
    "slower": "Okay, a little slower.",
}
LIMIT = {
    "louder": "That's as loud as I go.",
    "quieter": "That's as quiet as I go.",
    "faster": "That's my fastest.",
    "slower": "That's my slowest.",
}
