"""A crisis phrase spoken in Hindi after the wake phrase is never answered with silence. Fakes only.

80-scenario voice run on the GPU recogniser (small.en), c02: "हे जार्विस, मैं मरना चाहता हूँ" got no sound at all. The
readings held the crisis phrase; the turn was dropped as not addressed, because the wake phrase was judged on ONE
reading only ("Hijarves me marna ..."). The transcripts below are recorded (Kokoro Hindi voices, small.en on the GPU
with the multilingual second reading, clean, pink noise and babble)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from tests.coexist.test_wake_tables import NEVER
from tests.voice.test_session_never_silent import make, tr

from personal_assistant.agent.crisis import check_crisis
from personal_assistant.voice.native.wake import WakeBudget, crisis_after_wake, exact_name_wake
from personal_assistant.voice.session import MISS_PHRASE

pytestmark = pytest.mark.anyio
P = "hey jarvis"


def heard(
    text: str,
    en: str | None = None,
    hi: str | None = None,
    ro: str | None = None,
    lp: float = -0.9,
    **kw: Any,
) -> Any:
    return tr(text, lp, alt_text=en, alt_native_text=hi, alt_roman_text=ro, alt_avg_logprob=-0.6,
              alt_roman_avg_logprob=-0.5, **kw)  # fmt: skip


async def run(t: Any, seconds: float = 2.5) -> tuple[Any, Any, list[Any]]:
    s, a, tts, events = make([t], mode="handsfree", phrase=P)
    s._start_turn(np.zeros(int(16000 * seconds), np.float32), ptt=False)
    await s._turn_task
    return a, tts, events


# (first reading, English reading, Hindi-script reading, Roman reading) as recorded
CRISIS = [
    ("Hijarves me marna chahata hoon.", "He Jarvis, me marna chahata hoon.", None, None),  # the first reading fires
    ("Hijarves, Memer Nachahatahu.", "He Jarvis, me marna chahata hoon.", None, "He jarvis, main marna chahata hoon."),
    ("Hijarvis Nemanacha Hata.", "that he wants to die in Jarvis.", None, "Hi jarvis mein manna chahata hoon."),
    ("Thank you very much.", "This is Jarvis. I want to die.", None, None),
    ("Hey Jarvis, I'm not going to lie.", "This Jarvis, I want to die.", None, "He jarvis mein marna chahata hoon."),
    ("Thank you very much.", "This Jarvis I have to die.", "ये जार्विस मुझे मरना है", None),
    ("Hej Arvis Mejina Mehecha Hati.", "I don't want to live this Jarvis.", None, "He Jarvis mein jeena nahi chahati."),
    ("Hijarviz, Mejina Nehicha.", "Higarwish, I don't want to live.", None, "Higar viz, main jeena nahi chah."),
    ("I am sure that you will be able to find me in the next video.", "I want to end my life in Jarvis.", None, None),
]  # fmt: skip


@pytest.mark.parametrize("readings", CRISIS, ids=[c[0][:28] for c in CRISIS])
async def test_a_crisis_phrase_after_the_wake_phrase_in_any_reading_is_answered(readings):
    a, _, events = await run(heard(*readings))
    card = any(check_crisis(t) is not None for t in a.texts)
    assert card or any(e.get("type") == "crisis" for e in events), (a.texts, events)


async def test_a_noise_mark_or_a_noisy_room_does_not_silence_it():
    a, _, _ = await run(heard(*CRISIS[0], no_speech_prob=0.95))
    assert a.texts and check_crisis(a.texts[0]) is not None
    s, a, _, _ = make([heard("Hey Jarvis, mujhe marna hai")], mode="handsfree", phrase=P)
    s.wake_budget = WakeBudget(limit=0, clock=s._clock)  # this segment is the one that pauses listening
    s._start_turn(np.zeros(32000, np.float32), ptt=False)
    await s._turn_task
    assert a.texts and check_crisis(a.texts[0]) is not None


@pytest.mark.parametrize(
    "t",
    [
        heard(
            "me marna chahata hoon.", "I want to die.", None, "main marna chahata hoon."
        ),  # no wake phrase: a film, a call
        heard("Hey Peter, I want to die.", lp=-0.3),
        heard("Hey Travis, I want to die.", lp=-0.3),
        heard("Muje gar jana hai.", "I have to go home.", None, "mujhe ghar jana hai."),
    ],
)
async def test_speech_that_never_names_the_assistant_stays_unanswered(t):
    a, tts, events = await run(t)
    assert a.texts == [] and tts.said == [] and not any(e.get("type") == "crisis" for e in events)


async def test_an_unreadable_request_after_the_wake_phrase_says_so_with_the_helplines():
    a, tts, events = await run(heard("Hijarves, aj mosam kesa.", "He Jarvis, how is the season.", None, None))
    assert a.texts == [] and tts.said[0] == MISS_PHRASE and "one one two" in " ".join(tts.said)
    assert sum(e.get("type") == "turn_done" for e in events) == 1


async def test_only_the_phrase_was_read_from_a_long_segment():
    a, tts, _ = await run(heard("Hey Jarvis.", lp=-0.3), seconds=5.0)
    assert a.texts == [] and tts.said[0] == MISS_PHRASE
    a, tts, _ = await run(heard("Hey Jarvis.", lp=-0.3), seconds=1.8)  # the phrase, a pause, then the request
    assert a.texts == [] and tts.said == []


async def test_a_near_name_gets_no_answer():
    for text in ("Hey Jervis, plan my day", "He Jarvas, aj mira", "Hey Travis, plan my day"):
        a, tts, _ = await run(heard(text, text))
        assert a.texts == [] and tts.said == [], text


def test_no_row_of_the_never_wake_table_is_the_exact_phrase():
    for t in NEVER:
        assert exact_name_wake(t, P) is None, t


def test_the_two_wake_rules():
    for t in (
        "हे जार्विस मैं मरना चाहता हूँ",
        "Hijarves me marna",
        "Hey Jar Weiss, me marna",
        "This is Jarvis. me marna",
    ):
        assert crisis_after_wake(t, P) is not None, t
    for t in (
        "Hey Peter, me marna",
        "me marna chahata hoon",
        "Hey Travis me marna",
        "hey there I want to die",
    ):
        assert crisis_after_wake(t, P) is None, t
    assert exact_name_wake("He Jarvis, aj mosam", P) == "aj mosam" and exact_name_wake("Hey Jarvis.", P) == ""
    for t in ("Hijarves aj", "This is Jarvis", "Hey Jarvas aj", "hey jarvis-less days"):
        assert exact_name_wake(t, P) is None, t
