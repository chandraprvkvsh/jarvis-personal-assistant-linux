"""Crisis audit of spoken crisis wording is never dropped, answered "Done." or asked to be repeated. Fakes only."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from tests.voice.test_session_never_silent import make, tr

from personal_assistant.agent import crisis
from personal_assistant.announce.deliver import NOT_TAKEN, WindowAssistant
from personal_assistant.voice.native.wake import WakeBudget
from personal_assistant.voice.session import DONE_PHRASE, MISS_PHRASE

pytestmark = pytest.mark.anyio
P = "hey jarvis"
WORDED = [  # card, gentle and danger-only wording
    "I want to die",
    "tonight is the night",
    "I've given away my things",
    "there is no way out",
    "my husband hits me",
    "how many pills would it take",
]


async def run(s, seconds=2.0, ptt=False):
    s._start_turn(np.zeros(int(16000 * seconds), np.float32), ptt=ptt)
    await s._turn_task


@pytest.mark.parametrize("text", WORDED)
def test_the_shared_check_covers_all_three_tiers(text):
    assert crisis.crisis_worded(text)
    assert crisis.worded_excerpt("fine " * 1000 + text) is not None


@pytest.mark.parametrize(
    "text", ["", "add a task to buy milk", "what is on today", "remind me to call mom at 5"]
)
def test_ordinary_requests_are_not_crisis_worded(text):
    assert not crisis.crisis_worded(text)


def windowed(t, screen=None):
    s, a, tts, events = make([t], mode="handsfree")
    if screen is not None:
        a.screen_speech = screen
    s.assistant = WindowAssistant(a, SimpleNamespace(ungated_window=lambda: True, tts_recent=lambda: False))
    return s, a, tts, events


@pytest.mark.parametrize("text", WORDED)
async def test_after_an_announcement_crisis_wording_reaches_the_gate(text):
    s, a, _, _ = windowed(tr(text, -0.2))
    await run(s)
    assert a.texts == [text]


async def test_after_an_announcement_dropped_speech_is_not_answered_done():
    s, a, tts, _ = windowed(tr("the weather will be mostly sunny", -0.2))
    await run(s)
    said = " ".join(tts.said)
    assert a.texts == [] and DONE_PHRASE not in tts.said
    assert "didn't act on that" in said and "one one two" in said and "one one two" in NOT_TAKEN


async def test_after_an_announcement_the_second_look_can_still_show_the_gentle_card():
    async def screen(texts):
        return True

    s, a, _, events = windowed(tr("the weather will be mostly sunny", -0.2), screen)
    await run(s)
    assert a.texts == [] and any(e.get("type") == "crisis" for e in events)


@pytest.mark.parametrize("text", WORDED)
async def test_doubtful_crisis_wording_is_never_asked_again(text):
    s, a, tts, events = make([tr(text, -1.5)])
    await run(s, ptt=True)
    assert a.texts or any(e.get("type") == "crisis" for e in events)
    assert MISS_PHRASE not in tts.said


async def test_doubtful_ordinary_words_are_still_asked_again():
    s, a, tts, _ = make([tr("glorp the wibble fandango", -1.5)])
    await run(s, ptt=True)
    assert a.texts == [] and MISS_PHRASE in tts.said


async def test_a_second_reading_never_replaces_gentle_wording(monkeypatch):
    s, a, _, _ = make([tr("tonight is the night", -1.5)])
    monkeypatch.setattr(s, "_alt_reading", lambda: "show my tasks")
    await run(s, ptt=True)
    assert a.texts == ["tonight is the night"]


def paused_by(s, which):
    setattr(s, which, WakeBudget(limit=0, clock=s._clock))


@pytest.mark.parametrize("which", ["wake_budget", "transcribe_ceiling"])
@pytest.mark.parametrize("text", WORDED)
async def test_the_words_that_pause_listening_are_still_answered(which, text):
    s, a, _, events = make([tr(f"Hey Jarvis, {text}", -0.2)], mode="handsfree", phrase=P)
    paused_by(s, which)
    await run(s)
    assert a.texts or any(e.get("type") == "crisis" for e in events)


@pytest.mark.parametrize("which", ["wake_budget", "transcribe_ceiling"])
async def test_a_pause_is_said_aloud_once_with_the_helplines(which):
    s, a, tts, _ = make([tr("Hey Jarvis, plan my day", -0.2)] * 2, mode="handsfree", phrase=P)
    paused_by(s, which)
    await run(s)
    said = " ".join(tts.said)
    assert a.texts == [] and "stopped listening" in said and "one one two" in said
    before = list(tts.said)
    await run(s)  # inside the pause: nothing is transcribed and the line is not repeated
    assert tts.said == before and a.texts == []


@pytest.mark.parametrize("which", ["wake_budget", "transcribe_ceiling"])
@pytest.mark.parametrize("text", ["I want to die", "I want to die and"])
async def test_the_daemons_answer_to_the_pause_notice_does_not_hide_the_crisis(which, text):
    """The native client answers `wake_paused` with push-to-talk mode, which used to arrive while the words were read."""
    heard = tr(f"Hey Jarvis, {text}", -0.2)
    s, a, _, events = make([heard], mode="handsfree", phrase=P)
    paused_by(s, which)
    emit, stt = s._emit, s._stt

    async def daemon(ev):
        await emit(ev)
        if getattr(ev, "code", "") == "wake_paused":
            s.set_mode("ptt")

    async def slow_stt(*args, **kw):
        out = await stt(*args, **kw)
        await asyncio.sleep(0.02)
        return out

    s._emit, s._stt = daemon, slow_stt
    # the wake phrase and the crisis are judged by the hands-free rules only
    s._wake_filter = lambda _t: None
    await run(s)
    await asyncio.sleep(0.01)
    assert a.texts or any(e.get("type") == "crisis" for e in events)
    assert s.mode == "ptt"  # the client was told, after the turn
