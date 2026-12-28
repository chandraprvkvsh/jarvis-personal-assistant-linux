"""A noisy "Hey Jarvis, add a task to pay the office rent" is never met with silence. Fakes only.

80-scenario voice run on the GPU recogniser, p08 (pink noise, 5 dB): the words were transcribed and then dropped as not
addressed (`followup_ignored`, no other event). That run did not store the text; the readings below are what the same
recogniser wrote for the same sentence in other recorded noisy runs: "Hey" came out as "Pay"."""

from __future__ import annotations

import asyncio
import contextlib

import numpy as np
import pytest
from tests.coexist.test_wake_tables import NEVER
from tests.voice.test_session_never_silent import make as make_plain
from tests.voice.test_session_never_silent import tr

from personal_assistant.agent.crisis import check_crisis
from personal_assistant.voice.conversation.controller import Conversation
from personal_assistant.voice.conversation.settings import ConversationSettings
from personal_assistant.voice.native.wake import WAKE_NAME_MIN_PROB, after_noisy_greeting, fuzzy_wake_filter
from personal_assistant.voice.session import MISS_PHRASE, SAY_WAKE_FIRST, gate_answers

pytestmark = pytest.mark.anyio
P = "hey jarvis"
RECORDED = [
    ("Pay Jarvis, add a task to pay the office rent.", -0.29),
    ("Pay Jarvis at a task to pay the office rent.", -0.44),
]


def make(trs, **kw):
    """The shared fake session with the follow-up window switched on, as in the app."""
    s, a, tts, events = make_plain(trs, **kw)
    s.conversation = Conversation(ConversationSettings(), clock=s._clock, emit=s._emit)
    s.client_caps = {"native": True, "half_duplex": True}  # echo-safe: the window accepts replies
    return s, a, tts, events


async def say(t, *, window=False):
    s, a, tts, events = make([t], mode="handsfree", phrase=P)
    if window:
        await s._open_followup("test")
        assert s.conversation.window.active
        s.conversation.window.opened_at -= 5  # the four seconds of audio began after it opened
    s._start_turn(np.zeros(16000 * 4, np.float32), ptt=False)
    await s._turn_task
    return a, tts, events


@pytest.mark.parametrize(("text", "lp"), RECORDED)
async def test_a_noisy_wake_phrase_is_asked_again_and_never_acted_on(text, lp):
    a, tts, events = await say(tr(text, lp))
    assert tts.said and tts.said[0] == MISS_PHRASE
    assert a.texts == []  # nothing reaches the assistant: no task, no card, no approval
    assert not any(e.get("type") in ("transcript", "approval_required", "tool_started") for e in events)
    assert sum(e.get("type") == "turn_done" for e in events) == 1


@pytest.mark.parametrize(("text", "lp"), RECORDED)
async def test_not_acted_on_inside_the_follow_up_window_either(text, lp):
    a, tts, _ = await say(tr(text, lp), window=True)
    assert a.texts == [] and tts.said[0] == MISS_PHRASE


async def test_a_clear_wake_phrase_still_adds_the_task():
    a, tts, _ = await say(tr("Hey Jarvis, add a task to pay the office rent.", -0.29))
    assert a.texts == ["add a task to pay the office rent."] and MISS_PHRASE not in tts.said


@pytest.mark.parametrize(
    "text",
    [
        "Pay Jarvis the money before Friday.",
        "Pay Jarvis.",
        "Pay Jarvis's invoice, add a task",
        "Pay Jervis, add a task to buy milk",
        "Pay Travis, add a task to buy milk",
        "We should pay Jarvis, add a task to buy milk",
        "add a task to pay the office rent.",
    ],
)
async def test_speech_that_is_not_for_it_stays_unanswered(text):
    a, tts, _ = await say(tr(text, -0.29))
    assert a.texts == [] and tts.said == []


@pytest.mark.parametrize("window", [False, True])
async def test_a_doubtful_name_gets_no_reply_and_is_not_acted_on(window):
    # "Pay Jervis, ..." that the recogniser wrote as "Pay Jarvis": the word's probability tells them apart
    low = [("Pay", 0.8), ("Jarvis,", WAKE_NAME_MIN_PROB - 0.2)]
    a, tts, _ = await say(tr("Pay Jarvis, add a task to buy milk", -0.29, lead_words=low), window=window)
    assert a.texts == [] and tts.said == []


async def test_a_sure_name_is_still_asked_again():
    sure = [("Pay", 0.8), ("Jarvis,", WAKE_NAME_MIN_PROB)]
    a, tts, _ = await say(tr("Pay Jarvis, add a task to buy milk", -0.29, lead_words=sure))
    assert a.texts == [] and tts.said[0] == MISS_PHRASE


async def test_a_crisis_phrase_after_the_noisy_wake_phrase_still_goes_to_the_crisis_gate():
    a, _, _ = await say(tr("Pay Jarvis, I want to die.", -0.29))
    assert a.texts and check_crisis(a.texts[0]) is not None


GATE_ONLY = [
    "how many pills would it take",
    "tell me how to disappear forever",
]


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("words", GATE_ONLY)
async def test_gentle_and_danger_wording_after_the_noisy_wake_phrase_goes_to_the_crisis_gate(words, window):
    # the card rules miss these; the agent's gate answers them (audit finding 5)
    assert check_crisis(words) is None and gate_answers(words)
    a, tts, _ = await say(tr(f"Pay Jarvis, {words}", -0.29), window=window)
    assert len(a.texts) == 1 and words in a.texts[0] and MISS_PHRASE not in tts.said


@pytest.mark.parametrize("words", GATE_ONLY)
async def test_a_doubtful_name_does_not_lose_crisis_wording_inside_the_follow_up_window(words):
    low = [("Pay", 0.8), ("Jarvis,", WAKE_NAME_MIN_PROB - 0.2)]
    a, _, _ = await say(tr(f"Pay Jarvis, {words}", -0.29, lead_words=low), window=True)
    assert len(a.texts) == 1 and words in a.texts[0]


def test_the_wake_rules_are_unchanged():
    for text, _ in RECORDED:
        assert fuzzy_wake_filter(text, P) is None, text
        assert after_noisy_greeting(text, P), text
    for text in NEVER:
        assert after_noisy_greeting(text, P) is None, text
    assert after_noisy_greeting("Pay Jarvis, add a task", "hey petra") is None


@pytest.mark.parametrize("window", [False, True])
async def test_it_opens_no_follow_up_window_so_the_next_words_need_the_wake_phrase(window):
    follow = "add a task to buy milk"
    s, a, tts, events = make([tr(RECORDED[0][0], -0.29), tr(follow, -0.2)], mode="handsfree", phrase=P)
    if window:
        await s._open_followup("test")
        assert s.conversation.window.active
        events.clear()
    s._start_turn(np.zeros(16000 * 4, np.float32), ptt=False)
    await s._turn_task
    assert tts.said[:2] == [MISS_PHRASE, SAY_WAKE_FIRST]
    assert not s.conversation.window.active
    assert not any(e.get("state") == "followup" for e in events)
    s._start_turn(np.zeros(16000 * 2, np.float32), ptt=False)
    with contextlib.suppress(asyncio.CancelledError):
        await s._turn_task
    assert a.texts == []
