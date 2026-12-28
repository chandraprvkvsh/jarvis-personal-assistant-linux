# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls
"""in a noisy room three misheard requests became wrong tasks. Unclear speech is repeated back and only a
"yes" runs it; steady room noise is turned down before recognition. Fakes only; the sentences are what was really heard."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest
from tests.voice.test_session_never_silent import make, tr, turn

from personal_assistant.voice import session as vs
from personal_assistant.voice import vocab
from personal_assistant.voice.quiet import CLEAR_DB, quieten, speech_over_noise_db
from personal_assistant.voice.speak import readback as rb
from personal_assistant.voice.speak.settings import SpeechSettings

pytestmark = pytest.mark.anyio
SR = 16000


def speech(noise: float) -> np.ndarray:
    """Bursts of a tone (the "voice") with pauses, over steady hiss."""
    t = np.arange(3 * SR) / SR
    rng = np.random.default_rng(1)
    voice = np.sin(2 * np.pi * 700 * t) * 0.2 * ((t % 1.0 > 0.3) & (t > 0.5) & (t < 2.5))
    return (voice + rng.normal(0, noise, t.shape[0])).astype(np.float32)


async def noisy_turn(s, noise=0.08):
    s._start_turn(speech(noise), ptt=True)
    with contextlib.suppress(Exception):
        await s._turn_task


@pytest.mark.parametrize(
    "heard",
    [
        "remind me tomorrow that phones are under a new keyboard.",
        "remind me tomorrow, it's 6 to call the gardener.",
        "remind me tomorrow we will create all the electrician.",
        "Jonas and a task to send the pitch deck to Meera on Friday.",
        "note that the landlord is coming on Monday",
    ],
)
async def test_a_noisy_room_never_writes_without_a_yes(heard):
    s, a, tts, _ = make([tr(heard, -0.2)])  # the recogniser sounded sure
    await noisy_turn(s)
    assert a.texts == [] and tts.said[0].startswith("Did you say")


async def test_yes_runs_it_no_drops_it_and_silence_writes_nothing():
    ask = "add a task to order new towels"
    s, a, tts, _ = make([tr(ask, -0.2), tr("Yes.", -0.5)])
    await noisy_turn(s)
    await noisy_turn(s)
    assert a.texts == [ask]
    s, a, tts, _ = make([tr(ask, -0.2), tr("No.", -0.5)])
    await noisy_turn(s)
    await noisy_turn(s)
    assert a.texts == [] and tts.said[-1] == vs.DROPPED_PHRASE


async def test_another_request_instead_of_an_answer_drops_the_first_one():
    s, a, _, _ = make([tr("add a task to order new tanks", -0.2), tr("what are my tasks today", -0.2)])
    await noisy_turn(s)
    await noisy_turn(s)
    await noisy_turn(s)
    assert all("tanks" not in t for t in a.texts)


async def test_clear_speech_and_questions_are_not_held_up():
    s, a, _, _ = make([tr("add a task to order new towels", -0.45)])
    s._start_turn(speech(0.0005), ptt=True)
    await s._turn_task
    assert a.texts == ["add a task to order new towels"]
    s, a, _, _ = make([tr("what are my tasks today", -0.3)])
    await noisy_turn(s)
    assert a.texts == ["what are my tasks today"]


async def test_a_crisis_phrase_is_never_answered_with_a_read_back():
    s, a, tts, _ = make([tr("note that I want to kill myself", -0.9)])
    await noisy_turn(s)
    assert a.texts and not any(x.startswith("Did you say") for x in tts.said)


async def test_other_unclear_words_run_tainted_so_a_write_needs_its_card():
    s, a, _, _ = make([tr("I had two coffees after lunch", -0.2)])
    kws = []
    real = a.run_turn
    a.run_turn = lambda cid, text, **kw: (kws.append(kw), real(cid, text, **kw))[1]
    await noisy_turn(s)
    assert kws and kws[0].get("tts_recent") is True


async def test_one_unread_turn_leaves_no_question_open():
    s, _, _, _ = make([tr("what are my tasks today", -0.2)])
    await turn(s)
    assert s._pending_readback is None


def test_what_may_write():
    assert rb.may_write("Jorg and a task to call Asha") and rb.may_write("add milk to my list")
    assert not rb.may_write("what are my tasks today") and not rb.may_write("my wife says I'm never present")
    assert not rb.is_unclear(tr("x", -0.45), SpeechSettings(), 20.0)
    assert rb.is_unclear(tr("x", -0.1), SpeechSettings(), 5.0) and rb.is_unclear(
        tr("x", -0.7), SpeechSettings()
    )


def test_noise_is_turned_down_and_clear_speech_is_left_alone():
    clear, noisy = speech(0.0005), speech(0.08)
    assert (speech_over_noise_db(clear) or 0) > CLEAR_DB > (speech_over_noise_db(noisy) or 99)
    assert quieten(clear) is clear
    out = quieten(noisy)
    assert out.shape == noisy.shape and out.dtype == np.float32
    before, after = speech_over_noise_db(noisy), speech_over_noise_db(out)
    assert before is not None and after is not None and after > before + 6
    k = slice(SR, 2 * SR)  # the voice itself keeps its level
    assert abs(np.std(out[k]) / np.std(speech(0.0)[k]) - 1) < 0.25


@pytest.mark.parametrize("n", [0, 10, 512, 6400, 6401, 9000])
def test_short_and_silent_clips_pass(n):
    z = np.zeros(n, np.float32)
    assert quieten(z) is z and speech_over_noise_db(z) is None
    r = np.random.default_rng(0).normal(0, 0.05, n).astype(np.float32)
    assert quieten(r).shape == r.shape and np.isfinite(quieten(r)).all()


def test_the_prompt_opens_with_commands_and_holds_no_wake_name(monkeypatch):
    assert "jarvis" not in vocab.COMMAND_WORDS.lower() and "yes" not in vocab.COMMAND_WORDS.lower()
    monkeypatch.setattr(vocab, "_cached", None)
    p = vocab.stored_prompt()
    assert p is not None and p.startswith(vocab.COMMAND_WORDS)
    assert "Jarvis" not in (vocab.prompt_without(p, ["hey", "jarvis"]) or "")


def test_a_question_that_also_orders_something_is_no_plain_question():
    for said in (
        "plan my day and remind me to call Asha",
        "do add a task",
        "what's due today and cancel the meeting task",
    ):
        assert not rb.only_reads(said)
    assert rb.may_write("plan my day and remind me to call Asha") and rb.may_write("tell Jarvis to delete it")
    assert rb.only_reads("what did I add to my list")
