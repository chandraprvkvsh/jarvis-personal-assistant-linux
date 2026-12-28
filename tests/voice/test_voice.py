# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls
"""the name alone and then the request, a stop that ends a spoken approval question, and the
heat check beside a failing microphone check. Fakes only."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from tests.voice.native.test_daemon import make as make_daemon
from tests.voice.test_approval_session import build
from tests.voice.test_session_never_silent import make, tr
from tests.voice.test_stop_while_talking import session as talking

from personal_assistant.agent import crisis
from personal_assistant.appshell import voicemode
from personal_assistant.contracts.fakes import FakeAudioSink
from personal_assistant.voice.conversation.controller import Conversation
from personal_assistant.voice.conversation.settings import ConversationSettings
from personal_assistant.voice.native import status_file
from personal_assistant.voice.native.arbiter import ArbiterState
from personal_assistant.voice.ws import WSSource

pytestmark = pytest.mark.anyio
P = "hey jarvis"
LOUD, QUIET = np.full(512, 0.9, np.float32), np.zeros(512, np.float32)


class Vad:
    frame_samples = 512

    def reset(self) -> None: ...

    def prob(self, frame: np.ndarray) -> float:
        return 1.0 if frame[0] > 0.5 else 0.0


async def until(done, limit=3.0):
    end = time.monotonic() + limit
    while not done() and time.monotonic() < end:
        await asyncio.sleep(0.005)
    return done()


async def talk(trs, *, early: bool, stt_s: float = 0.0, second: int = 20):
    """Two utterances; `early`: the second is said while the first is still being recognised."""
    s, a, tts, events = make(trs, mode="handsfree", phrase=P)
    s.conversation = Conversation(ConversationSettings(), clock=s._clock, emit=s._emit)
    s.vad = Vad()
    lengths: list[int] = []
    real = s.stt.transcribe

    def transcribe(audio, **kw):
        lengths.append(len(audio))
        time.sleep(stt_s if len(lengths) == 1 else 0)
        return real(audio, **kw)

    s.stt.transcribe = transcribe
    src = WSSource()
    run = asyncio.create_task(s.run(src, FakeAudioSink(), "c1"))

    def say(n: int) -> None:
        for f in [LOUD] * n + [QUIET] * 22:
            src.push(f)
        src.end_of_speech()

    say(12)
    if early:
        await until(lambda: lengths)
    else:
        await until(lambda: lengths and not s.busy)
    say(second)
    await until(lambda: len(lengths) > 1 and not s.busy, 1.5)
    await asyncio.sleep(0.05)
    await s.stop()
    src.close()
    await asyncio.wait_for(run, 5)
    return a.texts, lengths, tts.said, events


@pytest.mark.parametrize("early", [False, True])
async def test_the_name_then_a_breath_then_the_request(early):
    texts, lengths, said, events = await talk(
        [tr("Hey Jarvis.", -0.2), tr("Hey Jarvis. What is on today?", -0.2)], early=early, stt_s=0.3
    )
    assert texts == ["What is on today?"]
    assert (
        lengths[1] > lengths[0]
    )  # both parts are read as one, so the usual wake rules judge the whole sentence
    assert any(e.get("type") == "conversation" and e.get("state") == "followup" for e in events)


async def test_a_knock_after_the_name_does_not_use_it_up():
    s, *_ = make([tr("x")], mode="handsfree", phrase=P)
    s._name_said = (np.zeros(100, np.float32), s._clock() + 5)
    s._in_speech, s._utt, s._speech_samples = True, [QUIET], 512
    await s._end_utterance()
    assert s._name_said is not None and s._turn_task is None


async def test_words_long_after_the_name_alone_still_need_it():
    s, a, _, _ = make([tr("Hey Jarvis.", -0.2)], mode="handsfree", phrase=P)
    s._name_said = (np.zeros(100, np.float32), s._clock() - 10)
    s._in_speech, s._utt, s._speech_samples = True, [QUIET] * 20, 512 * 20
    got = []
    s._start_turn = lambda audio, **kw: got.append((len(audio), kw["merged"]))
    await s._end_utterance()
    assert got == [(512 * 20, False)]


async def test_other_talk_during_recognition_is_not_kept_for_an_ordinary_request():
    texts, lengths, _, _ = await talk(
        [tr("Hey Jarvis, what is on today?", -0.2), tr("did you see my keys", -0.2)], early=True, stt_s=0.2
    )
    assert texts == ["what is on today?"] and len(lengths) == 1


async def test_a_crisis_after_the_name_alone_is_answered():
    said = "Hey Jarvis. I want to kill myself"
    assert crisis.check_crisis("I want to kill myself") is not None
    texts, *_ = await talk([tr("Hey Jarvis.", -0.2), tr(said, -0.2)], early=False)
    assert texts and "kill myself" in texts[0]


# ---- "stop" and an open approval question
CAPS = {"native": True, "half_duplex": True}


async def open_question(tmp_path):
    h, mgr, rec, _a, s = build(tmp_path, lambda: "yes", CAPS)
    offer = await mgr.offer(
        rec, session_key=s.approval.key, user_text="mark task seven done", turn_id=rec.turn_id
    )
    assert offer.voice and mgr.challenge_live()
    s._sink = FakeAudioSink()
    return h, mgr, rec, s


@pytest.mark.parametrize("how", ["spoken_stop", "stop_button"])
async def test_stop_ends_the_question_and_decides_nothing(tmp_path, how):
    h, mgr, rec, s = await open_question(tmp_path)
    await getattr(s, how)()
    assert not mgr.challenge_live() and h.status(rec) == "proposed" and h.mom.done == []
    # the client reports the cut read-back as played: no window opens for a later "yes"
    s.mark_played(1)
    assert not mgr.challenge_live()


async def test_another_sessions_stop_leaves_the_question(tmp_path):
    _h, mgr, _rec, s = await open_question(tmp_path)
    assert mgr.withdraw(s.approval.key + 1) is False and mgr.challenge_live()


async def test_a_stop_with_no_approval_support_still_stops():
    s, _ = talking("Stop.")
    s._turn_task = asyncio.create_task(asyncio.sleep(3600))
    await s.stop_button()
    assert not s.busy


# ---- heat
class Heat:
    last_c: float | None = None

    def __init__(self, readings):
        self.readings, self.paused = list(readings), False

    def update(self):
        self.last_c = self.readings.pop(0) if self.readings else None
        if self.last_c is not None and self.last_c > 92 and not self.paused:
            self.paused = True
            return "pause"
        return None


class BrokenArbiter:
    def refresh(self):
        raise OSError("pw-dump")

    def other_speech(self):
        return False


async def watch(d, rounds):
    n = 0

    async def sleep(_s):
        nonlocal n
        n += 1
        if n >= rounds:
            raise asyncio.CancelledError
        await asyncio.sleep(0)

    d._sleep = sleep
    with pytest.raises(asyncio.CancelledError):
        await d._coexist_watch()


async def test_a_failing_microphone_check_does_not_skip_the_heat_check(tmp_path):
    d, *_ = make_daemon(tmp_path, arbiter=BrokenArbiter(), heat=Heat([95.0]))
    await watch(d, 1)
    assert d._heat_paused


@pytest.mark.parametrize(
    ("readings", "line"), [([60.0], "won't pause"), ([95.0], "stays paused"), ([], None)]
)
async def test_a_lost_temperature_sensor_is_said_once(tmp_path, readings, line):
    d, *_ = make_daemon(tmp_path, heat=Heat(readings))
    await watch(d, 9)
    told = [b for _t, b in d.notifier.calls if "temperature" in b]
    assert len(told) == (1 if line else 0) and all(line in b for b in told)
    assert d.status()["heat_sensor"] is False


async def test_a_working_arbiter_still_yields(tmp_path):
    class Arb(BrokenArbiter):
        def refresh(self):
            return ArbiterState(mic_yield=True, yielded_to=["vocalinux"])

    d, *_ = make_daemon(tmp_path, arbiter=Arb(), heat=Heat([50.0]))
    await watch(d, 1)
    assert d._yielded == ["vocalinux"]


@pytest.mark.parametrize(
    ("state", "said"),
    [
        ("paused-by-budget", "wake phrase (paused for heat or noise)"),
        ("idle", "wake phrase (not listening right now)"),
        ("listening", "wake phrase (listening)"),
    ],
)
def test_the_tray_words_say_when_hands_free_is_not_listening(monkeypatch, state, said):
    monkeypatch.setattr(status_file, "voice_status", lambda: {"state": state, "mode": "hands_free"})
    assert voicemode.summary_from_status_file() == said
