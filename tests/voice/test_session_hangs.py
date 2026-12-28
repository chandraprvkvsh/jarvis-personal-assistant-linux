# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""A voice connection never stays open and deaf, and never leaves a session behind. Fakes only."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import anyio
import pytest
from starlette.websockets import WebSocketDisconnect

from personal_assistant.contracts.events import TextDelta, TurnDone, TurnStarted
from personal_assistant.contracts.fakes import FakeAssistantService, FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice import session as vs
from personal_assistant.voice import ws as vws
from personal_assistant.voice.runtime import FakeVoiceRuntime
from personal_assistant.voice.speak.safety import safe_sentences

from . import test_approval_session as approval
from .test_session import FRAME, Script, make, types, wait_for
from .test_slow_turn import ASK, SlowAssistant
from .test_ws import FRAME as PCM
from .test_ws import HELLO, ORIGIN, URL, client, close_code

NATIVE = {"native": True, "half_duplex": True}


class BrokenVAD(FakeVAD):
    def prob(self, frame):
        raise RuntimeError("vad died")


class BrokenSink(FakeAudioSink):
    async def play(self, utterance_id, pcm, fmt):
        raise OSError("no device")


@pytest.mark.parametrize("caps", [{}, NATIVE])
def test_a_dead_session_tells_the_client_and_closes(caps):
    c = client()
    c.app.state.voice_runtime = FakeVoiceRuntime(vad=BrokenVAD())
    hello = {**json.loads(HELLO), "mode": "handsfree", "capabilities": caps}
    with c.websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(json.dumps(hello))
        assert ws.receive_json()["type"] == "ready"
        for _ in range(3):
            ws.send_bytes(PCM)
        e = ws.receive_json()
        assert e["type"] == "error" and e["code"] == "voice_error" and e["retryable"] is True
        assert close_code(ws) == 1011


class GoneSocket:
    """The client left before `ready` could be sent."""

    def __init__(self, app):
        self.app = app

    async def send_text(self, _text):
        raise WebSocketDisconnect(1006)

    async def close(self, code=1000):
        return None


@pytest.mark.anyio
async def test_a_client_gone_before_ready_leaves_nothing_running(monkeypatch):
    made, detached, released = [], [], []

    class Runtime(FakeVoiceRuntime):
        async def make_session(self, *a, **kw):
            made.append(await super().make_session(*a, **kw))
            return made[-1]

    monkeypatch.setattr(vws, "attach_voice_client", lambda *a: lambda: detached.append("announcer"))
    monkeypatch.setattr(vws, "attach_approval", lambda *a: lambda: detached.append("approval"))
    app = client().app
    app.state.voice_runtime = Runtime()
    ws = GoneSocket(app)

    async def emit(obj):
        await ws.send_text(json.dumps(obj))

    before = asyncio.all_tasks()
    hold = SimpleNamespace(release=lambda: released.append(True))
    hello = {**json.loads(HELLO), "capabilities": NATIVE}
    await asyncio.wait_for(vws._serve(ws, emit, hold, hello, "c1", "ptt", True), 5)
    assert made[0].stopped and detached == ["announcer", "approval"] and released
    assert asyncio.all_tasks() <= before


@pytest.mark.anyio
async def test_a_sink_that_fails_ends_the_utterance_and_the_turn():
    s, _, events = make(FakeAssistantService())
    await asyncio.wait_for(s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), BrokenSink(), "c"), 5)
    t = types(events)
    assert t.count("tts_begin") == t.count("tts_cancel") == 1 and "tts_end" not in t
    assert s._turn_task.exception() is None and s.conversation.state != "speaking"


@pytest.mark.anyio
async def test_a_recogniser_that_never_returns_ends_the_turn_aloud(monkeypatch):
    monkeypatch.setattr(vs, "STT_MAX_S", 0.05)
    free = threading.Event()

    class HungSTT(FakeSTT):
        def transcribe(self, audio, **kw):
            free.wait(10)
            return super().transcribe(audio, **kw)

    a = FakeAssistantService()
    s, sink, events = make(a, stt=HungSTT(["hello"]))
    try:
        await asyncio.wait_for(s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c"), 5)
    finally:
        free.set()
    assert not s.busy and a.calls == []
    assert "error" in types(events) and any(c[0] == "play" for c in sink.calls)


@pytest.mark.anyio
async def test_a_synthesis_that_never_returns_ends_the_turn(monkeypatch):
    monkeypatch.setattr(vs, "TTS_MAX_S", 0.05)
    monkeypatch.setattr(vs, "_PHRASE_CACHE", {})
    free = threading.Event()

    class HungTTS(FakeTTS):
        def synthesize(self, sentence, **kw):
            free.wait(10)
            return super().synthesize(sentence, **kw)

    s, sink, events = make(FakeAssistantService())
    s.tts = HungTTS()
    try:
        await asyncio.wait_for(s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c"), 5)
    finally:
        free.set()
    assert not s.busy
    assert any(getattr(e, "code", "") == "tts_failed" for e in events)


@pytest.mark.anyio
async def test_an_approval_question_with_a_missing_part_cannot_be_answered_by_voice(tmp_path):
    _h, mgr, _rec, _a, s = approval.build(tmp_path, lambda: "", NATIVE)
    events = []

    async def emit(obj):
        events.append(obj)

    class SecondPartFails(FakeTTS):
        reading = False

        def synthesize(self, sentence, **kw):
            if (
                mgr.active is not None and sentence not in vs.CACHED_PHRASES
            ):  # the read-back: its first part is said, the next one fails
                if self.reading:
                    raise RuntimeError("synthesis died")
                self.reading = True
            return super().synthesize(sentence, **kw)

    s._emit_cb = emit
    s.tts = SecondPartFails()

    async def tail():
        await wait_for(lambda: "tts_cancel" in types(events))

    await asyncio.wait_for(
        s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up], tail), FakeAudioSink(), "c"), 5
    )
    assert "tts_end" not in types(
        events
    )  # so the client never reports it as played, and no answer window opens
    assert mgr.active is None or mgr.active.window_open is None


@pytest.mark.anyio
async def test_a_repeated_hello_keeps_the_held_button_and_the_words():
    a = FakeAssistantService()
    s, sink, _ = make(a)

    async def hello():
        cmd = {"type": "hello", "mode": "ptt", "capabilities": {**NATIVE, "headphones": True}}
        assert await vws._command(s, cmd)

    await s.run(Script([s.ptt_down, *[FRAME] * 5, hello, *[FRAME] * 5, s.ptt_up]), sink, "c")
    assert len(a.calls) == 1 and s.client_caps["headphones"] is True


@pytest.mark.anyio
async def test_a_hello_that_gives_the_microphone_up_or_changes_the_mode_still_drops_the_words():
    for cmd in (
        {"mode": "handsfree", "capabilities": {**NATIVE, "dictating": True}},
        {"mode": "ptt", "capabilities": NATIVE},
    ):
        s, _, _ = make(FakeAssistantService(), settings=VoiceSettings(mode="handsfree"))
        s._begin_speech_from_preroll()
        s._append(FRAME)
        assert await vws._command(s, {"type": "hello", **cmd})
        assert not s._in_speech and s._utt == [] and s.mode == cmd["mode"]


class HungAfter(FakeTTS):
    """Synthesises until `hang` is set, then never returns (until `free` is set)."""

    def __init__(self, hang):
        super().__init__()
        self.hang, self.free = hang, threading.Event()

    def synthesize(self, sentence, **kw):
        if self.hang:
            self.free.wait(10)
        return super().synthesize(sentence, **kw)


def spy_synth(s):
    asked, synth = [], s._synth

    async def spy(sentence):
        asked.append(sentence)
        return await synth(sentence)

    s._synth = spy
    return asked


def tts_errors(events):
    return [e for e in events if getattr(e, "code", "") == "tts_failed"]


@pytest.mark.anyio
async def test_a_hung_synthesiser_is_waited_for_once_not_once_per_sentence(monkeypatch):
    monkeypatch.setattr(vs, "TTS_MAX_S", 0.05)
    monkeypatch.setattr(vs, "_PHRASE_CACHE", {})
    parts = ["The first part is here. ", "The second part follows. ", "The third part ends it. "]

    def script(tid, _text):
        said = [TextDelta(turn_id=tid, text=p) for p in parts]
        return [TurnStarted(turn_id=tid), *said, TurnDone(turn_id=tid, message_id=1)]

    s, sink, events = make(FakeAssistantService(script))
    s.tts = HungAfter(True)
    asked = spy_synth(s)
    try:
        await asyncio.wait_for(s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c"), 5)
    finally:
        s.tts.free.set()
    assert len([a for a in asked if "part" in a]) == 1 and len(tts_errors(events)) == 1
    t = types(events)
    assert t.count("tts_cancel") == 1 and "tts_end" not in t and not s.busy
    assert "".join(e.text for e in events if getattr(e, "type", "") == "text_delta") == "".join(parts)


@pytest.mark.anyio
async def test_a_hung_synthesiser_is_waited_for_once_in_a_slow_answer_too(monkeypatch):
    monkeypatch.setattr(vs, "TTS_MAX_S", 0.3)
    monkeypatch.setattr(vs, "_PHRASE_CACHE", {})
    a = SlowAssistant(delay=0.3)
    s, sink, events = make(a, stt=FakeSTT([ASK]))
    s.tts = HungAfter(False)
    asked = spy_synth(s)
    before = []

    async def ack_said():
        await wait_for(lambda: s._slow.active and not s.busy)
        s.tts.hang = True
        before.extend(asked)

    async def finished():
        await wait_for(lambda: not s._slow.active)

    try:
        steps = [s.ptt_down, *[FRAME] * 10, s.ptt_up, ack_said, finished]
        await asyncio.wait_for(s.run(Script(steps), sink, "c"), 8)
    finally:
        s.tts.free.set()
    assert a.answered and len(tts_errors(events)) == 1
    answer = [x for x in asked[len(before) :] if x.startswith(("Start with", "Then write", "More on"))]
    assert len(answer) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("recovers", [True, False])
async def test_a_hung_synthesiser_is_asked_once_more_for_the_helplines(monkeypatch, recovers):
    """Audit finding 11: a hang dropped the spoken helplines with the rest of the utterance."""
    monkeypatch.setattr(vs, "TTS_MAX_S", 0.1)
    monkeypatch.setattr(vs, "_PHRASE_CACHE", {})
    free = threading.Event()
    asked = []

    class Hangs(FakeTTS):
        def synthesize(self, sentence, **kw):
            asked.append(sentence)
            if len(asked) == 1 or not recovers:
                free.wait(10)
            return super().synthesize(sentence, **kw)

    s, sink, events = make(FakeAssistantService(lambda tid, _t: []), stt=FakeSTT([""]))
    s.tts = Hangs()
    lines = safe_sentences("Are you safe?")

    async def talk():
        q = asyncio.Queue()
        for x in (*lines, None):
            q.put_nowait(x)
        s._sink, s._limiter_tts, s._active_utt = sink, anyio.CapacityLimiter(1), 7
        await s._speak(7, q)

    try:
        await asyncio.wait_for(talk(), 5)
    finally:
        free.set()
    if recovers:
        assert asked[0] == asked[1] and len(asked) == 3  # the first line again, then the helpline sentence
        assert "tts_end" in types(events) and tts_errors(events) == []
    else:
        assert len(asked) == 2 and "tts_cancel" in types(events) and len(tts_errors(events)) == 1


@pytest.mark.anyio
async def test_a_crisis_card_after_a_hung_sentence_is_still_said(monkeypatch):
    """The hang ended the speech of the whole turn, so a card that came after the first sentence was silent."""
    monkeypatch.setattr(vs, "TTS_MAX_S", 0.1)
    monkeypatch.setattr(vs, "_PHRASE_CACHE", {})
    free = threading.Event()

    class HangsOnText(FakeTTS):
        def synthesize(self, sentence, **kw):
            if "ordinary" in sentence:
                free.wait(10)
            return super().synthesize(sentence, **kw)

    s, sink, events = make(FakeAssistantService(lambda tid, _t: []), stt=FakeSTT([""]))
    s.tts = HangsOnText()
    q = asyncio.Queue()
    for x in ("An ordinary answer.", "More of it.", *safe_sentences("Are you safe?"), None):
        q.put_nowait(x)
    s._sink, s._limiter_tts, s._active_utt, s._next_utt = sink, anyio.CapacityLimiter(1), 7, 8
    try:
        await asyncio.wait_for(s._speak(7, q), 5)
    finally:
        free.set()
    t = types(events)
    assert t.count("tts_cancel") == t.count("tts_begin") == t.count("tts_end") == 1
    assert len(tts_errors(events)) == 1 and [c[1] for c in sink.calls if c[0] == "play"] == [8, 8]


@pytest.mark.anyio
async def test_a_late_card_after_a_hung_sentence_is_still_said_in_a_slow_answer(monkeypatch):
    monkeypatch.setattr(vs, "TTS_MAX_S", 0.1)
    monkeypatch.setattr(vs, "_PHRASE_CACHE", {})
    free = threading.Event()

    class HangsOnText(FakeTTS):
        def synthesize(self, sentence, **kw):
            if "ordinary" in sentence:
                free.wait(10)
            return super().synthesize(sentence, **kw)

    s, sink, events = make(FakeAssistantService(lambda tid, _t: []), stt=FakeSTT([""]))
    s.tts = HangsOnText()
    s._sink, s._limiter_tts = sink, anyio.CapacityLimiter(1)
    job = SimpleNamespace(cancelled=False, hushed=False, utt=None, said=[])
    lines = ["An ordinary answer.", "More of it.", *safe_sentences("Are you safe?")]
    try:
        await asyncio.wait_for(s._slow._say(job, lines, wait=False), 5)
    finally:
        free.set()
    assert len([c for c in sink.calls if c[0] == "play"]) == 2 and "tts_end" in types(events)
