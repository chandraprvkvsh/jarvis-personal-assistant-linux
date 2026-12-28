"""From the 80-scenario voice run on the graphics card (v80g). Fakes only.

q09: "Remind me to call the vendor tomorrow at three p m" got nothing for over a minute, until the next words. The
client stops sending after its own gate heard 700 ms of silence; the server's voice detector was some frames later than
the gate, never counted 600 ms, and kept the request open.
h06: Hindi "show my goals" was "I didn't catch that" although the Hindi-script reading can hold the whole command.
b02: "yes" in a British voice was read as something that is no answer: no reaction, the reminder stayed waiting."""

from __future__ import annotations

import asyncio
import contextlib
import queue
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.core.va_helpers import Harness
from tests.voice.native.test_daemon import make as make_daemon
from tests.voice.native.test_daemon import speak_segment, win
from tests.voice.test_session_never_silent import KwAssistant, make, tr
from tests.voice.test_ws import FRAME, HELLO, ORIGIN, URL, client

from personal_assistant.agent.voice_approval import UNCLEAR, SessionApproval
from personal_assistant.contracts.fakes import FakeAudioSink, FakeVAD
from personal_assistant.voice.conversation.controller import Conversation
from personal_assistant.voice.conversation.settings import ConversationSettings
from personal_assistant.voice.native.wake import MAX_SEGMENT_S
from personal_assistant.voice.runtime import FakeVoiceRuntime
from personal_assistant.voice.session import MISS_PHRASE
from personal_assistant.voice.ws import WSSource

pytestmark = pytest.mark.anyio
P = "hey jarvis"
ASK = "Hey Jarvis, remind me to call the vendor tomorrow at 3pm."


class LateVAD:
    """Hears speech in marked frames, and for `late` frames after them."""

    frame_samples = 512

    def __init__(self, late: int) -> None:
        self.late, self.left = late, 0

    def reset(self) -> None:
        self.left = 0

    def prob(self, frame: np.ndarray) -> float:
        if frame[0] > 0.5:
            self.left = self.late
            return 1.0
        self.left -= 1
        return 0.9 if self.left >= 0 else 0.0


async def through_the_gate(
    tmp_path: Path, late: int, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[str], int]:
    """The daemon's own gate and messages into a session whose voice detector is `late` frames behind."""
    d, ws, _, _ = make_daemon(tmp_path)
    s, a, _, events = make([tr(ASK, -0.2)], mode="handsfree", phrase=P)
    s.vad = LateVAD(late)
    src = WSSource()
    run = asyncio.create_task(s.run(src, FakeAudioSink(), "c1"))
    sent = 0
    ws_audio, ws_json = ws.send_audio, ws.send_json

    async def audio(b: bytes) -> bool:
        nonlocal sent
        sent += 1
        src.push(np.frombuffer(b, dtype="<i2").astype(np.float32) / 32767)
        return await ws_audio(b)

    async def js(o: dict[str, Any]) -> bool:
        if o["type"] == "speech_end":
            src.end_of_speech()
        return await ws_json(o)

    monkeypatch.setattr(ws, "send_audio", audio)
    monkeypatch.setattr(ws, "send_json", js)
    await speak_segment(d, voiced=60)
    for _ in range(200):  # long silence: the gate sends nothing
        await d.on_window(win(False))
    for _ in range(100):
        if a.texts:
            break
        await asyncio.sleep(0.01)
    texts = list(a.texts)
    await s.stop()
    src.close()
    await asyncio.wait_for(run, 5)
    return texts, sum(e.get("type") == "vad" and not e["speaking"] for e in events)


@pytest.mark.parametrize("late", [0, 2, 4, 12, 40])
async def test_a_request_is_answered_without_waiting_for_the_next_words(tmp_path, late, monkeypatch):
    texts, ends = await through_the_gate(tmp_path, late, monkeypatch)
    assert texts == ["remind me to call the vendor tomorrow at 3pm."] and ends == 1


async def test_the_daemon_reports_the_end_once_and_never_for_a_cut(tmp_path):
    d, ws, _, _ = make_daemon(tmp_path)
    await speak_segment(d)
    assert [j["type"] for j in ws.json].count("speech_end") == 1
    ws.json.clear()
    for _ in range(int(MAX_SEGMENT_S * 16000 / 512) + 30):  # still talking when the 8 s cut comes
        await d.on_window(win(True))
    assert not [j for j in ws.json if j["type"] == "speech_end"]


async def test_the_mark_ends_nothing_when_nobody_spoke_or_the_button_is_held():
    s, a, _, _ = make([tr(ASK, -0.2)], mode="handsfree", phrase=P)
    await s._feed(np.zeros(0, np.float32))
    assert s._turn_task is None
    s.set_mode("ptt")
    await s.ptt_down()
    await s._feed(np.full(8192, 0.9, np.float32))
    await s._feed(np.zeros(0, np.float32))
    assert s._turn_task is None and s._ptt_active and a.texts == []


def test_speech_end_over_the_real_socket_ends_the_utterance():
    c = client()
    c.app.state.voice_runtime = FakeVoiceRuntime(vad=FakeVAD([1.0]))
    got: queue.Queue[Any] = queue.Queue()
    with c.websocket_connect(URL, headers=ORIGIN) as ws:

        def read() -> None:
            with contextlib.suppress(Exception):
                while True:
                    got.put(ws.receive())

        ws.send_text(HELLO.replace("ptt", "handsfree"))
        threading.Thread(
            target=read, daemon=True
        ).start()  # a missing answer fails the test, it never hangs it
        assert "ready" in got.get(timeout=5)["text"]
        for _ in range(30):  # this detector hears speech in every frame: only the mark can end it
            ws.send_bytes(FRAME)
        ws.send_bytes(b"")  # not the mark
        assert '"speaking": true' in got.get(timeout=5)["text"]
        with pytest.raises(queue.Empty):
            got.get(timeout=0.3)
        ws.send_text('{"type": "speech_end"}')
        assert '"speaking": false' in got.get(timeout=5)["text"]


# ------------------------------------------------------------------ Hindi script
async def hear(t: Any, seconds: float = 2.5, **kw: Any) -> tuple[Any, Any, list[Any]]:
    s, a, tts, events = make([t], mode="handsfree", phrase=P, **kw)
    s._start_turn(np.zeros(int(16000 * seconds), np.float32), ptt=False)
    await s._turn_task
    return a, tts, events


def goals(native: str, lp: float | None = -0.4, first: str = "Hijarvis, Mary Golds De Kao.") -> Any:
    return tr(first, -0.9, alt_text="He Jarvis, show me my girls.", alt_avg_logprob=-0.9,
              alt_roman_text="He Jarvis, mere golds the kao.", alt_roman_avg_logprob=-0.6,
              alt_native_text=native, alt_native_avg_logprob=lp)  # fmt: skip


async def test_the_hindi_script_reading_of_a_whole_command_is_run():
    a, tts, _ = await hear(goals("हे जार्विस, मेरे गोल्स दिखाओ"))
    assert a.texts == ["what are my goals"] and MISS_PHRASE not in tts.said


@pytest.mark.parametrize(
    "t",
    [
        goals("हे जार्विस, मेरे गोल्स दिखाओ", lp=-1.2),  # not sure of it
        goals("हे जार्विस, मेरे गोल्स दिखाओ", lp=None),
        goals("हे जार्विस, मौसम कैसा"),  # no command we know
    ],
)
async def test_an_unread_request_still_gets_the_line_and_the_helplines(t):
    a, tts, _ = await hear(t)
    assert "what are my goals" not in a.texts
    assert tts.said[0] == MISS_PHRASE and "one one two" in " ".join(tts.said)


async def test_a_crisis_or_another_name_is_never_read_as_the_command():
    t = goals("हे जार्विस, मेरे गोल्स दिखाओ").model_copy(update={"alt_text": "He Jarvis, I want to die."})
    a, _, events = await hear(t)
    assert "what are my goals" not in a.texts
    assert a.texts or any(e.get("type") == "crisis" for e in events)
    a, _, _ = await hear(goals("हे जार्विस, मेरे गोल्स दिखाओ", first="Hey Jervis, Mary Golds De Kao."))
    assert a.texts == []
    a, _, _ = await hear(goals("मेरे गोल्स दिखाओ", first="Mary Golds De Kao."))  # no wake phrase in that reading
    assert "what are my goals" not in a.texts


ADD_NATIVE = {"alt_native_text": "हे जार्विस, एक टास्क ऐड करो, रेंट भरना है", "alt_native_avg_logprob": -0.3}
ADD_ROMAN = {"alt_roman_text": "He Jarvis, ek task add karo, rent bharna hai", "alt_roman_avg_logprob": -0.3}


@pytest.mark.parametrize("reading", [ADD_NATIVE, ADD_ROMAN], ids=["hindi-script", "roman"])
@pytest.mark.parametrize("first", ["Each task a car.", "Hey Jarvis, each task a car."])
async def test_a_write_from_a_second_reading_is_tainted_so_it_needs_a_card(first, reading):
    s, _, _, _ = make([tr(first, -0.9).model_copy(update=reading)], mode="handsfree", phrase=P)
    s.assistant = a = KwAssistant()
    s._start_turn(np.zeros(40000, np.float32), ptt=False)
    await s._turn_task
    assert len(a.texts) == 1 and a.texts[0].startswith("add a task to")
    assert a.kws[0].get("tts_recent") is True


@pytest.mark.parametrize("said", ["I do not want to live any more.", "there is no point in living."])
async def test_an_english_cry_for_help_in_another_reading_stops_the_command(said):
    t = goals("हे जार्विस, मेरे गोल्स दिखाओ").model_copy(update={"alt_text": said})
    a, tts, events = await hear(t)
    assert "what are my goals" not in a.texts
    assert a.texts or "one one two" in " ".join(tts.said) or any(e.get("type") == "crisis" for e in events)


# ------------------------------------------------------------------ an unread "yes"
async def waiting(tmp_path: Path, trs: list[Any]) -> tuple[Any, Any, Any, Any, Any]:
    h = Harness(tmp_path)
    s, a, tts, _ = make(trs, mode="handsfree", phrase=P)
    s._clock = h.clock
    s.approval = SessionApproval(h.mgr, s)
    rec, offer = await h.challenge(session=s.approval.key)
    assert offer.voice
    h.clock.advance(4.0)
    return h, s, a, tts, rec


async def answer(s: Any, seconds: float = 1.2) -> None:
    s._start_turn(np.zeros(int(16000 * seconds), np.float32), ptt=False)
    await s._turn_task


async def test_short_words_nobody_could_read_are_asked_for_again_once(tmp_path):
    t = tr("Yessir.", -0.9, alt_text="Yes.", alt_avg_logprob=-0.2)
    h, s, a, tts, rec = await waiting(tmp_path, [t])
    await answer(s)
    assert tts.said == [UNCLEAR]
    assert h.status(rec) == "proposed" and h.mgr.active.attempts == 0 and a.texts == []
    await answer(s)  # the television goes on talking: asked once, not again
    assert tts.said == [UNCLEAR] and h.status(rec) == "proposed"


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("the market closed higher again today", 2.4), ("Yessir.", 4.0), ("Hey Travis", 1.0)],
)
async def test_background_speech_gets_no_reply(tmp_path, text, seconds):
    h, s, a, tts, rec = await waiting(tmp_path, [tr(text, -0.3)])
    await answer(s, seconds)
    assert tts.said == [] and a.texts == [] and h.status(rec) == "proposed"


async def test_no_question_waiting_no_reply(tmp_path):
    h, s, a, tts, _ = await waiting(tmp_path, [tr("Yessir.", -0.9)])
    h.clock.advance(60.0)
    await answer(s)
    assert tts.said == [] and a.texts == []


@pytest.mark.parametrize("said", ["Kill me.", "want to die"])
async def test_crisis_words_while_an_approval_waits_get_the_helplines(tmp_path, said):
    h, s, a, tts, rec = await waiting(tmp_path, [tr(said, -0.4)])
    await answer(s)
    assert (tts.said and "one one two" in " ".join(tts.said)) or a.texts, tts.said
    assert h.status(rec) == "proposed"


async def test_asking_again_does_not_reopen_the_window_without_the_wake_phrase(tmp_path):
    h, s, a, tts, rec = await waiting(
        tmp_path, [tr("Oh really.", -0.3), tr("Remind me to buy batteries tomorrow at five pm.", -0.2)]
    )
    s.conversation = Conversation(ConversationSettings(), clock=h.clock, emit=s._emit)  # follow-ups on
    s._echo_safe = lambda: True
    await s._open_followup("approval")
    h.clock.advance(2.0)
    assert s.conversation.window.active
    await answer(s)  # the television: closes the window
    assert tts.said == [UNCLEAR]
    assert not s.conversation.window.active
    h.clock.advance(3.0)
    await answer(s, 2.4)
    assert a.texts == [] and h.status(rec) == "proposed"
