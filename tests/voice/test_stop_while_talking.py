""" "stop" while Jarvis talks. The words (voice/stop_words.py), the session and the socket."""

from __future__ import annotations

import asyncio
import json

import anyio
import numpy as np
import pytest

from personal_assistant.contracts.fakes import FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.conversation.settings import ConversationSettings
from personal_assistant.voice.runtime import FakeVoiceRuntime
from personal_assistant.voice.session import VoiceSessionImpl
from personal_assistant.voice.stop_words import heard_stop, is_stop

from .test_ws import HELLO, ORIGIN, URL, client, close_code

anyio_test = pytest.mark.anyio


@pytest.mark.parametrize(
    "text",
    ["Stop.", "stop", "Stop! Stop!", "Stop talking.", "Jarvis, stop.", "Hey Jarvis, stop talking.", "Jarvis stop talking please",
     "Okay, stop.", "Stop it, Jarvis.", "Be quiet.", "That's enough.", "Bas karo", "Chup", "Ruko", "Stop now.", "No, stop.",
     "And stop here.", "Stop speaking."],
)  # fmt: skip
def test_stop_phrases(text):
    assert is_stop(text) and heard_stop(text, "You have twelve open tasks.")


@pytest.mark.parametrize(
    "text",
    ["Stop the timer.", "Remind me to stop at the bank.", "Don't stop.", "Never stop.", "The bus stop is near", "When does it stop?",
     "Stop the music and call mom", "I can't stop working", "keep going", "", None, "start talking", "stop " * 60,
     "Yes.", "Approve it.", "confirm"],
)  # fmt: skip
def test_other_words_do_not_stop(text):
    assert not heard_stop(text, "You have twelve open tasks.")


def test_its_own_voice_never_stops_it():
    saying = "Say skip to move on, or stop to finish."
    assert not heard_stop("Stop.", saying)  # its own word, come back through the microphone
    assert not heard_stop("or stop to finish", saying)
    assert heard_stop("Jarvis, stop.", saying) and heard_stop("Stop talking.", saying)


def test_its_own_words_around_the_stop_are_left_out():
    assert heard_stop(
        "the accountant call stop", "The oldest one is the accountant call, which has been waiting."
    )
    assert not heard_stop("stop the car", "The oldest one is the accountant call.")


class Slow:
    """An assistant whose turn never ends by itself."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def run_turn(self, conversation_id, text, **kw):
        self.texts.append(text)
        await asyncio.sleep(3600)
        yield None


def session(heard: str, mode: str = "handsfree"):
    seen: list[dict[str, object]] = []

    async def emit(o):
        seen.append(o if isinstance(o, dict) else o.model_dump())

    s = VoiceSessionImpl(
        vad=FakeVAD([0.0]), stt=FakeSTT([heard]), tts=FakeTTS(), assistant=Slow(),  # type: ignore[arg-type]
        settings=VoiceSettings(mode=mode), emit=emit, conversation=ConversationSettings(),
    )  # fmt: skip
    s._sink = FakeAudioSink()
    s._limiter_stt, s._limiter_tts = anyio.CapacityLimiter(1), anyio.CapacityLimiter(1)
    return s, seen


@anyio_test
@pytest.mark.parametrize("mode", ["handsfree", "ptt"])
async def test_stop_cuts_the_turn_and_leaves_it_ready(mode):
    s, seen = session("Stop talking.", mode)
    s._turn_task = asyncio.create_task(asyncio.sleep(3600))
    s.echo.note("You have twelve open tasks.")
    assert await s.check_stop(np.zeros(8000, np.float32)) is True
    assert not s.busy and {"type": "stop_heard"} in seen
    assert s.assistant.texts == []  # the words never reach the assistant
    assert s.conversation.window.is_open(s._clock() + 0.1) is (
        mode == "handsfree"
    )  # next words need no wake phrase


@anyio_test
async def test_other_talk_changes_nothing():
    s, seen = session("Did you see my keys?")
    s._turn_task = asyncio.create_task(asyncio.sleep(3600))
    assert await s.check_stop(np.zeros(8000, np.float32)) is False
    assert s.busy and seen == [] and s.assistant.texts == []
    s._turn_task.cancel()


@anyio_test
async def test_a_spoken_stop_approves_and_rejects_nothing_and_leaves_the_kill_switch():
    class Approval:
        def __getattr__(self, name):
            raise AssertionError(f"approval.{name} touched")

    s, _ = session("Stop.")
    s.approval = Approval()
    assert await s.check_stop(np.zeros(8000, np.float32)) is True


@anyio_test
async def test_stop_listening_also_pauses():
    s, _ = session("Stop listening.")
    paused = []

    async def hook():
        paused.append(True)

    s.pause_hook = hook
    assert await s.check_stop(np.zeros(8000, np.float32)) is True and paused == [True]


class ClipStt(FakeSTT):
    def __init__(self) -> None:
        super().__init__(["x"])
        self.sizes: list[int] = []

    def transcribe(self, audio, **kw):
        self.sizes.append(len(audio))
        return Transcript(text="Stop.", duration_s=1.0, engine="fake")


def test_the_clip_travels_beside_the_requests():
    c = client()
    stt = ClipStt()
    c.app.state.voice_runtime = FakeVoiceRuntime(stt=stt)
    with c.websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(HELLO)
        while ws.receive_json()["type"] != "ready":
            pass
        ws.send_text(json.dumps({"type": "stop_check", "seq": 3, "samples": 3000}))
        ws.send_bytes(b"\0" * 4096)
        ws.send_bytes(b"\0" * 1904)
        got = []
        while not got or got[-1]["type"] != "stop_checked":
            got.append(ws.receive_json())
        assert got[-1] == {"type": "stop_checked", "seq": 3, "stop": True} and stt.sizes == [3000]
        ws.send_text(json.dumps({"type": "stop_check", "seq": 4, "samples": 10**9}))
        assert close_code(ws) == 1008
