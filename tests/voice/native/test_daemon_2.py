"""States that waited for a server message that never came, repeated notices, silent drops, one bad event."""

from __future__ import annotations

import asyncio
import json
import logging
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from personal_assistant.voice.native.daemon import (
    PTT_IDLE_TIMEOUT_S,
    RESTORE_MODE_TIMEOUT_S,
    RESTORE_NO_SPEECH_S,
    TTS_STALL_S,
    VoiceDaemon,
)
from personal_assistant.voice.native.sink import NativeSink
from personal_assistant.voice.native.source import NativeSource
from personal_assistant.voice.native.wsclient import WsClient

from .fakes import FakeSD, FakeStream
from .test_daemon import FakeWS, make, win
from .test_recovery import _spin, _spin_t

BEGIN = {"type": "tts_begin", "utterance_id": 1, "sample_rate": 24000}
ERROR = {"type": "error", "code": "voice_error", "message": "x"}


def modes(ws: FakeWS) -> list[Any]:
    return [j["mode"] for j in ws.json if j["type"] == "hello"]


def frame(utt: int = 1, n: int = 480) -> bytes:
    return struct.pack("<II", utt, 0) + np.ones(n, dtype="<i2").tobytes()


# ---------------------------------------------------------------- push to talk gives hands-free back
def test_ptt_without_speech_gives_handsfree_back(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, clock, _ = make(tmp_path)
        await d.ptt("down")
        clock.t += PTT_IDLE_TIMEOUT_S + 0.1
        await d.on_window(win(False))
        assert not d.ptt_active
        await d._recover()
        assert modes(ws) == ["ptt"]
        clock.t += RESTORE_NO_SPEECH_S
        await d._recover()
        await d._recover()
        assert modes(ws) == ["ptt", "handsfree"]

    asyncio.run(go())


def test_restore_waits_for_the_button_and_for_speech_to_end(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, clock, _ = make(tmp_path)
        await d.ptt("down")
        await d.on_window(win(True))
        await d.on_window(win(True))
        d._ptt_heard = True
        clock.t += RESTORE_MODE_TIMEOUT_S + 30  # a long dictation
        await d._recover()
        await d._on_event({"type": "turn_done"})  # of the turn this press cut off
        assert modes(ws) == ["ptt"]
        await d.ptt("up")
        clock.t += RESTORE_MODE_TIMEOUT_S - 1
        await d._recover()
        assert modes(ws) == ["ptt"]
        await d._on_event(BEGIN)
        clock.t += 2
        await d._recover()
        assert modes(ws) == ["ptt"] and d.mic_blocked()
        await d._on_event({"type": "tts_end", "utterance_id": 1})
        await d._recover()
        assert modes(ws) == ["ptt", "handsfree"]

    asyncio.run(go())


def test_restore_waits_while_paused(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, clock, _ = make(tmp_path)
        await d.ptt("down")
        d.muted = True
        clock.t += RESTORE_MODE_TIMEOUT_S + 1
        await d._recover()
        await d._on_event({"type": "turn_done"})
        assert modes(ws) == ["ptt"]
        d.muted = False
        await d._recover()
        assert modes(ws) == ["ptt", "handsfree"]

    asyncio.run(go())


def test_yield_that_ends_during_a_press_does_not_leave_ptt_mode(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, _, _ = make(tmp_path)
        await d._set_yield(["other"])
        await d.ptt("down")
        await d._set_yield([])
        await d.ptt("up")
        await d._on_event({"type": "turn_done"})
        assert modes(ws)[-1] == "handsfree"

    asyncio.run(go())


def test_restore_does_not_override_a_yield(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, _, _ = make(tmp_path)
        await d.ptt("down")
        await d._set_yield(["other"])
        await d.ptt("up")
        await d._on_event({"type": "turn_done"})
        assert "handsfree" not in modes(ws)
        await d._set_yield([])
        assert modes(ws)[-1] == "handsfree"

    asyncio.run(go())


# ---------------------------------------------------------------- an error in mid-speech
def test_error_without_tts_end_unblocks_the_mic_only_after_the_stall(tmp_path: Path) -> None:
    async def go() -> None:
        d, _, clock, _ = make(tmp_path)
        await d._on_event(BEGIN)
        await d._on_event(ERROR)
        await d._recover()
        assert d.mic_blocked()  # an error does not mean the speech is over
        clock.t += TTS_STALL_S - 0.1
        await d._recover()
        assert d.mic_blocked()
        clock.t += 0.2
        await d._recover()
        assert not d.mic_blocked()

    asyncio.run(go())


def test_mic_stays_blocked_while_audio_is_queued_or_no_error_came(tmp_path: Path) -> None:
    async def go() -> None:
        d, _, clock, _ = make(tmp_path)
        await d._on_event(BEGIN)
        clock.t += 10 * TTS_STALL_S
        await d._recover()
        assert d.mic_blocked()  # slow synthesis, no error
        await d._on_event(ERROR)
        d._on_audio(frame())
        clock.t += 10 * TTS_STALL_S
        await d._recover()
        assert d.mic_blocked()  # still something to say
        d.sink.buffer.read(480)
        await d._recover()
        assert d.mic_blocked()  # the stall counts from the last sound

    asyncio.run(go())


def test_late_audio_after_the_stall_blocks_the_mic_again(tmp_path: Path) -> None:
    async def go() -> None:
        d, _, clock, _ = make(tmp_path)
        await d._on_event(BEGIN)
        await d._on_event(ERROR)
        clock.t += TTS_STALL_S
        await d._recover()
        assert not d.mic_blocked()
        d._on_audio(frame())
        d.sink.buffer.read(480)
        clock.t += 2  # a gap between two sentences
        assert d.mic_blocked()
        await d._on_event({"type": "tts_end", "utterance_id": 1})
        assert not d.mic_blocked()

    asyncio.run(go())


# ---------------------------------------------------------------- speaker
async def _watch_sink(d: VoiceDaemon, clock: Any, until: Any, wait: Any = _spin) -> bool:
    async def sleep(s: float) -> None:
        clock.t += s
        await asyncio.sleep(0)

    d._sleep = sleep
    task = asyncio.create_task(d._sink_watch())
    ok = bool(await wait(until))
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return ok


def test_dead_speaker_is_reopened_in_mid_speech(tmp_path: Path) -> None:
    async def go() -> bool:
        d, _, clock, _ = make(tmp_path)
        d.sink_start()
        await d._on_event(BEGIN)
        d.sink.error = "output stream stopped"
        return await _watch_sink(d, clock, lambda: d.sink.ok)

    assert asyncio.run(go())


@pytest.mark.parametrize("detected", [False, None])
def test_unplugged_headphones_keep_the_mic_closed_when_speech_restarts(
    tmp_path: Path, detected: bool | None
) -> None:
    """The headphones went away in mid-speech: the queued speech restarts on the loudspeaker, so the mic is shut by then."""

    async def go() -> None:
        answers: list[bool | None] = [True]
        d, _, clock, _ = make(tmp_path, headphones="auto", detect_headphones=lambda: answers[-1])
        await d._redetect()
        d.sink_start()
        await d._on_event(BEGIN)
        d._on_audio(frame())
        assert d.headphones and not d.mic_blocked()
        answers.append(detected)
        d.sink.error = "output stream stopped"
        blocked_at_start: list[bool] = []
        start = d.sink.start

        def spy() -> None:
            blocked_at_start.append(d.mic_blocked())
            start()

        d.sink.start = spy  # type: ignore[method-assign]
        assert await _watch_sink(d, clock, lambda: d.sink.ok, _spin_t)  # the detection runs in a thread
        assert blocked_at_start == [True]
        assert d.mic_blocked()

    asyncio.run(go())


def test_headphones_still_there_after_a_reopen_are_detected_again(tmp_path: Path) -> None:
    async def go() -> None:
        d, _, clock, _ = make(tmp_path, headphones="auto", detect_headphones=lambda: True)
        await d._redetect()
        d.sink_start()
        d.sink.error = "output stream stopped"
        assert await _watch_sink(d, clock, lambda: d.sink.ok and d.headphones, _spin_t)

    asyncio.run(go())


class DeadSD(FakeSD):
    """The stream opens but does not start until `broken` is cleared."""

    broken = True

    def OutputStream(self, **kw: Any) -> FakeStream:  # noqa: N802
        s = super().OutputStream(**kw)
        if self.broken:

            def start() -> None:
                raise OSError("no such device")

            s.start = start  # type: ignore[method-assign]
        return s


def test_speaker_outage_is_notified_once_per_outage(tmp_path: Path) -> None:
    async def go() -> None:
        d, _, clock, _ = make(tmp_path)
        sd = DeadSD()
        d.sink = NativeSink(sd=sd)
        d.sink_start()
        assert not d.sink.ok and sd.outputs[0].closed  # a stream that did not start is not a working speaker
        assert await _watch_sink(d, clock, lambda: len(sd.outputs) >= 5)
        assert len(d.notifier.calls) == 1
        sd.broken = False
        assert await _watch_sink(d, clock, lambda: d.sink.ok)
        assert len(d.notifier.calls) == 1
        sd.broken = True
        d.sink.error = "output stream stopped"
        assert await _watch_sink(d, clock, lambda: len(d.notifier.calls) == 2)

    asyncio.run(go())


# ---------------------------------------------------------------- microphone queue
def test_dropped_audio_is_counted_and_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    async def go() -> int:
        src = NativeSource(sd=FakeSD())
        for _ in range(src._q.maxsize + 7):
            src._put(np.zeros(320, dtype=np.float32))
        return src.dropped

    with caplog.at_level(logging.WARNING, logger="pa.voice"):
        assert asyncio.run(go()) == 7
    assert sum("dropped" in r.getMessage() for r in caplog.records) == 1


def test_end_mark_survives_a_full_queue() -> None:
    async def go() -> None:
        src = NativeSource(sd=FakeSD())
        src.fail("gone")
        for _ in range(src._q.maxsize + 3):
            src._put(np.zeros(320, dtype=np.float32))

        async def drain() -> None:
            async for _ in src.frames():
                pass

        await asyncio.wait_for(drain(), 5)

    asyncio.run(go())


# ---------------------------------------------------------------- link
class ScriptedSocket:
    def __init__(self, msgs: list[str | bytes]) -> None:
        self.msgs = msgs

    async def __aenter__(self) -> ScriptedSocket:
        return self

    async def __aexit__(self, *a: Any) -> None: ...

    async def send(self, data: Any) -> None: ...

    async def __aiter__(self) -> Any:
        for m in self.msgs:
            yield m


def test_one_bad_event_or_frame_keeps_the_link() -> None:
    seen: list[Any] = []

    async def on_event(ev: dict[str, Any]) -> None:
        if ev["type"] == "bad":
            raise ValueError("boom")
        seen.append(ev["type"])

    def on_audio(data: bytes) -> None:
        if data == b"bad":
            raise ValueError("odd length")
        seen.append(data)

    msgs: list[str | bytes] = [
        json.dumps({"type": "ready"}),
        json.dumps({"type": "bad"}),
        b"bad",
        b"good",
        json.dumps({"type": "turn_done"}),
    ]

    async def go() -> None:
        c = WsClient(
            base_url="http://127.0.0.1:1",
            token_provider=lambda: "t",
            hello=dict,
            on_event=on_event,
            on_audio=on_audio,
            connect=lambda *a, **k: ScriptedSocket(msgs),
        )
        c._cookie = "c"
        await c._session()

    asyncio.run(go())
    assert seen == ["ready", b"good", "turn_done"]
