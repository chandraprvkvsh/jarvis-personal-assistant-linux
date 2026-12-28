"""In the native daemon: barge-in stops our speech within 300 ms (headphones), speakers keep the half-duplex
guard, the follow-up window keeps the acoustic wake gate open, conversation earcons, the dictation capability and the
conversation key in the status file. No microphone, no speaker: fake sounddevice, scripted windows."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np

from personal_assistant.voice.native import earcons
from personal_assistant.voice.native.frames import SAMPLE_RATE, WINDOW
from personal_assistant.voice.native.status_file import voice_status, write_status

from .test_daemon import make, win

WIN_S = WINDOW / SAMPLE_RATE  # 32 ms


def _effects(d: Any) -> list[int]:
    return [a.shape[0] for u, a in d.sink.buffer._q if u is None]


def test_barge_in_stops_speech_within_300_ms_on_headphones(tmp_path: Path) -> None:
    async def go() -> tuple[float | None, int, list[dict[str, Any]]]:
        d, ws, clock, _ = make(tmp_path, headphones="yes", barge_in=True)
        await d._on_event({"type": "tts_begin", "utterance_id": 7, "sample_rate": 24000})
        d.sink.buffer.write(7, np.ones(24000 * 3, dtype=np.float32) * 0.1)  # 3 s of answer queued
        t_voice = clock.t
        stopped_at = None
        for _ in range(20):
            clock.t += WIN_S
            await d.on_window(win(True))
            if stopped_at is None and d.sink.buffer.pending() == 0:
                stopped_at = clock.t
        return (None if stopped_at is None else stopped_at - t_voice), d.sink.buffer.pending(), ws.json

    took, left, sent = asyncio.run(go())
    assert took is not None and took <= 0.300, took
    assert left == 0 and {"type": "barge_in"} in sent


def test_speakers_never_barge_in(tmp_path: Path) -> None:
    async def go() -> tuple[int, list[dict[str, Any]]]:
        d, ws, clock, _ = make(tmp_path, headphones="no", barge_in=True)
        await d._on_event({"type": "tts_begin", "utterance_id": 7, "sample_rate": 24000})
        d.sink.buffer.write(7, np.ones(24000, dtype=np.float32) * 0.1)
        for _ in range(20):
            clock.t += WIN_S
            await d.on_window(win(True))
        return d.sink.buffer.pending(), ws.json

    left, sent = asyncio.run(go())
    assert left > 0 and {"type": "barge_in"} not in sent  # half-duplex: the mic is shut while we speak


class Acoustic:
    """An acoustic wake gate that never fires: only the follow-up window can let a segment through."""

    def feed(self, w: np.ndarray) -> bool:
        return False


def test_followup_window_bypasses_the_acoustic_gate_then_closes(tmp_path: Path) -> None:
    async def go() -> tuple[int, int, int]:
        d, ws, clock, _ = make(tmp_path, headphones="yes", acoustic=Acoustic())
        d.sink.buffer.last_audio_t = -1e9
        clock.t += 100
        await d._on_event({"type": "conversation", "state": "followup", "followup_s": 6.0})
        for _ in range(3):
            await d.on_window(win(False))
        for _ in range(10):
            await d.on_window(win(True))
        in_window = len(ws.audio)
        for _ in range(30):
            await d.on_window(win(False))
        await d._on_event({"type": "conversation", "state": "ended"})
        n0 = len(ws.audio)
        for _ in range(10):
            await d.on_window(win(True))
        return in_window, n0, len(ws.audio)

    in_window, before, after = asyncio.run(go())
    assert in_window > 0  # a reply in the window reaches the server without the wake word
    assert after == before  # after the session ended: held back until the wake model fires


def test_conversation_earcons_and_quiet_hours(tmp_path: Path) -> None:
    async def go() -> tuple[list[int], list[int]]:
        d, _, _, _ = make(tmp_path, headphones="yes")
        d.sink._stream = object()  # the speaker "works"
        d.cues.quiet = lambda: False  # type: ignore[method-assign]
        await d._on_event({"type": "conversation", "state": "followup", "followup_s": 6})
        await d._on_event({"type": "approval_required", "action": {}})
        await d._on_event({"type": "conversation", "state": "ended"})
        got = _effects(d)
        d.sink.buffer.clear()
        d.cues.quiet = lambda: True  # type: ignore[method-assign]
        await d._on_event({"type": "conversation", "state": "followup", "followup_s": 6})
        return got, _effects(d)

    got, quiet = asyncio.run(go())
    assert got == [
        earcons.followup_open().shape[0],
        earcons.approval_needed().shape[0],
        earcons.listen_stop().shape[0],
    ]
    assert quiet == []


def test_dictation_is_declared_to_the_server(tmp_path: Path) -> None:
    async def go() -> list[dict[str, Any]]:
        d, ws, _, _ = make(tmp_path)
        d._caps_sent = d.capabilities()
        await d._set_yield(["vocalinux"])
        await d._set_yield([])
        return [m for m in ws.json if m.get("type") == "hello"]

    hellos = asyncio.run(go())
    assert any(h["capabilities"]["dictating"] is True for h in hellos)
    assert hellos[-1]["capabilities"]["dictating"] is False


def test_status_carries_the_conversation_state(tmp_path: Path) -> None:
    async def go() -> dict[str, Any]:
        d, _, _, _ = make(tmp_path)
        await d._on_event({"type": "conversation", "state": "followup", "followup_s": 6})
        return d.status()

    st = asyncio.run(go())
    assert st["conversation"] == "followup" and st["followup_open"] is True
    p = tmp_path / "rt" / "voice-status.json"
    write_status({"state": "listening", "since": 1, "muted": False, "mode": "hands_free", "headphones": True,
                  "conversation": "followup"}, p, now=100.0)  # fmt: skip
    got = voice_status(p, now=lambda: 101.0)
    assert got is not None and got["conversation"] == "followup"
