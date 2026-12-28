"""Items 3, 4, 5: spoken errors (rate-limited), the listening-state machine with optional soft cues, and barge-in on
headphones (speakers keep the half-duplex gate). Synthetic windows only; no device is opened."""

from __future__ import annotations

import asyncio
import datetime as dt
import struct
from pathlib import Path
from typing import Any

import numpy as np

from personal_assistant.voice.native import earcons
from personal_assistant.voice.native.spoken_errors import (
    GLOBAL_S,
    LOCAL_UTT,
    PER_KIND_S,
    ErrorAnnouncer,
    mic_error_kind,
)
from personal_assistant.voice.native.state import CueSettings, PhaseTracker, in_quiet_hours, parse_quiet_hours

from .helpers import Clock, Notifier, make_daemon, speak_segment, win


def tts_frame(utt: int, n: int = 2400) -> bytes:
    pcm = (np.sin(np.arange(n) / 5.0) * 8000).astype("<i2").tobytes()
    return struct.pack("<II", utt, 0) + pcm


# ---------------------------------------------------------------------------- item 3: spoken errors


def _announcer(
    clock: Clock, quiet: bool = False, render: Any = None
) -> tuple[ErrorAnnouncer, list[str], Notifier]:
    played: list[str] = []
    n = Notifier()
    a = ErrorAnnouncer(
        notifier=n,
        play_speech=lambda pcm: played.append("speech"),
        play_effect=lambda pcm: played.append("tone"),
        render=render or (lambda text: np.ones(100, dtype=np.float32)),
        clock=clock,
        quiet=lambda: quiet,
    )
    return a, played, n


def test_error_is_spoken_once_then_rate_limited() -> None:
    c = Clock()
    a, played, n = _announcer(c)
    assert a.report("mic_missing") == "spoken"
    assert a.report("mic_missing") == "limited"
    c.t += GLOBAL_S + 1
    assert a.report("link_down") == "spoken"
    c.t += 5
    assert a.report("model_down") == "notified"  # within the global minute: notification only, no sound
    c.t += PER_KIND_S
    assert a.report("mic_missing") == "spoken"
    assert played == ["speech", "speech", "speech"] and len(n.calls) == 4


def test_tone_when_no_speech_engine_and_for_tts_failure() -> None:
    c = Clock()
    a, played, _ = _announcer(c, render=lambda text: None)
    assert a.report("link_down") == "tone"
    c.t += GLOBAL_S + 1
    b, played2, _ = _announcer(c)
    assert b.report("tts_failed") == "tone"  # never try to speak about broken speech
    assert played == ["tone"] and played2 == ["tone"]


def test_quiet_hours_skip_the_sound_but_still_notify() -> None:
    a, played, n = _announcer(Clock(), quiet=True)
    assert a.report("mic_missing") == "notified" and played == [] and n.calls


def test_mic_busy_is_told_apart_from_missing() -> None:
    assert mic_error_kind("PortAudioError: Device unavailable [PaErrorCode -9985]") == "mic_busy"
    assert mic_error_kind("DeviceMissing: input device 'USB' not found (unplugged?)") == "mic_missing"


def test_daemon_speaks_when_the_mic_stays_missing(tmp_path: Path) -> None:
    """The daemon's mic supervisor: after 10 s without a mic it notifies AND speaks one line through its own sink."""

    class Broken:
        error = "boom"

        def start(self) -> None:
            raise RuntimeError("Device unavailable [PaErrorCode -9985]")

        def close(self) -> None: ...

    async def go() -> tuple[list[tuple[str, str]], int]:
        clock = Clock()
        slept: list[float] = []

        async def sleep(s: float) -> None:
            slept.append(s)
            clock.t += s
            if len(slept) > 6:
                raise asyncio.CancelledError

        d, ws, _, said = make_daemon(tmp_path, clock=clock, sleep=sleep, source_factory=lambda dev: Broken())
        d.errors.render = lambda text: np.ones(240, dtype=np.float32)
        d.sink._stream = object()  # the speaker works
        try:
            await d._mic_supervisor()
        except asyncio.CancelledError:
            pass
        return d.errors.log, d.sink.buffer.pending_for(LOCAL_UTT)

    log, pending = asyncio.run(go())
    assert log == [("mic_busy", "spoken")]
    assert pending == 240  # played through the daemon's sink as a gated utterance


def test_daemon_announces_link_down_and_tts_failure(tmp_path: Path) -> None:
    async def go() -> list[tuple[str, str]]:
        d, ws, clock, said = make_daemon(tmp_path)
        d.sink._stream = object()
        d.errors.render = lambda text: np.ones(10, dtype=np.float32)
        await d._on_event({"type": "error", "code": "tts_failed", "message": "Speech synthesis failed."})
        await d._on_event({"type": "error", "code": "unreachable", "message": "x"})
        return d.errors.log

    log = asyncio.run(go())
    assert log[0] == ("tts_failed", "tone")
    assert (
        log[1][0] == "model_down"
    )  # the server speaks its own line; the daemon notifies (sound rate-limited)


# ---------------------------------------------------------------------------- item 4: state machine + cues


def test_phase_machine_walks_through_a_turn(tmp_path: Path) -> None:
    async def go() -> list[str]:
        d, ws, clock, said = make_daemon(tmp_path)
        d._source_ok = True
        seen = [d.status()["phase"]]
        await d._on_event({"type": "transcript", "text": "what time is it", "final": True})
        seen.append(d.status()["phase"])
        await d._on_event({"type": "tts_begin", "utterance_id": 3})
        d._on_audio(tts_frame(3))
        seen.append(d.status()["phase"])
        await d._on_event({"type": "tts_end", "utterance_id": 3})
        d.sink.buffer.clear()
        clock.t += 1
        seen.append(d.status()["phase"])
        await d._control("mute", "on")
        seen.append(d.status()["phase"])
        await d._control("mute", "off")
        await d._on_event({"type": "error", "code": "wake_paused", "message": "x"})
        seen.append(d.status()["phase"])
        d.ws.connected = False
        seen.append(d.status()["phase"])
        return seen

    assert asyncio.run(go()) == [
        "listening", "thinking", "speaking", "listening", "muted", "paused-by-budget", "error",
    ]  # fmt: skip


def test_thinking_times_out(tmp_path: Path) -> None:
    async def go() -> str:
        d, ws, clock, said = make_daemon(tmp_path)
        d._source_ok = True
        await d._on_event({"type": "transcript", "text": "x", "final": True})
        clock.t += 61
        return str(d.status()["phase"])

    assert asyncio.run(go()) == "listening"


def test_cues_are_off_by_default_and_silent_in_quiet_hours() -> None:
    played: list[int] = []
    noon = dt.datetime(2026, 12, 22, 12, 0)
    night = dt.datetime(2026, 12, 22, 23, 30)
    t = PhaseTracker(lambda pcm: played.append(len(pcm)), local_now=lambda: noon)
    t.update("listening")
    t.update("thinking")
    assert played == []  # default off
    t2 = PhaseTracker(lambda pcm: played.append(len(pcm)), CueSettings(mode="soft"), local_now=lambda: noon)
    t2.update("listening")
    t2.update("thinking")
    assert played == [len(earcons.wake_ack())]
    t3 = PhaseTracker(lambda pcm: played.append(len(pcm)), CueSettings(mode="soft"), local_now=lambda: night)
    t3.update("listening")
    t3.update("thinking")
    assert len(played) == 1  # quiet hours: no tone


def test_quiet_hours_parsing() -> None:
    w = parse_quiet_hours("22:00-07:00")
    assert w == (1320, 420)
    assert in_quiet_hours(w, dt.datetime(2026, 1, 1, 23, 0)) and in_quiet_hours(
        w, dt.datetime(2026, 1, 1, 6, 59)
    )
    assert not in_quiet_hours(w, dt.datetime(2026, 1, 1, 7, 0))
    assert parse_quiet_hours("off") is None
    for bad in ("7-9", "25:00-01:00", "10:00-10:00"):
        try:
            parse_quiet_hours(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_daemon_plays_cue_on_phase_change_when_enabled(tmp_path: Path) -> None:
    async def go() -> int:
        d, ws, clock, said = make_daemon(tmp_path)
        d.cues = PhaseTracker(d.sink.effect, CueSettings(mode="soft", quiet_hours=None))
        d._source_ok = True
        d.tick_phase()
        await d._on_event({"type": "transcript", "text": "x", "final": True})
        d.tick_phase()
        return len(d.sink.buffer._q)

    assert asyncio.run(go()) == 1


# ---------------------------------------------------------------------------- item 5: barge-in


async def _overlap(d: Any, clock: Clock) -> None:
    """The assistant is mid-answer (utterance 7 queued in the sink) when the user starts talking over it."""
    await d._on_event({"type": "tts_begin", "utterance_id": 7})
    for _ in range(20):
        d._on_audio(tts_frame(7))
    for _ in range(12):  # ~380 ms of the user's voice overlapping the playback
        await d.on_window(win(True))
        clock.t += 0.032


def test_headphones_barge_in_cancels_speech_and_the_turn(tmp_path: Path) -> None:
    async def go() -> tuple[list[str], int, int]:
        d, ws, clock, said = make_daemon(tmp_path, headphones="yes", barge_in=True)
        await _overlap(d, clock)
        return [j["type"] for j in ws.json], d.sink.buffer.pending(), len(ws.audio)

    types, pending, sent = asyncio.run(go())
    assert (
        types.count("barge_in") == 1
    )  # the server cancels TTS and the pending model call (session.barge_in)
    assert pending == 0  # local playback stopped at once, without waiting for the server
    assert sent > 0  # the interruption itself is forwarded so the server hears the new request


def test_headphones_short_blip_does_not_barge(tmp_path: Path) -> None:
    async def go() -> list[str]:
        d, ws, clock, said = make_daemon(tmp_path, headphones="yes", barge_in=True)
        await d._on_event({"type": "tts_begin", "utterance_id": 7})
        d._on_audio(tts_frame(7))
        for _ in range(4):  # 128 ms: a cough, a click
            await d.on_window(win(True))
        for _ in range(30):
            await d.on_window(win(False))
        return [j["type"] for j in ws.json]

    assert "barge_in" not in asyncio.run(go())


def test_speakers_keep_the_half_duplex_gate(tmp_path: Path) -> None:
    async def go() -> tuple[list[str], int, int]:
        d, ws, clock, said = make_daemon(tmp_path, headphones="no", barge_in=True)
        await _overlap(d, clock)
        return [j["type"] for j in ws.json], d.sink.buffer.pending(), len(ws.audio)

    types, pending, sent = asyncio.run(go())
    assert "barge_in" not in types and sent == 0 and pending > 0


def test_barge_in_off_by_default_on_headphones(tmp_path: Path) -> None:
    async def go() -> list[str]:
        d, ws, clock, said = make_daemon(tmp_path, headphones="yes")
        await _overlap(d, clock)
        return [j["type"] for j in ws.json]

    assert "barge_in" not in asyncio.run(go())
    _ = speak_segment
