# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""Pausing Jarvis releases the microphone (the stream is closed, not just ignored), makes it silent, survives a
settings reload, and resuming opens the microphone again. No device: fake sources count opens and closes."""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path

import numpy as np

from personal_assistant.voice.native.source import FakeSource

from .test_daemon import make, win


class Mic(FakeSource):
    live = 0  # streams open right now

    def start(self) -> None:
        self.open = True
        Mic.live += 1

    def close(self) -> None:
        if getattr(self, "open", False):
            self.open = False
            Mic.live -= 1
        super().close()


async def _until(cond, n=200):
    for _ in range(n):
        if cond():
            return True
        await asyncio.sleep(0.01)
    return False


def _run(tmp_path: Path, body, **kw):
    async def go():
        Mic.live = 0
        opened: list[Mic] = []

        def factory(dev):
            opened.append(Mic())
            return opened[-1]

        d, ws, clock, said = make(tmp_path, **kw)
        d._source_factory = factory
        sup = asyncio.create_task(d._mic_supervisor())
        try:
            return await body(d, ws, clock, said, opened)
        finally:
            sup.cancel()
            await asyncio.gather(sup, return_exceptions=True)

    return asyncio.run(go())


def test_mute_closes_the_stream_and_unmute_opens_a_new_one(tmp_path: Path) -> None:
    async def body(d, ws, clock, said, opened):
        assert await _until(lambda: Mic.live == 1)
        assert d.status()["mic_open"] is True
        r = await d._control("mute", "on")
        assert r["muted"] is True
        assert Mic.live == 0 and d.status()["mic_open"] is False
        await asyncio.sleep(0.05)
        assert Mic.live == 0, "the supervisor must not reopen the microphone while paused"
        assert d.status()["state"] == "muted" and d.phase()[0] == "muted"
        assert d.status()["mic_ok"] is True, "a released microphone is not a broken one"
        await d._control("mute", "off")
        assert await _until(lambda: Mic.live == 1)
        assert len(opened) == 2 and d.status()["mic_open"] is True

    _run(tmp_path, body)


def test_starting_paused_never_opens_the_microphone(tmp_path: Path) -> None:
    async def body(d, ws, clock, said, opened):
        return None

    async def go():
        d, _ws, _c, _s = make(tmp_path)
        d.muted = True
        opened = []
        d._source_factory = lambda dev: opened.append(1) or Mic()
        sup = asyncio.create_task(d._mic_supervisor())
        await asyncio.sleep(0.05)
        sup.cancel()
        await asyncio.gather(sup, return_exceptions=True)
        assert opened == []

    asyncio.run(go())


def test_a_settings_reload_does_not_resume_by_itself(tmp_path: Path) -> None:
    async def body(d, ws, clock, said, opened):
        assert await _until(lambda: Mic.live == 1)
        await d._control("mute", "on")
        d.apply_settings({"headphones": "yes"})  # any `pa voice set ...`
        assert d.muted and Mic.live == 0
        d.apply_settings({"enabled": False})
        assert d.muted and Mic.live == 0
        d.apply_settings({"enabled": True})
        assert not d.muted and await _until(lambda: Mic.live == 1)

    _run(tmp_path, body)


def test_paused_is_silent(tmp_path: Path) -> None:
    async def body(d, ws, clock, said, opened):
        assert await _until(lambda: Mic.live == 1)
        await d._on_event({"type": "tts_begin", "utterance_id": 7})
        pcm = struct.pack("<II", 7, 0) + np.ones(4800, dtype=np.int16).tobytes()
        d._on_audio(pcm)
        assert d.sink.buffer.pending() > 0
        await d._control("mute", "on")
        assert d.sink.buffer.pending() == 0, "what was being said stops"
        assert {"type": "stop"} in ws.json, "the server stops the turn too"
        d._on_audio(pcm)
        assert d.sink.buffer.pending() == 0, "nothing new is played while paused"
        d._say("noisy room")
        assert said == [], "daemon lines go to a notification, never to the speaker"
        assert d._can_sound() is False
        assert d.capabilities()["dictating"] is True, "the announcer must not pick a paused client"

    _run(tmp_path, body)


def test_push_to_talk_is_refused_while_paused(tmp_path: Path) -> None:
    async def body(d, ws, clock, said, opened):
        await _until(lambda: Mic.live == 1)
        await d.ptt("down")
        await d._control("mute", "on")
        assert d.ptt_active is False
        r = await d.ptt("toggle")
        assert r["ok"] is False and "paused" in r["error"].lower()
        assert Mic.live == 0

    _run(tmp_path, body, mode="ptt")


def test_frames_after_pause_go_nowhere(tmp_path: Path) -> None:
    async def body(d, ws, clock, said, opened):
        await _until(lambda: Mic.live == 1)
        await d._control("mute", "on")
        n = len(ws.audio)
        await d.on_window(win(True))
        assert len(ws.audio) == n

    _run(tmp_path, body)
