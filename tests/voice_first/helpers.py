"""Shared fakes for the voice-first tests: no microphone, no speaker, no network."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np

from personal_assistant.voice.native.daemon import VoiceDaemon
from personal_assistant.voice.native.frames import WINDOW
from personal_assistant.voice.native.gate import LocalGate
from personal_assistant.voice.native.sink import NativeSink
from personal_assistant.voice.native.source import FakeSource
from personal_assistant.voice.native.state import CueSettings, PhaseTracker
from personal_assistant.voice.native.wake import WakeBudget


class FakeStream:
    def __init__(self, **kw: Any) -> None:
        self.kw = kw

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


class FakeSD:
    def OutputStream(self, **kw: Any) -> FakeStream:  # noqa: N802
        return FakeStream(**kw)

    def InputStream(self, **kw: Any) -> FakeStream:  # noqa: N802
        return FakeStream(**kw)


class ScriptVAD:
    """Speech when the first sample of the window is above 0.5."""

    def reset(self) -> None: ...

    def prob(self, frame: np.ndarray) -> float:
        return 1.0 if frame[0] > 0.5 else 0.0


def win(speech: bool, marker: float = 0.0) -> np.ndarray:
    w = np.zeros(WINDOW, dtype=np.float32)
    if speech:
        w[0] = 0.9
    w[1] = marker  # lets a fake wake model tell windows apart
    return w


class FakeWS:
    def __init__(self, **kw: Any) -> None:
        self.kw = kw
        self.connected = True
        self.json: list[dict[str, Any]] = []
        self.audio: list[bytes] = []

    async def send_json(self, o: dict[str, Any]) -> bool:
        self.json.append(o)
        return True

    async def send_audio(self, b: bytes) -> bool:
        self.audio.append(b)
        return True

    async def run(self) -> None:
        await asyncio.sleep(3600)

    async def stop(self) -> None: ...


class Notifier:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def notify(self, title: str, body: str, *, urgency: str = "normal") -> bool:
        self.calls.append((title, body))
        return True


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_daemon(
    tmp_path: Path, mode: str = "handsfree", headphones: str = "no", **kw: Any
) -> tuple[VoiceDaemon, FakeWS, Clock, list[str]]:
    clock = kw.pop("clock", None) or Clock()
    said: list[str] = kw.pop("said", None) if "said" in kw else []
    sink = NativeSink(sd=FakeSD())
    sink.buffer._clock = clock
    d = VoiceDaemon(
        mode="handsfree" if mode == "handsfree" else "ptt",
        gate=LocalGate(ScriptVAD(), max_segment_s=8.0 if mode == "handsfree" else None),
        sink=sink,
        source_factory=kw.pop("source_factory", lambda dev: FakeSource()),
        ws_factory=lambda **k: FakeWS(**k),
        notifier=kw.pop("notifier", None) or Notifier(),
        headphones=headphones,
        speak=kw.pop("speak", said.append),
        control_path=tmp_path / "pa" / "v.sock",
        budget=kw.pop("budget", None) or WakeBudget(clock=clock),
        clock=clock,
        cues=kw.pop("cues", None) or PhaseTracker(sink.effect, CueSettings(quiet_hours=None), clock=clock),
        **kw,
    )
    return d, d.ws, clock, said


async def speak_segment(d: VoiceDaemon, voiced: int = 20, marker: float = 0.0) -> None:
    for _ in range(3):
        await d.on_window(win(False))
    for _ in range(voiced):
        await d.on_window(win(True, marker))
    for _ in range(30):
        await d.on_window(win(False))
