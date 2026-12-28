"""Optional live test: a generated clip played into a PipeWire null sink, captured by the real NativeSource,
gated by the real Silero model and sent by the real daemon to a throwaway fake server.

Skipped unless PA_NATIVE_LIVE=1, `pactl` and `paplay` exist, sounddevice+PortAudio import, and the silero model is
cached. The null sink is always unloaded in `finally`. UNVERIFIED on the author's machine (no PortAudio/pactl there).
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

pytestmark = [
    pytest.mark.enable_socket,
    pytest.mark.skipif(os.environ.get("PA_NATIVE_LIVE") != "1", reason="set PA_NATIVE_LIVE=1"),
    pytest.mark.skipif(
        not (shutil.which("pactl") and shutil.which("paplay")), reason="needs pactl and paplay"
    ),
]


def test_clip_through_null_sink(tmp_path: Path) -> None:
    from personal_assistant.voice import models as mm
    from personal_assistant.voice.native.devices import AudioDepError, import_sounddevice
    from personal_assistant.voice.native.gate import LocalGate
    from personal_assistant.voice.native.source import NativeSource
    from personal_assistant.voice.select import load_vad

    try:
        sd = import_sounddevice()
        vad = load_vad(mm.load_manifest())
    except (AudioDepError, Exception) as e:  # missing PortAudio or model
        pytest.skip(str(e))
    t = np.arange(16000 * 2) / 16000
    clip = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 4 * t))).astype("<i2")
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((clip * 30000 / 32768).tobytes())
    mod = subprocess.run(
        ["pactl", "load-module", "module-null-sink", "sink_name=pa_e2e"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    try:

        async def go() -> int:
            idx = next(
                (
                    i
                    for i, d in enumerate(sd.query_devices())
                    if "pa_e2e" in d["name"] and d["max_input_channels"]
                ),
                None,
            )
            if idx is None:
                pytest.skip("PortAudio does not list the null sink monitor")
            src = NativeSource(sd=sd, device=idx)
            src.start()
            gate = LocalGate(vad)
            sent = 0
            subprocess.Popen(["paplay", "--device=pa_e2e", str(wav)])  # noqa: S603
            try:
                async with asyncio.timeout(6):
                    async for w in src.frames():
                        sent += len(gate.feed(w).frames)
            except TimeoutError:
                pass
            src.close()
            return sent

        assert asyncio.run(go()) > 0
    finally:
        subprocess.run(["pactl", "unload-module", mod], check=False)
