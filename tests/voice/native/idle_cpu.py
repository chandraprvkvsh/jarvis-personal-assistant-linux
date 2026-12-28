"""Measure the idle CPU of the native voice gate (real Silero, 1 thread) over real-time silence.

Usage: PYTHONPATH=src thermal-run -- python tests/voice/native/idle_cpu.py [seconds]
Not a test (not collected). Reads this process's /proc/self/stat utime+stime before and after.
Prints CPU seconds / wall seconds as a percentage of one core. Excludes the PortAudio callback itself.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time

import numpy as np

from personal_assistant.voice import models as mm
from personal_assistant.voice.native.frames import Reframer
from personal_assistant.voice.native.gate import LocalGate
from personal_assistant.voice.select import load_vad


def cpu_seconds() -> float:
    f = open("/proc/self/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")  # utime + stime


async def main(seconds: float) -> None:
    gate = LocalGate(load_vad(mm.load_manifest()))
    rf = Reframer()
    rng = np.random.default_rng(0)
    sent = 0
    c0, t0 = cpu_seconds(), time.monotonic()
    nxt = t0
    while time.monotonic() - t0 < seconds:
        nxt += 0.02
        block = (rng.standard_normal(320) * 0.001).astype(np.float32)  # room noise, 20 ms
        for w in rf.push(block):
            sent += len(gate.feed(w).frames)
        await asyncio.sleep(max(0.0, nxt - time.monotonic()))
    cpu, wall = cpu_seconds() - c0, time.monotonic() - t0
    print(
        f"wall {wall:.1f}s cpu {cpu:.2f}s -> {100 * cpu / wall:.1f}% of one core; frames sent in silence: {sent}"
    )


if __name__ == "__main__":
    asyncio.run(main(float(sys.argv[1]) if len(sys.argv) > 1 else 120.0))
