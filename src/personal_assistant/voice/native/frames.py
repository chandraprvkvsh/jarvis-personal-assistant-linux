"""Re-framing of arbitrary capture blocks into fixed windows, and PCM helpers."""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 512  # Silero window at 16 kHz (32 ms)
OUT_RATE = 24000


class Reframer:
    """Collects blocks (any size, e.g. 20 ms = 320 samples) and yields exact `size`-sample float32 windows."""

    def __init__(self, size: int = WINDOW) -> None:
        self.size = size
        self._buf = np.zeros(0, dtype=np.float32)

    def push(self, block: np.ndarray) -> list[np.ndarray]:
        x = block.reshape(-1)
        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, x.astype(np.float32, copy=False)])
        n = self._buf.shape[0] // self.size
        out = [self._buf[i * self.size : (i + 1) * self.size] for i in range(n)]
        self._buf = self._buf[n * self.size :]
        return out

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)


def to_pcm16(x: np.ndarray) -> bytes:
    return bytes((np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
