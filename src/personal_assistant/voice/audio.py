"""Small audio helpers: PCM16 <-> float32 and a band-limited FFT resampler (numpy only)."""

from __future__ import annotations

import numpy as np


def pcm16_to_float(data: bytes) -> np.ndarray:
    if len(data) % 2:
        data = data[:-1]
    out: np.ndarray = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    return out


def float_to_pcm16(x: np.ndarray) -> bytes:
    return bytes((np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """FFT resampling (band-limited; fine for speech). Returns float32."""
    if src == dst or x.size == 0:
        return x.astype(np.float32)
    n = x.size
    m = int(round(n * dst / src))
    spec = np.fft.rfft(x.astype(np.float64))
    k = m // 2 + 1
    spec = spec[:k] if k <= spec.size else np.concatenate([spec, np.zeros(k - spec.size, dtype=spec.dtype)])
    y: np.ndarray = (np.fft.irfft(spec, m) * (m / n)).astype(np.float32)
    return y
