"""Steady room noise (a laptop fan, an air conditioner) taken out of one utterance before it is recognised.

on the user's USB microphone the room itself was at -28.5 dBFS, most of it a fan between 300 Hz and 2 kHz,
and speech was only 4 to 6 dB louder. The recogniser then writes confident nonsense. Measured on 38 recorded requests
(small.en): 13 right as they were, 21 with this filter and the command words in the vocabulary prompt.

A Wiener filter (decision-directed) with the noise read from the quietest fifth of the utterance itself, so nothing has to
be learned or stored between requests. Gains never go below `FLOOR`: a deeper cut leaves artefacts that read worse. Speech
that is already clear (`CLEAR_DB` or more over the noise) is returned untouched, the same array.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
CLEAR_DB = 15.0
FLOOR = 0.2
QUIET_SHARE = 0.2
BIAS = 1.3  # the quietest fifth lies a little under the mean of the noise
_N, _HOP = 512, 128
_FRAME = 512
_MIN_S = 0.4
_WINDOW = np.sqrt(np.hanning(_N + 1)[:-1])


def speech_over_noise_db(audio: np.ndarray) -> float | None:
    """How far the loud parts stand above the quiet parts; None when the clip is too short or is digital silence.
    Speech with no pause in it reads lower than it is, which only errs towards asking."""
    n = audio.shape[0] // _FRAME
    if audio.shape[0] < _MIN_S * SAMPLE_RATE:
        return None
    power = (audio[: n * _FRAME].astype(np.float64).reshape(n, _FRAME) ** 2).mean(axis=1)
    loud, low = float(np.quantile(power, 0.9)), float(np.quantile(power, 0.15))
    if loud < 1e-10:
        return None
    return float(10 * np.log10(max(loud - low, loud * 1e-3) / max(low, 1e-10)))


def quieten(audio: np.ndarray) -> np.ndarray:
    """The utterance with its steady noise turned down; the input itself when it is clear, too short, or not finite."""
    db = speech_over_noise_db(audio)
    if db is None or not np.isfinite(db) or db >= CLEAR_DB:
        return audio
    x = np.concatenate([np.zeros(_N), audio.astype(np.float64), np.zeros(2 * _N)])
    frames = (x.shape[0] - _N) // _HOP + 1
    spec = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, _N)[::_HOP] * _WINDOW, axis=1)
    power = np.abs(spec) ** 2
    pad = _N // _HOP
    inner = power[pad : frames - 2 * pad] if frames > 4 * pad else power  # not the zeros added at both ends
    cs = np.cumsum(np.vstack([np.zeros(inner.shape[1]), inner]), axis=0)
    smooth = (cs[8:] - cs[:-8]) / 8 if inner.shape[0] >= 8 else inner
    noise = np.quantile(smooth, QUIET_SHARE, axis=0) * BIAS + 1e-12
    before = np.zeros(spec.shape[1])
    for i in range(frames):
        ratio = 0.96 * before / noise + 0.04 * np.maximum(power[i] / noise - 1, 0)
        gain = np.maximum(ratio / (1 + ratio), FLOOR)
        spec[i] *= gain
        before = power[i] * gain**2
    out = np.zeros(x.shape[0])
    for i, f in enumerate(np.fft.irfft(spec, _N, axis=1) * _WINDOW):
        out[i * _HOP : i * _HOP + _N] += f
    y = out[_N : _N + audio.shape[0]] * (_HOP / (_N / 2))
    return np.asarray(y, dtype=np.float32)
