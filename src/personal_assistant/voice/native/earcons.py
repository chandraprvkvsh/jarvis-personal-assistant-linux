"""Short generated tones (no audio files). 24 kHz float32, played through the sink."""

from __future__ import annotations

import numpy as np

from personal_assistant.voice.native.frames import OUT_RATE


def _tone(freqs: list[float], ms: int = 70, gain: float = 0.18) -> np.ndarray:
    parts = []
    for f in freqs:
        n = OUT_RATE * ms // 1000
        t = np.arange(n) / OUT_RATE
        env = np.minimum(1.0, np.minimum(t, t[::-1] + 1 / OUT_RATE) / 0.008)  # 8 ms fades, no clicks
        parts.append((np.sin(2 * np.pi * f * t) * env * gain).astype(np.float32))
    return np.concatenate(parts)


def listen_start() -> np.ndarray:
    return _tone([660.0, 880.0])


def listen_stop() -> np.ndarray:
    return _tone([880.0, 587.0])


def muted() -> np.ndarray:
    return _tone([440.0, 330.0])


# Soft cues (state.PhaseTracker, off by default) and the error tone (spoken_errors, when no speech engine works).
def wake_ack() -> np.ndarray:
    return _tone([990.0], ms=60, gain=0.08)


def paused() -> np.ndarray:
    return _tone([523.0, 392.0], ms=90, gain=0.08)


def resumed() -> np.ndarray:
    return _tone([392.0, 523.0], ms=90, gain=0.08)


def error_tone() -> np.ndarray:
    """Three low falling notes: distinct from every other cue, so it is recognisable without words."""
    return _tone([440.0, 370.0, 294.0], ms=120, gain=0.12)


# Conversation earcons: soft and short; distinct from the push-to-talk tones.
def followup_open() -> np.ndarray:
    """Rising soft tick: the mic is open for a reply without the wake phrase."""
    return _tone([740.0, 988.0], ms=45, gain=0.06)


def approval_needed() -> np.ndarray:
    """Two even mid notes: an approval is waiting (its read-back follows)."""
    return _tone([698.0, 698.0], ms=80, gain=0.09)
