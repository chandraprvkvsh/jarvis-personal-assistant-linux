"""Prosody helpers: sentence pauses, output gain, and the optional Kokoro voice mix for slight warmth.

No fake emotions: warmth is only a small blend of two allowed female voices, and pacing is short silences between
sentences (Kokoro trims each synthesised sentence, so back-to-back sentences otherwise run together).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from personal_assistant.voice.speak.voices import FEMALE_VOICES

_MIX = re.compile(
    r"^([a-z]{2}_[a-z]+)\*(0(?:\.\d+)?|1(?:\.0+)?)(?:\+([a-z]{2}_[a-z]+)\*(0(?:\.\d+)?|1(?:\.0+)?))?$"
)


def pause(sample_rate: int, ms: int) -> np.ndarray:
    return np.zeros(max(0, int(sample_rate * ms / 1000)), dtype=np.float32)


def with_pause(pcm: np.ndarray, sample_rate: int, ms: int) -> np.ndarray:
    if ms <= 0 or pcm.size == 0:
        return pcm
    return np.concatenate([pcm.astype(np.float32, copy=False), pause(sample_rate, ms)])


def apply_gain(pcm: np.ndarray, volume: float) -> np.ndarray:
    """Scale and soft-limit to [-1, 1] (no wrap-around clicks)."""
    if abs(volume - 1.0) < 1e-6 or pcm.size == 0:
        return pcm
    y = pcm.astype(np.float32, copy=False) * float(volume)
    if volume > 1.0:
        y = np.tanh(y).astype(np.float32)
    return y


def parse_mix(spec: str | None) -> list[tuple[str, float]] | None:
    """'af_heart*0.8+af_bella*0.2' -> [('af_heart', 0.8), ('af_bella', 0.2)]. Only allowed female voices; weights are
    normalised. None for an empty or invalid spec (the plain voice is used)."""
    if not spec:
        return None
    m = _MIX.match(spec.strip().lower())
    if not m:
        return None
    parts = [(m.group(1), float(m.group(2)))]
    if m.group(3):
        parts.append((m.group(3), float(m.group(4))))
    if any(v not in FEMALE_VOICES for v, _ in parts):
        return None
    total = sum(w for _, w in parts)
    if total <= 0:
        return None
    return [(v, w / total) for v, w in parts]


def mixed_style(kokoro: Any, mix: list[tuple[str, float]]) -> Any:
    """The blended style vector for kokoro_onnx (`Kokoro.get_voice_style`)."""
    style = None
    for v, w in mix:
        s = kokoro.get_voice_style(v) * w
        style = s if style is None else style + s
    return style
