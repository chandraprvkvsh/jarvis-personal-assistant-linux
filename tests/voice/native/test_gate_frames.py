from __future__ import annotations

import numpy as np

from personal_assistant.voice.native import earcons
from personal_assistant.voice.native.frames import WINDOW, Reframer
from personal_assistant.voice.native.gate import LocalGate


class ScriptVAD:
    """prob() returns 1.0 for windows whose first sample is > 0.5, else 0.0."""

    resets = 0

    def reset(self) -> None:
        self.resets += 1

    def prob(self, frame: np.ndarray) -> float:
        return 1.0 if frame[0] > 0.5 else 0.0


def win(speech: bool, tag: float = 0.0) -> np.ndarray:
    w = np.full(WINDOW, tag, dtype=np.float32)
    if speech:
        w[0] = 0.9
    return w


def test_reframer_20ms_blocks_to_512() -> None:
    r = Reframer()
    total = 0
    for _ in range(50):  # 50 x 320 = 16000 samples
        for w in r.push(np.zeros(320, dtype=np.int16)):
            assert w.shape == (WINDOW,) and w.dtype == np.float32
            total += 1
    assert total == 16000 // WINDOW


def test_reframer_scales_int16() -> None:
    out = Reframer().push(np.full(WINDOW, 16384, dtype=np.int16))
    assert abs(float(out[0][0]) - 0.5) < 1e-4


def test_idle_sends_nothing() -> None:
    g = LocalGate(ScriptVAD())
    assert all(not g.feed(win(False)).frames for _ in range(500))


def test_preroll_then_speech_then_trailing_silence() -> None:
    g = LocalGate(ScriptVAD())
    for i in range(30):
        g.feed(win(False, tag=0.001 * i))  # distinct tags
    first = g.feed(win(True))
    assert first.started
    assert len(first.frames) == 10 + 1  # 300 ms / 32 ms = ~10 windows of pre-roll
    sent = 0
    ended = None
    for _ in range(100):
        o = g.feed(win(False))
        sent += len(o.frames)
        if o.ended:
            ended = o
            break
    assert ended is not None and sent == 22  # 700 ms trailing silence
    assert ended.speech_s == WINDOW / 16000
    assert not g.feed(win(False)).frames  # idle again


def test_max_segment_cut() -> None:
    g = LocalGate(ScriptVAD(), max_segment_s=1.0)
    ended = False
    for _ in range(100):
        ended = g.feed(win(True)).ended
        if ended:
            break
    assert ended


def test_earcons_are_short_and_quiet() -> None:
    for e in (earcons.listen_start(), earcons.listen_stop(), earcons.muted()):
        assert 0.05 < e.shape[0] / 24000 < 0.3
        assert float(np.abs(e).max()) < 0.3
        assert abs(float(e[0])) < 0.01  # fade in, no click
