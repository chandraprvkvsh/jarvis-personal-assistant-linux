""" "stop" through open speakers. The echo canceller, the spotter and the daemon around them."""

from __future__ import annotations

import asyncio

import numpy as np

from personal_assistant.voice.native.aec import EchoCanceller, Reference, Resampler24to16
from personal_assistant.voice.native.daemon import DUCK
from personal_assistant.voice.native.frames import WINDOW
from personal_assistant.voice.native.sink import PlaybackBuffer
from personal_assistant.voice.native.stopword import Heard, StopSpotter

from .test_daemon import make, win


def speechlike(seconds: float, seed: int, rate: int = 24000) -> np.ndarray:
    """Noise in syllables: about four bursts a second, coloured like a voice."""
    r = np.random.default_rng(seed)
    n = int(seconds * rate)
    x = np.convolve(r.normal(size=n), np.exp(-np.arange(40) / 8.0), mode="same")
    t = np.arange(n) / rate
    return (0.05 * x * np.clip(np.sin(2 * np.pi * 2 * t + seed), 0, 1)).astype(np.float32)


def room(played16: np.ndarray, delay: int = 1500) -> np.ndarray:
    h = np.random.default_rng(1).normal(size=3000) * np.exp(-np.arange(3000) / 500.0) * 0.1
    h[0] = 1.0
    return np.concatenate([np.zeros(delay), 0.8 * np.convolve(played16, h)]).astype(np.float32)


def test_resampler_keeps_length_and_tone_across_block_sizes():
    x = np.sin(2 * np.pi * 440 * np.arange(24000) / 24000).astype(np.float32)
    rs = Resampler24to16()
    y = np.concatenate([rs.push(x[i : i + 700]) for i in range(0, 24000, 700)])
    assert abs(len(y) - 16000) <= 1
    assert abs(np.argmax(np.abs(np.fft.rfft(y[2000:10000]))) * 2 - 440) <= 2


def test_reference_by_sample_number():
    ref = Reference()
    ref.note(np.ones(2400, np.float32))
    ref.pull()
    assert ref.count == 1600
    w = ref.window(ref.count - 10, 20)
    assert np.allclose(w[:10], 1.0, atol=0.02) and np.all(w[10:] == 0)


def run_room(owner_at: float | None = None):
    far = speechlike(12.0, 3)
    mic = room(Resampler24to16().push(far)) + 0.0005 * np.random.default_rng(2).normal(
        size=len(room(Resampler24to16().push(far)))
    )
    owner = np.zeros_like(mic)
    if owner_at is not None:
        s = speechlike(0.6, 9, 16000)
        a = int(owner_at * 16000)
        owner[a : a + len(s)] = s * 1.5
    aec = EchoCanceller()
    out = []
    for i in range(int(12.0 / 0.032)):
        aec.ref.note(far[i * 768 : (i + 1) * 768])
        out.append(aec.feed((mic + owner)[i * WINDOW : (i + 1) * WINDOW].astype(np.float32))[0])
    return aec, mic, owner, np.concatenate(out)


def db(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(np.dot(a, a) / np.dot(b, b)))


def test_the_echo_is_removed_and_the_owner_stays():
    aec, mic, _, out = run_room()
    assert aec.delay is not None and abs(aec.delay - 1500) < 100
    late = slice(6 * 16000, 11 * 16000)
    assert db(mic[late], out[late]) > 15  # 15 dB less echo
    _, _, owner, out2 = run_room(owner_at=8.0)
    said = slice(int(8.0 * 16000), int(8.6 * 16000))
    assert np.corrcoef(owner[said], out2[said])[0, 1] > 0.9


def test_silence_costs_nothing_and_keeps_the_time_line():
    aec = EchoCanceller()
    for _ in range(50):
        aec.ref.note(np.zeros(768, np.float32))
        aec.skip()
    assert aec._pos == aec.ref.count and aec.delay is None


def spot(owner_at: float | None):
    far = speechlike(12.0, 3)
    mic = room(Resampler24to16().push(far))
    if owner_at is not None:
        s = speechlike(0.6, 9, 16000)
        a = int(owner_at * 16000)
        mic[a : a + len(s)] += s * 1.5
    sp = StopSpotter(lambda w: 1.0 if float(np.abs(w).max()) > 0.002 else 0.0)
    got = []
    for i in range(int(12.0 / 0.032)):
        sp.aec.ref.note(far[i * 768 : (i + 1) * 768])
        h = sp.feed(mic[i * WINDOW : (i + 1) * WINDOW])
        if h.onset or h.clip is not None:
            got.append((i * 0.032, h))
    return got


def test_its_own_voice_is_not_taken_for_the_owner():
    assert [t for t, _ in spot(None) if t > 4.0] == []


def test_the_owner_is_heard_over_the_speakers():
    got = [(t, h) for t, h in spot(8.0) if t > 4.0]
    assert got and got[0][1].onset and 8.0 <= got[0][0] <= 8.5
    clips = [(t, h.clip) for t, h in got if h.clip is not None]
    assert clips and clips[-1][0] < 9.5 and len(clips[-1][1]) < 32000


def test_playback_is_turned_down_and_up_without_a_click():
    seen: list[np.ndarray] = []
    b = PlaybackBuffer()
    b.on_read = seen.append
    b.write(1, np.ones(3000, np.float32))
    b.read(500)
    b.duck(0.2)
    ramp = b.read(500)
    assert np.isclose(ramp[0], 1.0) and np.isclose(ramp[-1], 0.2) and np.allclose(b.read(500), 0.2)
    b.duck(1.0)
    b.read(500)
    assert np.allclose(b.read(500), 1.0) and len(seen) == 5  # the canceller sees what was really played


class Script(StopSpotter):
    """Says what it is told; counts the windows it was given."""

    def __init__(self, *heard: Heard) -> None:
        super().__init__(lambda w: 0.0)
        self.heard, self.fed, self.idled = list(heard), 0, 0

    def feed(self, w):
        self.fed += 1
        return self.heard.pop(0) if self.heard else Heard()

    def idle(self):
        self.idled += 1


CLIP = np.full(5000, 0.1, np.float32)


async def talking(tmp_path, mode="handsfree", headphones="no", **kw):
    sp = Script(Heard(onset=True), Heard(clip=CLIP, over=True))
    sp.aec.delay = 1000
    d, ws, clock, _ = make(tmp_path, mode=mode, headphones=headphones, spotter=sp, **kw)
    await d._on_event({"type": "tts_begin", "utterance_id": 1, "sample_rate": 24000})
    d.sink.play_frame(1, np.ones(24000, dtype="<i2").tobytes())
    return d, ws, clock, sp


def test_stop_on_speakers_in_both_modes(tmp_path):
    async def go(mode: str) -> None:
        d, ws, _, _ = await talking(tmp_path, mode=mode)
        await d.on_window(win(True))
        assert d.sink.buffer._gain_to == DUCK  # somebody talks: quieter
        await d.on_window(win(True))
        assert ws.json[-1] == {"type": "stop_check", "seq": 1, "samples": 5000}
        assert [len(b) for b in ws.audio] == [4096, 4096, 1808]  # the clip only, no request audio
        assert d.sink.buffer._gain_to == DUCK  # still being looked at
        await d._on_event({"type": "stop_checked", "seq": 1, "stop": True})
        assert (
            d.sink.buffer.pending() == 0 and not d._tts_active and not d.mic_blocked()
        )  # ready for the next words
        assert d.sink.buffer._gain_to == 1.0
        assert not d.sink.play_frame(1, b"\0\0")  # late audio of the cut answer is dropped

    for mode in ("handsfree", "ptt"):
        asyncio.run(go(mode))


def test_anything_else_only_dips_the_volume(tmp_path):
    async def go() -> None:
        d, _, _, _ = await talking(tmp_path)
        await d.on_window(win(True))
        await d.on_window(win(True))
        await d._on_event({"type": "stop_checked", "seq": 1, "stop": False})
        assert d.sink.buffer.pending() == 24000 and d._tts_active and d.sink.buffer._gain_to == 1.0

    asyncio.run(go())


def test_a_lost_answer_does_not_leave_it_quiet(tmp_path):
    async def go() -> None:
        d, _, clock, _ = await talking(tmp_path)
        await d.on_window(win(True))
        await d.on_window(win(True))
        clock.t += 3.0
        await d.on_window(win(False))
        assert d.sink.buffer._gain_to == 1.0

    asyncio.run(go())


def test_it_only_listens_while_talking_and_never_when_paused(tmp_path):
    async def go() -> None:
        sp = Script()
        d, ws, _, _ = make(tmp_path, spotter=sp)
        await d.on_window(win(False))
        assert (sp.fed, sp.idled) == (0, 1)
        await d._on_event({"type": "tts_begin", "utterance_id": 1, "sample_rate": 24000})
        d.muted = True
        await d.on_window(win(True))
        assert sp.fed == 0 and ws.audio == []

    asyncio.run(go())


def test_no_ducking_before_the_echo_is_known(tmp_path):
    async def go() -> None:
        d, _, _, sp = await talking(tmp_path)
        sp.aec.delay = None
        await d.on_window(win(True))
        assert d.sink.buffer._gain_to == 1.0

    asyncio.run(go())


def test_stop_control_command_still_works(tmp_path):
    async def go() -> None:
        d, ws, _, _ = await talking(tmp_path)
        assert (await d._control("stop", None))["ok"] is True
        assert ws.json[-1] == {"type": "stop"} and d.sink.buffer.pending() == 0

    asyncio.run(go())
