"""Echo canceller for the microphone while Jarvis speaks through open speakers ("stop" must be heard).

The daemon knows exactly what it plays (`PlaybackBuffer.on_read`), so the microphone signal minus a filtered copy of it
leaves mostly the user's voice. A partitioned block frequency-domain adaptive filter (overlap-save, 32 ms blocks, a
tail of about 350 ms) learns the path speaker -> room -> microphone; the bulk delay (sound buffers) is found by
cross-correlation. Plain numpy, well under 1 ms per 32 ms window. The output is used for spotting the stop phrase only
(native/stopword.py): it never becomes a request.
"""

from __future__ import annotations

import threading

import numpy as np

from personal_assistant.voice.native.frames import SAMPLE_RATE, WINDOW

PARTITIONS = 11  # 11 x 32 ms
HISTORY = 4 * SAMPLE_RATE  # reference samples kept
DELAY_MAX = int(0.7 * SAMPLE_RATE)  # the longest bulk delay looked for (buffers + sound card)
ALIGN_WINDOWS = 24  # windows of microphone audio one delay estimate looks at (0.77 s)
LEAD = WINDOW // 2  # the filter starts this much before the estimated delay
_TAPS = 48
COV_START = 1.0  # how unsure the filter is of the room at first
LEARN_WINDOWS = 150
REPLAY_EVERY = 6
KEEP = 0.9985  # per window: how much the room is expected to stay the same


def _lowpass() -> np.ndarray:
    """24 kHz -> 16 kHz goes through 48 kHz: a windowed sinc at 7.6 kHz, gain 2 for the doubled rate."""
    n = np.arange(_TAPS * 2 + 1) - _TAPS
    fc = 7600 / 48000
    h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(n.shape[0])
    return np.asarray(2 * h / h.sum(), dtype=np.float32)


class Resampler24to16:
    """Streaming 3:2 resampler: any block size in, state kept between blocks."""

    def __init__(self) -> None:
        self._h = _lowpass()
        self._tail = np.zeros(self._h.shape[0] - 1, dtype=np.float32)
        self._phase = 0

    def push(self, x: np.ndarray) -> np.ndarray:
        up = np.zeros(x.shape[0] * 2, dtype=np.float32)
        up[::2] = x
        buf = np.concatenate([self._tail, up])
        y = np.convolve(buf, self._h, mode="valid")
        self._tail = buf[-(self._h.shape[0] - 1) :]
        out = y[self._phase :: 3]
        self._phase = (self._phase - y.shape[0]) % 3
        return np.asarray(out, dtype=np.float32)


class Reference:
    """What the speaker was given, at 16 kHz, by absolute sample number. Written by the audio callback thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._raw: list[np.ndarray] = []
        self._rs = Resampler24to16()
        self._buf = np.zeros(HISTORY, dtype=np.float32)
        self.count = 0

    def note(self, pcm24: np.ndarray) -> None:
        """Called from the audio callback: only keeps the block, the work is done in `take`."""
        with self._lock:
            self._raw.append(pcm24.copy())
            if len(self._raw) > 400:  # nobody reads (microphone closed): keep about the last seconds
                del self._raw[:200]

    def pull(self) -> None:
        with self._lock:
            raw, self._raw = self._raw, []
        if not raw:
            return
        x = self._rs.push(np.concatenate(raw))[-HISTORY:]
        n = x.shape[0]
        if n:
            self._buf = np.concatenate([self._buf[n:], x])
            self.count += n

    def window(self, start: int, n: int) -> np.ndarray:
        """Samples [start, start+n); what is not there (too old, or not played yet) is silence."""
        out = np.zeros(n, dtype=np.float32)
        first = self.count - HISTORY
        a, b = max(start, first), min(start + n, self.count)
        if b > a:
            out[a - start : b - start] = self._buf[a - first : b - first]
        return out


class EchoCanceller:
    """`feed(mic window)` -> (window with the echo removed, estimated echo)."""

    def __init__(self, ref: Reference | None = None) -> None:
        self.ref = ref or Reference()
        n = WINDOW + 1
        self._w = np.zeros((PARTITIONS, n), dtype=np.complex64)
        self._x = np.zeros((PARTITIONS, n), dtype=np.complex64)
        self._cov = np.full((PARTITIONS, n), COV_START, dtype=np.float32)
        self._err = np.zeros(n, dtype=np.float32)
        self._mic: list[np.ndarray] = []
        self._pos: int | None = (
            None  # reference sample number that matches the next microphone window, before the delay
        )
        self.delay: int | None = None
        self._learnt = 0  # windows of echo seen since the delay was set
        self._since = 0
        self._rival: int | None = None  # a different delay seen once: taken over when it is seen again

    def restart(self) -> None:
        """The microphone was closed or audio was lost: the two streams must be lined up again. The learnt room stays."""
        self._pos = None
        self._mic = []
        self._x[:] = 0

    def skip(self) -> None:
        """A microphone window that needs no cleaning (nothing is played): the two streams stay lined up."""
        self.ref.pull()
        if self._pos is None:
            self._pos = self.ref.count - WINDOW
        self._pos += WINDOW
        if self._mic:
            self._mic = []
            self._x[:] = 0

    def _align(self) -> None:
        """The delay between what was played and what is heard (cross-correlation with whitening)."""
        assert self._pos is not None
        mic = np.concatenate(self._mic)
        ref = self.ref.window(self._pos - mic.shape[0] - DELAY_MAX, mic.shape[0] + DELAY_MAX)
        if float(np.dot(ref, ref)) / ref.shape[0] < 1e-6 or float(np.dot(mic, mic)) / mic.shape[0] < 1e-8:
            return
        size = 1 << int(np.ceil(np.log2(ref.shape[0] + mic.shape[0])))
        spec = np.fft.rfft(mic, size) * np.conj(np.fft.rfft(ref, size))
        spec /= np.abs(spec) ** 0.8 + 1e-9
        corr = np.abs(np.fft.irfft(spec, size))
        # mic[n] = ref[n + DELAY_MAX - d]: the peak sits at lag d - DELAY_MAX (negative lags wrap)
        lags = np.concatenate([corr[size - DELAY_MAX :], corr[:1]])
        peak = int(np.argmax(lags))
        if float(lags[peak]) < 6.0 * float(np.sqrt(np.mean(lags * lags))):
            return  # no clear echo (headphones, volume at zero)
        if self.delay is None:
            self._set_delay(peak)
        elif abs(peak - self.delay) > WINDOW:
            if self._rival is not None and abs(peak - self._rival) < WINDOW // 4:
                self._set_delay(peak)
            else:
                self._rival = peak
        else:
            self._rival = None

    def _set_delay(self, d: int) -> None:
        self.delay, self._rival = d, None
        self._w[:] = 0
        self._x[:] = 0
        self._cov[:] = COV_START
        # learn at once from the audio already heard, instead of only from what comes next
        assert self._pos is not None
        self._learnt = 0
        self._replay(2)

    def _replay(self, times: int) -> None:
        """Learn again from the microphone audio still held, which ends at the current position."""
        assert self._pos is not None and self.delay is not None
        start = self._pos - len(self._mic) * WINDOW
        for _ in range(times):
            for b in range(PARTITIONS - 1, 0, -1):  # what was played before the first window
                self._x = np.roll(self._x, 1, axis=0)
                self._x[0] = np.fft.rfft(self._block(start - b * WINDOW))
            for i, m in enumerate(self._mic):
                self._step(m, start + i * WINDOW)

    def _block(self, pos: int) -> np.ndarray:
        assert self.delay is not None
        return self.ref.window(pos - self.delay + LEAD - WINDOW, 2 * WINDOW)

    def feed(self, mic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.ref.pull()
        if self._pos is None:
            self._pos = self.ref.count - WINDOW
        pos = self._pos
        self._pos += WINDOW
        self._mic.append(mic)
        del self._mic[:-ALIGN_WINDOWS]
        self._since += 1
        ready = len(self._mic) >= (8 if self.delay is None else ALIGN_WINDOWS)
        if ready and self._since >= (4 if self.delay is None else ALIGN_WINDOWS):
            self._since = 0
            self._align()
        if self.delay is None:
            return mic, np.zeros_like(mic)
        out = self._step(mic, pos)
        if self._learnt < LEARN_WINDOWS and float(np.abs(out[1]).max()) > 1e-4:
            self._learnt += 1
            if self._learnt % REPLAY_EVERY == 0:
                self._replay(1)  # a new room is learnt in about two seconds instead of six
        return out

    def _step(self, mic: np.ndarray, pos: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.delay is not None
        self._x = np.roll(self._x, 1, axis=0)
        self._x[0] = np.fft.rfft(self._block(pos))
        echo = np.fft.irfft((self._w * self._x).sum(axis=0))[WINDOW:].astype(np.float32)
        out = mic - echo
        level = (np.abs(self._x) ** 2).sum(axis=0)
        if float(level.mean()) < 1e-3:
            return out, echo  # nothing was played: nothing to learn
        err = np.fft.rfft(np.concatenate([np.zeros(WINDOW, dtype=np.float32), out]))
        # A Kalman filter per band: the step is large while the room is unknown and shrinks by itself when the leftover
        # is the user's voice (`_err`), so learning goes on while he talks without spoiling the filter.
        self._err = 0.6 * self._err + 0.4 * np.abs(err) ** 2
        power = np.abs(self._x) ** 2
        gain = self._cov / (0.5 * (power * self._cov).sum(axis=0) + self._err + 1e-9)
        g = np.fft.irfft(gain * np.conj(self._x) * err, axis=1)
        g[:, WINDOW:] = 0
        self._w = (self._w + np.fft.rfft(g, axis=1)).astype(np.complex64)
        self._cov = KEEP * (1 - 0.5 * gain * power) * self._cov + (1 - KEEP) * np.abs(self._w) ** 2
        return out, echo
