"""NativeSink: 24 kHz output with a cancellable ring buffer. tts_cancel drops buffered audio and later frames."""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from personal_assistant.voice.audio import pcm16_to_float
from personal_assistant.voice.native.frames import OUT_RATE


class PlaybackBuffer:
    """Thread-safe FIFO of (utterance_id, samples). `read` is what the audio callback calls."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._q: deque[tuple[int | None, np.ndarray]] = deque()
        self._lock = threading.Lock()
        self._cancelled: set[int] = set()
        self._clock = clock
        self.last_audio_t = -1e9  # when speech audio last left the buffer (or was written)
        self.on_read: Callable[[np.ndarray], None] | None = (
            None  # what the speaker gets (the echo canceller's reference)
        )
        self._gain = self._gain_to = 1.0

    def write(self, utt: int | None, pcm: np.ndarray) -> bool:
        """False when the utterance was cancelled (frame dropped). utt None is an earcon (never cancelled)."""
        with self._lock:
            if utt is not None and utt in self._cancelled:
                return False
            self._q.append((utt, pcm.astype(np.float32, copy=False)))
            if utt is not None:
                self.last_audio_t = self._clock()
            return True

    def cancel(self, utt: int) -> None:
        with self._lock:
            self._cancelled.add(utt)
            if len(self._cancelled) > 256:
                self._cancelled = set(sorted(self._cancelled)[-128:])
            self._q = deque(x for x in self._q if x[0] != utt)
            self.last_audio_t = self._clock()

    def duck(self, gain: float) -> None:
        """Play at this volume from now on (1.0: normal): turned down while the user seems to say something."""
        self._gain_to = gain

    def forget_cancelled(self) -> None:
        with self._lock:
            self._cancelled.clear()

    def clear(self) -> None:
        with self._lock:
            self._q.clear()
            self.last_audio_t = -1e9  # a user action (hotkey): listen at once

    def pending_for(self, utt: int) -> int:
        with self._lock:
            return sum(x[1].shape[0] for x in self._q if x[0] == utt)

    def pending(self) -> int:
        with self._lock:
            return sum(x[1].shape[0] for x in self._q if x[0] is not None)

    def read(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        got = 0
        spoke = False
        with self._lock:
            while got < n and self._q:
                utt, a = self._q[0]
                take = min(n - got, a.shape[0])
                out[got : got + take] = a[:take]
                got += take
                spoke = spoke or utt is not None
                if take == a.shape[0]:
                    self._q.popleft()
                else:
                    self._q[0] = (utt, a[take:])
            if spoke:
                self.last_audio_t = self._clock()
        if (to := self._gain_to) != self._gain or to != 1.0:
            out *= np.linspace(self._gain, to, n, dtype=np.float32)  # over one block: no click
            self._gain = to
        if self.on_read is not None:
            self.on_read(out)
        return out


class NativeSink:
    """sounddevice.OutputStream fed from a PlaybackBuffer. `sd` is injectable for tests."""

    def __init__(self, *, sd: Any = None, device: int | str | None = None, rate: int = OUT_RATE) -> None:
        self._sd = sd
        self.device = device
        self.rate = rate
        self.buffer = PlaybackBuffer()
        self._stream: Any = None
        self.error: str | None = None

    def start(self) -> None:
        sd = self._sd or _import_sd()
        self.error = None

        def cb(outdata: Any, frames: int, _time: Any, status: Any) -> None:
            outdata[:, 0] = self.buffer.read(frames)

        stream = self._stream = sd.OutputStream(
            samplerate=self.rate,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=cb,
            finished_callback=self._finished,
        )
        try:
            stream.start()
        except Exception:
            self._stream = None  # `ok` must be False, so the daemon tries again
            with contextlib.suppress(Exception):
                stream.close()
            raise

    def _finished(self) -> None:
        if self._stream is not None:  # not our own close(): the device went away
            self.error = "output stream stopped"

    @property
    def ok(self) -> bool:
        return self._stream is not None and self.error is None

    def close(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass

    # AudioSink-style API used by the daemon (binary frames from the server: u32 utt, u32 seq, PCM16)
    def play_frame(self, utt: int, pcm16: bytes) -> bool:
        return self.buffer.write(utt, pcm16_to_float(pcm16))

    def cancel(self, utt: int) -> None:
        self.buffer.cancel(utt)

    def effect(self, samples: np.ndarray) -> None:
        self.buffer.write(None, samples)


def _import_sd() -> Any:
    from personal_assistant.voice.native.devices import import_sounddevice

    return import_sounddevice()
