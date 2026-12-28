"""NativeSource: sounddevice.InputStream at 16 kHz mono, re-framed to 512-sample windows."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from personal_assistant.voice.native.frames import SAMPLE_RATE, Reframer

log = logging.getLogger("pa.voice")
DROP_LOG_EVERY_S = 5.0


class NativeSource:
    """`frames()` yields 512-sample float32 windows. Device errors set `error` and end the iterator."""

    def __init__(self, *, sd: Any = None, device: int | str | None = None, block_ms: int = 20) -> None:
        self._sd = sd
        self.device = device
        self.block = SAMPLE_RATE * block_ms // 1000
        self._q: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=500)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream: Any = None
        self._reframer = Reframer()
        self.error: str | None = None
        self.dropped = 0  # blocks lost because the reader fell behind
        self._drops_logged = 0
        self._drop_log_at = float("-inf")

    def start(self) -> None:
        sd = self._sd
        if sd is None:
            from personal_assistant.voice.native.devices import import_sounddevice

            sd = import_sounddevice()
        self._loop = asyncio.get_running_loop()
        self.error = None

        def cb(indata: Any, frames: int, _time: Any, status: Any) -> None:
            if status:
                self._fail_or_note(str(status))
            block = np.array(indata[:, 0], dtype=np.float32, copy=True)
            self._post(block)

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.block,
            device=self.device,
            callback=cb,
        )
        self._stream.start()

    def _fail_or_note(self, status: str) -> None:
        # overflow/underflow flags are transient; only hard failures end the stream
        if "overflow" not in status.lower() and "underflow" not in status.lower():
            self.error = status
            self._post(None)

    def _post(self, item: np.ndarray | None) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._put, item)

    def _put(self, item: np.ndarray | None) -> None:
        if self._q.full():
            if self._q.get_nowait() is None:
                item = None  # the end mark is never lost: the reader must stop
            else:
                self._note_drop()
        self._q.put_nowait(item)

    def _note_drop(self) -> None:
        """Audio was lost: say so in the log, at most every few seconds."""
        self.dropped += 1
        now = time.monotonic()
        if now - self._drop_log_at >= DROP_LOG_EVERY_S:
            log.warning(
                "microphone reader is behind: %d audio blocks dropped (%d in total)",
                self.dropped - self._drops_logged,
                self.dropped,
            )
            self._drop_log_at, self._drops_logged = now, self.dropped

    def fail(self, message: str) -> None:
        self.error = message
        self._put(None)

    def close(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self._put(None)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        while True:
            b = await self._q.get()
            if b is None:
                return
            for w in self._reframer.push(b):
                yield w


class FakeSource:
    """Test/pipe source: `feed(samples)` from anywhere in the loop, `close()` to end."""

    def __init__(self) -> None:
        self._q: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self._re = Reframer()
        self.error: str | None = None

    def feed(self, samples: np.ndarray) -> None:
        for w in self._re.push(samples):
            self._q.put_nowait(w)

    def close(self) -> None:
        self._q.put_nowait(None)

    def start(self) -> None:
        pass

    async def frames(self) -> AsyncIterator[np.ndarray]:
        while True:
            w = await self._q.get()
            if w is None:
                return
            yield w
