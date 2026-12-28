from __future__ import annotations

import asyncio

import numpy as np

from personal_assistant.voice.native.sink import NativeSink, PlaybackBuffer
from personal_assistant.voice.native.source import NativeSource

from .fakes import FakeSD


def test_buffer_fifo_and_partial_reads() -> None:
    b = PlaybackBuffer()
    b.write(1, np.arange(10, dtype=np.float32))
    assert list(b.read(4)) == [0, 1, 2, 3]
    out = b.read(10)
    assert list(out[:6]) == [4, 5, 6, 7, 8, 9] and not out[6:].any()  # padded with silence
    assert b.pending() == 0


def test_cancel_drops_buffered_and_later_frames() -> None:
    b = PlaybackBuffer()
    b.write(1, np.ones(100, dtype=np.float32))
    b.write(2, np.full(50, 2, dtype=np.float32))
    b.cancel(1)
    assert b.write(1, np.ones(10, dtype=np.float32)) is False  # late frame of the cancelled utterance
    assert b.pending() == 50
    assert float(b.read(50)[0]) == 2.0
    b.forget_cancelled()
    assert b.write(1, np.ones(10, dtype=np.float32)) is True  # new session may reuse ids


def test_earcon_does_not_count_as_speech() -> None:
    t = [100.0]
    b = PlaybackBuffer(clock=lambda: t[0])
    b.write(None, np.ones(10, dtype=np.float32))
    assert b.pending() == 0 and b.last_audio_t < 0


def test_sink_output_callback_reads_buffer() -> None:
    sd = FakeSD()
    sink = NativeSink(sd=sd, device=3)
    sink.start()
    st = sd.outputs[0]
    assert st.kw["samplerate"] == 24000 and st.kw["device"] == 3 and st.started
    pcm = (np.arange(8, dtype="<i2") * 1000).tobytes()
    assert sink.play_frame(5, pcm)
    out = np.zeros((8, 1), dtype=np.float32)
    st.kw["callback"](out, 8, None, None)
    assert abs(float(out[7, 0]) - 7000 / 32768) < 1e-4
    sink.cancel(5)
    assert sink.play_frame(5, pcm) is False
    sink.close()
    assert st.closed


def test_source_reframes_callback_blocks() -> None:
    async def go() -> list[int]:
        sd = FakeSD()
        src = NativeSource(sd=sd, device=None)
        src.start()
        st = sd.inputs[0]
        assert st.kw["samplerate"] == 16000 and st.kw["channels"] == 1 and st.kw["blocksize"] == 320
        for _ in range(8):  # 8 x 320 = 2560 = 5 windows
            st.kw["callback"](np.ones((320, 1), dtype=np.float32), 320, None, None)
        await asyncio.sleep(0.05)
        src.close()
        return [w.shape[0] async for w in src.frames()]

    assert asyncio.run(go()) == [512] * 5


def test_source_hard_error_ends_stream_with_error() -> None:
    async def go() -> str | None:
        sd = FakeSD()
        src = NativeSource(sd=sd)
        src.start()
        sd.inputs[0].kw["callback"](np.zeros((320, 1), dtype=np.float32), 320, None, "input stream aborted")
        await asyncio.sleep(0.05)
        async for _ in src.frames():
            pass
        return src.error

    assert asyncio.run(go()) == "input stream aborted"
