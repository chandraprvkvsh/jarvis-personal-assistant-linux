"""Silero VAD loaded directly with onnxruntime (no torch, no silero-vad package).

Supports the v5 model (inputs input/state/sr, 64-sample context) and the v4 model (input/h/c/sr),
chosen from the model's input names. Frame size at 16 kHz is 512 samples (32 ms).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
_CONTEXT = 64


class SileroVAD:
    frame_samples = FRAME_SAMPLES

    def __init__(self, model_path: Path | str, *, threads: int = 1) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found,import-untyped,unused-ignore]

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}
        self._v5 = "state" in self._inputs
        self.reset()

    def clone(self) -> SileroVAD:
        """A VAD with its own state and context that shares this one's ONNX session (one per /ws/voice session)."""
        other = object.__new__(SileroVAD)
        other._sess, other._inputs, other._v5 = self._sess, self._inputs, self._v5
        other.reset()
        return other

    def reset(self) -> None:
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)
        if self._v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        if frame.shape[0] != FRAME_SAMPLES:
            raise ValueError(f"Silero VAD needs {FRAME_SAMPLES} samples at 16 kHz, got {frame.shape[0]}")
        x = frame.astype(np.float32, copy=False).reshape(1, -1)
        sr = np.array(SAMPLE_RATE, dtype=np.int64)
        feeds: dict[str, Any]
        if self._v5:
            x = np.concatenate([self._context, x], axis=1)
            feeds = {"input": x, "state": self._state, "sr": sr}
            out, self._state = self._sess.run(None, feeds)
            self._context = x[:, -_CONTEXT:]
        else:
            feeds = {"input": x, "h": self._h, "c": self._c, "sr": sr}
            out, self._h, self._c = self._sess.run(None, feeds)
        return float(np.asarray(out).reshape(-1)[0])
