"""openWakeWord-compatible streaming wake-word scorer on plain onnxruntime (CPU), no `openwakeword` package needed.

Pipeline (same as openWakeWord 0.5.1 `utils.AudioFeatures` + `model.Model.predict`, re-implemented here so the only
runtime dependency is onnxruntime, which the voice stack already uses):
  every 80 ms chunk (1280 int16 samples at 16 kHz) ->
  melspectrogram.onnx on the chunk plus 480 samples of left context, transformed x/10 + 2 ->
  embedding_model.onnx on the last 76 mel frames -> one 96-dim embedding ->
  wake model (e.g. hey_jarvis_v0.1.onnx) on the last 16 embeddings -> score in [0, 1].
The first 5 scores after a (re)start are forced to 0, as upstream does, while the buffers fill.

The three model files come from `pa models fetch wake-hey-jarvis` (models.toml, sha256-pinned). They are licensed
CC BY-NC-SA 4.0 by their author (personal, non-commercial use only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

CHUNK = 1280  # 80 ms at 16 kHz
_CONTEXT = 160 * 3  # left context the mel model needs, as upstream
_MEL_WINDOW = 76  # mel frames per embedding
_EMB_FRAMES = 16  # embeddings per wake-model input (about 1.3 s)
_MEL_MAX = 10 * 97  # about 10 s of mel frames kept
_WARMUP_PREDICTIONS = 5


def _session(path: Path, threads: int) -> Any:
    import onnxruntime as ort  # type: ignore[import-not-found,import-untyped,unused-ignore]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class OnnxWakeWord:
    """`predict(int16[1280]) -> {name: score}` and `reset()`: the interface `AcousticWakeGate` expects."""

    def __init__(
        self, melspec: Path, embedding: Path, model: Path, *, name: str = "hey_jarvis", threads: int = 1
    ) -> None:
        self.name = name
        self._mel = _session(melspec, threads)
        self._emb = _session(embedding, threads)
        self._clf = _session(model, threads)
        self._mel_in = self._mel.get_inputs()[0].name
        self._emb_in = self._emb.get_inputs()[0].name
        self._clf_in = self._clf.get_inputs()[0].name
        shape = self._clf.get_inputs()[0].shape
        self._n_emb = int(shape[1]) if len(shape) == 3 and isinstance(shape[1], int) else _EMB_FRAMES
        self.reset()

    def reset(self) -> None:
        self._raw = np.zeros(0, dtype=np.int16)
        self._melbuf = np.ones((_MEL_WINDOW, 32), dtype=np.float32)
        # deterministic start: embeddings of silence (upstream uses random noise; only the first ~1.3 s differ)
        silence = self._embed(np.ones((_MEL_WINDOW, 32), dtype=np.float32))
        self._feat = np.repeat(silence[None, :], self._n_emb, axis=0)
        self._n_pred = 0

    def _melspec(self, pcm: np.ndarray) -> np.ndarray:
        out = np.asarray(self._mel.run(None, {self._mel_in: pcm.astype(np.float32)[None, :]})[0])
        spec: np.ndarray = np.squeeze(out).reshape(-1, 32).astype(np.float32) / 10.0 + 2.0
        return spec

    def _embed(self, mel76: np.ndarray) -> np.ndarray:
        x = mel76.astype(np.float32)[None, :, :, None]
        return np.asarray(self._emb.run(None, {self._emb_in: x})[0], dtype=np.float32).reshape(-1)

    def predict(self, chunk: np.ndarray) -> dict[str, float]:
        if chunk.dtype != np.int16 or chunk.shape != (CHUNK,):
            raise ValueError("predict takes exactly 1280 int16 samples (80 ms at 16 kHz)")
        self._raw = np.concatenate([self._raw, chunk])[-(CHUNK + _CONTEXT) :]
        self._melbuf = np.vstack([self._melbuf, self._melspec(self._raw)])[-_MEL_MAX:]
        emb = self._embed(self._melbuf[-_MEL_WINDOW:])
        self._feat = np.vstack([self._feat[1:], emb[None, :]])
        x = self._feat[None, :, :].astype(np.float32)
        score = float(np.asarray(self._clf.run(None, {self._clf_in: x})[0]).reshape(-1)[0])
        self._n_pred += 1
        if self._n_pred <= _WARMUP_PREDICTIONS:
            score = 0.0
        return {self.name: score}
