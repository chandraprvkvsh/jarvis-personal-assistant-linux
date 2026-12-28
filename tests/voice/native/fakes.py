"""Fake sounddevice module for the native voice tests."""

from __future__ import annotations

from typing import Any


class FakeStream:
    def __init__(self, **kw: Any) -> None:
        self.kw = kw
        self.started = self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeSD:
    def __init__(self) -> None:
        self.inputs: list[FakeStream] = []
        self.outputs: list[FakeStream] = []

    def InputStream(self, **kw: Any) -> FakeStream:  # noqa: N802
        s = FakeStream(**kw)
        self.inputs.append(s)
        return s

    def OutputStream(self, **kw: Any) -> FakeStream:  # noqa: N802
        s = FakeStream(**kw)
        self.outputs.append(s)
        return s
