"""Owner-writable paths read by the console never hang on a FIFO or special file."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.plugins.conftest import HELLO

from personal_assistant.plugins.manifest import ManifestError, load_manifest


def _finishes(fn: Callable[[], Any], seconds: float = 3.0) -> list[Any]:
    out: list[Any] = []

    def run() -> None:
        try:
            out.append(fn())
        except Exception as e:  # noqa: BLE001 - the test only cares that it returned
            out.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    assert out, f"{fn} blocked on a FIFO"
    return out


def test_plugin_toml_fifo(penv: Any) -> None:
    d = penv.install(HELLO)
    (d / "plugin.toml").unlink()
    os.mkfifo(d / "plugin.toml", 0o600)
    (res,) = _finishes(lambda: load_manifest(d))
    assert isinstance(res, ManifestError) and "regular file" in str(res)


def test_fifo_inside_the_plugin_folder(penv: Any) -> None:
    d = penv.install(HELLO)
    os.mkfifo(d / "pipe", 0o600)
    (res,) = _finishes(lambda: load_manifest(d))
    assert isinstance(res, ManifestError) and "special file" in str(res)


def test_plugin_state_fifo(tmp_path: Path) -> None:
    from personal_assistant.plugins.state import PluginState

    p = tmp_path / "plugins.json"
    os.mkfifo(p, 0o600)
    st = PluginState(p)
    _finishes(lambda: st.get("x"))
    assert st.error


def test_voice_status_fifo(tmp_path: Path) -> None:
    from personal_assistant.voice.native.status_file import voice_status

    p = tmp_path / "voice-status.json"
    os.mkfifo(p, 0o600)
    assert _finishes(lambda: voice_status(p)) == [None]


def test_plugin_log_fifo_does_not_hang(tmp_path: Path) -> None:
    from personal_assistant.plugins.host import _open_log

    p = tmp_path / "plugin.log"
    os.mkfifo(p, 0o600)
    (res,) = _finishes(lambda: _open_log(p))
    assert isinstance(res, OSError)


@pytest.mark.anyio
async def test_api_reads_state_off_the_event_loop(penv: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from personal_assistant.plugins import api

    monkeypatch.setattr(api, "STATUS_TIMEOUT_S", 0.2)
    gate = threading.Event()
    with pytest.raises(HTTPException) as ei:
        await api._off_loop(lambda: gate.wait(5))
    gate.set()
    assert ei.value.status_code == 504
