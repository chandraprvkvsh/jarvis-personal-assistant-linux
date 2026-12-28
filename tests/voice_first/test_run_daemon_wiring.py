"""`pa voice` builds its daemon from saved settings (wake model, cues, quiet hours, barge-in, enabled) without
opening any device: every audio and network piece is replaced here."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

import pytest

from personal_assistant.voice.native import cli as ncli
from personal_assistant.voice.native import daemon as dmod

from .helpers import FakeSD, ScriptVAD


def test_run_daemon_wires_saved_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    built: dict[str, Any] = {}
    monkeypatch.setattr(
        ncli,
        "daemon_config",
        lambda: {"mode": "handsfree", "headphones": "yes", "barge_in": True, "cues": "soft",
                 "quiet_hours": "23:00-06:00", "enabled": False, "wake_model": None},
    )  # fmt: skip
    import personal_assistant.voice.native.devices as dev
    import personal_assistant.voice.select as sel

    monkeypatch.setattr(dev, "import_sounddevice", lambda: FakeSD())
    monkeypatch.setattr(sel, "load_vad", lambda manifest: ScriptVAD())

    async def fake_run(self: Any) -> None:
        built["d"] = self

    monkeypatch.setattr(dmod.VoiceDaemon, "run", fake_run)
    args = argparse.Namespace(mode=None, input=None, output=None, headphones=None, url="http://127.0.0.1:28601",
                              socket=None)  # fmt: skip
    assert asyncio.run(ncli.run_daemon(args)) == 0
    d = built["d"]
    assert d.mode == "handsfree" and d.headphones and d.barge_in and d.muted  # disabled: runs muted
    assert d.cues.settings.mode == "soft" and d.cues.settings.quiet_hours == (23 * 60, 6 * 60)
    assert d.acoustic is None and d.status()["wake_engine"] == "text"
    assert d._status_path is not None and d._status_path.name == "voice-status.json"
