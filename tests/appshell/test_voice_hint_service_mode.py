"""with jarvis.service installed there is no jarvis-console-voice.service; the voice daemon is one of the
unit's services. The console header told a fresh --all install: "Start it yourself with: systemctl --user start
jarvis-console-voice.service" (a unit that does not exist there)."""

from __future__ import annotations

import pytest

from personal_assistant.agent import status
from personal_assistant.appshell import service_mode, voicemode


class _Conn:
    def close(self) -> None:
        pass


@pytest.fixture
def unit(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(voicemode, "_saved_mode", lambda conn: "wake")

    def install() -> None:
        p = service_mode.unit_path()
        p.parent.mkdir(parents=True)
        p.write_text("[Service]\n")

    return install


def _read(reply):
    return voicemode.read(lambda *a, **k: reply, lambda: _Conn())


def test_without_the_unit_the_old_commands_stay(unit):
    assert _read({"ok": False})["start_command"] == "systemctl --user start jarvis-console-voice.service"
    assert (
        _read({"ok": True, "mode": "ptt"})["start_command"]
        == "systemctl --user restart jarvis-console-voice.service"
    )
    assert status.build({"web": {"up": True}})[1].fix == "systemctl --user start jarvis-console-voice"


def test_with_jarvis_service_the_commands_name_its_voice_service(unit):
    unit()
    assert _read({"ok": False})["start_command"] == "pa services up voice"
    assert _read({"ok": True, "mode": "ptt"})["start_command"] == "pa services restart voice"
    rows = status.build({"web": {"up": False}})
    assert rows[0].fix == "pa services restart assistant" and rows[1].fix == "pa services up voice"
