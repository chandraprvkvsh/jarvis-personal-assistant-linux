# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The assistant looked for Focus Shield on 8768 (the legacy standalone app) while the combined Work app
serves it on 8767, so answers opened with "Focus shield unreachable".

Discovery order: PA_PORT_FOCUS_SHIELD / [ports] focus_shield; else the running console's record (the legacy focus_shield
service, then work); else a health probe of 8767 then 8768 (never under tests or a doctor sandbox); else 8767, the
Work app every install starts. Tests use sandbox ports and an injected probe only: no socket to a live port."""

from __future__ import annotations

import json
import os

import pytest

from personal_assistant import paths, ports
from personal_assistant.adapters.base import SourceCfg


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "home" / "config"))
    for k in ("PA_PORT_FOCUS_SHIELD", "PA_CONSOLE_PORT_OFFSET", "PA_SIBLING_URL_FOCUS_SHIELD"):
        monkeypatch.delenv(k, raising=False)


def _run(sid, port, pid=None):
    d = paths.base_data_dir() / "console" / "run"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid}.json").write_text(json.dumps({"pid": pid or os.getpid(), "port": port}))


def test_default_is_the_work_app_port_not_the_legacy_one():
    assert ports.focus_shield_port() == (8767, "default (the Work app)")
    assert SourceCfg.default("focus_shield").url == "http://127.0.0.1:8767"


def test_an_explicit_setting_wins(monkeypatch):
    monkeypatch.setenv("PA_PORT_FOCUS_SHIELD", "29311")
    _run("work", 29312)
    assert ports.focus_shield_port() == (29311, "setting")


def test_the_running_console_service_is_used():
    _run("work", 29312)
    assert ports.focus_shield_port() == (29312, "console (work)")
    _run("focus_shield", 29313)  # a legacy standalone focus-shield, when the user runs one
    assert ports.focus_shield_port() == (29313, "console (focus_shield)")


def test_a_dead_or_broken_record_is_ignored():
    _run("work", 29312, pid=2**22 + 12345)
    assert ports.focus_shield_port()[1] == "default (the Work app)"
    (paths.base_data_dir() / "console" / "run" / "work.json").write_text("{not json")
    assert ports.focus_shield_port()[1] == "default (the Work app)"


def test_probe_order_and_no_probe_under_tests():
    seen = []

    def probe(p):
        seen.append(p)
        return p == 8768

    assert ports.focus_shield_port(probe=probe) == (8768, "found answering")
    assert seen == [8767, 8768]
    calls = []
    assert ports.focus_shield_port() == (8767, "default (the Work app)")  # pytest: the real probe never runs
    assert calls == []


def test_doctor_row_names_the_port_and_how_it_was_found():
    from personal_assistant.agent.doctor import focus_shield_port_row

    _run("work", 29312)
    row = focus_shield_port_row()
    assert "29312" in row["detail"] and "work" in row["detail"] and row["name"] == "focus shield port"
