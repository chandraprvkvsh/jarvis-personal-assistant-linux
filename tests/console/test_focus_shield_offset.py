# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""with PA_CONSOLE_PORT_OFFSET=20000 every advice answer began "Focus shield unreachable": the assistant
polled 28768 (the legacy standalone focus-shield port + offset) while the console's Work app serves Focus Shield on
28767. And a `pa serve` started with an offset but no PA_PORT_* fell back to the LIVE apps' default ports."""

from __future__ import annotations

import json
import os

import pytest

from personal_assistant import paths, ports
from personal_assistant.console.cli import _sup

OFF = 20000


@pytest.fixture
def offset(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith("PA_PORT"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    return tmp_path


def _work_record(port: int) -> None:
    run = paths.base_data_dir() / "console" / "run"
    run.mkdir(parents=True, exist_ok=True)
    (run / "work.json").write_text(json.dumps({"pid": os.getpid(), "port": port}))


def test_console_child_gets_the_work_apps_port(offset, monkeypatch):
    monkeypatch.setenv(
        "PA_PORT_FOCUS_SHIELD", str(8768 + OFF)
    )  # what the installer's jarvis.env first carried
    s = _sup()
    env = s._env(s.registry.get("assistant"))
    assert env["PA_PORT_FOCUS_SHIELD"] == env["PA_PORT_BUSINESS_HUB"] == str(8767 + OFF)


def test_direct_serve_with_offset_never_falls_back_to_live_ports(offset):
    assert ports.focus_shield_port(probe=lambda _p: False) == (8767 + OFF, "default (the Work app)")
    assert ports.port("momentum") == 8765 + OFF
    assert ports.port("vitalis") == 8766 + OFF
    assert ports.port("business_hub") == 8767 + OFF
    assert ports.port("searxng") == ports.DEFAULT_PORTS["searxng"]  # the search service is not shifted
    seen: list[int] = []
    ports.focus_shield_port(probe=lambda p: seen.append(p) or False)
    assert seen == [8767 + OFF, 8768 + OFF]  # the live 8767/8768 are never probed


def test_stale_legacy_setting_loses_to_the_running_work_app(offset, monkeypatch):
    monkeypatch.setenv("PA_PORT_FOCUS_SHIELD", str(8768 + OFF))
    _work_record(8767 + OFF)
    p, how = ports.focus_shield_port(probe=lambda _p: False)
    assert p == 8767 + OFF and "old standalone" in how
    assert ports.port("focus_shield") == 8767 + OFF


def test_any_other_explicit_setting_still_wins(offset, monkeypatch):
    monkeypatch.setenv("PA_PORT_FOCUS_SHIELD", "29999")
    _work_record(8767 + OFF)
    assert ports.focus_shield_port(probe=lambda _p: False) == (29999, "setting")
    monkeypatch.setenv("PA_PORT_MOMENTUM", "29001")
    assert ports.port("momentum") == 29001


def test_without_offset_nothing_changes(monkeypatch):
    monkeypatch.delenv("PA_CONSOLE_PORT_OFFSET", raising=False)
    for k in list(os.environ):
        if k.startswith("PA_PORT"):
            monkeypatch.delenv(k, raising=False)
    assert ports.port("momentum") == 8765
    assert ports.focus_shield_port(probe=lambda _p: False) == (8767, "default (the Work app)")
    assert ports.configured_port("momentum") == 8765


@pytest.mark.parametrize("bad", ["2_0000", "abc", "60000"])
def test_bad_or_overflowing_offset_never_falls_back_to_live_ports(offset, monkeypatch, bad):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", bad)
    with pytest.raises(ValueError):
        ports.port("momentum")
    with pytest.raises(ValueError):
        ports.focus_shield_port(probe=lambda _p: False)


def test_probe_cache_is_per_offset(offset, monkeypatch):
    monkeypatch.setattr(ports, "_probing_allowed", lambda: True)
    monkeypatch.setattr(ports, "_PROBED", {})
    answers = {8767: True, 8767 + OFF: False, 8768 + OFF: True}
    monkeypatch.setattr(ports, "_http_probe", lambda p: answers.get(p, False))
    monkeypatch.delenv("PA_CONSOLE_PORT_OFFSET")
    assert ports.focus_shield_port() == (8767, "found answering")  # live install, no offset
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    assert ports.focus_shield_port() == (8768 + OFF, "found answering")  # not the cached live answer
    seen: list[int] = []
    monkeypatch.setattr(ports, "_http_probe", lambda p: seen.append(p) or False)
    ports.configured_port("focus_shield")
    assert seen == []  # the unshifted (live) ports are never probed under an offset
