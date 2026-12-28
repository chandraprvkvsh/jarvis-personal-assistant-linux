"""with jarvis.service installed, every local client finds Jarvis and its apps on the catalogue's ports.

Found on a fresh `install-linux.sh --all` install: the launcher pins no port, so `pa doctor`, `pa open`, `pa app status`
and `pa approve` looked for the assistant on 8780 and the apps on 8765-8769 (the OLD live apps), while jarvis.service
ran them on the catalogue ports."""

from __future__ import annotations

import pytest

from personal_assistant import ports
from personal_assistant.appshell import service_mode


@pytest.fixture
def svc(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
    for k in (
        "PA_PORT",
        "PA_CONSOLE_PORT_OFFSET",
        "JARVIS_SERVICES_FILE",
        *(f"PA_PORT_{n.upper()}" for n in ports.DEFAULT_PORTS),
    ):
        monkeypatch.delenv(k, raising=False)
    ports._SERVICE_CACHE.clear()

    def install(override: str | None = None) -> None:
        unit = service_mode.unit_path()
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text("[Service]\nExecStart=/x/pa services run\n")
        if override is not None:
            (cfg / "jarvis").mkdir(exist_ok=True)
            (cfg / "jarvis" / "services.toml").write_text(override)
        ports._SERVICE_CACHE.clear()

    yield install
    ports._SERVICE_CACHE.clear()


def test_without_the_unit_nothing_changes(svc):
    assert ports.assistant_port() == 8780
    assert ports.port("momentum") == 8765 and ports.port("daybook") == 8769
    assert ports.focus_shield_port(probe=lambda _p: False) == (8767, "default (the Work app)")


def test_with_the_unit_clients_use_the_catalogue_ports(svc):
    svc()
    assert ports.assistant_port() == 28610 and ports.assistant_url() == "http://127.0.0.1:28610"
    assert (
        "http://127.0.0.1:28610" in ports.ASSISTANT_ORIGINS
        and "http://127.0.0.1:8780" not in ports.ASSISTANT_ORIGINS
    )
    assert [ports.port(n) for n in ("momentum", "vitalis", "business_hub", "daybook", "wellbeing", "searxng")] == [
        28601, 28602, 28603, 28604, 28310, 28888]  # fmt: skip
    assert ports.focus_shield_port(probe=lambda _p: False) == (28603, "jarvis.service (work)")
    assert ports.port("focus_shield") == 28603


def test_owner_override_is_followed_and_reread_when_it_changes(svc):
    svc("[service.assistant]\nport = 28685\n[service.planner]\nport = 28686\n")
    assert (
        ports.assistant_port() == 28685 and ports.port("momentum") == 28686 and ports.port("vitalis") == 28602
    )
    import os

    p = service_mode.unit_path().parents[2] / "jarvis" / "services.toml"
    p.write_text("[service.assistant]\nport = 28687\n")
    os.utime(p, (1, 1))  # a different mtime even on a coarse clock
    assert ports.assistant_port() == 28687 and ports.port("momentum") == 28601


def test_explicit_settings_still_win(svc, monkeypatch):
    svc()
    monkeypatch.setenv("PA_PORT", "28999")
    monkeypatch.setenv("PA_PORT_MOMENTUM", "28998")
    monkeypatch.setenv("PA_PORT_FOCUS_SHIELD", "28997")
    assert ports.assistant_port() == 28999 and ports.port("momentum") == 28998
    assert ports.focus_shield_port(probe=lambda _p: False) == (28997, "setting")


def test_an_offset_install_keeps_its_shifted_ports(svc, monkeypatch):
    svc()
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "20000")
    assert ports.port("momentum") == 28765 and ports.focus_shield_port(probe=lambda _p: False)[0] == 28767


def test_a_broken_override_uses_the_built_in_catalogue_not_the_old_live_ports(svc, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "nostate"))
    monkeypatch.delenv("JARVIS_STATE_DIR", raising=False)
    svc("this is not toml [")
    assert ports.assistant_port() == 28610 and ports.port("momentum") == 28601


def test_a_symlinked_unit_does_not_count(svc, tmp_path):
    unit = service_mode.unit_path()
    unit.parent.mkdir(parents=True)
    (tmp_path / "real.service").write_text("x")
    unit.symlink_to(tmp_path / "real.service")
    assert ports.assistant_port() == 8780


def test_a_broken_override_falls_back_to_what_the_manager_last_ran_never_to_8780(svc, tmp_path, monkeypatch):
    """Seen live: with a damaged ~/.config/jarvis/services.toml, `pa app status` said "running at 127.0.0.1:8780" (the
    OLD live app's port) while jarvis.service kept running Jarvis on 28685."""
    import json

    svc("[service.assistant\nport = ")
    state = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    monkeypatch.delenv("JARVIS_STATE_DIR", raising=False)
    (state / "jarvis").mkdir(parents=True)
    rows = [
        {"name": "assistant", "port": 28685},
        {"name": "planner", "port": 28686},
        {"name": "work", "port": "x"},
    ]
    (state / "jarvis" / "status.json").write_text(json.dumps({"services": rows}))
    assert ports.assistant_port() == 28685 and ports.port("momentum") == 28686
    assert ports.port("vitalis") == 28602  # not in the manager's list: the built-in catalogue's port
    assert ports.port("business_hub") == 28603  # a bad value in the file is not used
    # no status file either: the built-in catalogue, still never the old live ports
    (state / "jarvis" / "status.json").unlink()
    ports._SERVICE_CACHE.clear()
    assert ports.assistant_port() == 28610 and ports.port("momentum") == 28601
