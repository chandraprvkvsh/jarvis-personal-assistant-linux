# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""menu entry, login entry, systemd units and GNOME shortcuts written from an isolated install (own XDG
folders and offset ports, started through a wrapper like `jpa`) must start Jarvis with that same isolation, never the
bare `pa` that falls back to the live install's folders and port 8780."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from personal_assistant import isolation
from personal_assistant.appshell import desktop
from personal_assistant.coexist import hotkey
from personal_assistant.packaging import service as pa_service
from personal_assistant.voice.native import service as voice_service

CANARY = "integ3-canary-value-never-copied"


@pytest.fixture
def iso(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / "inst"
    for k, sub in (
        ("XDG_DATA_HOME", "data"),
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_STATE_HOME", "state"),
        ("XDG_CACHE_HOME", "cache"),
    ):
        (root / sub).mkdir(parents=True)
        monkeypatch.setenv(k, str(root / sub))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "20000")
    monkeypatch.setenv("PA_PORT", "28780")
    monkeypatch.setenv("PA_PORT_FOCUS_SHIELD", "28767")
    monkeypatch.setenv("PA_PLANNER_DATA", str(root / "planner"))
    monkeypatch.setenv("LLM_API_KEY", CANARY)
    monkeypatch.setenv("LLM_BASE_URL", "http://10.0.0.5:8000/v1")
    monkeypatch.setenv("PA_SOMETHING_ELSE", "x")
    monkeypatch.delenv("PA_LAUNCHER", raising=False)
    return root


def _wrapper(root: Path) -> Path:
    w = root / "bin" / "jpa"
    w.parent.mkdir(parents=True)
    w.write_text("#!/bin/sh\nexit 0\n")
    w.chmod(0o755)
    return w


def test_allow_list_only_folders_and_ports(iso):
    env = isolation.pinned_env()
    assert set(env) == {
        "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME",
        "PA_CONSOLE_PORT_OFFSET", "PA_PORT", "PA_PORT_FOCUS_SHIELD", "PA_PLANNER_DATA",
    }  # fmt: skip
    assert CANARY not in repr(env) and "LLM_BASE_URL" not in env


@pytest.mark.parametrize(
    ("k", "v"),
    [
        ("XDG_DATA_HOME", "/a b/x"),
        ("XDG_DATA_HOME", "rel/x"),
        ("PA_PORT", "80;rm"),
        ("PA_PLANNER_DATA", "/x$(id)"),
    ],
)
def test_unsafe_values_are_refused_not_quoted(iso, monkeypatch, k, v):
    monkeypatch.setenv(k, v)
    with pytest.raises(isolation.IsolationError):
        isolation.pinned_env()


def test_menu_and_login_entries_pin_the_install(iso):
    entry = desktop.render_desktop([*desktop.pa_argv(), "app"])
    exec_line = next(x for x in entry.splitlines() if x.startswith("Exec="))
    assert exec_line.startswith("Exec=/usr/bin/env ")
    for needle in (f"XDG_DATA_HOME={iso / 'data'}", f"XDG_CONFIG_HOME={iso / 'config'}", "PA_PORT=28780",
                   "PA_CONSOLE_PORT_OFFSET=20000", "PA_PORT_FOCUS_SHIELD=28767"):  # fmt: skip
        assert needle in exec_line
    assert exec_line.endswith(" app") and CANARY not in entry
    assert desktop.validate_desktop(entry) == []
    assert desktop.autostart(True, lambda _s: None, lambda _s: None) == 0
    body = desktop.autostart_path().read_text()
    assert f"XDG_DATA_HOME={iso / 'data'}" in body and "app --background" in body


def test_launcher_wins_everywhere(iso, monkeypatch):
    w = _wrapper(iso)
    monkeypatch.setenv("PA_LAUNCHER", str(w))
    assert desktop.pa_argv() == [str(w)]
    assert hotkey.pa_command() == str(w)
    unit = pa_service.make_plan(platform="linux").content
    assert f"ExecStart={w} serve" in unit
    vunit = voice_service.make_plan(platform="linux").content
    assert f"ExecStart={w} voice" in vunit


def test_bad_launcher_is_an_error(iso, monkeypatch):
    monkeypatch.setenv("PA_LAUNCHER", str(iso / "missing"))
    with pytest.raises(desktop.DesktopError):
        desktop.pa_argv()
    lines: list[str] = []
    rc = hotkey.run_cli(mode="print", dry_run=False, yes=False, pa_path=None, ptt="<Super>F9", stop="<Super>F10",
                        run=lambda _a: "", platform="linux", out=lines.append)  # fmt: skip
    assert rc == 2 and "PA_LAUNCHER" in lines[0]


@pytest.mark.parametrize("make", [pa_service.make_plan, voice_service.make_plan])
def test_units_carry_environment_lines(iso, make):
    unit = make(platform="linux", exec_start="/opt/pa/bin/pa").content
    assert f"Environment=XDG_DATA_HOME={iso / 'data'}" in unit
    assert f"Environment=XDG_CONFIG_HOME={iso / 'config'}" in unit
    assert "Environment=PA_PORT=28780" in unit and "Environment=PA_PORT_FOCUS_SHIELD=28767" in unit
    assert CANARY not in unit and "LLM_" not in unit
    lines = unit.splitlines()
    assert lines.index(next(x for x in lines if x.startswith("Environment=XDG"))) < lines.index("[Install]")


def test_hotkey_binds_pinned_pa_not_bare(iso):
    cmd = hotkey.pa_command()
    assert (
        cmd.startswith("/usr/bin/env ")
        and f"XDG_CONFIG_HOME={iso / 'config'}" in cmd
        and "PA_PORT=28780" in cmd
    )
    wants = hotkey.wanted(cmd)
    assert all(w.command.startswith("/usr/bin/env ") for w in wants)


def test_no_isolation_keeps_plain_pa(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("XDG_", "PA_PORT", "PA_CONSOLE")) or k.endswith("_DATA") or k == "PA_LAUNCHER":
            monkeypatch.delenv(k, raising=False)
    assert isolation.pa_argv()[0] != "/usr/bin/env"
    unit = pa_service.make_plan(platform="linux", exec_start="/opt/pa/bin/pa").content
    assert "Environment=XDG" not in unit and "ExecStart=/opt/pa/bin/pa serve" in unit
