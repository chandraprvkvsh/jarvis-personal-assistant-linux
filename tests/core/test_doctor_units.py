# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`pa doctor` named `personal-assistant` and said "no unit file yet" although the installer wrote
`jarvis-console.service`; voicelog said "<python> was not found" when only its folder was missing; the backup advice
did not cover every app folder that holds the user's data.

Units: both names are detected; enabled/active come from read-only `systemctl --user is-enabled / is-active` (injected
here: no systemctl runs in tests). The restart hint names the unit that is really there."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from personal_assistant.agent import doctor_system
from personal_assistant.console.registry import Service


@pytest.fixture
def units(tmp_path, monkeypatch):
    d = tmp_path / "home" / ".config" / "systemd" / "user"
    d.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "home" / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / "data"))
    return d


def _ctl(state):
    calls = []

    def run(args):
        calls.append(tuple(args))
        assert args[0] == "systemctl" and args[1] == "--user" and args[2] in ("is-enabled", "is-active")
        return state.get((args[2], args[3]), "")

    run.calls = calls
    return run


def test_the_jarvis_console_unit_is_found_and_named(units):
    (units / "jarvis-console.service").write_text("[Service]\n")
    ctl = _ctl(
        {
            ("is-enabled", "jarvis-console.service"): "enabled",
            ("is-active", "jarvis-console.service"): "active",
        }
    )
    found = doctor_system.assistant_units(run=ctl)
    assert [(u.name, u.present, u.enabled, u.active) for u in found] == [
        ("jarvis-console", True, "enabled", "active"),
        ("personal-assistant", False, "", ""),
    ]
    assert doctor_system.web_unit_name(found) == "jarvis-console"
    assert doctor_system.restart_web(found) == "systemctl --user restart jarvis-console"
    assert all(c[2] in ("is-enabled", "is-active") for c in ctl.calls)  # read-only queries only


def test_autostart_row_says_which_unit_and_its_state(units, monkeypatch):
    from personal_assistant.firstrun import check

    (units / "jarvis-console.service").write_text("[Service]\n")
    monkeypatch.setattr(
        doctor_system,
        "_systemctl",
        _ctl(
            {
                ("is-enabled", "jarvis-console.service"): "disabled",
                ("is-active", "jarvis-console.service"): "inactive",
            }
        ),  # fmt: skip
    )
    it = check._autostart(None)
    assert "jarvis-console" in it.detail and "disabled" in it.detail and "no unit file" not in it.detail
    assert it.status == "todo" and "systemctl --user enable --now jarvis-console.service" in (it.fix or "")
    monkeypatch.setattr(
        doctor_system,
        "_systemctl",
        _ctl(
            {
                ("is-enabled", "jarvis-console.service"): "enabled",
                ("is-active", "jarvis-console.service"): "active",
            }
        ),  # fmt: skip
    )
    it = check._autostart(None)
    assert it.status == "ok" and "jarvis-console" in it.detail and "enabled" in it.detail


def test_no_unit_at_all_still_says_so(units, monkeypatch):
    from personal_assistant.firstrun import check

    monkeypatch.setattr(doctor_system, "_systemctl", _ctl({}))
    it = check._autostart(None)
    assert it.status == "todo" and "no unit file" in it.detail


def test_voicelog_missing_folder_is_not_called_a_missing_program(tmp_path):
    svc = Service("voicelog", "Voicelog", "tool", (sys.executable, "-m", "http.server", "{port}"), tmp_path / "nope", 8790,
                  requires_dir=True, install_hint="clone voicelog next to your other projects")  # fmt: skip
    msg = svc.not_installed_message()
    assert (
        sys.executable not in msg
        and "was not found" in msg
        and "folder" in msg
        and str(tmp_path / "nope") in msg
    )


def test_backup_plan_lists_every_app_folder_with_owner_data(units, tmp_path):
    data = tmp_path / "home" / "data"
    for app in ("momentum", "focus-shield", "business-hub", "vitalis", "personal-assistant"):
        (data / app).mkdir(parents=True)
        (data / app / "app.db").write_bytes(b"")
    lines = doctor_system.backup_plan()
    text = "\n".join(lines)
    for app in ("momentum", "focus-shield", "business-hub", "vitalis", "personal-assistant"):
        assert f"tar -C {data} " in text and f" {app}\n" in text + "\n", app
    assert "tar" in text
    assert all(Path(p).exists() for p in doctor_system.backup_dirs())


def test_pa_status_fix_names_the_installed_unit():
    from personal_assistant.agent import status

    rows = status.build({"web": {"up": False}, "restart_web": "systemctl --user restart jarvis-console"})
    web = next(r for r in rows if r.label == "web")
    assert web.fix == "systemctl --user restart jarvis-console"
