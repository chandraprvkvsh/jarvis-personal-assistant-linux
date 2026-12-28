# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""One launch path: once jarvis.service is installed, `pa app` and "Start at login" defer to it. The app never
starts a second assistant through the console supervisor and never keeps its own login entry next to the unit.
Fakes only: no systemctl, browser, process or port is touched."""

from __future__ import annotations

import subprocess

import pytest

from personal_assistant.appshell import desktop, launcher, service_mode

from .test_launcher import FakeSup, make


class FakeSvc:
    UNIT_NAME = "jarvis.service"

    def __init__(self, installed=True, start_ok=True, enable_ok=True):
        self._installed, self.start_ok, self.enable_ok = installed, start_ok, enable_ok
        self.calls: list[str] = []

    def installed(self):
        return self._installed

    def assistant_base(self):
        return "http://127.0.0.1:28610"

    def start(self):
        self.calls.append("start")
        return self.start_ok

    def ensure_apps(self):
        self.apps_asked = True
        return True

    def set_enabled(self, on):
        self.calls.append(f"enable={on}")
        return self.enable_ok, "jarvis.service starts at login" if on else "off"


def _with_svc(L, svc):
    L.svc = svc
    return L


def test_open_uses_the_service_and_never_the_supervisor(home):
    up: list[bool] = []
    L, sup, rec = make(home, healthy=lambda base: bool(up) and base.endswith(":28610"))
    svc = FakeSvc()
    orig_start = svc.start

    def start():
        up.append(True)
        return orig_start()

    svc.start = start
    _with_svc(L, svc)
    assert L.open() == 0
    assert svc.calls == ["start"] and sup.calls == []  # the unit started it; no second copy
    st = launcher.read_state()
    assert st["base"] == "http://127.0.0.1:28610" and st["service"] and st["started"] == []
    L.stop()
    assert sup.calls == [] and any("pa services down" in m for m in rec["out"])


def test_service_already_up_starts_nothing(home):
    L, sup, _ = make(home, healthy=lambda base: True)
    svc = _with_svc(L, FakeSvc()).svc
    assert L.open(background=True) == 0
    assert svc.calls == [] and sup.calls == []


def test_service_that_fails_to_start_is_reported(home):
    L, sup, rec = make(home, healthy=lambda base: False)
    _with_svc(L, FakeSvc(start_ok=False))
    assert L.open() == 1
    assert sup.calls == [] and any("could not start jarvis.service" in m for m in rec["out"])


def test_without_the_unit_the_supervisor_path_is_unchanged(home):
    L, sup, _ = make(home, sup=FakeSup())
    _with_svc(L, FakeSvc(installed=False))
    assert L.open(apps=False) == 0
    assert ("start", "assistant") in sup.calls


def test_login_start_enables_the_unit_and_removes_the_app_entry(home):
    # an older app login entry exists: it must go, or two launchers start at login
    assert desktop.autostart(True, lambda s: None, lambda s: None, svc=FakeSvc(installed=False)) == 0
    assert desktop.autostart_path().is_file()
    svc = FakeSvc()
    out: list[str] = []
    assert desktop.autostart(True, out.append, out.append, svc=svc) == 0
    assert svc.calls == ["enable=True"] and not desktop.autostart_path().exists()
    assert desktop.autostart(False, out.append, out.append, svc=svc) == 0
    assert svc.calls[-1] == "enable=False" and not desktop.autostart_path().exists()


def test_login_start_failure_is_an_error(home):
    errs: list[str] = []
    assert desktop.autostart(True, lambda s: None, errs.append, svc=FakeSvc(enable_ok=False)) == 1
    assert errs and errs[0].startswith("error:")


def test_unit_path_and_systemctl_calls(home):
    assert service_mode.unit_path() == home / ".config" / "systemd" / "user" / "jarvis.service"
    assert not service_mode.installed()
    service_mode.unit_path().parent.mkdir(parents=True)
    service_mode.unit_path().write_text("[Unit]\n")
    assert service_mode.installed()
    seen: list[list[str]] = []

    def run(argv):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="enabled\n", stderr="")

    assert service_mode.start(run) and service_mode.enabled(run)
    assert service_mode.set_enabled(False, run)[0]
    assert [a[1:] for a in seen] == [
        ["--user", "start", "jarvis.service"],
        ["--user", "is-enabled", "jarvis.service"],
        ["--user", "disable", "jarvis.service"],
    ]


@pytest.mark.parametrize(
    ("error", "started"),
    [(subprocess.TimeoutExpired("systemctl", 60), True), (FileNotFoundError("systemctl"), False)],
)
def test_a_slow_or_missing_systemctl_never_raises(home, error, started):
    def run(argv):
        raise error

    assert service_mode.start(run) is started  # slow: still starting, the launcher waits for the assistant


def test_assistant_base_comes_from_the_catalogue(home):
    assert service_mode.assistant_base() == "http://127.0.0.1:28610"


@pytest.mark.parametrize("enabled", [True, False])
def test_settings_page_shows_the_service(home, monkeypatch, enabled):
    from personal_assistant.web import jarvis_settings

    monkeypatch.setattr(service_mode, "installed", lambda: True)
    monkeypatch.setattr(service_mode, "enabled", lambda: enabled)
    st = jarvis_settings._autostart_state()
    assert st["on"] is enabled and st["service"] == "jarvis.service"


def test_opening_jarvis_asks_for_the_apps_it_answers_from(home, monkeypatch):
    L, _sup, _ = make(home, healthy=lambda base: True)
    svc = _with_svc(L, FakeSvc()).svc
    assert L.open(background=True) == 0 and svc.apps_asked

    from personal_assistant.services import daemon

    sent: list[dict] = []
    monkeypatch.setattr(daemon, "request", lambda msg, timeout=0: sent.append(msg) or {"ok": True})
    assert service_mode.ensure_apps() is True
    assert sent == [{"op": "up", "names": ["planner", "vitalis"]}]

    def gone(msg, timeout=0):
        raise OSError("no manager")

    monkeypatch.setattr(daemon, "request", gone)
    assert service_mode.ensure_apps() is False  # the window opens either way
