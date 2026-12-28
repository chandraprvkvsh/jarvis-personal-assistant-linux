# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A sandbox run with PA_CONSOLE_PORT_OFFSET and no PA_PORT sent `pa app` (health GET, then /auth) to the
assistant's DEFAULT port, 8780: on the user's machine that is the live assistant. The offset now moves the assistant's
own default port like every sibling's, for every local client (`pa app`, `pa open`, `pa approve`, doctor, the voice
daemon).

Every test here replaces socket.connect with a spy that records the address and refuses, so nothing leaves the test
process whatever the code under test does."""

from __future__ import annotations

import socket

import pytest

from personal_assistant import ports

# pytest-socket is switched off here so the code reaches socket.connect; every test uses `spy`, which refuses there
pytestmark = pytest.mark.enable_socket

OFF = 19905  # 8780 + 19905 = 28685
SHIFTED = ports.ASSISTANT_DEFAULT_PORT + OFF
DEFAULTS = set(ports.DEFAULT_PORTS.values()) | {
    ports.ASSISTANT_DEFAULT_PORT,
    ports.WORK_APP_PORT,
    ports.OWNER_WELLBEING_PORT,
    ports.LEGACY_SEARXNG_PORT,
}


@pytest.fixture(autouse=True)
def spy(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    for name, sub in (
        ("DATA", ".local/share"),
        ("CONFIG", ".config"),
        ("STATE", ".local/state"),
        ("CACHE", ".c"),
    ):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(h / sub))
    rt = tmp_path / "run"
    rt.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(rt))
    for k in ("PA_PORT", "PA_CONSOLE_ALLOW_LIVE_PORTS", "PA_DOCTOR_SANDBOX"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    seen: list[int] = []

    def refuse(self, address, *a, **k):
        if isinstance(address, tuple):
            seen.append(int(address[1]))
        raise ConnectionRefusedError(111, "refused by the test spy")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, address, *a, **k: refuse(self, address))
    return seen


def test_the_assistants_default_port_moves_with_the_offset(spy, monkeypatch):
    assert ports.assistant_port() == SHIFTED
    assert ports.assistant_url() == f"http://127.0.0.1:{SHIFTED}"
    assert f"http://127.0.0.1:{SHIFTED}" in ports.ASSISTANT_ORIGINS
    monkeypatch.setenv("PA_PORT", "28686")  # an explicit port still wins, unshifted
    assert ports.assistant_port() == 28686
    monkeypatch.setenv("PA_PORT", "99")  # unusable: the fallback is the shifted port, not 8780
    assert ports.assistant_port() == SHIFTED and f"using {SHIFTED} instead" in (
        ports.assistant_port_problem() or ""
    )
    monkeypatch.delenv("PA_PORT")
    monkeypatch.delenv("PA_CONSOLE_PORT_OFFSET")
    assert ports.assistant_port() == ports.ASSISTANT_DEFAULT_PORT  # no offset: unchanged


@pytest.mark.parametrize("bad", ["abc", "-5", "2_0000", "60001", "57000"])
def test_a_bad_offset_is_never_read_as_no_offset(spy, monkeypatch, bad):
    """ "abc" as "0" would send a sandbox to 8780. 57000 is a valid offset that puts 8780 past 65535."""
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", bad)
    with pytest.raises(ValueError, match="PA_CONSOLE_PORT_OFFSET"):
        ports.assistant_port()


def test_pa_app_status_and_window_checks_connect_only_to_the_shifted_port(spy):
    from personal_assistant.appshell.launcher import Launcher

    lines: list[str] = []
    la = Launcher(out=lines.append)
    assert "not running" in la.status_line()
    assert la._window_usable({"pid": 1}) is False
    assert spy and set(spy) == {SHIFTED}, spy
    assert not DEFAULTS & set(spy)


def test_pa_app_start_checks_only_the_shifted_port_before_it_starts_anything(spy):
    from personal_assistant.appshell.launcher import Launcher

    class NoStart:
        def __getattr__(self, name):
            raise AssertionError(f"the test must not start anything (supervisor.{name})")

    la = Launcher(sup_factory=NoStart, out=lambda _m: None, sleep=lambda _s: None)
    with pytest.raises(AssertionError, match="must not start"):
        la._ensure_stack({}, apps=False)
    assert spy and set(spy) == {SHIFTED}, spy


def test_doctor_and_approve_follow_the_offset(spy):
    from personal_assistant.agent import doctor_system

    row = doctor_system.web_service(unit=lambda: None)
    text = str(row)
    assert str(SHIFTED) in text and str(ports.ASSISTANT_DEFAULT_PORT) not in text
    assert spy and set(spy) == {SHIFTED}, spy


@pytest.mark.parametrize("argv", [["app", "status"], ["doctor"], ["open"]])
def test_a_bad_offset_is_one_plain_line_and_contacts_nothing(spy, monkeypatch, capsys, argv):
    from personal_assistant import cli

    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "abc")
    monkeypatch.setenv("PA_DOCTOR_SANDBOX", "1")
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert "PA_CONSOLE_PORT_OFFSET must be an integer" in err and "Traceback" not in err
    assert not DEFAULTS & set(spy), spy
