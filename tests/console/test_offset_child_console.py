# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The web app a console starts on shifted ports did not know about the offset. Its own Console panel then
worked out the UNSHIFTED ports (8765, 8766, ...), showed every app as "Refused: protected port", and kept its records
in a second console folder inside the sandbox, so it could not see what the console had started.

Now the console tells that one child the offset, and a process running inside a console sandbox uses the console's own
folder. Sockets are replaced by a spy that refuses, so nothing leaves the test process."""

from __future__ import annotations

import os
import socket

import pytest

from personal_assistant import paths, ports
from personal_assistant.console import supervisor
from personal_assistant.console.supervisor import REFUSED, Supervisor

pytestmark = pytest.mark.enable_socket  # every test uses `spy`, which refuses at socket.connect

OFF = 19905
DEFAULTS = set(ports.DEFAULT_PORTS.values()) | {
    ports.ASSISTANT_DEFAULT_PORT,
    ports.WORK_APP_PORT,
    ports.OWNER_WELLBEING_PORT,
    ports.LEGACY_SEARXNG_PORT,
    8790,  # voicelog
}


@pytest.fixture(autouse=True)
def spy(monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    for k in [k for k in os.environ if k.startswith("PA_PORT") or k == "PA_VOICELOG_PORT"]:
        monkeypatch.delenv(k)
    seen: list[int] = []

    def refuse(self, address, *a, **k):
        if isinstance(address, tuple):
            seen.append(int(address[1]))
        raise ConnectionRefusedError(111, "refused by the test spy")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, address, *a, **k: refuse(self, address))
    return seen


def _parent(tmp_path):
    return Supervisor(root=tmp_path / "console", kill_switch=lambda: False)


def _become_child(monkeypatch, env):
    """This process now has exactly the environment the console gave its assistant child."""
    for k in [k for k in os.environ if k.startswith(("PA_", "XDG_"))]:
        monkeypatch.delenv(k)
    for k, v in env.items():
        if k.startswith(("PA_", "XDG_")):
            monkeypatch.setenv(k, v)


def test_only_the_assistant_child_is_told_the_offset(tmp_path):
    sup = _parent(tmp_path)
    env = sup._env(sup.registry.get("assistant"))
    assert env["PA_CONSOLE_PORT_OFFSET"] == str(OFF) and env["PA_PORT"] == str(8780 + OFF)
    for sid in ("planner", "vitalis", "work"):
        assert "PA_CONSOLE_PORT_OFFSET" not in sup._env(sup.registry.get(sid))


def test_the_child_sees_the_same_console_same_ports_and_same_data(tmp_path, monkeypatch):
    sup = _parent(tmp_path)
    want = {s.id: supervisor.effective_port(s) for s in sup.registry.all()}
    data = tmp_path / "console" / "sandbox" / "data" / paths.APP_NAME
    _become_child(monkeypatch, sup._env(sup.registry.get("assistant")))
    child = Supervisor(kill_switch=lambda: False)
    assert child.root == sup.root  # one console: the same records, locks and sandbox
    assert paths.console_sandbox() is None and paths.data_dir() == data
    assert {s.id: supervisor.effective_port(s) for s in child.registry.all()} == want
    assert ports.assistant_port() == 8780 + OFF
    assert ports.port("momentum") == 8765 + OFF and ports.port("vitalis") == 8766 + OFF
    from personal_assistant.adapters.voicelog import VoicelogAdapter

    assert VoicelogAdapter().port == 8790 + OFF  # the offset once, not twice
    first = sup._env(sup.registry.get("assistant"))
    grandchild = child._env(child.registry.get("assistant"))  # what the panel would hand an app it starts
    same = [
        k for k in first if k.startswith("PA_PORT") or k in ("PA_VOICELOG_PORT", "PA_CONSOLE_PORT_OFFSET")
    ]
    assert {k: grandchild[k] for k in same} == {k: first[k] for k in same}
    assert grandchild["XDG_DATA_HOME"] == str(
        tmp_path / "console" / "sandbox" / "data"
    )  # no sandbox inside the sandbox


def test_the_childs_panel_refuses_nothing_and_never_touches_a_default_port(tmp_path, monkeypatch, spy):
    sup = _parent(tmp_path)
    _become_child(monkeypatch, sup._env(sup.registry.get("assistant")))
    rows = Supervisor(kill_switch=lambda: False).status("all")
    refused = [(r.id, r.detail) for r in rows if r.state == REFUSED]
    assert refused == []
    assert all(r.port is None or r.port not in DEFAULTS for r in rows), [(r.id, r.port) for r in rows]
    assert not DEFAULTS & set(spy), spy


def test_the_focus_shield_lookup_reads_the_consoles_record_from_inside_the_sandbox(tmp_path, monkeypatch):
    import json

    sup = _parent(tmp_path)
    run = sup.root / "run"
    run.mkdir(parents=True)
    (run / "work.json").write_text(json.dumps({"pid": os.getpid(), "port": 8767 + OFF}))
    env = sup._env(sup.registry.get("assistant"))
    env.pop("PA_PORT_FOCUS_SHIELD")  # leave only the record to go by
    _become_child(monkeypatch, env)
    assert ports.focus_shield_port(probe=lambda _p: False) == (8767 + OFF, "console (work)")
