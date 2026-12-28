# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""With PA_PORT_MOMENTUM=29500 and PA_CONSOLE_PORT_OFFSET=20735, the console started the Planner on 29500
(8765 + 20735) but told the assistant to poll 50235 (29500 + 20735: the offset applied twice). And in offset mode the
console-started assistant used a different database from the one `pa` commands used.

Now: a sibling port handed to a child is the port the console really runs that sibling on (its registry service, offset
applied once); only a sibling the console does not run falls back to PA_PORT_<NAME> + offset. All children share ONE
sandbox (data, config), and a `pa` command run with the same offset resolves the same data folder and database."""

from __future__ import annotations

import sys
from pathlib import Path

from personal_assistant import paths
from personal_assistant.console import supervisor
from personal_assistant.console.registry import Registry, Service, load_registry
from personal_assistant.console.supervisor import Supervisor

OFF = 20735


def _sup(tmp_path, reg=None):
    return Supervisor(reg or load_registry(), root=tmp_path / "c", kill_switch=lambda: False)


def _assistant():
    return Service(
        "assistant", "Assistant desk", "desk", (sys.executable, "-c", "pass"), None, 8780, port_env="PA_PORT"
    )


def test_sibling_ports_are_where_the_console_runs_them_offset_once(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    monkeypatch.setenv("PA_PORT_MOMENTUM", "29500")  # the user pointed the CLI at the shifted Planner
    sup = _sup(tmp_path)
    planner = supervisor.effective_port(sup.registry.get("planner"))
    work = supervisor.effective_port(sup.registry.get("work"))
    assert planner == 29500 and work == 8767 + OFF
    env = sup._env(sup.registry.get("assistant"))
    assert env["PA_PORT_MOMENTUM"] == "29500"  # was 50235
    assert env["PA_PORT_VITALIS"] == str(8766 + OFF)
    assert (
        env["PA_PORT_BUSINESS_HUB"] == env["PA_PORT_FOCUS_SHIELD"] == str(work)
    )  # both live in the Work app
    assert env["PA_PORT"] == str(8780 + OFF)


def test_a_sibling_the_console_does_not_run_keeps_the_override_plus_offset(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "20000")
    monkeypatch.setenv("PA_PORT_MOMENTUM", "9001")
    env = _sup(tmp_path, Registry({"assistant": _assistant()}))._env(_assistant())
    assert env["PA_PORT_MOMENTUM"] == "29001"


def test_every_child_shares_one_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    sup = _sup(tmp_path)
    envs = [sup._env(sup.registry.get(s)) for s in ("planner", "work", "vitalis", "assistant")]
    assert len({e["XDG_DATA_HOME"] for e in envs}) == 1 and len({e["XDG_CONFIG_HOME"] for e in envs}) == 1
    assert Path(envs[0]["XDG_DATA_HOME"]) == tmp_path / "c" / "sandbox" / "data"


def test_pa_commands_use_the_same_data_folder_as_the_console_started_server(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    real = paths.base_data_dir()
    sup = Supervisor(load_registry(), kill_switch=lambda: False)  # the default root, as `pa console` uses
    assert sup.root == real / "console"  # never inside the sandbox it creates
    child = Path(sup._env(sup.registry.get("assistant"))["XDG_DATA_HOME"])
    assert paths.data_dir() == child / "personal-assistant"
    assert paths.db_path() == child / "personal-assistant" / "assistant.db"
    assert paths.sibling_data_dir("momentum") == child / "momentum"  # the Planner the server reads
    # the child itself (XDG_DATA_HOME = the sandbox, no offset variable) resolves the same folder
    monkeypatch.delenv("PA_CONSOLE_PORT_OFFSET")
    monkeypatch.setenv("XDG_DATA_HOME", str(child))
    assert paths.data_dir() == child / "personal-assistant"
    # an inherited offset inside the sandbox never nests a second sandbox
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    assert paths.data_dir() == child / "personal-assistant"


def test_live_ports_or_no_offset_change_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("PA_CONSOLE_PORT_OFFSET")
    assert paths.data_dir() == paths.base_data_dir()
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFF))
    monkeypatch.setenv("PA_CONSOLE_ALLOW_LIVE_PORTS", "1")
    assert paths.data_dir() == paths.base_data_dir()
    monkeypatch.setenv("PA_PLANNER_DATA", str(tmp_path / "mine"))
    monkeypatch.delenv("PA_CONSOLE_ALLOW_LIVE_PORTS")
    assert paths.sibling_data_dir("momentum") == tmp_path / "mine"  # an explicit folder still wins
