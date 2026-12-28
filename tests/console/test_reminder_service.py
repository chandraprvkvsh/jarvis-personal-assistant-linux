# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The console runs the Planner's reminder clock (`momentum daemon`) as a managed child of the planner.

Fake programs only (a loopback server on 28xxx for the "planner", `sleep` for the "daemon"); sandboxed HOME/XDG."""

from __future__ import annotations

import json
import sys
import time

import pytest

from personal_assistant.console.registry import Service, load_registry
from personal_assistant.console.supervisor import RUNNING, STOPPED, Supervisor, sanitized_env

from .conftest import fake_service, mport
from .test_console_registry import write_cfg

pytestmark = pytest.mark.enable_socket


def test_reminders_service_follows_the_planner_by_default(sandbox):
    by = {s.id: s for s in load_registry().all()}
    r = by["reminders"]
    assert r.argv == ("momentum", "daemon") and r.port is None and r.kind == "core"
    assert r.follows == "planner"
    assert {"DBUS_SESSION_BUS_ADDRESS", "DISPLAY", "WAYLAND_DISPLAY"} <= set(r.env_allow)


def test_reminders_service_uses_the_planners_program_and_data(sandbox, tmp_path):
    data = tmp_path / "pdata"
    write_cfg(
        sandbox,
        "[console.services.planner]\n"
        'argv = ["/opt/suite/bin/momentum", "serve", "--port", "{port}"]\n'
        f'cwd = "{tmp_path}"\ndata_env = "MOMENTUM_DATA"\ndata_dir = "{data}"\n',
    )
    r = {s.id: s for s in load_registry().all()}["reminders"]
    assert r.argv == ("/opt/suite/bin/momentum", "daemon")
    assert r.cwd == tmp_path and r.data_env == "MOMENTUM_DATA" and r.data_dir == data


def test_an_explicit_reminders_table_wins(sandbox):
    write_cfg(
        sandbox, '[console.services.reminders]\nargv = ["momentum", "daemon", "--capture", "/tmp/x.jsonl"]\n'
    )
    r = {s.id: s for s in load_registry().all()}["reminders"]
    assert r.argv == ("momentum", "daemon", "--capture", "/tmp/x.jsonl") and r.follows == "planner"


def test_external_planner_means_external_reminders(sandbox, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_EXTERNAL", "planner")
    r = {s.id: s for s in load_registry().all()}["reminders"]
    assert r.externally_managed


def test_dbus_names_reach_only_the_reminder_child():
    src = {"PATH": "/bin", "DBUS_SESSION_BUS_ADDRESS": "unix:path=/x", "DISPLAY": ":0", "SECRET_TOKEN": "s"}
    daemon = Service("reminders", "r", "core", ("momentum", "daemon"), None, None,
                     env_allow=("DBUS_SESSION_BUS_ADDRESS", "DISPLAY", "WAYLAND_DISPLAY"), follows="planner")  # fmt: skip
    planner = Service("planner", "p", "core", ("momentum", "serve", "--port", "{port}"), None, 8765)
    assert sanitized_env(daemon, src)["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/x"
    assert "SECRET_TOKEN" not in sanitized_env(daemon, src)
    assert "DBUS_SESSION_BUS_ADDRESS" not in sanitized_env(planner, src)


def test_reminder_child_is_told_the_assistants_name(monkeypatch):
    """A fired reminder is filed under "Jarvis" (or the configured name), not "Momentum"."""
    daemon = Service("reminders", "r", "core", ("momentum", "daemon"), None, None, follows="planner")
    planner = Service("planner", "p", "core", ("momentum", "serve", "--port", "{port}"), None, 8765)
    monkeypatch.delenv("PA_ASSISTANT_NAME", raising=False)
    assert sanitized_env(daemon, {"PATH": "/bin"})["MOMENTUM_NOTIFY_APP_NAME"] == "Jarvis"
    assert "MOMENTUM_NOTIFY_APP_NAME" not in sanitized_env(planner, {"PATH": "/bin"})
    monkeypatch.setenv("PA_ASSISTANT_NAME", "Friday")
    assert sanitized_env(daemon, {"PATH": "/bin"})["MOMENTUM_NOTIFY_APP_NAME"] == "Friday"


def _sleeper(sid: str = "reminders") -> Service:
    return Service(sid, "Reminder clock", "core", (sys.executable, "-c", "import time; time.sleep(60)"), None, None,
                   follows="planner")  # fmt: skip


def _pair(make_sup, server_script) -> Supervisor:
    sup: Supervisor = make_sup(fake_service(server_script, sid="planner", port=mport(8811)), _sleeper())
    return sup


def _state(sup: Supervisor, sid: str) -> str:
    return sup.status(sid)[0].state


def test_up_all_starts_the_daemon_after_the_planner_and_down_stops_both(make_sup, server_script):
    sup = _pair(make_sup, server_script)
    res = sup.up("all")
    assert [r.status.id for r in res] == ["planner", "reminders"], [r.message for r in res]
    assert _state(sup, "planner") == RUNNING and _state(sup, "reminders") == RUNNING
    sup.down("planner")  # stopping the planner stops its reminder clock too
    assert _state(sup, "planner") == STOPPED and _state(sup, "reminders") == STOPPED


def test_up_all_without_a_running_planner_does_not_start_the_daemon(make_sup, server_script):
    sup = make_sup(fake_service(server_script, sid="planner", port=mport(8812), mode="exit"), _sleeper())
    res = {r.status.id: r for r in sup.up("all")}
    assert not res["planner"].ok and "reminders" in res and not res["reminders"].ok
    assert _state(sup, "reminders") == STOPPED


def _kill(sup: Supervisor, sid: str) -> None:
    import os
    import signal

    rec = json.loads(sup.pid_path(sid).read_text())
    os.killpg(int(rec["pid"]), signal.SIGKILL)
    for _ in range(100):
        sup._reap_all()
        if _state(sup, sid) != RUNNING:
            return
        time.sleep(0.05)


def test_ensure_running_restarts_a_dead_daemon_at_most_three_times_an_hour(make_sup, server_script):
    sup = _pair(make_sup, server_script)
    sup.up("all")
    for _i in range(3):
        _kill(sup, "reminders")
        out = sup.ensure_running("reminders")
        assert out.startswith("restarted"), out
        assert _state(sup, "reminders") == RUNNING
    _kill(sup, "reminders")
    out = sup.ensure_running("reminders")
    assert out.startswith("restart limit"), out
    assert _state(sup, "reminders") == STOPPED
    budget = json.loads((sup.run_dir / "reminders.restarts.json").read_text())
    assert len(budget["times"]) == 3


def test_ensure_running_leaves_an_explicitly_stopped_daemon_alone(make_sup, server_script):
    sup = _pair(make_sup, server_script)
    sup.up("all")
    sup.stop("reminders")
    assert sup.ensure_running("reminders").startswith("not wanted")
    assert _state(sup, "reminders") == STOPPED


def test_ensure_running_needs_the_planner(make_sup, server_script):
    sup = _pair(make_sup, server_script)
    sup.up("all")
    sup.stop("planner")
    _kill(sup, "reminders")
    assert sup.ensure_running("reminders").startswith("planner not running")
    assert _state(sup, "reminders") == STOPPED


def test_sanitized_env_accepts_a_service_like_object_without_an_id():
    """Plug-ins build their child environment with an object that has no `id`; that must keep working."""
    from personal_assistant.console import supervisor

    class NoId:
        env_allow: tuple[str, ...] = ()

    env = supervisor.sanitized_env(NoId(), source={"PATH": "/usr/bin", "OPENAI_API_KEY": "x"})
    assert "MOMENTUM_NOTIFY_APP_NAME" not in env and "OPENAI_API_KEY" not in env


# ---- exactly one reminder clock: jarvis.service (services.toml [service.reminders]) or momentum.service may already
# run `momentum daemon` on the same Planner database; the console then starts no second one
def _momentum_clock(tmp_path, *extra: str) -> Service:
    shim = tmp_path / "momentum"
    shim.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    shim.chmod(0o700)
    return Service(
        "reminders", "Reminder clock", "core", (str(shim), "daemon", *extra), None, None, follows="planner"
    )


def test_the_console_starts_no_second_clock_when_one_runs_elsewhere(
    make_sup, server_script, tmp_path, monkeypatch
):
    sup = make_sup(fake_service(server_script, sid="planner", port=8813), _momentum_clock(tmp_path))
    seen: list[str] = []
    monkeypatch.setattr(Supervisor, "_clock_procs", staticmethod(lambda db: seen.append(str(db)) or [4242]))
    res = {r.status.id: r for r in sup.up("all")}
    assert res["reminders"].ok and "already running outside the console (pid 4242" in res["reminders"].message
    assert not sup.pid_path("reminders").exists()  # nothing was spawned
    st = sup.status("reminders")[0]
    assert st.state == RUNNING and st.pid is None and "not started a second time" in st.detail
    assert seen and all(x.endswith("/momentum/app.db") for x in seen), seen
    assert (
        sup.ensure_running("reminders") == "running"
    )  # and the announcer's watch does not restart it either
    out = sup.stop("reminders")
    assert out.ok and "left running" in out.message  # never stopped by the console: it is not ours


def test_the_console_starts_its_clock_once_the_other_one_is_gone(
    make_sup, server_script, tmp_path, monkeypatch
):
    sup = make_sup(fake_service(server_script, sid="planner", port=8814), _momentum_clock(tmp_path))
    box = {"pids": [4242]}
    monkeypatch.setattr(Supervisor, "_clock_procs", staticmethod(lambda db: list(box["pids"])))
    sup.up("all")
    assert not sup.pid_path("reminders").exists()
    box["pids"] = []  # jarvis.service stopped
    assert _state(sup, "reminders") == STOPPED
    assert sup.ensure_running("reminders").startswith("restarted")
    assert sup.pid_path("reminders").exists() and _state(sup, "reminders") == RUNNING
    box["pids"] = [
        4242
    ]  # a late duplicate: ours stays ours (the Planner's own lock keeps the duplicate silent)
    assert sup.status("reminders")[0].detail == "background process"


def test_the_clock_database_follows_db_flag_and_is_unknown_for_other_programs(
    make_sup, server_script, tmp_path
):
    with_db = _momentum_clock(tmp_path, "--db", "/x/y/app.db")
    sup = make_sup(fake_service(server_script, sid="planner", port=8815), with_db)
    assert str(sup._clock_db(with_db)) == "/x/y/app.db"
    assert sup._clock_db(_sleeper()) is None  # not `momentum daemon`: never guessed
    assert sup._clock_elsewhere(_sleeper()) is None


def test_installed_console_script_counts_as_momentum():
    from personal_assistant.console.clock_procs import is_momentum, other_reminder_daemons

    assert is_momentum(
        ["/venv/bin/python", "/venv/bin/momentum", "daemon"]
    )  # how the kernel shows a pip script
    assert is_momentum(["/venv/bin/python3.14", "-m", "momentum", "daemon"])
    assert not is_momentum(["/usr/bin/python3", "/tmp/notes.py", "momentum", "daemon"])
    procs = [
        {"pid": 9, "pgid": 9, "argv": ["/v/bin/python", "/v/bin/momentum", "daemon"], "env": {"HOME": "/h"}}
    ]
    from pathlib import Path

    assert other_reminder_daemons(Path("/h/.local/share/momentum/app.db"), None, procs) == [9]
