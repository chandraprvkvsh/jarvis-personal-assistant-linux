# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`pa services` says what really happened: one manager at a time, failed stops, unanswered starts, bad arguments.
No service, docker or systemctl is started: fakes only."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

from personal_assistant.cli import main
from personal_assistant.services import catalogue as C
from personal_assistant.services import cli, daemon, unit
from personal_assistant.services.dockerctl import DockerRefused, DockerResult
from personal_assistant.services.manager import Manager


def docker_manager(tmp_path, results):
    """A manager with one docker service whose `stop` gives each of `results` in turn (an exception is raised)."""
    compose = tmp_path / "compose.yml"
    compose.write_text("services: {}\n")
    cat = C.parse(
        'version = 1\nsandbox = true\n[service.x]\ntitle = "X"\nkind = "docker-compose"\n'
        f'project = "jarvis-bg-test-x"\ncompose = ["{compose}"]\nport = 28460\nport_env = "P"\nhealth = "/"\n'
    )

    class Docker:
        def stop(self, name):
            r = results.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

    m = Manager(cat, state_dir=tmp_path / "st", docker=Docker())
    m.rt["x"].want, m.rt["x"].state = True, "running"
    return m


def test_a_second_manager_is_refused_and_leaves_the_first_alone(monkeypatch, capsys):
    monkeypatch.setattr(daemon, "build_manager", lambda: pytest.fail("a second manager was built"))
    first = daemon.acquire_lock()
    assert first is not None
    try:
        daemon.socket_path().touch()
        assert daemon.run(once=True) == 1
        assert "already running" in capsys.readouterr().err
        assert daemon.socket_path().exists()
    finally:
        os.close(first)
    again = daemon.acquire_lock()  # free once the first one ends
    assert again is not None
    os.close(again)


@pytest.mark.parametrize("failure", [DockerResult(False, "boom"), DockerRefused("boom")])
def test_a_failed_docker_stop_is_not_reported_as_stopped(tmp_path, monkeypatch, capsys, failure):
    m = docker_manager(tmp_path, [failure, DockerResult(True, "")])
    monkeypatch.setattr(cli, "_cat", lambda: m.cat)
    monkeypatch.setattr(daemon, "request", lambda req, timeout=30.0: daemon.handle(m, req))
    assert cli._control("down", ["x"]) == 1
    assert "boom" in capsys.readouterr().err
    st = m.status()[0]
    assert (st.state, st.color, st.last_error) == ("failed", "red", "boom")
    assert "pa services down x" in st.hint
    assert cli._control("down", ["x"]) == 0  # the retry works: no old error stays behind
    st = m.status()[0]
    assert st.state == "stopped" and not st.last_error and "down x" not in st.hint


def test_up_one_service_fails_when_the_manager_never_answers(monkeypatch, capsys, fake_systemctl):
    monkeypatch.setattr(daemon, "request", lambda req, timeout=30.0: None)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    cli.unit_path().parent.mkdir(parents=True)
    cli.unit_path().write_text("[Unit]\n")
    assert main(["services", "up", "planner"]) == 1
    assert "planner was not started" in capsys.readouterr().err
    assert main(["services", "up"]) == 0  # the unit itself brings up every login service


def test_unit_refuses_a_bad_or_missing_pa_path(tmp_path, monkeypatch, capsys):
    assert main(["services", "unit", "--pa", "/home/me/My Projects/pa"]) == 2
    assert capsys.readouterr().err.startswith("error:")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    assert main(["services", "unit"]) == 2
    out = capsys.readouterr()
    assert "does not exist" in out.err and not out.out


@pytest.mark.parametrize("n", ["0", "-3"])
def test_logs_needs_at_least_one_line(n, capsys):
    with pytest.raises(SystemExit) as e:
        main(["services", "logs", "planner", f"--lines={n}"])
    assert e.value.code == 2 and "1 or more" in capsys.readouterr().err


def test_the_unit_allows_time_to_stop_every_process_service(tmp_path):
    found = re.search(r"^TimeoutStopSec=(\d+)$", unit.render("/x/pa"), re.M)
    assert found
    cat = C.load()
    count = sum(1 for s in cat.services.values() if s.kind == "process" and not s.provided_by)
    worst = count * (
        Manager(cat, state_dir=Path(tmp_path)).stop_timeout + 3.0
    )  # SIGTERM wait, then SIGKILL wait
    assert int(found[1]) > worst
