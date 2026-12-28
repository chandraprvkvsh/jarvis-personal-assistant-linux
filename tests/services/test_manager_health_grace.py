"""one missed health probe must not restart a service that was healthy.

Seen on the installed app: another process held the assistant's database for a few seconds, the assistant's event loop
was busy for about 5 s, ONE 2-second health probe timed out, and the manager stopped and restarted the assistant at
once (health_timeout was measured from the start time only). Every open window lost its sign-in and the turn in
progress was dropped. A service that was healthy in this run now has to stay silent for `unhealthy_after` seconds."""

from __future__ import annotations

import sys

from personal_assistant.services import catalogue as C
from personal_assistant.services.manager import Manager

TOML = f"""version = 1
sandbox = true
[defaults]
backoff_initial = 1.0
backoff_max = 4.0
stable_after = 5.0
health_timeout = 10.0
unhealthy_after = 20.0
[service.web]
title = "Fake web"
kind = "process"
command = ["{sys.executable}", "-c", "pass", "{{port}}"]
port = 28470
health = "/"
"""


class FakeRunner:
    def __init__(self) -> None:
        self.pids: dict[str, int] = {}
        self.exit_codes: dict[str, int] = {}
        self.starts = 0
        self.stops = 0

    def start(self, name, cmd, env, cwd=None):
        self.starts += 1
        self.pids[name] = 1000 + self.starts
        return self.pids[name]

    def alive(self, name):
        return self.pids.get(name)

    def stop(self, name, timeout=10.0):
        self.stops += 1
        self.pids.pop(name, None)

    def rotate(self, name):
        pass

    def log_path(self, name):
        return f"/nowhere/{name}.log"


def make(tmp_path):
    now = {"t": 100.0}
    ok = {"v": True}
    runner = FakeRunner()
    m = Manager(C.parse(TOML), state_dir=tmp_path / "st", runner=runner, health=lambda url: ok["v"],
                port_busy=lambda p: False, clock=lambda: now["t"], kill_switch=lambda: False,
                blockers=lambda names: {})  # fmt: skip
    m.want(None)

    def tick(dt: float = 3.0) -> str:
        now["t"] += dt
        m.tick()
        return str(m.rt["web"].state)

    return m, runner, ok, tick


def test_a_short_silence_does_not_restart_a_healthy_service(tmp_path):
    m, runner, ok, tick = make(tmp_path)
    for _ in range(6):
        tick()
    assert m.rt["web"].state == "running" and runner.starts == 1
    ok["v"] = False
    assert tick() == "degraded"  # said, not killed
    assert "not answering" in m.rt["web"].detail and runner.stops == 0
    assert tick() == "degraded" and tick() == "degraded"  # 9 s of silence so far
    ok["v"] = True
    assert tick() == "running" and runner.stops == 0 and runner.starts == 1 and m.rt["web"].restarts == 0
    # a new silence starts its own clock
    ok["v"] = False
    assert tick() == "degraded" and runner.stops == 0


def test_a_long_silence_still_restarts_it(tmp_path):
    m, runner, ok, tick = make(tmp_path)
    for _ in range(6):
        tick()
    ok["v"] = False
    seen = [tick() for _ in range(8)]  # 24 s of silence: past unhealthy_after = 20
    assert "restarting" in seen and runner.stops == 1 and m.rt["web"].restarts == 1
    assert "no answer" in m.rt["web"].last_error and "20s" in m.rt["web"].last_error
    ok["v"] = True
    for _ in range(4):
        tick()
    assert m.rt["web"].state == "running" and runner.starts == 2


def test_a_service_that_never_answered_is_restarted_at_the_start_timeout(tmp_path):
    m, runner, ok, tick = make(tmp_path)
    ok["v"] = False
    seen = [tick() for _ in range(5)]  # 15 s: past health_timeout = 10, it never answered in this run
    assert seen[0] == "starting" and "restarting" in seen and runner.stops == 1


def test_unhealthy_after_is_a_catalogue_default(tmp_path):
    assert C.parse(TOML).defaults.unhealthy_after == 20.0
    assert C.parse(TOML.replace("unhealthy_after = 20.0\n", "")).defaults.unhealthy_after == 20.0
    assert C.load(C.builtin_path()).defaults.unhealthy_after == 20.0
