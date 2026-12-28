# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Health watchdog and self-heal with real fake processes (tiny loopback servers on free ports in 28450-28499) and a
fake docker CLI:
start order, kill each service -> restarted within N s, backoff, unhealthy -> restart, port held by a stranger is left
alone, dependency down -> waiting/blocked/degraded (Wellbeing down: Jarvis keeps running and says so), adoption."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from personal_assistant.services import catalogue as C
from personal_assistant.services import envfiles
from personal_assistant.services.manager import Manager, ProcessRunner, http_health

from .conftest import HEAD, no_port_toml, proc_toml

pytestmark = pytest.mark.enable_socket
RESTART_WITHIN = 5.0  # N seconds: a killed service must answer again within this


@pytest.fixture
def managers(tmp_path):
    made: list[Manager] = []

    def make(toml: str, **kw) -> Manager:
        cat = C.parse(toml)
        m = Manager(cat, state_dir=tmp_path / f"st{len(made)}", stop_timeout=3.0, **kw)
        made.append(m)
        return m

    yield make
    for m in made:
        m.down(None)


def spin(m: Manager, cond, timeout: float = 15.0, step: float = 0.1) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        m.tick()
        if cond():
            return time.monotonic() - t0
        time.sleep(step)
    raise AssertionError(
        f"timed out; states: {[(s.name, s.state, s.detail, s.last_error) for s in m.status()]}"
    )


def states(m: Manager) -> dict[str, str]:
    return {s.name: s.state for s in m.status()}


def three(server: Path, port) -> str:
    return (HEAD + proc_toml(server, "a", port("a")) + proc_toml(server, "b", port("b"), depends_on='["a"]')
            + no_port_toml("c", depends_on='["b"]'))  # fmt: skip


def test_start_in_dependency_order_and_all_green(managers, server_script, sbx_port):
    m = managers(three(server_script, sbx_port))
    started: list[str] = []
    real = m.runner.start

    def spy(name, *a, **k):
        started.append(name)
        return real(name, *a, **k)

    m.runner.start = spy
    assert m.want(["c"]) == ["a", "b", "c"]
    spin(m, lambda: set(states(m).values()) == {"running"})
    assert started == ["a", "b", "c"]
    assert all(s.color == "green" for s in m.status())


def test_kill_each_service_it_comes_back_within_n_seconds(managers, server_script, sbx_port):
    m = managers(three(server_script, sbx_port))
    m.want(None)
    spin(m, lambda: set(states(m).values()) == {"running"})
    for name in ("a", "b", "c"):
        old = m.rt[name].pid
        assert old
        os.killpg(old, signal.SIGKILL)
        took = spin(m, lambda n=name, o=old: m.rt[n].pid not in (None, o) and m.rt[n].state == "running",
                    timeout=RESTART_WITHIN + 5)  # fmt: skip
        assert took < RESTART_WITHIN, f"{name} took {took:.1f}s"
        st = {s.name: s for s in m.status()}[name]
        assert st.restarts >= 1 and "exit" in st.last_error or "stopped unexpectedly" in st.last_error


def test_crash_loop_backs_off_and_reports_the_error(managers, server_script, sbx_port):
    m = managers(HEAD + proc_toml(server_script, "bad", sbx_port("bad"), mode="exit"))
    m.want(None)
    seen: list[float] = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < 6:
        m.tick()
        r = m.rt["bad"]
        if r.state == "restarting" and (not seen or r.next_start != seen[-1]):
            seen.append(r.next_start)
        time.sleep(0.05)
    gaps = [b - a for a, b in zip(seen, seen[1:], strict=False)]
    assert len(seen) >= 3 and gaps[-1] >= gaps[0]  # backoff grows (capped at backoff_max)
    spin(m, lambda: m.rt["bad"].state == "restarting", step=0.01)
    st = m.status()[0]
    assert st.color == "red" and "exited with code 3" in st.last_error and "pa services logs bad" in st.hint


def test_unhealthy_service_is_restarted(managers, server_script, sbx_port):
    toml = HEAD.replace("health_timeout = 6.0", "health_timeout = 1.0") + proc_toml(
        server_script, "sick", sbx_port("sick"), mode="sick"
    )
    m = managers(toml)
    m.want(None)
    spin(m, lambda: m.rt["sick"].restarts >= 1)
    assert "no answer" in m.rt["sick"].last_error


def test_port_held_by_a_stranger_is_reported_and_left_alone(managers, server_script, sbx_port):
    stranger = subprocess.Popen([sys.executable, str(server_script), str(sbx_port("p")), "ok"])
    try:
        for _ in range(50):
            if http_health(f"http://127.0.0.1:{sbx_port('p')}/"):
                break
            time.sleep(0.1)
        m = managers(HEAD + proc_toml(server_script, "p", sbx_port("p")))
        m.want(None)
        spin(m, lambda: m.rt["p"].state == "port busy")
        st = m.status()[0]
        assert "did not start" in st.last_error and "ss -ltnp" in st.hint
        m.down(None)
        assert stranger.poll() is None  # never killed
    finally:
        stranger.kill()
        stranger.wait()


def test_dependency_down_waits_then_blocks_and_running_dependents_degrade(managers, server_script, sbx_port):
    m = managers(HEAD + proc_toml(server_script, "dep", sbx_port("dep"), mode="exit") +
                 proc_toml(server_script, "top", sbx_port("top"), depends_on='["dep"]'))  # fmt: skip
    m.want(["top"])
    spin(m, lambda: m.rt["top"].state == "waiting")
    spin(m, lambda: m.rt["top"].state == "blocked", timeout=10)
    st = {s.name: s for s in m.status()}["top"]
    assert "dep" in st.detail and "pa services status dep" in st.hint


def test_a_dependency_dying_degrades_its_dependent_which_keeps_running(managers, server_script, sbx_port):
    m = managers(
        HEAD
        + proc_toml(server_script, "dep", sbx_port("dep"))
        + proc_toml(server_script, "top", sbx_port("top"), depends_on='["dep"]')
    )
    m.want(None)
    spin(m, lambda: set(states(m).values()) == {"running"})
    top_pid = m.rt["top"].pid
    m.runner.stop("dep")
    m.rt["dep"].next_start = time.monotonic() + 30  # keep it down for this check
    m.rt["dep"].ever_started = False
    m.rt["dep"].state = "restarting"
    m.tick()
    assert m.rt["top"].state == "degraded" and m.rt["top"].pid == top_pid
    assert "dep" in m.rt["top"].detail


def docker_toml(server: Path, tmp_path: Path, port) -> str:
    compose = tmp_path / "wb" / "compose.yml"
    compose.parent.mkdir(exist_ok=True)
    compose.write_text("services:\n  app:\n    image: busybox\n")
    return (HEAD + f'[service.wellbeing]\ntitle = "Wellbeing"\nkind = "docker-compose"\nproject = "jarvis-bg-test-wb"\n'
            f'compose = ["{compose}"]\nport = {port("wellbeing")}\nport_env = "WB_PORT"\nhealth = "/api/health"\n'
            + proc_toml(server, "assistant", port("assistant"), wants='["wellbeing"]'))  # fmt: skip


def test_wellbeing_down_jarvis_keeps_working_and_says_so(
    managers, server_script, fake_docker, tmp_path, sbx_port
):
    (fake_docker / "fail-up").write_text("1")
    m = managers(docker_toml(server_script, tmp_path, sbx_port))
    m.want(None)
    spin(m, lambda: m.rt["assistant"].state == "degraded" and m.rt["wellbeing"].state == "restarting")
    st = {s.name: s for s in m.status()}
    assert st["assistant"].pid and http_health(f"http://127.0.0.1:{sbx_port('assistant')}/")
    assert "wellbeing" in st["assistant"].detail and "keeps working" in st["assistant"].detail
    assert st["wellbeing"].color == "red" and "boom" in st["wellbeing"].last_error
    assert st["wellbeing"].hint == "pa services logs wellbeing"


def test_wellbeing_adapter_down_gives_a_plain_answer_not_a_crash(monkeypatch, sbx_port):
    import asyncio

    from personal_assistant.adapters.base import SourceUnavailable
    from personal_assistant.adapters.wellbeing import WellbeingAdapter

    monkeypatch.setenv("PA_PORT_WELLBEING", str(sbx_port()))  # nothing listens
    with pytest.raises(SourceUnavailable, match="not reachable"):
        asyncio.run(WellbeingAdapter().ask("hello"))


def test_docker_containers_that_die_are_brought_back(
    managers, server_script, fake_docker, tmp_path, sbx_port
):
    m = managers(docker_toml(server_script, tmp_path, sbx_port))
    m.health = lambda url: (
        False if str(sbx_port("wellbeing")) in url else http_health(url)
    )  # wellbeing health via containers only
    m.want(["wellbeing"])
    spin(m, lambda: m.rt["wellbeing"].ever_started and not m.rt["wellbeing"].busy)
    rows = json.loads((fake_docker / "containers.json").read_text())
    rows["jarvis-bg-test-wb"][0]["State"] = "exited"
    (fake_docker / "containers.json").write_text(json.dumps(rows))
    ups_before = sum(1 for line in (fake_docker / "calls.jsonl").read_text().splitlines() if '"up"' in line)
    spin(
        m,
        lambda: (
            sum(1 for line in (fake_docker / "calls.jsonl").read_text().splitlines() if '"up"' in line)
            > ups_before
        ),
    )
    assert m.rt["wellbeing"].restarts >= 1


def test_restart_policy_no_reports_failed_and_does_not_restart(managers, server_script, sbx_port):
    m = managers(HEAD + proc_toml(server_script, "once", sbx_port("once"), mode="exit", restart='"no"'))
    m.want(None)
    spin(m, lambda: m.rt["once"].state == "failed")
    for _ in range(10):
        m.tick()
        time.sleep(0.05)
    assert m.rt["once"].restarts == 0 and "pa services restart once" in m.status()[0].hint


def test_kill_switch_refuses_to_start(managers, server_script, sbx_port):
    m = managers(HEAD + proc_toml(server_script, "k", sbx_port("k")), kill_switch=lambda: True)
    m.want(None)
    m.tick()
    assert m.rt["k"].state == "refused" and m.rt["k"].pid is None


def test_down_stops_in_reverse_order_and_takes_dependents_along(managers, server_script, sbx_port):
    m = managers(three(server_script, sbx_port))
    m.want(None)
    spin(m, lambda: set(states(m).values()) == {"running"})
    pids = {n: m.rt[n].pid for n in "abc"}
    assert m.down(["a"]) == ["c", "b", "a"]
    for _n, pid in pids.items():
        assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text().split()[2]
    assert set(states(m).values()) == {"stopped"}


def test_a_restarted_manager_adopts_running_processes(managers, server_script, tmp_path, sbx_port):
    toml = HEAD + proc_toml(server_script, "keep", sbx_port("keep"))
    cat = C.parse(toml)
    st = tmp_path / "shared"
    m1 = Manager(cat, state_dir=st, stop_timeout=3.0)
    m1.want(None)
    spin(m1, lambda: m1.rt["keep"].state == "running")
    pid = m1.rt["keep"].pid
    m2 = Manager(cat, state_dir=st, stop_timeout=3.0)  # the daemon restarted: new Manager, same state folder
    try:
        m2.want(None)
        spin(m2, lambda: m2.rt["keep"].state == "running")
        assert m2.rt["keep"].pid == pid and m2.rt["keep"].restarts == 0
    finally:
        m2.down(None)


def test_a_recycled_pid_in_the_pid_file_is_never_adopted(tmp_path):
    r = ProcessRunner(tmp_path)
    r.run_dir.mkdir(parents=True, mode=0o700)
    p = r.run_dir / "x.json"
    p.write_text(json.dumps({"pid": os.getpid(), "start_ticks": "1"}))  # our own pid, wrong start time
    p.chmod(0o600)
    assert r.alive("x") is None and not p.exists()


def test_child_env_is_minimal_with_ports_and_secret(managers, server_script, monkeypatch, iso, sbx_port):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    toml = HEAD + proc_toml(server_script, "envy", sbx_port("envy"), mode="ok", sibling='"momentum"', secrets='["MY_TOKEN"]',
                            port_env='"MY_PORT"')  # fmt: skip
    m = managers(toml)
    envfiles.ensure(m.cat.get("envy"))
    env = m.env_for(m.cat.get("envy"))
    assert (
        "OPENAI_API_KEY" not in env
        and env["PA_PORT_MOMENTUM"] == str(sbx_port("envy"))
        and env["MY_PORT"] == str(sbx_port("envy"))
    )
    assert env["MY_TOKEN"] and env["PATH"].split(os.pathsep)[0] == str(C.bin_dir())
    assert env["HOME"] == str(iso)


def test_reminder_daemon_is_told_the_assistants_name(managers, server_script, monkeypatch, iso, sbx_port):
    """A fired reminder is filed under "Jarvis" (or the configured name), not "Momentum"."""
    m = managers(
        HEAD
        + proc_toml(server_script, "reminders", sbx_port("reminders"), mode="ok")
        + proc_toml(server_script, "web", sbx_port("web"))
    )
    assert m.env_for(m.cat.get("reminders"))["MOMENTUM_NOTIFY_APP_NAME"] == "Jarvis"
    assert "MOMENTUM_NOTIFY_APP_NAME" not in m.env_for(m.cat.get("web"))
    monkeypatch.setenv("PA_ASSISTANT_NAME", "Friday")
    assert m.env_for(m.cat.get("reminders"))["MOMENTUM_NOTIFY_APP_NAME"] == "Friday"


def test_log_file_is_private_and_rotates(tmp_path):
    r = ProcessRunner(tmp_path, log_cap=100)
    r.start("w", [sys.executable, "-c", "print('x' * 500)"], {"PATH": os.environ["PATH"]})
    time.sleep(0.5)
    log = r.log_path("w")
    assert log.stat().st_mode & 0o077 == 0 and log.parent.stat().st_mode & 0o077 == 0
    r.rotate("w")
    assert log.stat().st_size == 0 and Path(str(log) + ".1").stat().st_size <= 100


def test_port_in_use_probe_is_loopback(server_script):
    from personal_assistant.services.manager import port_in_use

    s = socket.socket()
    s.bind(("127.0.0.1", 0))  # the OS picks a free port
    port = s.getsockname()[1]
    s.listen(1)
    try:
        assert port_in_use(port)
    finally:
        s.close()
    assert not port_in_use(port)


def test_one_broken_app_does_not_keep_jarvis_down(managers, server_script, sbx_port):
    """A dependency that cannot start: Jarvis waited for it, then stayed blocked for good. Now it starts and says so."""
    broken = f'[service.app]\ntitle = "App"\nkind = "process"\ncommand = ["/bin/false"]\nport = {sbx_port("app")}\nport_env = "P"\nhealth = "/"\n'
    m = managers(
        HEAD
        + broken
        + proc_toml(server_script, "jarvis", sbx_port("jarvis"), depends_on='["app"]')
        + "start_without_after = 0.5\n"
    )
    m.want(None)
    m.tick()
    assert m.rt["jarvis"].state == "waiting" and m.rt["jarvis"].pid is None  # it does wait first
    spin(m, lambda: m.rt["jarvis"].state == "degraded")
    st = {s.name: s for s in m.status()}
    assert st["jarvis"].pid and "app" in st["jarvis"].detail
    assert http_health(f"http://127.0.0.1:{sbx_port('jarvis')}/")


@pytest.mark.parametrize("state", ["blocked", "failed", "port busy"])
def test_a_dependency_that_already_failed_is_not_waited_for(managers, server_script, sbx_port, state):
    m = managers(
        HEAD
        + proc_toml(server_script, "app", sbx_port("app"))
        + proc_toml(server_script, "jarvis", sbx_port("jarvis"), depends_on='["app"]')
        + "start_without_after = 600\n"
    )
    r, spec = m.rt["jarvis"], m.cat.get("jarvis")
    m.rt["app"].state = "waiting"
    assert m._start_without(spec, r, ["app"], time.monotonic()) is False
    m.rt["app"].state = state
    assert m._start_without(spec, r, ["app"], time.monotonic()) is True


def test_a_service_has_its_own_temp_folder(tmp_path):
    """28 December, live: /tmp was full (other programs), and Jarvis lost its voice."""
    r = ProcessRunner(tmp_path / "st")
    r.start(
        "w",
        [sys.executable, "-c", "import tempfile; print(tempfile.gettempdir())"],
        {"PATH": os.environ["PATH"]},
    )
    until = time.monotonic() + 10
    while r.alive("w") and time.monotonic() < until:
        time.sleep(0.05)
    assert r.log_path("w").read_text().split()[-1] == str(tmp_path / "st" / "tmp")
    assert (tmp_path / "st" / "tmp").stat().st_mode & 0o777 == 0o700
