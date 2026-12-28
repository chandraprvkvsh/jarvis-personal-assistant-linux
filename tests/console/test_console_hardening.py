# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Fixes from the Jarvis Console end-to-end test and adversarial review (E2E-RESULTS-3 D1-D7, review findings).
Ports are shifted by 20000 (so >= 28000) by the sandbox fixture; nothing here touches a live port or app."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.console import procinfo
from personal_assistant.console.registry import (
    ConsoleConfigError,
    ConsoleError,
    Registry,
    Service,
    load_registry,
)
from personal_assistant.console.supervisor import (
    PORT_BUSY,
    REFUSED,
    RUNNING,
    STOPPED,
    UNKNOWN,
    Supervisor,
)
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security import auth

from .conftest import fake_service, lport, mport

pytestmark = pytest.mark.enable_socket

# 8780 + the conftest offset (20000): the offset also moves the assistant's own default port. The client
# is in-process (TestClient); nothing connects there.
ORIGIN = "http://127.0.0.1:28780"
GOOD = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}

# A stand-in for `pa serve`: the port comes ONLY from the environment (PA_PORT), like the real command.
ENV_SERVER = r"""
import http.server, os, sys
port = int(os.environ["PA_PORT"])
open(sys.argv[1], "w").write(str(port))
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""

# A launcher: starts the real server as a child in the same group and exits at once (or execs it later).
LAUNCHER = r"""
import os, subprocess, sys, time
server, port, mode = sys.argv[1], sys.argv[2], sys.argv[3]
if mode == "fork":
    subprocess.Popen([sys.executable, server, port, "ok"])
    sys.exit(0)
if mode == "exec":
    time.sleep(0.4)
    os.execv(sys.executable, [sys.executable, server, port, "ok"])
"""


def get(port, path="/"):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:  # noqa: S310
        return bytes(r.read())


def zombies_of_me():
    me = str(os.getpid())
    out = []
    for e in Path("/proc").iterdir():
        if not e.name.isdigit():
            continue
        try:
            f = (e / "stat").read_text().rsplit(")", 1)[-1].split()
        except OSError:
            continue
        if f[0] == "Z" and f[1] == me:
            out.append(int(e.name))
    return out


# ---- A: ports reach the child ------------------------------------------------------------------------------


def test_builtin_services_all_carry_their_port():
    reg = load_registry()
    for s in reg.all():
        if s.argv and s.port is not None:
            assert any("{port}" in a for a in s.argv) or s.port_env, s.id
    assert reg.get("assistant").port_env == "PA_PORT"


def test_port_without_argv_or_env_is_a_registry_error(sandbox):
    d = sandbox / "config" / "personal-assistant"
    d.mkdir(parents=True)
    (d / "config.toml").write_text('[console.services.wellbeing]\nargv = ["/opt/start-wellbeing"]\n')
    with pytest.raises(ConsoleConfigError, match="port"):
        load_registry()
    (d / "config.toml").write_text(
        '[console.services.wellbeing]\nargv = ["/opt/start-wellbeing"]\nport_env = "WB_PORT"\n'
    )
    assert load_registry().get("wellbeing").port_env == "WB_PORT"
    (d / "config.toml").write_text(
        '[console.services.wellbeing]\nargv = ["/opt/start-wellbeing"]\nport_fixed = true\n'
    )
    assert load_registry().get("wellbeing").port_fixed


def test_fixed_port_service_never_starts_on_a_shifted_offset(make_sup, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    svc = Service("fx", "Fx", "optional", (sys.executable, "-V"), None, mport(8851), port_fixed=True)
    r = make_sup(svc).start("fx")
    assert not r.ok and r.status.state == REFUSED and "cannot be moved" in r.message


# The user's own install can run on the default test offset (28780 = 8780 + 20000), and other checkouts' sandboxes hold
# other fixed ranges: the two tests that use the assistant's port pick an offset that puts 8780 on a port that is free
# right now (`lport("asst")`), so nothing live ever collides.
def safe_offset() -> str:
    # below 45000: the offset also shifts the highest default sibling port (28888), which must stay under 65536
    return str(lport("asst", 29000, 45000) - 8780)


def test_assistant_gets_the_offset_port_through_env(make_sup, tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", safe_offset())
    want = lport("asst")
    script = tmp_path / "pa_like.py"
    script.write_text(ENV_SERVER)
    seen = tmp_path / "seen_port"
    svc = Service(
        "asst", "Asst", "desk", (sys.executable, str(script), str(seen)), None, 8780,
        health="/", port_env="PA_PORT",
    )  # fmt: skip
    sup = make_sup(svc)
    assert sup._env(svc)["PA_PORT"] == str(want)
    r = sup.start("asst")
    assert r.ok and r.status.port == want
    assert seen.read_text() == str(want) and get(want) == b"ok"


def test_inherited_pa_port_cannot_override_the_offset(make_sup, tmp_path, monkeypatch):
    monkeypatch.setenv("PA_PORT", "8780")
    svc = Service("asst", "Asst", "desk", ("x",), None, 8780, port_env="PA_PORT")
    assert make_sup(svc)._env(svc)["PA_PORT"] == "28780"


def test_protected_port_check_covers_the_port_passed_to_the_child(make_sup, tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", safe_offset())
    script = tmp_path / "pa_like.py"
    script.write_text(ENV_SERVER)
    svc = Service(
        "asst", "Asst", "desk", (sys.executable, str(script), str(tmp_path / "p")), None, 8780,
        port_env="PA_PORT",
    )  # fmt: skip
    sup = make_sup(svc)
    real_env = sup._env
    monkeypatch.setattr(sup, "_env", lambda s, port=None: {**real_env(s, port), "PA_PORT": "8780"})  # a bug
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    r = sup.start("asst")
    assert not r.ok and r.status.state == REFUSED and "8780" in r.message


def test_argv_port_mismatch_is_refused(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8852)))
    monkeypatch.setattr(sup, "_argv", lambda s, p: [sys.executable, str(server_script), "8765", "ok"])
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    r = sup.start("fake")
    assert not r.ok and r.status.state == REFUSED


# ---- B: concurrency -----------------------------------------------------------------------------------------


def test_thirty_parallel_starts_one_process(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8853)))
    results, errors = [], []

    def go():
        try:
            results.append(sup.start("fake"))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=go) for _ in range(30)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not errors and len(results) == 30 and all(r.ok for r in results)
    assert len({r.status.pid for r in results}) == 1
    rec = json.loads(sup.pid_path("fake").read_text())
    assert procinfo.group_pids(rec["pgid"]) == [rec["pid"]]
    assert get(lport(8853)) == b"ok"
    assert sup.stop("fake").ok
    assert procinfo.group_pids(rec["pgid"]) == []


def test_parallel_starts_and_stops_through_two_supervisors(make_sup, server_script, tmp_path):
    """Two Supervisors on one root (the CLI and the assistant) race through the cross-process lock."""
    a = make_sup(fake_service(server_script, port=mport(8854)))
    b = Supervisor(
        Registry({"fake": fake_service(server_script, port=mport(8854))}),
        root=a.root,
        kill_switch=lambda: False,
        health_timeout=8.0,
        stop_timeout=5.0,
    )
    errors = []

    def go(i):
        try:
            (a if i % 2 else b).start("fake") if i % 5 else (a if i % 2 else b).stop("fake")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=go, args=(i,)) for i in range(30)]
    [t.start() for t in ts]
    [t.join(90) for t in ts]
    assert not errors
    assert a.start("fake").ok
    rec = json.loads(a.pid_path("fake").read_text())
    assert len(procinfo.group_pids(rec["pgid"])) == 1
    assert a.stop("fake").ok and procinfo.group_pids(rec["pgid"]) == []
    assert not list(a.run_dir.glob("*.tmp"))


def test_pid_file_temp_names_are_unique(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8855)))
    sup._ensure_dirs()
    errs = []

    def w(i):
        try:
            for _ in range(50):
                sup._write_rec("fake", {"pid": 1, "i": i})
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=w, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and not list(sup.run_dir.glob("*.tmp"))


def test_api_thirty_parallel_starts_no_5xx(make_sup, server_script, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    sup = make_sup(fake_service(server_script, port=mport(8856)), health_timeout=30.0)
    app = create_app(fake_services(), auth=True)
    app.state.console = sup
    c = TestClient(app, base_url=ORIGIN)
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")
    codes = []

    def go(verb):
        codes.append(c.post(f"/api/v1/console/services/fake/{verb}", headers=GOOD).status_code)

    ts = [threading.Thread(target=go, args=("start",)) for _ in range(30)]
    [t.start() for t in ts]
    [t.join(90) for t in ts]
    assert len(codes) == 30 and all(x < 500 for x in codes), codes
    assert 200 in codes, codes  # one start won; a pile of 409s (port taken) must not pass as "no 5xx"
    rec = json.loads(sup.pid_path("fake").read_text())
    assert len(procinfo.group_pids(rec["pgid"])) == 1
    codes.clear()
    ts = [threading.Thread(target=go, args=("stop" if i % 2 else "start",)) for i in range(30)]
    [t.start() for t in ts]
    [t.join(90) for t in ts]
    assert all(x < 500 for x in codes), codes
    c.post("/api/v1/console/services/fake/stop", headers=GOOD)
    assert procinfo.group_pids(rec["pgid"]) == [] or sup.status("fake")[0].state != STOPPED


# ---- C: launcher scripts, ownership by process group -------------------------------------------------------


def launcher_service(tmp_path, server_script, port, mode):
    script = tmp_path / "launcher.py"
    script.write_text(LAUNCHER)
    return Service(
        "launch", "Launch", "core",
        (sys.executable, str(script), str(server_script), "{port}", mode), None, port, health="/",
    )  # fmt: skip


def test_launcher_that_forks_and_exits_is_still_ours(make_sup, server_script, tmp_path):
    sup = make_sup(launcher_service(tmp_path, server_script, mport(8857), "fork"))
    r = sup.start("launch")
    assert r.ok and get(lport(8857)) == b"ok"
    time.sleep(0.3)  # the launcher has exited by now; its child lives on in our group
    st = sup.status("launch")[0]
    assert st.state == RUNNING, st
    assert sup.stop("launch").ok
    assert procinfo.listeners(lport(8857)) == []
    assert sup.status("launch")[0].state == STOPPED


def test_launcher_that_execs_later_is_still_ours(make_sup, server_script, tmp_path):
    sup = make_sup(launcher_service(tmp_path, server_script, mport(8858), "exec"))
    r = sup.start("launch")
    assert r.ok
    time.sleep(0.3)
    assert get(lport(8858)) == b"ok"
    assert sup.status("launch")[0].state == RUNNING  # argv hash changed after the exec: still our process
    assert sup.stop("launch").ok and procinfo.listeners(lport(8858)) == []


def test_unrelated_process_in_another_group_is_never_signalled(make_sup, server_script, tmp_path):
    bystander = subprocess.Popen(["sleep", "60"], start_new_session=True)  # noqa: S607
    try:
        sup = make_sup(fake_service(server_script, port=mport(8859)))
        sup._ensure_dirs()
        # a record that claims the bystander's group, but pgid != pid (we always create the session)
        sup._write_rec(
            "fake",
            {
                "pid": bystander.pid + 1,
                "pgid": bystander.pid,
                "start_ticks": "1",
                "argv_hash": "x",
                "started": time.time(),
                "port": None,
            },
        )
        sup.stop("fake")
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


# ---- J: pgid verification ----------------------------------------------------------------------------------


def test_stop_refuses_when_leader_is_not_its_own_group(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8860)))
    assert sup.start("fake").ok
    pid = json.loads(sup.pid_path("fake").read_text())["pid"]
    killed = []
    real_getpgid = os.getpgid
    with monkeypatch.context() as m:
        m.setattr(os, "getpgid", lambda pid: os.getpgrp() if pid != os.getpid() else real_getpgid(pid))
        m.setattr(os, "killpg", lambda *a: killed.append(a))
        sup.stop("fake")
    assert killed == []  # the pid is not the leader of its own group: nothing signalled
    os.killpg(pid, signal.SIGKILL)  # test cleanup: the record was (rightly) dropped as untrustworthy


# ---- D: zombies ---------------------------------------------------------------------------------------------


def test_no_zombie_after_stop(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8861)))
    assert sup.start("fake").ok
    assert sup.stop("fake").ok
    assert zombies_of_me() == []


def test_stop_from_another_supervisor_is_reaped_on_next_status(make_sup, server_script):
    a = make_sup(fake_service(server_script, port=mport(8862)))
    b = Supervisor(
        Registry({"fake": fake_service(server_script, port=mport(8862))}),
        root=a.root,
        kill_switch=lambda: False,
        stop_timeout=5.0,
    )
    assert a.start("fake").ok
    assert b.stop("fake").ok
    a.status("fake")
    assert zombies_of_me() == []


# ---- K: unknown listener information -----------------------------------------------------------------------


def test_unknown_listeners_refuse_start_unless_argv_binds_loopback(make_sup, server_script, monkeypatch):
    monkeypatch.setattr(procinfo, "listeners", lambda p: None)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    sup = make_sup(fake_service(server_script, port=mport(8863)))
    r = sup.start("fake")
    assert not r.ok and r.status.state == UNKNOWN and "verify" in r.message


def test_unknown_listeners_allowed_when_argv_carries_loopback(make_sup, tmp_path, monkeypatch):
    script = tmp_path / "s.py"
    script.write_text(
        "import http.server,sys\nclass H(http.server.BaseHTTPRequestHandler):\n"
        "  def do_GET(s): s.send_response(200); s.end_headers(); s.wfile.write(b'ok')\n"
        "  def log_message(s,*a): pass\n"
        "http.server.HTTPServer((sys.argv[2], int(sys.argv[1])), H).serve_forever()\n"
    )
    svc = Service("b", "B", "core", (sys.executable, str(script), "{port}", "{host}"), None, mport(8864))
    monkeypatch.setattr(procinfo, "listeners", lambda p: None)
    monkeypatch.setattr(procinfo, "group_listening", lambda g, p: None)
    sup = make_sup(svc)
    assert sup.start("b").ok
    assert sup.status("b")[0].state == RUNNING


# ---- M: a bad offset never breaks the list ------------------------------------------------------------------


def test_bad_offset_gives_per_service_error_states(make_sup, server_script, monkeypatch):
    sup = make_sup(
        fake_service(server_script, port=mport(8865)), fake_service(server_script, sid="b", port=mport(8866))
    )
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "abc")
    sts = sup.status("all")
    assert [s.state for s in sts] == ["error", "error"] and "PA_CONSOLE_PORT_OFFSET" in sts[0].detail
    r = sup.start("fake")
    assert not r.ok and r.status.state == "error"


def test_api_services_never_500_on_bad_offset(make_sup, server_script, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    sup = make_sup(fake_service(server_script, port=mport(8867)))
    app = create_app(fake_services(), auth=True)
    app.state.console = sup
    c = TestClient(app, base_url=ORIGIN)
    assert c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False).status_code == 303
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "-5")
    r = c.get("/api/v1/console/services")
    assert r.status_code == 200 and r.json()[0]["state"] == "error"
    assert "PA_CONSOLE_PORT_OFFSET" in r.headers["x-console-warning"]


# ---- G: `up all` starts only the core apps --------------------------------------------------------------------


def test_up_all_starts_core_only_unless_autostart(make_sup, server_script, tmp_path):
    core = fake_service(server_script, sid="c1", port=mport(8868))
    tool = Service("t1", "T", "tool", core.argv, None, mport(8869), health="/")
    opt = Service("o1", "O", "optional", core.argv, None, mport(8870), health="/")
    sup = make_sup(core, tool, opt)
    out = sup.up("all")
    assert [r.status.id for r in out] == ["c1"]
    sup.registry.autostart = ("o1",)
    assert sorted(r.status.id for r in sup.up("all")) == ["c1", "o1"]
    assert sup.status("t1")[0].state == STOPPED
    assert sup.up("t1")[0].ok  # named: starts


def test_autostart_config(sandbox):
    d = sandbox / "config" / "personal-assistant"
    d.mkdir(parents=True)
    (d / "config.toml").write_text('[console]\nautostart = ["voicelog"]\n')
    assert load_registry().autostart == ("voicelog",)
    (d / "config.toml").write_text('[console]\nautostart = ["nope"]\n')
    with pytest.raises(ConsoleConfigError, match="autostart"):
        load_registry()


def test_default_up_all_targets_are_planner_vitalis_work(make_sup):
    sup = Supervisor(load_registry(), kill_switch=lambda: True)
    # plus the planner's reminder clock, always after the planner
    assert [r.status.id for r in sup.up("all")] == ["planner", "vitalis", "work", "reminders"]


# ---- E: not-installed text ------------------------------------------------------------------------------------


def test_not_installed_line_is_not_doubled():
    svc = Service("g", "G", "tool", ("nope-xyz", "go"), None, None, install_hint="From g/: pip install -e .")
    from personal_assistant.console.supervisor import Status

    line = Status("g", "not installed", svc.not_installed_message()).line()
    assert line.count("not installed") == 1 and not line.endswith(".)")


# ---- N: config file permissions -----------------------------------------------------------------------------


def test_group_writable_config_warns(sandbox):
    d = sandbox / "config" / "personal-assistant"
    d.mkdir(parents=True)
    f = d / "config.toml"
    f.write_text('[console.services.x]\ntitle = "X"\nargv = ["/bin/true"]\n')
    f.chmod(0o666)
    assert any("writable" in w for w in load_registry().warnings)
    f.chmod(0o600)
    assert load_registry().warnings == ()


def test_shell_guard_is_documented_as_a_lint():
    from personal_assistant.console import registry

    assert "does not sandbox" in " ".join((registry._lint_command.__doc__ or "").split())


# ---- F: body size cap on the API ----------------------------------------------------------------------------


@pytest.fixture
def api(make_sup, server_script, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    sup = make_sup(fake_service(server_script, port=mport(8871)))
    app = create_app(fake_services(), auth=True)
    app.state.console = sup
    c = TestClient(app, base_url=ORIGIN)
    assert c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")
    return c, sup


def test_big_body_is_413_and_nothing_starts(api):
    c, sup = api
    r = c.post("/api/v1/console/services/fake/start", headers=GOOD, content=b"x" * (1024 * 1024))
    assert r.status_code == 413
    assert not sup.pid_path("fake").exists()
    r = c.post("/api/v1/console/services/fake/start", headers=GOOD, content=b"x" * 16385)
    assert r.status_code == 413
    r = c.post("/api/v1/console/services/fake/start", headers=GOOD, content=b"{}")
    assert r.status_code == 200


def test_chunked_big_body_is_413(api):
    c, sup = api

    def gen():
        for _ in range(64):
            yield b"y" * 1024

    r = c.post("/api/v1/console/services/fake/start", headers=GOOD, content=gen())
    assert r.status_code == 413 and not sup.pid_path("fake").exists()


@pytest.mark.parametrize("sid", ["a" * 65, "a" * 200, "x" * 33])
def test_long_ids_are_404(api, sid):
    c, _ = api
    assert c.post(f"/api/v1/console/services/{sid}/start", headers=GOOD).status_code in (404, 422)
    assert c.post(f"/api/v1/console/services/{sid}/stop", headers=GOOD).status_code in (404, 422)


# ---- E: the assistant's own tile ------------------------------------------------------------------------------


def test_assistant_tile_is_this_app(api):
    c, sup = api
    sup.registry = Registry(
        {
            **{s.id: s for s in sup.registry.all()},
            "assistant": Service(
                "assistant", "Assistant desk", "desk", ("pa", "serve"), None, 8780, port_env="PA_PORT"
            ),
        }
    )
    row = next(r for r in c.get("/api/v1/console/services").json() if r["id"] == "assistant")
    assert row["state"] == "running" and row["self"] is True and row["startable"] is False
    assert "you are here" in row["detail"]
    assert c.post("/api/v1/console/services/assistant/stop", headers=GOOD).status_code == 409
    assert c.post("/api/v1/console/services/assistant/start", headers=GOOD).status_code == 409


def test_sigkilled_leader_group_is_cleaned(make_sup, server_script):
    sup = make_sup(fake_service(server_script, sid="k", port=mport(8873)))
    assert sup.start("k").ok
    rec = json.loads(sup.pid_path("k").read_text())
    os.kill(rec["pid"], signal.SIGKILL)
    deadline = time.monotonic() + 10
    while sup.status("k")[0].state not in (STOPPED, PORT_BUSY) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert sup.status("k")[0].state in (STOPPED, PORT_BUSY)


def test_idempotent_start_reports_running_without_second_spawn(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8874)))
    first = sup.start("fake")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("second spawn"))
    again = sup.start("fake")
    assert again.ok and again.status.pid == first.status.pid and "already" in again.message


def test_consoleerror_import_used():
    assert ConsoleError
