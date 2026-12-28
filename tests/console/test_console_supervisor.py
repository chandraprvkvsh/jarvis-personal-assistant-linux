# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

import pytest

from personal_assistant.console import procinfo
from personal_assistant.console.registry import ConsoleError, Service
from personal_assistant.console.supervisor import (
    NOT_INSTALLED,
    PORT_BUSY,
    REFUSED,
    RUNNING,
    STOPPED,
    UNHEALTHY,
    Supervisor,
    live_ports_allowed,
    protected_reason,
)

from .conftest import fake_service, lport, mport

pytestmark = pytest.mark.enable_socket


def get(port: int, path: str = "/") -> bytes:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:  # noqa: S310
        return bytes(r.read())


def test_start_status_stop(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8801)))
    r = sup.start("fake")
    assert r.ok and r.status.state == RUNNING and r.status.port == lport(8801)
    assert get(lport(8801)) == b"ok"
    pid = r.status.pid
    assert sup.status("fake")[0].state == RUNNING
    again = sup.start("fake")  # idempotent
    assert again.ok and again.status.pid == pid
    r = sup.stop("fake")
    assert r.ok and sup.status("fake")[0].state == STOPPED
    assert not procinfo.pid_alive(pid)
    assert not sup.pid_path("fake").exists()


def test_files_are_owner_only(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8802)))
    assert sup.start("fake").ok
    for p in (sup.log_path("fake"), sup.pid_path("fake")):
        assert p.stat().st_mode & 0o777 == 0o600, p
    for d in (sup.root, sup.log_dir, sup.run_dir):
        assert d.stat().st_mode & 0o777 == 0o700, d
    rec = json.loads(sup.pid_path("fake").read_text())
    assert {"pid", "start_ticks", "argv_hash", "pgid"} <= set(rec)


def test_existing_log_is_tightened(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8803)))
    sup._ensure_dirs()
    sup.log_path("fake").write_text("old")
    sup.log_path("fake").chmod(0o666)
    assert sup.start("fake").ok
    assert sup.log_path("fake").stat().st_mode & 0o777 == 0o600


def test_child_env_is_sanitized(make_sup, server_script, monkeypatch):
    monkeypatch.setenv("PA_TEST_SECRET", "hunter2")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PA_LLM_API_KEY", "k")
    sup = make_sup(fake_service(server_script, port=mport(8804)))
    assert sup.start("fake").ok
    full = get(lport(8804), "/envfull").decode()
    names = set(json.loads(get(lport(8804), "/env")))
    assert "hunter2" not in full and "sk-test" not in full
    assert not {"PA_TEST_SECRET", "OPENAI_API_KEY", "PA_LLM_API_KEY"} & names
    assert {"PATH", "HOME"} <= names
    env = json.loads(full)
    assert env["XDG_DATA_HOME"] == str(
        sup.root / "sandbox" / "data"
    )  # offset run: one shared throw-away sandbox (12b F4)


def test_env_allow_is_per_service(make_sup, server_script, monkeypatch):
    monkeypatch.setenv("MY_APP_TOKEN", "t0k")
    sup = make_sup(fake_service(server_script, port=mport(8805), env_allow=("MY_APP_TOKEN",)))
    assert sup.start("fake").ok
    assert "MY_APP_TOKEN" in set(json.loads(get(lport(8805), "/env")))


def test_health_timeout_is_unhealthy(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8806), mode="hang"), health_timeout=1.0)
    r = sup.start("fake")
    assert not r.ok and r.status.state == UNHEALTHY
    time.sleep(1.2)
    assert sup.status("fake")[0].state == UNHEALTHY
    assert sup.stop("fake").ok and sup.status("fake")[0].state == STOPPED


def test_early_exit_reports_stopped(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8807), mode="exit"))
    r = sup.start("fake")
    assert not r.ok and r.status.state == STOPPED and "code 3" in r.message
    assert not sup.pid_path("fake").exists()


def test_foreign_process_on_port_is_not_killed(make_sup, server_script):
    foreign = subprocess.Popen([sys.executable, str(server_script), str(lport(8808)), "ok"])  # noqa: S603
    try:
        for _ in range(50):
            try:
                get(lport(8808))
                break
            except OSError:
                time.sleep(0.1)
        sup = make_sup(fake_service(server_script, port=mport(8808)))
        assert sup.status("fake")[0].state == PORT_BUSY
        r = sup.start("fake")
        assert not r.ok and r.status.state == PORT_BUSY and "left alone" in r.message
        s = sup.stop("fake")
        assert not s.ok and "not started by the console" in s.message
        assert foreign.poll() is None  # still running
        assert get(lport(8808)) == b"ok"
    finally:
        foreign.kill()
        foreign.wait()


def test_external_service_running_is_reported_not_managed(make_sup, server_script):
    foreign = subprocess.Popen([sys.executable, str(server_script), str(lport(8809)), "ok"])  # noqa: S603
    try:
        for _ in range(50):
            try:
                get(lport(8809))
                break
            except OSError:
                time.sleep(0.1)
        ext = Service("wellbeing", "Wellbeing", "optional", (), None, mport(8809), consent_category="health")
        sup = make_sup(ext)
        st = sup.status("wellbeing")[0]
        assert st.state == RUNNING and "not started by the console" in st.detail
        r = sup.start("wellbeing")
        assert not r.ok and "no start command" in r.message
        assert foreign.poll() is None
    finally:
        foreign.kill()
        foreign.wait()


def test_listening_beyond_loopback_is_stopped(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8810), mode="expose"))
    r = sup.start("fake")
    assert not r.ok and "beyond 127.0.0.1" in r.message
    assert sup.status("fake")[0].state == STOPPED
    assert procinfo.listeners(lport(8810)) == []


def test_protected_ports_refused_without_opt_in(make_sup, server_script, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "0")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    monkeypatch.setattr(procinfo, "listeners", lambda p: pytest.fail("must not even probe a live port"))
    for port in (8765, 8766, 8767, 8768, 8770, 8780, 3000, 5433, 8888, 11434):
        sup = make_sup(fake_service(server_script, sid="live", port=port))
        r = sup.start("live")
        assert not r.ok and r.status.state == REFUSED and "PA_CONSOLE_ALLOW_LIVE_PORTS" in r.message
        assert sup.status("live")[0].state == REFUSED
        with pytest.raises(ConsoleError):
            sup.open_url("live")


def test_protected_ports_opt_in(monkeypatch, sandbox):
    monkeypatch.setenv("PA_CONSOLE_ALLOW_LIVE_PORTS", "1")
    assert live_ports_allowed() and protected_reason(8765) is None
    monkeypatch.delenv("PA_CONSOLE_ALLOW_LIVE_PORTS")
    assert protected_reason(8765) is not None
    cfg = sandbox / "config" / "personal-assistant"
    cfg.mkdir(parents=True)
    (cfg / "config.toml").write_text("[console]\nallow_live_ports = true\n")
    assert protected_reason(8765) is None
    assert protected_reason(28765) is None


def test_offset_validation(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8811)))
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "abc")
    with pytest.raises(ConsoleError):
        sup.status("fake")
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "70000")
    with pytest.raises(ConsoleError):
        sup.status("fake")


def test_kill_switch_blocks_start(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8812)), kill=True)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    r = sup.start("fake")
    assert not r.ok and "kill switch" in r.message
    assert sup.up("all")[0].message.count("kill switch") == 1
    assert not sup.pid_path("fake").exists()


def test_kill_switch_default_reads_settings_and_fails_closed(server_script, tmp_path):
    from personal_assistant import paths
    from personal_assistant.console.registry import Registry
    from personal_assistant.data.db import connect
    from personal_assistant.memory.store import SettingsStore

    reg = Registry({"fake": fake_service(server_script, port=mport(8813))})
    sup = Supervisor(reg, root=tmp_path / "c")
    SettingsStore(connect(paths.db_path())).set_kill_switch(True)
    assert "kill switch" in sup.start("fake").message
    assert not sup.pid_path("fake").exists()
    paths.db_path().write_bytes(b"not a database")  # unreadable settings: fail closed
    assert "kill switch" in sup.start("fake").message


def test_stop_allowed_while_kill_switch_on(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8814)))
    assert sup.start("fake").ok
    sup._kill_switch = lambda: True
    assert sup.stop("fake").ok and sup.status("fake")[0].state == STOPPED


def test_pid_reuse_is_never_killed(make_sup, server_script):
    bystander = subprocess.Popen(["sleep", "60"])  # noqa: S607
    try:
        sup = make_sup(fake_service(server_script, port=mport(8815)))
        sup._ensure_dirs()
        sup._write_rec(
            "fake",
            {
                "pid": bystander.pid,
                "pgid": bystander.pid,
                "start_ticks": procinfo.start_ticks(bystander.pid),
                "argv_hash": procinfo.hash_bytes(b"something\x00else\x00"),
                "started": time.time(),
                "port": lport(8815),
            },
        )
        r = sup.stop("fake")
        assert r.ok and "stale" in r.message or "already stopped" in r.message
        assert bystander.poll() is None and procinfo.pid_alive(bystander.pid)
        assert not sup.pid_path("fake").exists()
        # right cmdline but a different start time (pid recycled to an identical command): still refused
        sup._write_rec(
            "fake",
            {
                "pid": bystander.pid,
                "pgid": bystander.pid,
                "start_ticks": "1",
                "argv_hash": procinfo.hash_bytes(procinfo.cmdline(bystander.pid) or b""),
                "started": time.time(),
                "port": None,
            },
        )
        sup.stop("fake")
        assert bystander.poll() is None
    finally:
        bystander.send_signal(signal.SIGKILL)
        bystander.wait()


def test_stale_pid_file_is_cleaned(make_sup, server_script):
    done = subprocess.Popen([sys.executable, "-c", "pass"])  # noqa: S603
    done.wait()
    sup = make_sup(fake_service(server_script, port=mport(8816)))
    sup._ensure_dirs()
    sup._write_rec(
        "fake", {"pid": done.pid, "pgid": done.pid, "start_ticks": "1", "argv_hash": "x", "started": 0}
    )
    st = sup.status("fake")[0]
    assert st.state == STOPPED and not sup.pid_path("fake").exists()
    sup.pid_path("fake").write_text("{not json")
    sup.pid_path("fake").chmod(
        0o600
    )  # a file that is not private is "not trustworthy" instead (test_console_fixes4)
    assert sup.status("fake")[0].state == STOPPED and not sup.pid_path("fake").exists()


def test_stop_kills_the_whole_group(make_sup, server_script, tmp_path):
    marker = tmp_path / "grandchild.pid"
    svc = fake_service(server_script, port=mport(8817), mode="group")
    svc = Service(svc.id, svc.title, svc.kind, (*svc.argv, str(marker)), None, mport(8817))
    sup = make_sup(svc)
    assert sup.start("fake").ok
    gpid = int(marker.read_text())
    assert procinfo.pid_alive(gpid)
    assert sup.stop("fake").ok
    for _ in range(40):
        if not procinfo.pid_alive(gpid):
            break
        time.sleep(0.1)
    assert not procinfo.pid_alive(gpid)


def test_not_installed_message(make_sup):
    svc = Service(
        "ghost",
        "Ghost",
        "tool",
        ("definitely-not-installed-xyz", "go"),
        None,
        None,
        install_hint="From ghost/: pip install -e .",
    )
    sup = make_sup(svc)
    st = sup.status("ghost")[0]
    assert (
        st.state == NOT_INSTALLED
        and "pip install -e ." in st.detail
        and "definitely-not-installed-xyz" in st.detail
    )
    r = sup.start("ghost")
    assert not r.ok and r.status.state == NOT_INSTALLED and "From ghost/: pip install -e ." in r.message


def test_missing_cwd_is_not_installed(make_sup, tmp_path):
    svc = Service("m", "M", "tool", (sys.executable, "-V"), tmp_path / "nope", None, install_hint="clone it")
    assert make_sup(svc).start("m").status.state == NOT_INSTALLED


def test_disabled_service_does_not_start(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8818), enabled=False))
    r = sup.start("fake")
    assert not r.ok and r.status.state == "disabled" and not sup.pid_path("fake").exists()


def test_port_less_tool_runs_in_background(make_sup):
    svc = Service("t", "T", "tool", (sys.executable, "-c", "print('hi')"), None, None)
    sup = make_sup(svc)
    r = sup.start("t")
    assert r.ok and "finished" in r.message
    assert "hi" in sup.log_path("t").read_text()


@pytest.mark.parametrize("bad", ["../x", "a;b", "x" * 500, "a b", "$(id)", "", "-rf", "a/b", "A"])
def test_hostile_ids(make_sup, server_script, bad, tmp_path):
    sup = make_sup(fake_service(server_script, port=mport(8819)))
    for fn in (sup.start, sup.stop, sup.open_url, sup.status):
        with pytest.raises(ConsoleError):
            fn(bad)
    assert not (tmp_path / "console").exists() or not list((tmp_path / "console").rglob("*x*"))


def test_open_url(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8820)))
    assert sup.open_url("fake") == f"http://127.0.0.1:{lport(8820)}/"
    t = Service("t", "T", "tool", ("x",), None, None)
    with pytest.raises(ConsoleError, match="no web page"):
        make_sup(t).open_url("t")


def test_audit_hook_called(make_sup, server_script):
    seen: list[tuple[str, str, str]] = []
    sup = make_sup(fake_service(server_script, port=mport(8821)), audit=lambda *a: seen.append(a))
    sup.start("fake")
    sup.stop("fake")
    assert [e[1] for e in seen] == ["console.start", "console.stop"]
    assert os.getpid() > 0


def test_concurrent_status_reads_never_report_starting(make_sup, server_script, monkeypatch):
    """Two pages (the Console poll and the Today overview) read the state at the same time: a READ must not make the
    other read report "starting" (the browser check saw a running service flip to starting and fail its stop-confirm
    assertions). A real start or stop in progress still reports starting."""
    import threading

    sup = make_sup(fake_service(server_script, port=mport(8801)))
    assert sup.start("fake").status.state == RUNNING
    real = sup._status

    def slow(svc):  # a slow read (procfs walk under load) widens the window deterministically
        time.sleep(0.4)
        return real(svc)

    monkeypatch.setattr(sup, "_status", slow)
    out: list[str] = []
    ts = [threading.Thread(target=lambda: out.append(sup.status("fake")[0].state)) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert out == [RUNNING] * 3, out
    # a mutation that holds the lock is still shown as in progress
    with sup._exclusive("fake", wait=0) as got:
        assert got
        holder = threading.Thread(target=lambda: out.append(sup.status("fake")[0].state))
        holder.start()
        holder.join()
    assert out[-1] == "starting", out
