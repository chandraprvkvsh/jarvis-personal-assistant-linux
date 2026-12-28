# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Regression tests for E2E-RESULTS-4 defects N1-N8 (console side). Ports 29xxx are used unshifted; the rest are
shifted by the autouse 20000 offset (so 28xxx)."""

from __future__ import annotations

import errno
import json
import os
import signal
import stat
import subprocess
import threading
import time
import urllib.request

import pytest

from personal_assistant.console import procinfo, supervisor
from personal_assistant.console.supervisor import RUNNING, STOPPED, Supervisor

from .conftest import fake_service, lport, mport

pytestmark = pytest.mark.enable_socket


def get(port: int, path: str = "/") -> bytes:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:  # noqa: S310
        return bytes(r.read())


# ---- N6 ---------------------------------------------------------------------------------------------------------
def test_n6_pidfile_write_failure_kills_the_new_group(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8901)))
    seen: list[int] = []

    def boom(self, sid, rec):
        seen.append(rec["pid"])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Supervisor, "_write_rec", boom)
    r = sup.start("fake")
    assert not r.ok
    assert "\n" not in r.message and "Traceback" not in r.message
    assert "No space" in r.message or "space" in r.message
    assert seen and procinfo.group_pids(seen[0]) == [] and not procinfo.pid_alive(seen[0])
    assert procinfo.listeners(lport(8901)) == []


# ---- N5 ---------------------------------------------------------------------------------------------------------
def test_n5_symlink_log_is_refused_and_target_untouched(make_sup, server_script, tmp_path):
    target = tmp_path / "victim.txt"
    target.write_text("precious")
    target.chmod(0o644)
    sup = make_sup(fake_service(server_script, port=mport(8902)))
    sup._ensure_dirs()
    sup.log_path("fake").symlink_to(target)
    r = sup.start("fake")
    assert not r.ok and "\n" not in r.message and "symbolic link" in r.message
    assert target.read_text() == "precious" and stat.S_IMODE(target.stat().st_mode) == 0o644
    assert procinfo.listeners(lport(8902)) == []


def test_n5_fifo_log_is_refused_without_blocking(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8903)))
    sup._ensure_dirs()
    os.mkfifo(sup.log_path("fake"))
    t0 = time.monotonic()
    r = sup.start("fake")
    assert not r.ok and "regular file" in r.message and time.monotonic() - t0 < 5
    assert procinfo.listeners(lport(8903)) == []


# ---- N7 ---------------------------------------------------------------------------------------------------------
CAP = 5 * 1024 * 1024


def test_n7_log_is_capped_with_one_rotated_generation(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8904), mode="flood"))
    log, old = sup.log_path("fake"), sup.log_path("fake").with_name("fake.log.1")
    peak = [0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            for p in (log, old):
                try:
                    peak[0] = max(peak[0], p.stat().st_size)
                except OSError:
                    pass
            time.sleep(0.005)

    th = threading.Thread(target=sample)
    th.start()
    try:
        assert sup.start("fake").ok
        last, deadline = -1, time.monotonic() + 8
        while time.monotonic() < deadline:  # the pump drains asynchronously: wait until it settles
            size = log.stat().st_size + (old.stat().st_size if old.exists() else 0)
            if size == last and size > CAP:
                break
            last = size
            time.sleep(0.3)
    finally:
        stop.set()
        th.join()
    assert old.exists(), "no rotated generation"
    assert log.stat().st_size <= CAP and old.stat().st_size <= CAP and peak[0] <= CAP
    assert stat.S_IMODE(log.stat().st_mode) == 0o600 and stat.S_IMODE(old.stat().st_mode) == 0o600
    assert not log.with_name("fake.log.2").exists()


def test_n7_log_is_rotated_at_start(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8905)))
    sup._ensure_dirs()
    sup.log_path("fake").write_text("previous run")
    assert sup.start("fake").ok
    old = sup.log_path("fake").with_name("fake.log.1")
    assert old.read_text() == "previous run" and stat.S_IMODE(old.stat().st_mode) == 0o600


# ---- N3 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rec",
    [
        {"pid": 2**70, "pgid": 2**70},
        {"pid": -5, "pgid": -5},
        {"pid": 1.5, "pgid": 1.5},
        {"pid": True, "pgid": True},
        {"pid": "123", "pgid": "123"},
        {"pid": 123456, "pgid": 2**70},
        {"pid": 123456, "pgid": 123456, "start_ticks": [1], "started": "x"},
    ],
)
def test_n3_absurd_pid_records_are_unreadable(make_sup, server_script, rec):
    sup = make_sup(fake_service(server_script, port=mport(8906)))
    sup._ensure_dirs()
    sup._write_rec("fake", rec)
    st = sup.status("all")  # must not raise
    assert st[0].state == STOPPED
    assert sup.stop("fake").ok is not None and sup.down("all") is not None
    assert not sup.pid_path("fake").exists()


def test_n3_api_list_never_500s(make_sup, server_script):
    from fastapi.testclient import TestClient

    from personal_assistant.app import create_app
    from personal_assistant.contracts.fakes import fake_services
    from personal_assistant.security import auth

    sup = make_sup(fake_service(server_script, port=mport(8907)))
    sup._ensure_dirs()
    sup._write_rec("fake", {"pid": 2**70, "pgid": 2**70})
    app = create_app(fake_services(), auth=True)
    app.state.console = sup
    origin = "http://127.0.0.1:8780"
    c = TestClient(app, base_url=origin)
    assert c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False).status_code == 303
    r = c.get("/api/v1/console/services")
    assert r.status_code == 200 and r.json()[0]["state"] == "stopped"


# ---- N2 ---------------------------------------------------------------------------------------------------------
def _decoy():
    return subprocess.Popen(["sleep", "60"], start_new_session=True)  # noqa: S607


def _forged(decoy, **kw):
    rec = {
        "pid": decoy.pid,
        "pgid": decoy.pid,
        "start_ticks": procinfo.start_ticks(decoy.pid),
        "argv_hash": "0" * 64,  # wrong command line hash
        "started": time.time(),
        "port": None,
    }
    rec.update(kw)
    return rec


def test_n2_cmdline_hash_alone_is_only_a_note(make_sup, server_script):
    # identity is the private pid file + our group + the leader's start time. A changed command line
    # (a service that re-executed) is reported, not a reason to drop the record or refuse stop. A wrong start time
    # (test_pid_reuse_is_never_killed) or a non-leader (test_n2_recorded_pgid_...) is still never signalled.
    d = _decoy()
    try:
        sup = make_sup(fake_service(server_script, port=mport(8908)))
        sup._ensure_dirs()
        sup._write_rec("fake", _forged(d))
        assert "command line changed" in sup.status("fake")[0].detail
        assert sup.pid_path("fake").exists()
        r = sup.stop("fake")
        assert r.ok, r.message
        d.wait(5)
        assert d.poll() is not None
    finally:
        d.kill()
        d.wait()


def test_n2_symlinked_pid_file_is_not_followed(make_sup, server_script, tmp_path):
    d = _decoy()
    try:
        sup = make_sup(fake_service(server_script, port=mport(8909)))
        sup._ensure_dirs()
        real = tmp_path / "elsewhere.json"
        real.write_text(
            json.dumps(
                _forged(
                    d, argv_hash=procinfo.hash_bytes(procinfo.cmdline(d.pid) or b"")
                )  # even a perfect record
            )
        )
        real.chmod(0o600)
        sup.pid_path("fake").symlink_to(real)
        r = sup.stop("fake")
        assert not r.ok and "pid file is not trustworthy" in r.message
        time.sleep(0.3)
        assert d.poll() is None and real.exists()
    finally:
        d.kill()
        d.wait()


def test_n2_foreign_owner_or_loose_mode_is_not_trusted(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8910)))
    assert sup.start("fake").ok
    pid = json.loads(sup.pid_path("fake").read_text())["pid"]
    real = os.fstat
    monkeypatch.setattr(
        supervisor,
        "_file_stat",
        lambda fd: type("S", (), {"st_mode": real(fd).st_mode, "st_uid": os.getuid() + 1})(),
    )
    r = sup.stop("fake")
    assert not r.ok and "pid file is not trustworthy" in r.message
    assert procinfo.pid_alive(pid)
    monkeypatch.undo()
    sup.pid_path("fake").chmod(0o644)  # group/world readable: also refused
    r = sup.stop("fake")
    assert not r.ok and "pid file is not trustworthy" in r.message and procinfo.pid_alive(pid)
    sup.pid_path("fake").chmod(0o600)
    assert sup.stop("fake").ok and not procinfo.pid_alive(pid)


def test_n2_recorded_pgid_must_equal_pid_and_live_group_leader(make_sup, server_script):
    # decoy is NOT a group leader (same group as the test): ticks and hash match, getpgid(pid) != pid
    d = subprocess.Popen(["sleep", "60"])  # noqa: S607
    try:
        sup = make_sup(fake_service(server_script, port=mport(8911)))
        sup._ensure_dirs()
        sup._write_rec(
            "fake",
            _forged(d, argv_hash=procinfo.hash_bytes(procinfo.cmdline(d.pid) or b"")),
        )
        sup.stop("fake")
        time.sleep(0.2)
        assert d.poll() is None
    finally:
        d.kill()
        d.wait()


# ---- N4 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["daemon", "daemon1"])
def test_n4_daemonised_service_is_adopted_and_stoppable(make_sup, server_script, mode):
    sup = make_sup(  # a detaching daemon is adopted only on explicit opt-in
        fake_service(
            server_script, port=mport(8912) if mode == "daemon" else mport(8913), mode=mode, daemonizes=True
        )
    )
    r = sup.start("fake")
    assert r.ok and r.status.state == RUNNING, r.message
    port = lport(8912) if mode == "daemon" else lport(8913)
    assert get(port) == b"ok"
    assert sup.status("fake")[0].state == RUNNING
    assert sup.stop("fake").ok
    time.sleep(0.3)
    assert procinfo.listeners(port) == [] and not sup.pid_path("fake").exists()


def test_n4_exit_zero_with_nothing_listening_is_not_success(make_sup, server_script):
    sup = make_sup(fake_service(server_script, port=mport(8914), mode="exit0"), health_timeout=1.5)
    r = sup.start("fake")
    assert not r.ok and "daemonised" in r.message and "not tracked" in r.message
    assert not sup.pid_path("fake").exists()


def test_n4_a_foreign_listener_is_not_adopted(make_sup, server_script):
    # something else already holds the port: the console reports port busy, adopts nothing
    other = subprocess.Popen(  # noqa: S603
        [__import__("sys").executable, str(server_script), str(lport(8915)), "ok"], start_new_session=True
    )
    try:
        for _ in range(100):
            if procinfo.listeners(lport(8915)):
                break
            time.sleep(0.05)
        sup = make_sup(fake_service(server_script, port=mport(8915), mode="daemon", daemonizes=True))
        r = sup.start("fake")
        assert not r.ok and not sup.pid_path("fake").exists()
        assert other.poll() is None
    finally:
        os.killpg(other.pid, signal.SIGKILL)
        other.wait()


# ---- N1 ---------------------------------------------------------------------------------------------------------
def test_n1_offset_run_redirects_sibling_ports(make_sup, server_script):
    import sys

    svc = fake_service(server_script, port=mport(8916), mode="ports", env_allow=("PYTHONPATH",))
    assert sys.path  # the stub imports personal_assistant through the inherited PYTHONPATH
    sup = make_sup(svc)
    assert sup.start("fake").ok
    got = json.loads(get(lport(8916), "/ports"))
    assert got == {
        "momentum": 28765,
        "vitalis": 28766,
        "business_hub": 28767,
        "focus_shield": 28767,  # Focus Shield lives in the Work app (8767)
        "wellbeing": 48310,  # the Jarvis Wellbeing default (28310) shifted; the console does not run it
        "searxng": 48888,  # Jarvis's own SearXNG defaults to 28888 (+ the 20000 offset)
        "daybook": 28769,
    }
    assert not set(got.values()) & supervisor.PROTECTED_PORTS


def test_n1_no_offset_changes_nothing(make_sup, server_script, monkeypatch):
    monkeypatch.delenv("PA_CONSOLE_PORT_OFFSET")
    sup = make_sup(
        fake_service(server_script, port=mport(8917))
    )  # no offset: the manifest port is the real (free) one
    assert sup.start("fake").ok and sup.status("fake")[0].port == lport(8917)
    env = json.loads(get(lport(8917), "/env"))
    assert not [k for k in env if k.startswith("PA_PORT_")]
