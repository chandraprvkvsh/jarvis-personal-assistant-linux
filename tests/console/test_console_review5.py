# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Fixes from the fifth adversarial review of the console supervisor. Real children only on
loopback ports 29000-29099 (manifest port 9000-9099 + the test offset 20000), in the sandboxed XDG tree."""

from __future__ import annotations

import logging
import logging.config
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import httpx
import pytest

from personal_assistant.console import logpump, procinfo, supervisor
from personal_assistant.console.registry import Registry, Service, load_registry
from personal_assistant.console.supervisor import (
    PORT_BUSY,
    PROTECTED_PORTS,
    REFUSED,
    RUNNING,
    STOPPED,
    Supervisor,
)
from personal_assistant.security import logredact

from .conftest import fake_service, lport, mport

pytestmark = pytest.mark.enable_socket


def get(port: int, path: str = "/") -> bytes:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:  # noqa: S310
        return bytes(r.read())


def wait_listen(port: int, up: bool = True, t: float = 8.0) -> bool:
    end = time.monotonic() + t
    while time.monotonic() < end:
        if bool(procinfo.listeners(port)) == up:
            return True
        time.sleep(0.05)
    return False


def stranger(server_script: Path, port: int) -> subprocess.Popen[bytes]:
    return subprocess.Popen(  # noqa: S603
        [sys.executable, str(server_script), str(port), "ok"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def kill(p: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
    p.wait()


def portless(sid: str = "tool") -> Service:
    return Service(sid, "Tool", "tool", (sys.executable, "-c", "pass"), None, None)


# ---- H1: derived sibling ports must never land on a protected port -------------------------------------------------
def test_h1_every_offset_1_to_200_never_hands_a_protected_or_bad_port(tmp_path, monkeypatch):
    reg = load_registry()
    sup = Supervisor(reg, root=tmp_path / "c", kill_switch=lambda: False)
    refused = set()
    for off in range(1, 201):
        monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(off))
        for svc in reg.all():
            try:
                env = sup._env(svc)
            except supervisor.ConsoleError as e:
                assert "port" in str(e)
                refused.add(off)
                continue
            vals = [int(v) for k, v in env.items() if k.startswith("PA_PORT_") or k == "PA_VOICELOG_PORT"]
            assert vals, off
            assert not set(vals) & PROTECTED_PORTS, (off, svc.id, env)
            assert all(1024 <= v <= 65535 for v in vals)
    assert {1, 2, 3, 5, 98} <= refused


def test_h1_start_is_refused_with_one_line_and_nothing_runs(make_sup, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "1")  # momentum+1 = 8766 (vitalis, live)
    sup = make_sup(portless())
    r = sup.start("tool")
    assert not r.ok and r.status.state == REFUSED and "\n" not in r.message and "8766" in r.message
    assert not sup.pid_path("tool").exists()


def test_h1_opt_in_allows_it(make_sup, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "1")
    monkeypatch.setenv("PA_CONSOLE_ALLOW_LIVE_PORTS", "1")
    sup = make_sup(portless())
    assert sup.start("tool").ok


def test_h1_sibling_ports_follow_the_configured_override(tmp_path, monkeypatch):
    sup = Supervisor(Registry({}), root=tmp_path / "c", kill_switch=lambda: False)
    monkeypatch.setenv("PA_PORT_MOMENTUM", "9001")
    env = sup._env(portless())
    assert env["PA_PORT_MOMENTUM"] == "29001"
    monkeypatch.setenv("PA_PORT_MOMENTUM", "8700")
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "65")  # 8700 + 65 = 8765: the live planner
    with pytest.raises(supervisor.ConsoleError, match="8765"):
        sup._env(portless())


# ---- M1: a service that re-execs after its health check stays managed ---------------------------------------------
REEXEC = r"""
import http.server, os, sys, threading, time
port = int(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a):
        pass
srv = http.server.HTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
time.sleep(2.5)
srv.server_close()
os.execv(sys.executable, [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"])
"""


def test_m1_reexec_after_health_check_stays_managed_and_stoppable(make_sup, tmp_path):
    script = tmp_path / "reexec.py"
    script.write_text(REEXEC)
    svc = Service("rx", "Rx", "core", (sys.executable, str(script), "{port}"), tmp_path, mport(9011))
    sup = make_sup(svc)
    assert sup.start("rx").ok
    for _ in range(300):  # wait for the re-exec'd server itself (the first one answers "ok")
        try:
            if get(lport(9011)) != b"ok":
                break
        except OSError:
            pass
        time.sleep(0.1)
    else:
        pytest.fail("the service never re-exec'd")
    st = sup.status("rx")[0]
    assert st.state == RUNNING, st
    r = sup.stop("rx")
    assert r.ok, r.message
    assert wait_listen(lport(9011), up=False)


# ---- M2: a stranger that binds our port after the launcher exited is not adopted -------------------------------------
def test_m2_stranger_binding_after_launcher_start_is_not_adopted(make_sup, server_script):
    launcher = Service(
        "lz",
        "Lz",
        "core",
        (sys.executable, "-c", "import time; time.sleep(0.4)", "{port}"),
        None,
        mport(9021),
    )
    sup = make_sup(launcher, health_timeout=3.0)
    box: dict[str, subprocess.Popen[bytes]] = {}

    def later() -> None:
        time.sleep(0.7)
        box["p"] = stranger(server_script, lport(9021))

    t = threading.Thread(target=later)
    t.start()
    try:
        r = sup.start("lz")
        t.join()
        assert not r.ok and "not tracked" in r.message, r.message
        sup.stop("lz")
        assert box["p"].poll() is None and wait_listen(lport(9021))
    finally:
        t.join()
        if "p" in box:
            kill(box["p"])


def test_m2_daemonizes_opt_in_still_adopts(make_sup, server_script):
    sup = make_sup(fake_service(server_script, "dz", mport(9022), "daemon", daemonizes=True))
    r = sup.start("dz")
    assert r.ok and r.status.state == RUNNING, r.message
    assert sup.stop("dz").ok and wait_listen(lport(9022), up=False)


def test_m2_daemon_without_opt_in_is_not_tracked(make_sup, server_script):
    sup = make_sup(fake_service(server_script, "dn", mport(9023), "daemon"), health_timeout=2.0)
    r = sup.start("dn")
    assert not r.ok and "not tracked" in r.message
    # the daemon is not ours: clean it up by hand (test only)
    for pid in procinfo.listener_pids(lport(9023)) or ():
        os.kill(pid, signal.SIGKILL)
    assert wait_listen(lport(9023), up=False)


# ---- M3: percent-encoded and case-shifted token keys are redacted --------------------------------------------------
LEAKS = [
    ("/auth?%74=SECRET01&next=/", "SECRET01"),
    ("/auth?%6b=SECRET02", "SECRET02"),
    ("/auth?%6B=SECRET03", "SECRET03"),
    ("/auth?T=SECRET04", "SECRET04"),
    ("/auth?next=/&t=a&t=SECRET05", "SECRET05"),
    ("/auth?%2574=SECRET06", "SECRET06"),
    ("/auth?zz=SECRET07", "SECRET07"),  # /auth: the whole query goes
    ("/AUTH/?q=SECRET08", "SECRET08"),
    ("/%61uth?q=SECRET09", "SECRET09"),
    ("/other?%54=SECRET10&x=1", "SECRET10"),
    ("/other?a=1;t=SECRET11", "SECRET11"),
]


def _access_log(path: str, capsys) -> str:
    saved = {
        n: (lg.handlers[:], lg.filters[:], lg.propagate)
        for n in ("uvicorn.access", "uvicorn")
        for lg in [logging.getLogger(n)]
    }
    try:
        logging.config.dictConfig(logredact.uvicorn_log_config())
        # exactly what uvicorn's h11/httptools protocol logs: (client, method, path+query, http version, status)
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d', "127.0.0.1:5", "GET", path, "1.1", 303
        )
        out = capsys.readouterr()
        return str(out.out + out.err)
    finally:
        for n, (h, f, p) in saved.items():
            lg = logging.getLogger(n)
            lg.handlers[:], lg.filters[:], lg.propagate = h, f, p


@pytest.mark.parametrize(("path", "secret"), LEAKS)
def test_m3_encoded_keys_never_reach_the_access_log(path, secret, capsys):
    text = _access_log(path, capsys)
    assert "GET /" in text and secret not in text, text


def test_m3_harmless_queries_are_kept(capsys):
    assert "/api/v1/health?x=1&page=2" in _access_log("/api/v1/health?x=1&page=2", capsys)


# ---- M4 / L2: the log writer recovers, counts drops, and holds its cap -------------------------------------------
def _run_pump(path: str, cap: int, chunks: list[bytes], gap: float = 0.15) -> None:
    r, w = os.pipe()
    t = threading.Thread(target=logpump.pump, args=(path, cap, r))
    t.start()
    try:
        for c in chunks:
            os.write(w, c)
            time.sleep(gap)
    finally:
        os.close(w)
        t.join(10)
        os.close(r)
    assert not t.is_alive()


def test_m4_failed_open_recovers_and_marks_the_drop(tmp_path, monkeypatch):
    real = logpump.open_log
    calls = {"n": 0}

    def flaky(p: str) -> int:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OSError(28, "No space left on device")
        return int(real(p))

    monkeypatch.setattr(logpump, "open_log", flaky)
    monkeypatch.setattr(logpump, "RETRY_MIN", 0.0, raising=False)
    path = str(tmp_path / "s.log")
    _run_pump(path, 1 << 20, [b"A" * 100, b"B" * 50])
    data = Path(path).read_bytes()
    assert b"B" * 50 in data and b"A" not in data
    assert b"100 bytes" in data and b"dropped" in data


def test_l2_rotation_failure_still_holds_the_cap(tmp_path):
    path = str(tmp_path / "s.log")
    os.mkdir(path + ".1")  # rotation target is a directory: os.replace fails
    cap = 200_000
    _run_pump(path, cap, [b"x" * 60_000] * 15, gap=0.01)
    assert os.path.getsize(path) <= cap


def test_l2_prepare_log_with_a_directory_rotation_target_still_starts(make_sup):
    sup = make_sup(portless())
    sup._ensure_dirs()
    logp = sup.log_path("tool")
    logp.write_bytes(b"old\n")
    os.chmod(logp, 0o600)
    os.mkdir(str(logp) + ".1")
    r = sup.start("tool")
    assert r.ok, r.message


# ---- L1: a dead log writer is reported as such ---------------------------------------------------------------------
PIPEY = r"""
import http.server, signal, sys
signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # like a native program: a write to a closed pipe kills it
port = int(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        sys.stdout.write("hit\n" * 20000); sys.stdout.flush()
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def test_l1_log_writer_death_is_reported(make_sup, tmp_path):
    script = tmp_path / "pipey.py"
    script.write_text(PIPEY)
    svc = Service("pp", "Pp", "core", (sys.executable, str(script), "{port}"), None, mport(9041))
    sup = make_sup(svc)
    assert sup.start("pp").ok
    pump = sup._pumps[-1]
    pump.kill()
    pump.wait()
    st = sup.status("pp")[0]
    assert "log writer died" in st.detail, st
    try:
        get(lport(9041))
    except OSError:
        pass
    for _ in range(50):
        st = sup.status("pp")[0]
        if st.state == STOPPED:
            break
        time.sleep(0.1)
    assert st.state == STOPPED and "log writer died" in st.detail, st


# ---- L3: a stranger on our port is detected even while our launcher lives -----------------------------------------
def test_l3_status_sees_a_stranger_while_our_leader_lives(make_sup, server_script):
    sup = make_sup(fake_service(server_script, "hg", mport(9051), "hang"), health_timeout=1.0)
    r = sup.start("hg")
    assert not r.ok
    p = stranger(server_script, lport(9051))
    try:
        assert wait_listen(lport(9051))
        st = sup.status("hg")[0]
        assert st.state == PORT_BUSY, st
        sup.stop("hg")
        assert p.poll() is None
    finally:
        kill(p)


def test_l3_start_does_not_take_a_strangers_answer_as_ours(make_sup, server_script):
    sup = make_sup(fake_service(server_script, "hs", mport(9052), "hang"), health_timeout=4.0)
    box: dict[str, subprocess.Popen[bytes]] = {}

    def later() -> None:
        time.sleep(0.5)
        box["p"] = stranger(server_script, lport(9052))

    t = threading.Thread(target=later)
    t.start()
    try:
        r = sup.start("hs")
        t.join()
        assert not r.ok and r.status.state == PORT_BUSY, r.message
        assert box["p"].poll() is None
    finally:
        t.join()
        if "p" in box:
            kill(box["p"])


# ---- L4: a sibling URL alone does not make a service external ---------------------------------------------------
@pytest.fixture
def no_ext_env(monkeypatch):
    for k in ("PA_CONSOLE_MODE", "PA_CONSOLE_EXTERNAL", "PA_SIBLING_URL_MOMENTUM", "PA_SIBLING_URL_VITALIS"):
        monkeypatch.delenv(k, raising=False)


def test_l4_sibling_url_alone_keeps_console_mode(monkeypatch, no_ext_env):
    monkeypatch.setenv("PA_SIBLING_URL_MOMENTUM", "http://127.0.0.1:8765")
    assert load_registry().get("planner").managed == "console"


def test_l4_explicit_external_list(monkeypatch, no_ext_env):
    monkeypatch.setenv("PA_CONSOLE_EXTERNAL", "planner, vitalis")
    reg = load_registry()
    assert reg.get("planner").managed == "external" and reg.get("vitalis").managed == "external"
    assert reg.get("work").managed == "console"


# ---- L5: the model probe never follows a proxy or a redirect ------------------------------------------------------
def test_l5_model_probe_ignores_proxy_env_and_redirects():
    from personal_assistant.agent import doctor_system as ds

    seen: dict[str, object] = {}

    def fake_get(url, **kw):
        seen.update(kw)
        return httpx.Response(200)

    ds.model_reachable("http://127.0.0.1:1/v1", "k", get=fake_get)
    assert seen.get("trust_env") is False and seen.get("follow_redirects") is False


# ---- L6: a hanging DNS lookup in external mode is bounded ------------------------------------------------------
def test_l6_external_dns_is_bounded(tmp_path, monkeypatch, no_ext_env):
    from personal_assistant.adapters import base

    monkeypatch.setenv("PA_CONSOLE_MODE", "container")
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", "slowhost")
    monkeypatch.setenv("PA_PORT_MOMENTUM", "29061")  # a configured sibling port, so the URL passes the policy
    monkeypatch.setenv("PA_SIBLING_URL_MOMENTUM", "http://slowhost:29061")
    monkeypatch.setattr(supervisor, "EXTERNAL_DNS_TIMEOUT", 0.5, raising=False)
    resolved = []

    def slow(*a, **k):
        resolved.append(a)
        time.sleep(6)
        raise OSError("timeout")

    monkeypatch.setattr(base, "_getaddrinfo", slow)
    sup = Supervisor(load_registry(), root=tmp_path / "c", kill_switch=lambda: False)
    t0 = time.monotonic()
    st = sup.status("planner")[0]
    assert st.state == "unreachable" and time.monotonic() - t0 < 3.0, st
    assert resolved  # the lookup really was attempted (the test is not passing on a policy refusal)


# ---- Swift-port parity: id regex and offset parsing ---------------------------------------------------------------
@pytest.mark.parametrize("bad", ["planner\n", "planner\r\n", "\nplanner", "plan\nner"])
def test_service_id_with_a_newline_is_not_a_valid_id(bad):
    from personal_assistant.console.registry import ID_RE, ConsoleError

    assert not ID_RE.match(bad)
    with pytest.raises(ConsoleError, match="not a valid service id"):
        load_registry().get(bad)


def test_config_table_key_with_a_newline_is_refused(sandbox):
    from personal_assistant import paths
    from personal_assistant.console.registry import ConsoleConfigError

    cfg = paths.config_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "config.toml").write_text('[console.services."x\\n"]\ntitle = "X"\nargv = ["x"]\n')
    with pytest.raises(ConsoleConfigError, match="not a valid service id"):
        load_registry()


@pytest.mark.parametrize(
    "raw", ["2_0000", "\uff12\uff10\uff10\uff10\uff10", "+20000", " 2 0000", "20000\n1", "٢٠٠٠٠"]
)
def test_port_offset_accepts_ascii_digits_only(monkeypatch, raw):
    from personal_assistant import ports

    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", raw)
    with pytest.raises(ValueError, match="integer"):
        ports.port_offset()
    with pytest.raises(supervisor.ConsoleError):
        supervisor.port_offset()


def test_port_offset_plain_digits_still_work(monkeypatch):
    from personal_assistant import ports

    for raw, want in (("20000", 20000), (" 20000 ", 20000), ("0", 0), ("", 0)):
        monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", raw)
        assert ports.port_offset() == want
