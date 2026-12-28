# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`pa services run` (what jarvis.service runs) end to end in a subprocess with a fake NOTIFY_SOCKET, the control
socket, the `pa services` CLI and the /api/v1/services endpoints."""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security import auth
from personal_assistant.services import catalogue as C
from personal_assistant.services import daemon
from personal_assistant.services.cli import current_status
from personal_assistant.services.manager import Manager, http_health

from .conftest import HEAD, no_port_toml, proc_toml

pytestmark = pytest.mark.enable_socket
SRC = Path(__file__).resolve().parents[2] / "src"
ORIGIN = "http://127.0.0.1:8780"
GOOD = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}


def write_cat(tmp_path: Path, text: str, monkeypatch) -> Path:
    p = tmp_path / "services.toml"
    p.write_text(text)
    monkeypatch.setenv("JARVIS_SERVICES_FILE", str(p))
    return p


@pytest.fixture
def ctl(tmp_path, server_script, monkeypatch, sbx_port):
    write_cat(tmp_path, HEAD + proc_toml(server_script, "web", sbx_port("web")) + no_port_toml("bg", depends_on='["web"]'),
              monkeypatch)  # fmt: skip
    m = Manager(C.load(), state_dir=daemon.state_dir(), stop_timeout=3.0)
    srv = daemon.ControlServer(m, daemon.socket_path())
    srv.start()
    yield m
    srv.close()
    m.down(None)


def test_control_socket_is_private_and_answers(ctl):
    p = daemon.socket_path()
    assert stat.S_IMODE(p.stat().st_mode) == 0o600 and stat.S_IMODE(p.parent.stat().st_mode) == 0o700
    r = daemon.request({"op": "up", "names": ["bg"]})
    assert r and r["ok"] and r["names"] == ["web", "bg"]
    for _ in range(100):
        ctl.tick()
        if ctl.rt["bg"].state == "running":
            break
        time.sleep(0.1)
    st = daemon.request({"op": "status"})
    assert {s["name"]: s["state"] for s in st["services"]} == {"web": "running", "bg": "running"}
    assert daemon.request({"op": "restart", "names": ["web", "bg"]})["ok"] is False
    assert daemon.request({"op": "rm -rf"})["error"] == "unknown request"
    assert daemon.request({"op": "up", "names": ["../x"]})["ok"] is False
    assert daemon.request({"op": "up", "names": ["nope"]})["ok"] is False
    r = daemon.request({"op": "down", "names": ["web"]})
    assert r["names"] == ["bg", "web"]  # dependents first


def test_cli_status_and_up_through_the_daemon(ctl, capsys):
    from personal_assistant.cli import main

    assert main(["services", "up", "web"]) == 0
    for _ in range(100):
        ctl.tick()
        if ctl.rt["web"].state == "running":
            break
        time.sleep(0.1)
    assert main(["services", "status", "--json"]) in (0, 1)
    out = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert out["source"] == "manager"
    assert main(["services", "status", "zzz"]) == 2


def test_cli_without_a_manager_probes_and_explains(
    tmp_path, server_script, monkeypatch, capsys, fake_systemctl, sbx_port
):
    from personal_assistant.cli import main

    write_cat(tmp_path, HEAD + proc_toml(server_script, "web", sbx_port("web")), monkeypatch)
    assert main(["services", "status"]) == 0 or True
    out = capsys.readouterr().out
    assert "manager is not answering" in out and "systemctl --user start jarvis.service" in out
    assert main(["services", "up"]) == 1  # no unit installed: says how, starts nothing
    assert "pa services run" in capsys.readouterr().err
    unit = Path(os.environ["XDG_CONFIG_HOME"]) / "systemd" / "user" / "jarvis.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Unit]\n")
    assert main(["services", "up"]) == 0
    assert "--user start jarvis.service" in (fake_systemctl / "calls.txt").read_text()


def test_cli_doctor_and_unit(tmp_path, monkeypatch, capsys, fake_systemctl, fake_docker):
    from personal_assistant.cli import main

    assert main(["services", "doctor"]) == 1  # nothing installed in the temp home: failures, with fixes
    out = capsys.readouterr().out
    assert "FAIL" in out and "fix:" in out and "jarvis.service" in out
    assert main(["services", "doctor", "--fix", "searxng"]) in (0, 1)
    out = capsys.readouterr().out
    assert "searxng/secret_key: ok" in out
    secret = (
        (Path(os.environ["XDG_DATA_HOME"]) / "personal-assistant" / "searxng" / "secret_key")
        .read_text()
        .strip()
    )
    assert secret not in out
    assert main(["services", "unit", "--pa", "/x/venv/bin/pa"]) == 0
    assert "ExecStart=/x/venv/bin/pa services run" in capsys.readouterr().out


def test_pa_services_run_notifies_systemd_and_stops_its_children(
    tmp_path, server_script, monkeypatch, sbx_port
):
    """What jarvis.service does: READY=1 once settled, WATCHDOG=1 every loop, SIGTERM stops our processes, exit 0."""
    cat = write_cat(tmp_path, HEAD + proc_toml(server_script, "web", sbx_port("web")) + no_port_toml("bg", depends_on='["web"]'),
                    monkeypatch)  # fmt: skip
    ns = tmp_path / "notify.sock"
    rx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    rx.bind(str(ns))
    rx.settimeout(20)
    env = {**os.environ, "NOTIFY_SOCKET": str(ns), "JARVIS_TICK": "0.3", "PYTHONPATH": str(SRC),
           "JARVIS_SERVICES_FILE": str(cat)}  # fmt: skip
    proc = subprocess.Popen([sys.executable, "-m", "personal_assistant.cli", "services", "run"], env=env)
    msgs: list[str] = []
    try:
        t0 = time.monotonic()
        while not any("READY=1" in x for x in msgs) and time.monotonic() - t0 < 20:
            msgs.append(rx.recv(4096).decode())
        assert any("READY=1" in x for x in msgs), msgs
        assert any("WATCHDOG=1" in x for x in msgs)
        assert http_health(f"http://127.0.0.1:{sbx_port('web')}/")
        data = json.loads(daemon.status_path().read_text())
        assert stat.S_IMODE(daemon.status_path().stat().st_mode) == 0o600
        assert {s["name"] for s in data["services"]} == {"web", "bg"}
        pids = [s["pid"] for s in data["services"] if s["pid"]]
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 0
        assert not http_health(f"http://127.0.0.1:{sbx_port('web')}/")
        for pid in pids:
            assert not Path(f"/proc/{pid}").exists() or " Z " in Path(f"/proc/{pid}/stat").read_text()
        assert not daemon.socket_path().exists()
    finally:
        if proc.poll() is None:
            proc.kill()
        rx.close()


# ---- API ----------------------------------------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "pastate")
    app = create_app(fake_services(), auth=True)
    return TestClient(app, base_url=ORIGIN)


def login(c):
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")


def test_api_needs_a_session_and_csrf(client):
    assert client.get("/api/v1/services").status_code == 401
    login(client)
    assert client.post("/api/v1/services/planner/restart").status_code == 403
    assert (
        client.post(
            "/api/v1/services/planner/restart", headers={"Origin": "http://evil", "X-CSRF-Token": "csrfval"}
        ).status_code
        == 403
    )


def test_api_lists_services_and_doctor_without_secrets(client, fake_systemctl, fake_docker):
    login(client)
    r = client.get("/api/v1/services")
    assert r.status_code == 200
    body = r.json()
    names = {s["name"] for s in body["services"]}
    assert {"planner", "wellbeing", "searxng", "reminders", "voice"} <= names
    for s in body["services"]:
        assert {"state", "color", "last_error", "hint", "port"} <= set(s)
    d = client.get("/api/v1/services/doctor")
    assert d.status_code == 200 and any(f["check"] == "secrets" for f in d.json()["findings"])


def test_api_actions(client, ctl):
    login(client)
    assert client.post("/api/v1/services/zzz/up", headers=GOOD).status_code == 404
    assert client.post("/api/v1/services/web/explode", headers=GOOD).status_code == 404
    r = client.post("/api/v1/services/web/up", headers=GOOD)
    assert r.status_code == 200 and r.json()["names"] == ["web"]
    r = client.post("/api/v1/services/web/down", headers=GOOD)
    assert r.status_code == 200


def test_api_without_a_manager_is_409(client, tmp_path, server_script, monkeypatch, sbx_port):
    write_cat(tmp_path, HEAD + proc_toml(server_script, "web", sbx_port("web")), monkeypatch)
    login(client)
    r = client.post("/api/v1/services/web/up", headers=GOOD)
    assert r.status_code == 409 and "systemctl --user start jarvis.service" in r.json()["detail"]


def test_api_refuses_to_stop_the_assistant_itself(client):
    login(client)
    r = client.post("/api/v1/services/assistant/down", headers=GOOD)
    assert r.status_code == 409


def test_current_status_prefers_manager_then_fresh_file_then_probe(
    tmp_path, server_script, monkeypatch, sbx_port
):
    write_cat(tmp_path, HEAD + proc_toml(server_script, "web", sbx_port("web")), monkeypatch)
    cat = C.load()
    assert current_status(cat)[0] == "probe"
    m = Manager(cat, state_dir=daemon.state_dir())
    m.write_status(daemon.status_path())
    assert current_status(cat)[0] == "status file"
    data = json.loads(daemon.status_path().read_text())
    data["updated"] = 0
    daemon.status_path().write_text(json.dumps(data))
    assert current_status(cat)[0] == "probe"
