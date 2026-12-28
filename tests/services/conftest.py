# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Service-manager tests. Every port is a FREE one in the sandbox range 28450-28499
(the `sbx_port` fixture: never a fixed number, other checkouts run this suite at the same time); HOME/XDG point at a temp folder;
docker and systemctl are fake scripts that log their argv (the real CLIs are never run here)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SERVER = r"""
import http.server, os, sys, time
port, mode = int(sys.argv[1]), sys.argv[2]
if mode == "exit":
    sys.exit(3)
if mode == "slow":
    time.sleep(float(sys.argv[3]))
if mode == "nolisten":
    time.sleep(600)
    sys.exit(0)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = repr(sorted(os.environ)).encode() if self.path == "/env" else b"ok"
        if self.path == "/envv":
            body = repr({k: os.environ.get(k) for k in sys.argv[3:]}).encode()
        self.send_response(500 if mode == "sick" else 200)
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""

FAKE_DOCKER = r"""#!/usr/bin/env python3
import json, os, sys
state = STATE_DIR
log = os.path.join(state, "calls.jsonl")
with open(log, "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "env": sorted(k for k in os.environ),
                        "secret_seen": os.path.exists(os.path.join(state, "secret")) and any(v == open(os.path.join(state, "secret")).read() for v in sys.argv)}) + "\n")
args = sys.argv[1:]
def proj():
    return args[args.index("-p") + 1] if "-p" in args else ""
cfile = os.path.join(state, "containers.json")
containers = json.load(open(cfile)) if os.path.exists(cfile) else {}
if args[:1] == ["compose"]:
    p = proj()
    if "config" in args and "--services" in args:
        print("\n".join(json.load(open(os.path.join(state, "services.json"))).get(p, ["app"])))
        sys.exit(0)
    if "ps" in args:
        rows = containers.get(p, [])
        print("\n".join(json.dumps(r) for r in rows))
        sys.exit(0)
    if "up" in args:
        if os.path.exists(os.path.join(state, "fail-up")):
            print("boom: up failed", file=sys.stderr)
            sys.exit(1)
        containers[p] = [{"Name": f"{p}-app-1", "Service": "app", "State": "running", "Health": "", "ID": f"id-{p}",
                          "Project": p}]
        json.dump(containers, open(cfile, "w"))
        sys.exit(0)
    if "stop" in args:
        for r in containers.get(p, []):
            r["State"] = "exited"
        json.dump(containers, open(cfile, "w"))
        sys.exit(0)
    if "restart" in args or "logs" in args or "down" in args:
        print("log line" if "logs" in args else "")
        sys.exit(0)
if args[:1] == ["inspect"]:
    for cid in args[3:]:
        print(f"/{cid.replace('id-', '')}-app-1 unless-stopped")
    sys.exit(0)
if args[:1] == ["ps"]:
    print("abc homepage ghcr.io/gethomepage/homepage running")
    sys.exit(0)
sys.exit(0)
"""

FAKE_SYSTEMCTL = r"""#!/usr/bin/env python3
import os, sys
with open(os.path.join(os.environ["FAKE_SYSTEMCTL_STATE"], "calls.txt"), "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
args = sys.argv[1:]
active = set(os.environ.get("FAKE_ACTIVE_UNITS", "").split(","))
if "is-enabled" in args:
    print(os.environ.get("FAKE_DOCKER_ENABLED", "enabled"))
    sys.exit(0)
if "is-active" in args:
    print("active" if args[-1] in active else "inactive")
    sys.exit(0 if args[-1] in active else 3)
sys.exit(0)
"""


@pytest.fixture(autouse=True)
def iso(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for k, v in {
        "HOME": home, "XDG_CONFIG_HOME": home / "config", "XDG_DATA_HOME": home / "data",
        "XDG_STATE_HOME": home / "state", "JARVIS_STATE_DIR": home / "state" / "jarvis",
        "JARVIS_REPOS_DIR": home / "repos",
    }.items():  # fmt: skip
        monkeypatch.setenv(k, str(v))
    monkeypatch.delenv("JARVIS_SERVICES_FILE", raising=False)
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    monkeypatch.delenv("PA_VAULT_KEY_FILE", raising=False)
    monkeypatch.setenv("JARVIS_IGNORE_KILL_SWITCH", "1")
    return home


@pytest.fixture
def sbx_port(free_port):
    """`sbx_port("web")` -> a free port in the catalogue's sandbox range; the same label gives the same port."""
    from personal_assistant.services.catalogue import SANDBOX

    def take(label: object = None) -> int:
        return int(free_port(SANDBOX.start, SANDBOX.stop - 1, label=label))

    return take


@pytest.fixture
def server_script(tmp_path: Path) -> Path:
    p = tmp_path / "fake_server.py"
    p.write_text(SERVER)
    return p


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    d = tmp_path / "fakedocker"
    d.mkdir()
    exe = d / "docker"
    exe.write_text(
        FAKE_DOCKER.replace("#!/usr/bin/env python3", f"#!{sys.executable}").replace(
            "STATE_DIR", repr(str(d))
        )
    )
    exe.chmod(0o755)
    (d / "services.json").write_text("{}")
    monkeypatch.setenv("JARVIS_DOCKER", str(exe))
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(d))
    return d


@pytest.fixture
def fake_systemctl(tmp_path, monkeypatch):
    d = tmp_path / "fakesystemctl"
    d.mkdir()
    exe = d / "systemctl"
    exe.write_text(FAKE_SYSTEMCTL.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
    exe.chmod(0o755)
    monkeypatch.setenv("JARVIS_SYSTEMCTL", str(exe))
    monkeypatch.setenv("FAKE_SYSTEMCTL_STATE", str(d))
    return d


def docker_calls(d: Path) -> list[dict[str, object]]:
    import json

    p = d / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def proc_toml(server: Path, name: str, port: int, mode: str = "ok", extra: str = "", **kw) -> str:
    cmd = [sys.executable, str(server), "{port}", mode]
    lines = [f"[service.{name}]", f'title = "Fake {name}"', 'kind = "process"', f"command = {cmd!r}".replace("'", '"'),
             f"port = {port}", 'health = "/"']  # fmt: skip
    for k, v in kw.items():
        lines.append(f"{k} = {v}")
    return "\n".join(lines) + "\n" + extra + "\n"


def no_port_toml(name: str, **kw) -> str:
    cmd = [sys.executable, "-c", "import time; time.sleep(600)"]
    lines = [
        f"[service.{name}]",
        f'title = "Fake {name}"',
        'kind = "process"',
        f"command = {cmd!r}".replace("'", '"'),
    ]
    for k, v in kw.items():
        lines.append(f"{k} = {v}")
    return "\n".join(lines) + "\n"


HEAD = """version = 1
sandbox = true
[defaults]
backoff_initial = 0.2
backoff_max = 1.0
stable_after = 2.0
health_timeout = 6.0
dependency_timeout = 4.0
"""
