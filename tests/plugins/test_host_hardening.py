"""Plug-in host hardening from the review: stderr/log growth and a transport whose listener is verified to be our
own child before anything is sent (L3: `transport = "unix"` with SO_PEERCRED, and a listener-ownership check for http).
"""

from __future__ import annotations

import asyncio
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.plugins.conftest import _private_tree, owner_ready

from personal_assistant.plugins import host as host_mod
from personal_assistant.plugins.host import LOG_CAP, PluginError, PluginHost
from personal_assistant.plugins.manifest import ManifestError, load_manifest

pytestmark = pytest.mark.anyio

TOML = """id = "{pid}"
title = "Demo"
version = "0.1.0"
description = "Demo plug-in for a review."
protocol = 1
[transport]
kind = "{kind}"
command = ["python", "main.py"]
[[tools]]
name = "hello"
description = "Says hello."
tier = "read"
category = "general"
schema = {{ type = "object", additionalProperties = false, properties = {{}} }}
"""
NOISY = """import sys, json
MB = int(sys.argv[1]) if len(sys.argv) > 1 else 0
for line in sys.stdin:
    r = json.loads(line)
    if r["method"] == "hello":
        res = {"protocol": 1, "id": "noisy"}
    else:
        chunk = "E" * 65536 + "\\n"
        for _ in range(MB * 16):
            sys.stderr.write(chunk)
        sys.stderr.flush()
        res = {"text": "done"}
    print(json.dumps({"id": r["id"], "ok": True, "result": res}), flush=True)
"""
UNIX = """import json, os, socket
path = os.environ["PA_PLUGIN_SOCKET"]
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(path)
srv.listen(1)
while True:
    conn, _ = srv.accept()
    f = conn.makefile("rwb")
    for line in f:
        r = json.loads(line)
        res = {"protocol": 1, "id": "sock"} if r["method"] == "hello" else {"text": "via unix socket"}
        f.write((json.dumps({"id": r["id"], "ok": True, "result": res}) + "\\n").encode())
        f.flush()
"""


def _plugin(penv: Any, pid: str, kind: str, main: str, argv: str = "") -> Path:
    p = penv.root / pid
    p.mkdir(mode=0o700)
    toml = TOML.format(pid=pid, kind=kind)
    if argv:
        toml = toml.replace('command = ["python", "main.py"]', f'command = ["python", "main.py", "{argv}"]')
    (p / "plugin.toml").write_text(toml)
    (p / "main.py").write_text(main)
    _private_tree(p)
    return p


# ---- L2: the log never grows past its cap; a child that writes without end is killed
async def test_stderr_log_is_capped_in_place(penv: Any, conn: Any) -> None:
    _plugin(penv, "noisy", "stdio", NOISY, argv="3")
    owner_ready(penv, conn, "noisy")
    host = PluginHost(penv.catalog, timeout_s=10.0)
    try:
        assert "done" in await host.call_tool("noisy", "hello", {})
        for _ in range(200):  # the log writer runs on its own; wait for its first bytes
            log = penv.catalog.log_path("noisy")
            if os.path.exists(log) and os.stat(log).st_size > 0:
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.3)
        size = os.stat(penv.catalog.log_path("noisy")).st_size
        assert 0 < size <= LOG_CAP + 4096, size
        assert host.pid("noisy") is not None  # 3 MiB is under the kill budget
    finally:
        await host.aclose()


async def test_child_writing_without_end_is_killed(penv: Any, conn: Any) -> None:
    _plugin(penv, "noisy", "stdio", NOISY, argv="40")
    owner_ready(penv, conn, "noisy")
    host = PluginHost(penv.catalog, timeout_s=10.0)
    try:
        with pytest.raises(PluginError):
            await host.call_tool("noisy", "hello", {})
        assert host.pid("noisy") is None
        assert os.stat(penv.catalog.log_path("noisy")).st_size <= LOG_CAP + 4096
    finally:
        await host.aclose()


# ---- L3: unix-socket transport with a peer check
async def test_unix_transport_round_trip_and_private_socket(penv: Any, conn: Any) -> None:
    _plugin(penv, "sock", "unix", UNIX)
    owner_ready(penv, conn, "sock")
    host = PluginHost(penv.catalog, timeout_s=5.0)
    try:
        assert "via unix socket" in await host.call_tool("sock", "hello", {})
        sock_dir = penv.catalog.home("sock") / "sock"
        assert stat.S_IMODE(os.stat(sock_dir).st_mode) == 0o700
        assert not penv.catalog.token_path("sock").exists()  # no bearer token is needed or written
    finally:
        await host.aclose()


def test_unix_transport_takes_no_port(penv: Any) -> None:
    p = _plugin(penv, "sock", "unix", UNIX)
    (p / "plugin.toml").write_text(
        (p / "plugin.toml").read_text().replace('kind = "unix"', 'kind = "unix"\nport = 29250')
    )
    with pytest.raises(ManifestError, match="port"):
        load_manifest(p)


def test_peer_check_refuses_a_listener_that_is_not_our_child(tmp_path: Path) -> None:
    path = str(tmp_path / "s.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        cli.connect(path)
        assert (
            host_mod._peer_is_child(cli, child.pid) is False
        )  # the listener is this test process, not the child
        assert host_mod._peer_is_child(cli, os.getpgid(0)) is True
        cli.close()
    finally:
        child.kill()
        child.wait()
        srv.close()


# ---- L3: http listener ownership before the token is sent
@pytest.mark.enable_socket
def test_http_listener_ownership_check(free_port: Any) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))  # the OS picks a free port
    port = srv.getsockname()[1]
    srv.listen(1)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        assert host_mod._listener_owned(port, child.pid) is False  # an impostor holds the port
        assert host_mod._listener_owned(port, os.getpgid(0)) is True
        assert host_mod._listener_owned(free_port(), os.getpgid(0)) is False  # nobody listens
    finally:
        child.kill()
        child.wait()
        srv.close()
