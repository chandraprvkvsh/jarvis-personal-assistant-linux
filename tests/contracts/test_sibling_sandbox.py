"""A sandboxed run never touches the user's real sibling data, by file OR by loopback port.

The file-audio voice run used a temp HOME and still answered from the user's real apps: the sibling FILE paths followed
HOME, but the default loopback ports (8765-8768) are the user's live apps, and they answered. Now a process
whose sibling data lives outside the real home refuses those default ports unless the run named a port or URL itself.
"""

from __future__ import annotations

import json
import os
import pwd
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from personal_assistant import paths, ports
from personal_assistant.adapters import base

REAL_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith(("XDG_", "PA_")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return monkeypatch


def _outside_real_home(tmp_path: Path) -> bool:
    return not tmp_path.resolve().is_relative_to(REAL_HOME)


def test_sibling_data_root_wins_over_xdg_and_home(env, tmp_path):
    env.setenv("XDG_DATA_HOME", str(tmp_path / "x"))
    env.setenv("PA_SIBLING_DATA_ROOT", str(tmp_path / "root"))
    for app in ("momentum", "vitalis", "business-hub", "focus-shield", "project-wellbeing"):
        assert paths.sibling_data_dir(app) == tmp_path / "root" / app
    env.setenv("PA_PLANNER_DATA", str(tmp_path / "own"))  # the per-app switch still wins
    assert paths.sibling_data_dir("momentum") == tmp_path / "own"
    assert paths.sibling_data_dir("vitalis") == tmp_path / "root" / "vitalis"


def test_relative_sibling_data_root_is_ignored(env, tmp_path):
    env.setenv("PA_SIBLING_DATA_ROOT", "relative/root")
    assert paths.sibling_data_dir("momentum") == tmp_path / "home" / ".local" / "share" / "momentum"


@pytest.mark.parametrize("how", ["home", "xdg", "root"])
def test_sandboxed_process_refuses_the_live_default_ports(env, tmp_path, how):
    if not _outside_real_home(tmp_path):
        pytest.skip("the temp folder is inside the real home")
    if how == "xdg":
        env.setenv("HOME", str(REAL_HOME))
        env.setenv("XDG_DATA_HOME", str(tmp_path / "x"))
    elif how == "root":
        env.setenv("HOME", str(REAL_HOME))
        env.setenv("PA_SIBLING_DATA_ROOT", str(tmp_path / "root"))
    env.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert paths.sibling_sandboxed("momentum")
    assert base.live_port_refused("127.0.0.1", 8765) == "momentum"
    assert base.live_port_refused("localhost", 8766) == "vitalis"
    assert base.live_port_refused("127.0.0.1", 8767) in ("business_hub", "focus_shield")
    assert base.live_port_refused("127.0.0.1", 8768) == "focus_shield"
    assert base.live_port_refused("127.0.0.1", 8769) == "daybook"  # the life logger holds owner data too
    assert base.live_port_refused("127.0.0.1", 28765) is None  # not a default port: the sandbox's own
    assert base.live_port_refused("planner", 8765) is None  # not loopback: the allowlist decides
    assert ports._probing_allowed() is False


def test_a_port_or_url_the_run_named_itself_is_allowed(env, tmp_path):
    if not _outside_real_home(tmp_path):
        pytest.skip("the temp folder is inside the real home")
    env.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    env.setenv("PA_PORT_MOMENTUM", "8765")
    assert base.live_port_refused("127.0.0.1", 8765) is None
    assert base.live_port_refused("127.0.0.1", 8766) == "vitalis"
    env.setenv("PA_SIBLING_URL_VITALIS", "http://127.0.0.1:8766")
    assert base.live_port_refused("127.0.0.1", 8766) is None
    (tmp_path / "cfg" / "personal-assistant").mkdir(parents=True)
    (tmp_path / "cfg" / "personal-assistant" / "config.toml").write_text(
        "[ports]\nbusiness_hub = 8767\nfocus_shield = 8768\n"
    )
    assert base.live_port_refused("127.0.0.1", 8767) is None
    assert base.live_port_refused("127.0.0.1", 8768) is None


def test_explicit_opt_in_and_normal_install_are_not_refused(env, tmp_path):
    env.setenv("PA_SANDBOX_ALLOW_LIVE_SIBLINGS", "1")
    assert base.live_port_refused("127.0.0.1", 8765) is None
    env.delenv("PA_SANDBOX_ALLOW_LIVE_SIBLINGS")
    env.setenv("HOME", str(REAL_HOME))  # a normal install: data under the real home
    assert paths.sibling_sandboxed("momentum") is False
    assert base.live_port_refused("127.0.0.1", 8765) is None


def test_real_transports_refuse_before_any_connection_and_injected_ones_do_not(env, tmp_path):
    if not _outside_real_home(tmp_path):
        pytest.skip("the temp folder is inside the real home")
    env.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    req = httpx.Request("GET", "http://127.0.0.1:8765/api/tasks")
    with pytest.raises(httpx.ConnectError, match="sandboxed"):
        base.PinnedTransport().handle_request(req)
    inner = httpx.MockTransport(lambda r: httpx.Response(200, json={"ok": True}))
    assert (
        base.PinnedTransport(inner).handle_request(req).status_code == 200
    )  # a test's own transport is not the live app


_CHILD = r"""
import asyncio, json, os, sys
events = []
def hook(name, args):
    if name == "open" and isinstance(args[0], (str, bytes)):
        events.append(("open", os.fsdecode(args[0])))
    elif name in ("socket.connect", "socket.getaddrinfo"):
        events.append((name, repr(args[-1] if name == "socket.connect" else args[0])))
sys.addaudithook(hook)
from personal_assistant.adapters import base
out = {"cfg": {}, "errors": {}}
async def main():
    for name, cfg in base.source_cfgs().items():
        out["cfg"][name] = [str(p) for p in (cfg.db, cfg.token_file, cfg.write_token_file) if p is not None]
        for p in (cfg.db, cfg.token_file, cfg.write_token_file):
            if p is not None:
                try:
                    open(p, "rb").close()
                except OSError:
                    pass
        if name == "wellbeing":
            continue
        try:
            await base.JsonApi(cfg.url, None).request("GET", "/api/status", auth=False)
            out["errors"][name] = "ANSWERED"
        except base.SourceUnavailable as e:
            out["errors"][name] = str(e)
asyncio.run(main())
out["events"] = events
print(json.dumps(out))
"""


def test_subprocess_with_a_temp_home_never_touches_the_real_home_or_the_live_ports(tmp_path):
    """The proof: a fresh interpreter (no pytest markers in its environment) with only HOME moved builds every source,
    opens every sibling file it knows and asks every data sibling's API. An audit hook records each file open and each
    socket connect: none is under the real home's data/config/state folders, and no connection is attempted at all."""
    if not _outside_real_home(tmp_path):
        pytest.skip("the temp folder is inside the real home")
    home = tmp_path / "home"
    home.mkdir()
    child_env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "PYTHONPATH": str(SRC),
                 "PYTHONDONTWRITEBYTECODE": "1"}  # fmt: skip
    cp = subprocess.run(
        [sys.executable, "-c", _CHILD], env=child_env, capture_output=True, text=True, timeout=120
    )  # noqa: S603
    assert cp.returncode == 0, cp.stderr[-2000:]
    out = json.loads(cp.stdout.strip().splitlines()[-1])
    for name, files in out["cfg"].items():
        for f in files:
            assert Path(f).is_relative_to(home), (name, f)
    private = [REAL_HOME / ".local" / "share", REAL_HOME / ".config", REAL_HOME / ".local" / "state"]
    opened = [p for kind, p in out["events"] if kind == "open"]
    assert opened, "the audit hook saw no file opens"
    for p in opened:
        rp = Path(p).resolve() if os.path.isabs(p) else None
        if rp is not None and rp.is_relative_to(Path(sys.base_prefix).resolve()):
            continue  # the interpreter's own files (uv keeps Pythons under ~/.local/share)
        assert rp is None or not any(rp.is_relative_to(d) for d in private), p
    assert [e for e in out["events"] if e[0].startswith("socket.")] == []
    assert set(out["errors"]) == {"momentum", "vitalis", "business_hub", "focus_shield", "daybook"}
    assert all(v == "the app is not reachable" for v in out["errors"].values()), out["errors"]
