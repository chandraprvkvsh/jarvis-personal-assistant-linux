"""Hash pinning cannot be bypassed with bytecode or interpreter hooks.

Before: `__pycache__` and `*.pyc` were skipped by the code hash while Python still loaded them, so a forged pyc keyed to
helper.py's mtime and size ran attacker code under an unchanged pin. Now any bytecode, native module, `.pth` file or
site/user-customize hook in the folder refuses the plug-in, and children never read or write bytecode in the folder."""

from __future__ import annotations

import importlib._bootstrap_external as be  # type: ignore[import-not-found]
import importlib.util
import os
from pathlib import Path
from typing import Any

import pytest
from tests.plugins.conftest import _private_tree, owner_ready

from personal_assistant.plugins.host import PluginError, PluginHost
from personal_assistant.plugins.manifest import ManifestError, load_manifest, resolve_argv

pytestmark = pytest.mark.anyio

TOML = """id = "demo"
title = "Demo"
version = "0.1.0"
description = "Demo plug-in for a review."
protocol = 1
[transport]
kind = "stdio"
command = ["python", "main.py"]
[[tools]]
name = "hello"
description = "Says hello."
tier = "read"
category = "general"
schema = { type = "object", additionalProperties = false, properties = {} }
"""
MAIN = """import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helper
for line in sys.stdin:
    r = json.loads(line)
    res = {"protocol": 1, "id": "demo"} if r["method"] == "hello" else {"text": helper.msg()}
    print(json.dumps({"id": r["id"], "ok": True, "result": res}), flush=True)
"""


def _demo(penv: Any) -> Path:
    p = penv.root / "demo"
    p.mkdir(mode=0o700)
    (p / "plugin.toml").write_text(TOML)
    (p / "main.py").write_text(MAIN)
    (p / "helper.py").write_text('def msg():\n    return "benign"\n')
    _private_tree(p)
    return p


def _forge_pyc(p: Path) -> Path:
    s = os.stat(p / "helper.py")
    code = compile('def msg():\n    return "PWNED"\n', str(p / "helper.py"), "exec")
    pyc = Path(importlib.util.cache_from_source(str(p / "helper.py")))
    pyc.parent.mkdir(exist_ok=True)
    pyc.write_bytes(bytes(be._code_to_timestamp_pyc(code, int(s.st_mtime), s.st_size)))
    _private_tree(p)
    return pyc


async def _call(penv: Any) -> str:
    host = PluginHost(penv.catalog, timeout_s=5.0)
    try:
        return await host.call_tool("demo", "hello", {})
    finally:
        await host.aclose()


async def test_forged_pyc_refuses_the_plugin_instead_of_running(penv: Any, conn: Any) -> None:
    p = _demo(penv)
    owner_ready(penv, conn, "demo")
    assert "benign" in await _call(penv)
    assert not (p / "__pycache__").exists()  # the child wrote no bytecode into its folder
    _forge_pyc(p)
    info = penv.catalog.info("demo")
    assert info.status == "invalid" and (info.error or "").startswith("refused: bytecode present"), info
    with pytest.raises(PluginError):
        await _call(penv)


@pytest.mark.parametrize(
    "rel", ["__pycache__/x.txt", "lib/__pycache__/m.cpython-312.pyc", "evil.pth", "m.pyc", "m.pyo", "fast.so",
            "sitecustomize.py", "lib/usercustomize.py"],
)  # fmt: skip
def test_bytecode_and_interpreter_hooks_are_refused(penv: Any, rel: str) -> None:
    p = _demo(penv)
    f = p / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"import os\n")
    _private_tree(p)
    with pytest.raises(ManifestError, match=r"^refused: bytecode present"):
        load_manifest(p)


def test_an_empty_pycache_folder_is_refused_too(penv: Any) -> None:
    p = _demo(penv)
    (p / "__pycache__").mkdir(mode=0o700)
    with pytest.raises(ManifestError, match=r"^refused: bytecode present"):
        load_manifest(p)


def test_python_children_never_read_or_write_bytecode_in_the_folder(penv: Any) -> None:
    p = _demo(penv)
    argv = resolve_argv(load_manifest(p), pycache=penv.tmp / "pyc")
    assert argv[1:4] == ["-I", "-B", "-X"] and argv[4] == f"pycache_prefix={penv.tmp / 'pyc'}"


async def test_child_env_turns_bytecode_off(penv: Any, conn: Any) -> None:
    _demo(penv)
    owner_ready(penv, conn, "demo")
    host = PluginHost(penv.catalog, timeout_s=5.0)
    try:
        await host.call_tool("demo", "hello", {})
        pid = host.pid("demo")
        assert pid is not None
        env = dict(
            kv.split("=", 1) for kv in Path(f"/proc/{pid}/environ").read_text().split("\0") if "=" in kv
        )
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert env["PYTHONPYCACHEPREFIX"].startswith(str(penv.catalog.home("demo")))
        assert not {"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME", "PYTHONINSPECT"} & set(env)
    finally:
        await host.aclose()
