# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Wiring tests sandbox: throwaway HOME/XDG, every sibling port pointed at a closed port in 28290-28299, and an audit
hook that REFUSES (and records) any loopback connect/bind outside 28200-28299 while a wiring test runs, so nothing here
can reach a live app (8765-8768, 8770, 8780, 3000, 5433, 8888, 11434)."""

from __future__ import annotations

import socket
import sys

import pytest

from personal_assistant import llm_host, paths
from personal_assistant.agent import services

PORT_LO, PORT_HI = 28200, 28299
LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", "", "::"}  # noqa: S104 - matching, not binding
VIOLATIONS: list[str] = []
ACTIVE = {"on": False}
CLOSED = {"momentum": 28290, "vitalis": 28291, "business_hub": 28292, "focus_shield": 28293, "wellbeing": 28294,
          "searxng": 28295}  # fmt: skip


def _guard(event: str, args: tuple) -> None:
    if not ACTIVE["on"] or event not in ("socket.connect", "socket.bind"):
        return
    try:
        sock, addr = args[0], args[1]
        if (
            not isinstance(addr, tuple)
            or len(addr) < 2
            or sock.family not in (socket.AF_INET, socket.AF_INET6)
        ):
            return
        host, port = str(addr[0]), int(addr[1])
    except Exception:  # noqa: BLE001
        return
    if host not in LOOPBACK and not host.startswith("127."):
        return
    if port == 0 and event == "socket.bind":
        return
    if not PORT_LO <= port <= PORT_HI:
        VIOLATIONS.append(f"{event} {host}:{port}")
        raise PermissionError(f"wiring sandbox: {event} to {host}:{port} refused")


if not getattr(sys, "_wiring_guard", False):
    sys.addaudithook(_guard)
    sys._wiring_guard = True  # type: ignore[attr-defined]


@pytest.fixture(autouse=True)
def wiring_sandbox(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for k, v in {"XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "data", "XDG_STATE_HOME": "state"}.items():
        monkeypatch.setenv(k, str(home / v))
    for n, p in CLOSED.items():
        monkeypatch.setenv(f"PA_PORT_{n.upper()}", str(p))
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "20000")
    for k in ("PA_CONSOLE_ALLOW_LIVE_PORTS", "PA_CONSOLE_MODE", "PA_VAULT_KEY_FILE", "PA_ASSISTANT_NAME",
              "PA_CONSOLE_PROJECTS_ROOT", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):  # fmt: skip
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(services, "load_llm_config", lambda *a, **k: None)
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "data")
    llm_host.set_current(None)
    before = len(VIOLATIONS)
    ACTIVE["on"] = True
    yield home
    ACTIVE["on"] = False
    llm_host.set_current(None)
    assert VIOLATIONS[before:] == [], VIOLATIONS[before:]
