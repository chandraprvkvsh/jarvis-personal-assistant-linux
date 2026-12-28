"""Structural guarantees: enabling or trusting a plug-in is a user action on the CLI. No model tool, HTTP route that
changes state, or WebSocket path can do it, and nothing but plugins/cli.py calls the state-changing methods."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import personal_assistant
from personal_assistant.plugins.api import router as plugins_router
from personal_assistant.tools.definitions import build_registry

SRC = Path(personal_assistant.__file__).parent
MUTATORS = {"owner_set_enabled", "owner_pin", "owner_set_category"}
# conformance.py pins and enables only the throwaway copy in its own TemporaryDirectory (tests/plugins/test_conformance.py
# checks that the user's state is never touched)
OWNER_ONLY_FILES = {
    SRC / "plugins" / "cli.py",
    SRC / "plugins" / "state.py",
    SRC / "plugins" / "conformance.py",
}


def test_no_tool_can_manage_plugins() -> None:
    reg = build_registry()
    for name in reg.names():
        low = name.lower()
        spec = reg.get(name).spec  # type: ignore[union-attr]
        if low.startswith("plugin_"):
            continue  # a plug-in's own tools, namespaced; they never reach plugins/state.py (see below)
        assert "plugin" not in low, name
        assert "plugin" not in spec.source.lower(), name
        for word in ("plug-in", "plugin"):
            assert word not in spec.description.lower(), (name, word)


def test_plugins_api_is_read_only() -> None:
    for route in plugins_router.routes:
        methods = getattr(route, "methods", None)
        assert methods is not None, "no WebSocket routes in the plug-ins API"
        assert set(methods) <= {"GET", "HEAD"}, (route.path, methods)  # type: ignore[attr-defined]


def _walk(routes: list[Any]) -> list[Any]:
    """Flatten routes, including routers kept as included-router objects by newer FastAPI versions."""
    out: list[Any] = []
    for r in routes:
        inner = getattr(r, "original_router", None)
        if inner is not None:
            out += _walk(list(inner.routes))
        else:
            out.append(r)
    return out


def test_app_has_no_mutating_or_websocket_plugin_route() -> None:
    from personal_assistant.app import create_app

    app = create_app(fake=True, auth=False)
    found = False
    for route in _walk(app.routes):
        path = getattr(route, "path", "")
        if "plugin" not in path.lower():
            continue
        found = True
        methods = getattr(route, "methods", None)
        assert methods is not None, f"WebSocket route {path} must not touch plug-ins"
        assert set(methods) <= {"GET", "HEAD"}, (path, methods)
    assert found, "the read-only plug-ins API should be mounted"


def test_only_the_cli_calls_state_mutators() -> None:
    offenders = []
    for py in SRC.rglob("*.py"):
        if py in OWNER_ONLY_FILES or "examples" in py.parts:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in MUTATORS
            ):
                offenders.append(f"{py.relative_to(SRC)}:{node.lineno}:{node.func.attr}")
    assert offenders == []


def test_plugins_cli_not_imported_by_model_or_voice_paths() -> None:
    for sub in ("agent", "voice", "api", "tools", "announce", "console", "web"):
        for py in (SRC / sub).rglob("*.py"):
            text = py.read_text(encoding="utf-8")
            assert "plugins.cli" not in text and "plugins import cli" not in text, py
            assert "plugins.state" not in text, py
