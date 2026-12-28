# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""App-shell tests: HOME and every XDG_* folder point at a fresh temp tree per test. Nothing here starts a browser,
touches a real port, writes the user's ~/.local/share/applications or ~/.config/autostart, or changes GNOME settings."""

from __future__ import annotations

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("XDG_DATA_HOME", str(h / ".local" / "share"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(h / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(h / ".local" / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(h / ".cache"))
    rt = tmp_path / "run"
    rt.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(rt))
    monkeypatch.delenv("PA_PORT", raising=False)
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "20000")
    return h
