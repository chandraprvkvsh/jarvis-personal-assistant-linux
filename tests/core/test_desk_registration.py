# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Item 8: `desk.*` exists only when jarvis-computer-use-agent is installed or desktop control is switched on. With the `jarvis`
binary absent and desk off, no desk tool is registered, none is in the model's tool list, and a desk phrase gets a fixed
"off" reply instead of a crash."""

from __future__ import annotations

import pytest

from personal_assistant import paths
from personal_assistant.tools.definitions import build_registry
from personal_assistant.tools.devtools import desk_enabled

from .helpers import FakeModel, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio
DESK = {"desk.open", "desk.switch_window", "desk.status"}


@pytest.fixture
def no_jarvis(monkeypatch, tmp_path):
    empty = tmp_path / "bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("PA_JARVIS_BIN", raising=False)
    monkeypatch.delenv("PA_DESK", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    return empty


def test_absent_binary_and_desk_off_means_no_desk_tools_anywhere(no_jarvis):
    assert desk_enabled() is False
    reg = build_registry()
    assert not DESK & set(reg.names())
    for platform in ("linux", "darwin"):
        names = {s["function"]["name"] for s in reg.openai_schemas(platform)}
        assert not {n for n in names if n.startswith("desk__")}, names


def test_installed_binary_turns_desk_tools_on(no_jarvis):
    b = no_jarvis / "jarvis"
    b.write_text("#!/bin/sh\nexit 0\n")
    b.chmod(0o755)
    assert desk_enabled() is True
    assert DESK <= set(build_registry().names())


def test_desk_switch_on_by_env_or_config(no_jarvis, monkeypatch):
    monkeypatch.setenv("PA_DESK", "1")
    assert desk_enabled() is True and DESK <= set(build_registry().names())
    monkeypatch.delenv("PA_DESK")
    d = paths.config_dir()
    d.mkdir(parents=True)
    (d / "config.toml").write_text("[desk]\nenabled = true\n")
    assert desk_enabled() is True
    (d / "config.toml").write_text("[desk]\nenabled = false\n")
    assert desk_enabled() is False
    monkeypatch.setenv("PA_DESK", "0")
    b = no_jarvis / "jarvis"
    b.write_text("#!/bin/sh\nexit 0\n")
    b.chmod(0o755)
    assert desk_enabled() is False, "an explicit off wins over an installed binary"


async def test_desk_phrase_with_desk_off_gets_a_fixed_reply(no_jarvis, tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("should not be called")))
    assert "desk.open" not in rt.assistant.registry.names()
    evs = await collect(rt, "open gmail")
    text = "".join(getattr(e, "text", "") or "" for e in evs if e.type == "text_delta")
    assert "Desktop control is off" in text
    assert not any(e.type == "approval_required" for e in evs)
