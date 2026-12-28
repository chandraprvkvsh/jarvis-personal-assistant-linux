# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""Every first-run test runs in a sandbox: HOME and XDG_* in a temp folder, no model or port variables, no live ports."""

from __future__ import annotations

import pytest

from personal_assistant import llm_host, paths
from personal_assistant.data.db import connect
from personal_assistant.firstrun import deps as fdeps

from .helpers import CANARY, FakeProbe


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for k, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
        ("XDG_STATE_HOME", "state"),
        ("XDG_CACHE_HOME", "cache"),
    ):
        monkeypatch.setenv(k, str(tmp_path / sub))
    for k in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "PA_SAFETY_REGION",
        "PA_ASSISTANT_NAME",
        "PA_PORT",
        "PA_VAULT_KEY_FILE",
    ):
        monkeypatch.delenv(k, raising=False)
    llm_host.set_current(None)
    from personal_assistant.firstrun import steps

    monkeypatch.setattr(steps, "pa_cmd", lambda: "pa")
    yield tmp_path
    llm_host.set_current(None)


@pytest.fixture
def probe():
    return FakeProbe()


@pytest.fixture
def deps(probe):
    def db():
        return connect(paths.db_path())

    return fdeps.Deps(
        env={"MY_KEY": CANARY}, probe=probe, db_factory=db, ro_db_factory=db, voice_installed=lambda: False
    )
