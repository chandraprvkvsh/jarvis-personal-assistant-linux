"""Fixtures: an isolated HOME/XDG tree, a fake-services app with a real throwaway database, a fake model probe."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from personal_assistant import config, llm_host
from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.data.db import connect
from personal_assistant.firstrun.deps import ProbeResult

from .site_helper import Site


class FakeProbe:
    """Records every call; never opens a socket."""

    def __init__(self, ok: bool = True, models: list[str] | None = None) -> None:
        self.ok, self.models = ok, models or ["m1"]
        self.calls: list[tuple[str, ...]] = []

    def ping(self, url: str, key: str, model: str) -> ProbeResult:
        self.calls.append(("ping", url, key, model))
        return ProbeResult(self.ok, "reachable and answered" if self.ok else "cannot reach the model server")

    def list_models(self, url: str, key: str) -> list[str]:
        self.calls.append(("list", url, key))
        return self.models


@pytest.fixture
def iso(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    root = tmp_path / "w13iso"
    d = {k: root / k for k in ("home", "config", "data", "state", "cache")}
    for p in d.values():
        p.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(d["home"]))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(d["config"]))
    monkeypatch.setenv("XDG_DATA_HOME", str(d["data"]))
    monkeypatch.setenv("XDG_STATE_HOME", str(d["state"]))
    monkeypatch.setenv("XDG_CACHE_HOME", str(d["cache"]))
    for k in list(os.environ):
        if k.startswith("LLM_") or k.startswith("PA_PORT"):
            monkeypatch.delenv(k)
    for k in config.LLM_KEYS:
        monkeypatch.delenv(k, raising=False)
    llm_host.set_current(None)
    yield SimpleNamespace(**d, root=root)
    llm_host.set_current(None)


@pytest.fixture
def probe() -> FakeProbe:
    return FakeProbe()


@pytest.fixture
def site(iso: SimpleNamespace, probe: FakeProbe) -> Iterator[Any]:
    app = create_app(fake_services(), fake=True)
    app.state.model_probe = probe
    app.state.runtime = SimpleNamespace(conn=connect(iso.data / "w13.db"))
    s = Site(app)
    yield s
    s.client.close()
