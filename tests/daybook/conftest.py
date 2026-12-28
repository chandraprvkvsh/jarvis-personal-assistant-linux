# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Life logger tests: a throwaway database, the fake daybook, fake targets, a fake model; never a real llm.env."""

from __future__ import annotations

import pytest

from personal_assistant import llm_host, paths
from personal_assistant.agent import services


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "load_llm_config", lambda *a, **k: None)
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "data")
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    llm_host.set_current(None)
    yield
    llm_host.set_current(None)


@pytest.fixture
def srv(tmp_path, monkeypatch):
    """The real daybook server (the checkout's `daybook serve`) on a sandbox port 28200-28299, its own data dir."""
    from tests.daybook.helpers import HAVE_DAYBOOK, RealDaybook

    if not HAVE_DAYBOOK:
        pytest.skip("daybook checkout not found (set DAYBOOK_SRC)")
    s = RealDaybook(tmp_path)
    monkeypatch.setenv(
        "PA_PORT_DAYBOOK", str(s.port)
    )  # the documented port override: a configured sibling port
    yield s
    s.stop()
