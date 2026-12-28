# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Runtime wiring in core tests never picks up the user's real llm.env or credentials from the environment."""

import pytest


@pytest.fixture(autouse=True)
def _no_real_llm_config(monkeypatch):
    from personal_assistant.agent import services

    monkeypatch.setattr(services, "load_llm_config", lambda *a, **k: None)
