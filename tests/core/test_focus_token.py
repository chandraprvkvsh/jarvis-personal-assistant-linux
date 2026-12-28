""" "log gym 45 minutes" failed with "Focus-shield did not accept the assistant's access token".

The combined `work` app (focus-shield + business-hub in one process) writes ONE assistant token, under business-hub/,
while the assistant only looked under focus-shield/. The adapter now looks in both and prefers the running app's:
when focus-shield and business-hub share a port (the combined app), business-hub's token; else focus-shield's own, with
business-hub's as the fallback. `pa doctor` has a "focus token readable" row.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_assistant.adapters.base import SourceCfg, focus_token_file
from personal_assistant.agent import doctor


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    # sibling data resolves at call time: PA_*_DATA, else $XDG_DATA_HOME, else ~/.local/share. The work app
    # writes its token under its own $XDG_DATA_HOME, so point both at the same folder the test writes into.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / ".local" / "share"))
    for name in ("PA_WORK_DATA", "PA_BUSINESS_HUB_DATA", "PA_FOCUS_DATA", "PA_FOCUS_SHIELD_DATA"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def token(home: Path, folder: str) -> Path:
    p = home / ".local" / "share" / folder / "assistant_token"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("t0ken\n")
    p.chmod(0o600)
    return p


def combined(monkeypatch, yes: bool) -> None:
    monkeypatch.setenv("PA_PORT_BUSINESS_HUB", "29702")
    monkeypatch.setenv("PA_PORT_FOCUS_SHIELD", "29702" if yes else "29703")


def test_combined_work_app_token_is_found_under_business_hub(home, monkeypatch):
    combined(monkeypatch, True)
    hub = token(home, "business-hub")
    assert SourceCfg.default("focus_shield").write_token_file == hub
    assert focus_token_file() == hub


def test_combined_app_prefers_business_hub_even_when_a_stale_focus_token_exists(home, monkeypatch):
    combined(monkeypatch, True)
    token(home, "focus-shield")
    hub = token(home, "business-hub")
    assert focus_token_file() == hub


def test_separate_focus_shield_uses_its_own_token_and_falls_back_to_the_hub(home, monkeypatch):
    combined(monkeypatch, False)
    hub = token(home, "business-hub")
    assert focus_token_file() == hub  # only the hub token exists: better than "missing"
    fg = token(home, "focus-shield")
    assert focus_token_file() == fg


def test_doctor_has_a_focus_token_readable_row(home, monkeypatch):
    combined(monkeypatch, True)
    rows = {r["name"]: r for r in doctor.check_sources()}
    assert rows["focus token readable"]["status"] == "fail"
    assert "business-hub" in rows["focus token readable"]["detail"]
    token(home, "business-hub")
    rows = {r["name"]: r for r in doctor.check_sources()}
    assert rows["focus token readable"]["status"] == "ok"
    assert "business-hub" in rows["focus token readable"]["detail"]
