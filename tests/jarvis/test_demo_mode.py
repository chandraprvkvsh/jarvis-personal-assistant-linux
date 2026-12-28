"""Demo mode (`pa serve --fake`, no runtime) shows the page but never writes the real llm.env or a login entry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from personal_assistant.appshell import desktop


def test_demo_mode_writes_nothing(site: Any, iso: SimpleNamespace) -> None:
    site.app.state.runtime = None
    assert site.get("/console/settings").status_code == 200
    r = site.post("/console/settings/model", {"url": "http://127.0.0.1:9/v1", "model": "m", "key": "k"})
    assert r.status_code == 503
    assert site.post("/console/settings/autostart", {"state": "on"}).status_code == 503
    assert site.post("/console/settings/voice", {"choice": "ptt"}).status_code == 503
    assert not (iso.config / "personal-assistant" / "llm.env").exists()
    assert not desktop.autostart_path().exists()
