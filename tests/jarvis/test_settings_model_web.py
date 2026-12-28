"""The Settings panel's model form, connection test and web search toggle."""

from __future__ import annotations

import logging
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from personal_assistant import llm_host
from personal_assistant.security.consent import ConsentStore

KEY = "zz-W13-SECRET-KEY-31337"
LAN = "http://192.168.1.20:8000/v1"
FORM = {"url": LAN, "model": "qwen", "key": KEY, "lan_ok": "on"}


def llm_env(iso: SimpleNamespace) -> Path:
    return Path(iso.config) / "personal-assistant" / "llm.env"


def test_page_has_every_panel_and_csrf(site: Any) -> None:
    r = site.get("/console/settings")
    assert r.status_code == 200
    for anchor in ('id="model-h"', 'id="web-h"', 'id="voice-h"', 'id="login-h"', 'id="svc-h"', 'id="rem-h"'):
        assert anchor in r.text
    assert 'name="csrf_token"' in r.text
    assert 'href="/settings/advice"' in r.text
    assert 'type="password"' in r.text and 'name="key"' in r.text


def test_console_links_to_settings(site: Any) -> None:
    html = site.get("/console").text
    assert 'href="/console/settings"' in html


@pytest.mark.parametrize(
    "path",
    [
        "/console/settings/model",
        "/console/settings/model/test",
        "/console/settings/web",
        "/console/settings/voice",
        "/console/settings/autostart",
    ],
)
def test_every_post_needs_origin_and_csrf(site: Any, path: str) -> None:
    assert site.post(path, FORM, csrf=False).status_code == 403
    assert site.post(path, FORM, origin="http://evil.example").status_code == 403
    assert site.post(path, FORM, origin=None).status_code == 403
    assert site.get(path).status_code == 405  # a GET never changes anything


def test_model_save_writes_llm_env_0600_under_xdg_and_never_echoes_key(
    site: Any, iso: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    r = site.post("/console/settings/model", FORM)
    assert r.status_code == 303
    assert KEY not in r.headers["location"] and "?" not in r.headers["location"].replace("?m=saved", "")
    p = llm_env(iso)
    assert p.exists() and stat.S_IMODE(p.stat().st_mode) == 0o600
    text = p.read_text()
    assert f"LLM_BASE_URL={LAN}" in text and "LLM_MODEL=qwen" in text and f"LLM_API_KEY={KEY}" in text
    assert not (iso.home / ".config").exists()
    page = site.get("/console/settings")
    assert KEY not in page.text and KEY not in caplog.text
    assert "a key is set" in page.text
    assert f'value="{LAN}"' in page.text and 'value="qwen"' in page.text


def test_bad_url_is_refused_without_echo(site: Any, iso: SimpleNamespace) -> None:
    bad = "http://evil.example.com/v1?token=abc"
    r = site.post("/console/settings/model", {**FORM, "url": bad})
    assert r.status_code == 422 and "evil.example.com" not in r.text and KEY not in r.text
    assert not llm_env(iso).exists()


def test_plain_http_lan_needs_the_ack(site: Any, iso: SimpleNamespace) -> None:
    form = {k: v for k, v in FORM.items() if k != "lan_ok"}
    r = site.post("/console/settings/model", form)
    assert r.status_code == 422 and "clear text" in r.text
    assert not llm_env(iso).exists()
    assert site.post("/console/settings/model", {**form, "url": "http://127.0.0.1:9/v1"}).status_code == 303


def test_blank_key_kept_for_same_host_dropped_for_new_host(site: Any, iso: SimpleNamespace) -> None:
    site.post("/console/settings/model", FORM)
    site.post("/console/settings/model", {**FORM, "key": "", "model": "other"})
    assert f"LLM_API_KEY={KEY}" in llm_env(iso).read_text()
    site.post("/console/settings/model", {**FORM, "key": "", "url": "http://192.168.1.99:8000/v1"})
    text = llm_env(iso).read_text()
    assert KEY not in text and "LLM_API_KEY=\n" in text


def test_blank_model_is_filled_from_the_server_list(site: Any, iso: SimpleNamespace, probe: Any) -> None:
    probe.models = ["listed-model"]
    assert site.post("/console/settings/model", {**FORM, "model": ""}).status_code == 303
    assert "LLM_MODEL=listed-model" in llm_env(iso).read_text()


def test_host_change_grants_and_carries_no_consent(site: Any, iso: SimpleNamespace) -> None:
    conn = site.app.state.runtime.conn
    llm_host.set_from_url("http://192.168.1.20:8000/v1")
    before_state = ConsentStore(conn).advice_state()
    before_rows = conn.execute("SELECT COUNT(*) FROM consent").fetchone()[0] if _has(conn, "consent") else 0
    site.post("/console/settings/model", {**FORM, "url": "http://192.168.1.77:8000/v1"})
    assert llm_host.current() == "http://192.168.1.20:8000"  # the running host binding is untouched
    assert ConsentStore(conn).advice_state() == before_state
    after_rows = conn.execute("SELECT COUNT(*) FROM consent").fetchone()[0] if _has(conn, "consent") else 0
    assert after_rows == before_rows
    page = site.get("/console/settings").text
    assert "does not carry over" in page and "/settings/advice" in page


def _has(conn: Any, table: str) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone())


def test_connection_test_reports_plainly_and_saves_nothing(
    site: Any, iso: SimpleNamespace, probe: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    r = site.post("/console/settings/model/test", FORM)
    assert r.status_code == 200 and "reachable and answered" in r.text
    assert probe.calls == [("ping", LAN, KEY, "qwen")]
    assert KEY not in r.text and KEY not in caplog.text
    assert not llm_env(iso).exists()
    probe.ok = False
    r = site.post("/console/settings/model/test", FORM)
    assert "cannot reach the model server" in r.text


def test_connection_test_never_sends_the_stored_key_to_a_different_host(
    site: Any, iso: SimpleNamespace, probe: Any
) -> None:
    site.post("/console/settings/model", FORM)
    probe.calls.clear()
    site.post("/console/settings/model/test", {**FORM, "key": "", "url": "http://192.168.1.99:8000/v1"})
    assert probe.calls[0][2] == ""
    site.post("/console/settings/model/test", {**FORM, "key": ""})
    assert probe.calls[1][2] == KEY


def test_connection_test_refuses_a_bad_url_before_any_request(site: Any, probe: Any) -> None:
    r = site.post("/console/settings/model/test", {**FORM, "url": "http://169.254.169.254/v1"})
    assert r.status_code == 422 and probe.calls == []


def test_web_search_toggle_sets_both_gates(site: Any) -> None:
    page = site.get("/console/settings").text
    assert "search queries leave this machine" in page.lower()
    assert site.post("/console/settings/web", {"enabled": "on"}).status_code == 303
    s = _settings(site)
    assert s.web_search_enabled is True and s.sources["web"].enabled and s.sources["web"].share_with_llm
    assert site.post("/console/settings/web", {}).status_code == 303
    s = _settings(site)
    assert (
        s.web_search_enabled is False and not s.sources["web"].enabled and not s.sources["web"].share_with_llm
    )


def _settings(site: Any) -> Any:
    import asyncio

    return asyncio.run(site.app.state.services.settings.get())
