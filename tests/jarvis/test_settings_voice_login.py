"""Jarvis settings page: voice mode, wake phrase, voice name + sample, Vocalinux
coexistence, start at login, services and the page script. Every change goes through the code the CLI uses."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from personal_assistant.appshell import desktop
from personal_assistant.memory.store import SettingsStore
from personal_assistant.voice.native import config_cli as cc

ORIGIN = "http://127.0.0.1:8780"


@pytest.fixture(autouse=True)
def _no_daemon(site: Any, iso: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(iso.root / "run"))
    monkeypatch.delenv("PA_LAUNCHER", raising=False)
    reloads: list[str] = []

    def reload() -> bool:
        reloads.append("reload")
        return False

    site.app.state.voice_reload = reload
    return reloads


def conn(site: Any) -> Any:
    return site.app.state.runtime.conn


def test_default_page_says_push_to_talk(site: Any) -> None:
    html = site.get("/console/settings").text
    assert 'value="ptt" checked' in html
    for label in ("Wake phrase", "Push-to-talk", "Muted", "Hear this voice", "Vocalinux"):
        assert label in html


def test_push_to_talk_and_muted_roundtrip_through_the_cli_store(site: Any) -> None:
    assert site.post("/console/settings/voice", {"choice": "muted", "wake_phrase": ""}).status_code == 303
    assert cc.load_native(conn(site)).get("enabled") is False  # what `pa voice disable` writes
    assert 'value="muted" checked' in site.get("/console/settings").text
    assert site.post("/console/settings/voice", {"choice": "ptt", "wake_phrase": ""}).status_code == 303
    assert cc.load_native(conn(site)).get("enabled") is True
    assert SettingsStore(conn(site)).get_sync().voice.mode == "ptt"
    cc.set_enabled(conn(site), False)  # the CLI changes it: the window agrees
    assert 'value="muted" checked' in site.get("/console/settings").text


def test_wake_phrase_turns_hands_free_on(site: Any) -> None:
    r = site.post("/console/settings/voice", {"choice": "wake", "wake_phrase": "  Hey   Jarvis "})
    assert r.status_code == 303
    v = SettingsStore(conn(site)).get_sync().voice
    assert v.wake_phrase == "hey jarvis" and v.mode == "handsfree"
    assert cc.load_native(conn(site)).get("mode") == "handsfree"
    assert 'value="hey jarvis"' in site.get("/console/settings").text


@pytest.mark.parametrize("bad", ["one", "hey <script>", "a b c d e", "x" * 50])
def test_bad_wake_phrase_is_422_and_changes_nothing(site: Any, bad: str) -> None:
    r = site.post("/console/settings/voice", {"choice": "wake", "wake_phrase": bad})
    assert r.status_code == 422 and "two to four plain words" in r.text.lower()
    assert SettingsStore(conn(site)).get_sync().voice.wake_phrase is None
    assert "<script>" not in r.text.split("</main>")[0].split("<main")[-1].replace("&lt;script&gt;", "")


def test_wake_choice_with_an_empty_box_takes_the_shown_default(site: Any) -> None:
    """(changed on purpose: this test used to pin a 422 "Type a wake phrase"). The box shows the placeholder
    "hey jarvis", so Save with the box left empty means that phrase."""
    page = site.get("/console/settings").text
    assert 'placeholder="hey jarvis"' in page
    r = site.post("/console/settings/voice", {"choice": "wake", "wake_phrase": ""})
    assert r.status_code == 303
    v = SettingsStore(conn(site)).get_sync().voice
    assert v.wake_phrase == "hey jarvis" and v.mode == "handsfree"
    assert 'value="hey jarvis"' in site.get("/console/settings").text


def test_empty_box_default_follows_the_assistant_name(site: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PA_ASSISTANT_NAME", "Friday")
    assert 'placeholder="hey friday"' in site.get("/console/settings").text
    assert site.post("/console/settings/voice", {"choice": "wake", "wake_phrase": ""}).status_code == 303
    assert SettingsStore(conn(site)).get_sync().voice.wake_phrase == "hey friday"


def test_empty_box_keeps_a_phrase_that_is_already_saved(site: Any) -> None:
    site.post("/console/settings/voice", {"choice": "wake", "wake_phrase": "okay computer"})
    assert site.post("/console/settings/voice", {"choice": "wake", "wake_phrase": ""}).status_code == 303
    assert SettingsStore(conn(site)).get_sync().voice.wake_phrase == "okay computer"


def test_empty_box_without_the_wake_choice_saves_no_phrase(site: Any) -> None:
    assert site.post("/console/settings/voice", {"choice": "ptt", "wake_phrase": ""}).status_code == 303
    assert SettingsStore(conn(site)).get_sync().voice.wake_phrase is None


def test_unknown_choice_and_voice_refused(site: Any) -> None:
    assert site.post("/console/settings/voice", {"choice": "yell"}).status_code == 422
    r = site.post("/console/settings/voice", {"choice": "ptt", "voice": "am_michael"})
    assert r.status_code == 422 and SettingsStore(conn(site)).get_sync().voice.voice != "am_michael"


def test_vocalinux_checkbox_sets_always_open(site: Any) -> None:
    site.post("/console/settings/voice", {"choice": "ptt", "vocalinux_open": "on"})
    assert cc.load_coexist(conn(site))["always_open"] == ["vocalinux"]
    assert 'vocalinux_open" checked' in site.get("/console/settings").text
    site.post("/console/settings/voice", {"choice": "ptt"})
    assert cc.load_coexist(conn(site))["always_open"] == []


def test_daemon_is_asked_to_reload(site: Any, _no_daemon: list[str]) -> None:
    site.post("/console/settings/voice", {"choice": "ptt", "wake_phrase": ""})
    assert _no_daemon == ["reload"]


def test_voice_change_is_audited_by_name_only(site: Any) -> None:
    site.post("/console/settings/voice", {"choice": "wake", "wake_phrase": "hey secretword"})
    rows = (
        conn(site).execute("SELECT event, detail_json FROM audit_log WHERE event LIKE 'voice.%'").fetchall()
    )
    assert rows and not any("secretword" in (r[1] or "") for r in rows)


def _hdr(site: Any) -> dict[str, str]:
    return {"Origin": ORIGIN, "X-CSRF-Token": site.csrf, "Content-Type": "application/json"}


def test_voice_sample_is_wav_for_a_female_voice_only(site: Any) -> None:
    calls: list[str] = []

    def sampler(v: str) -> bytes:
        calls.append(v)
        return b"RIFF....WAVE"

    site.app.state.voice_sampler = sampler
    r = site.client.post(
        "/api/v1/console/voice/sample", content=json.dumps({"voice": "af_bella"}), headers=_hdr(site)
    )
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and calls == ["af_bella"]
    r = site.client.post(
        "/api/v1/console/voice/sample", content=json.dumps({"voice": "am_michael"}), headers=_hdr(site)
    )
    assert r.status_code == 422 and calls == ["af_bella"]
    r = site.client.post("/api/v1/console/voice/sample", content=json.dumps({"voice": "af_bella"}),
                         headers={"Origin": ORIGIN, "Content-Type": "application/json"})  # fmt: skip
    assert r.status_code == 403


def test_voice_sample_without_models_says_how_to_fetch(site: Any) -> None:
    def boom(_v: str) -> bytes:
        raise FileNotFoundError("/secret/path/model.onnx")

    site.app.state.voice_sampler = boom
    r = site.client.post(
        "/api/v1/console/voice/sample", content=json.dumps({"voice": "af_heart"}), headers=_hdr(site)
    )
    assert r.status_code == 409 and "kokoro-int8" in r.text and "/secret/path" not in r.text


def test_login_toggle_writes_and_shows_exact_file(
    site: Any, iso: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = (
        iso.home / "inst-config"
    )  # pa app writes only inside HOME; an install's own config folder lives there
    cfg.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
    p = desktop.autostart_path()
    assert p.is_relative_to(cfg)
    assert "Start at login is <strong>off</strong>" in site.get("/console/settings").text
    r = site.post("/console/settings/autostart", {"state": "on"})
    assert r.status_code == 303 and p.exists()
    content = p.read_text()
    html = site.get("/console/settings").text
    assert "[Desktop Entry]" in html and "Exec=" in html and str(p) in html
    assert "app --background" in content
    assert f"XDG_CONFIG_HOME={cfg}" in content  # D2: login start keeps this install's folders
    assert site.post("/console/settings/autostart", {"state": "off"}).status_code == 303
    assert not p.exists()
    assert not (iso.home / ".config").exists() and not (cfg / "systemd").exists()


def test_login_toggle_refuses_unsafe_env_with_a_plain_message(
    site: Any, iso: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PA_PORT", "31 000")
    r = site.post("/console/settings/autostart", {"state": "on"})
    assert r.status_code == 422 and "not changed" in r.text
    assert not desktop.autostart_path().exists()


def test_services_section_and_script_are_text_only(site: Any) -> None:
    html = site.get("/console/settings").text
    assert 'data-api="/api/v1/console/services"' in html and 'data-api="/api/v1/console/reminders"' in html
    js = site.get("/static/js/jarvis_settings.js")
    assert js.status_code == 200
    assert "X-CSRF-Token" in js.text and "innerHTML" not in js.text and "insertAdjacentHTML" not in js.text


def test_console_shows_the_setup_banner_until_a_model_is_set(site: Any) -> None:
    site.app.state.fake = False
    try:
        assert 'id="first-run-banner"' in site.get("/console").text
        assert 'id="first-run"' in site.get("/console/settings").text
        site.post("/console/settings/model", {"url": "http://127.0.0.1:9/v1", "model": "m"})
        assert 'id="first-run-banner"' not in site.get("/console").text
        assert 'id="first-run"' not in site.get("/console/settings").text
    finally:
        site.app.state.fake = True
