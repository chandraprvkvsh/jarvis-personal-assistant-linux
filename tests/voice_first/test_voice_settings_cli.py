"""Item 2: `pa voice status|enable|disable|set ...|voices` without the web UI. Settings persist in the existing
settings table (`app` for VoiceSettings, `voice.native` for the daemon's own keys); every change is audited by
setting NAME only (never the value: a wake phrase or a model path is not logged)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from personal_assistant.data.db import connect
from personal_assistant.memory.store import SettingsStore
from personal_assistant.voice.native import config_cli as cc


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    return connect(tmp_path / "a.db")


def native(conn: sqlite3.Connection) -> dict:
    row = conn.execute("SELECT value_json FROM settings WHERE key='voice.native'").fetchone()
    return json.loads(row[0]) if row else {}


def audits(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return [
        (r["event"], r["detail_json"] or "")
        for r in conn.execute("SELECT event, detail_json FROM audit_log WHERE event LIKE 'voice.%'")
    ]


def test_set_wake_phrase_mode_and_headphones_persist_and_audit_names_only(conn: sqlite3.Connection) -> None:
    assert cc.set_value(conn, "wake-phrase", "hey petra").ok
    assert cc.set_value(conn, "mode", "hands-free").ok
    assert cc.set_value(conn, "headphones", "on").ok
    s = SettingsStore(conn).get_sync().voice
    assert s.wake_phrase == "hey petra" and s.mode == "handsfree" and s.barge_in is True
    n = native(conn)
    assert n["mode"] == "handsfree" and n["headphones"] == "yes"
    log = audits(conn)
    assert [e for e, _ in log] == ["voice.setting_changed"] * 3
    blob = " ".join(d for _, d in log)
    assert "petra" not in blob and "wake_phrase" in blob and "headphones" in blob


def test_headphones_off_turns_barge_in_off(conn: sqlite3.Connection) -> None:
    cc.set_value(conn, "headphones", "on")
    cc.set_value(conn, "headphones", "off")
    assert SettingsStore(conn).get_sync().voice.barge_in is False
    assert native(conn)["headphones"] == "no"


def test_mode_push_to_talk_and_bad_values(conn: sqlite3.Connection) -> None:
    assert cc.set_value(conn, "mode", "push-to-talk").ok
    assert SettingsStore(conn).get_sync().voice.mode == "ptt"
    for key, val in (("mode", "loud"), ("headphones", "maybe"), ("wake-phrase", "x"), ("nope", "1")):
        r = cc.set_value(conn, key, val)
        assert not r.ok and r.message
    assert len(audits(conn)) == 1  # refused changes are not recorded as changes


def test_enable_disable(conn: sqlite3.Connection) -> None:
    assert cc.set_enabled(conn, False).ok and native(conn)["enabled"] is False
    assert cc.set_enabled(conn, True).ok and native(conn)["enabled"] is True
    assert [e for e, _ in audits(conn)] == ["voice.disabled", "voice.enabled"]


def test_quiet_hours_cues_and_wake_model(conn: sqlite3.Connection, tmp_path: Path) -> None:
    assert cc.set_value(conn, "quiet-hours", "23:00-06:30").ok
    assert cc.set_value(conn, "cues", "soft").ok
    assert not cc.set_value(conn, "quiet-hours", "late").ok
    m = tmp_path / "my_wake.onnx"
    m.write_bytes(b"x")
    assert cc.set_value(conn, "wake-model", str(m)).ok
    assert not cc.set_value(
        conn, "wake-model", "alexa"
    ).ok  # a bundled (non-commercial) model by name: refused
    assert cc.set_value(conn, "wake-model", "off").ok
    n = native(conn)
    assert n["quiet_hours"] == "23:00-06:30" and n["cues"] == "soft" and n.get("wake_model") is None
    assert str(m) not in " ".join(d for _, d in audits(conn))


def make_voices(tmp_path: Path, names: list[str]) -> Path:
    p = tmp_path / "voices-v1.0.bin"
    with open(p, "wb") as f:
        np.savez(f, **{n: np.zeros((2, 2), dtype=np.float32) for n in names})
    return p


def test_set_voice_needs_an_installed_female_voice(conn: sqlite3.Connection, tmp_path: Path) -> None:
    vf = make_voices(tmp_path, ["af_heart", "af_bella", "am_adam"])
    assert cc.set_value(conn, "voice", "af_bella", voices_file=vf).ok
    assert SettingsStore(conn).get_sync().voice.voice == "af_bella"
    assert not cc.set_value(conn, "voice", "am_adam", voices_file=vf).ok  # not on the female allowlist
    assert not cc.set_value(conn, "voice", "af_kore", voices_file=vf).ok  # not installed


def test_voices_listing_shows_default_fallback_and_licence(tmp_path: Path) -> None:
    vf = make_voices(tmp_path, ["af_heart", "af_bella", "bf_emma", "am_adam", "hf_alpha"])
    text = "\n".join(cc.voices_report(vf, current="af_heart"))
    assert "af_heart" in text and "default" in text and "af_bella" in text and "fallback" in text
    assert "Apache-2.0" in text  # Kokoro-82M weights licence note
    assert "am_adam" not in text.split("Other installed")[0]  # the female list comes first


def test_voices_listing_without_kokoro_names_piper_plainly(tmp_path: Path) -> None:
    text = "\n".join(cc.voices_report(tmp_path / "missing.bin", current="af_heart"))
    assert "Kokoro is not installed" in text and "Piper" in text and "GPL" in text


def test_status_report_without_daemon(conn: sqlite3.Connection) -> None:
    cc.set_value(conn, "wake-phrase", "hey petra")
    lines = cc.status_report(conn, daemon={"ok": False, "error": "not running"})
    text = "\n".join(lines)
    assert "wake phrase: hey petra" in text and "daemon: not running" in text
