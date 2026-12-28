# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""`voice.coexist always_open` had no writer (the runbook needed raw SQL). Now `pa voice set coexist
always-open vocalinux` (and the settings page) set it; the daemon's loader reads it back."""

from __future__ import annotations

import json

import pytest

from personal_assistant import paths
from personal_assistant.cli import main
from personal_assistant.coexist.config import load_config
from personal_assistant.data.db import connect
from personal_assistant.voice.native import config_cli as cc


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    c = connect(paths.db_path())
    yield c
    c.close()


def test_set_and_clear_keeps_other_keys(conn):
    conn.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('voice.coexist',?,0)",
                 (json.dumps({"yield_to": ["vocalinux"], "heat_pause_c": 93}),))  # fmt: skip
    r = cc.set_value(conn, "coexist", "always-open Vocalinux, dictate-x")
    assert r.ok and "trade-off" in r.message
    val = cc.load_coexist(conn)
    assert val["always_open"] == ["dictate-x", "vocalinux"] and val["heat_pause_c"] == 93
    conn.commit()
    assert load_config().always_open == ("dictate-x", "vocalinux")
    assert cc.set_value(conn, "coexist", "always-open none").ok
    assert cc.load_coexist(conn)["always_open"] == []
    rows = conn.execute("SELECT detail_json FROM audit_log WHERE event='voice.setting_changed'").fetchall()
    assert any("coexist.always_open" in r[0] for r in rows)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "yield-to x",
        "always-open a",
        "always-open $(id)",
        "always-open " + ",".join(f"ab{i}" for i in range(9)),
    ],
)
def test_bad_values_refused(conn, bad):
    assert not cc.set_value(conn, "coexist", bad).ok
    assert "always_open" not in cc.load_coexist(conn)


def test_cli_command(conn, capsys, monkeypatch):
    monkeypatch.setattr("personal_assistant.voice.native.control.request", lambda *a, **k: {"ok": False})
    assert main(["voice", "set", "coexist", "always-open", "vocalinux"]) == 0
    assert "always-open: vocalinux" in capsys.readouterr().out
    assert load_config().always_open == ("vocalinux",)
