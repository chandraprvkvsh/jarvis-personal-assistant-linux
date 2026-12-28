# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""a config.toml that cannot be read is said by `pa doctor`.

Seen on the installed app: with a damaged config.toml every reader fell back to its defaults without a word (a `[ports]`
table in it stopped counting), and `pa doctor` showed all ok."""

from __future__ import annotations

import asyncio

from personal_assistant import paths
from personal_assistant.agent import doctor


def _cfg(tmp_path, monkeypatch, body: bytes | None):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    p = paths.config_dir() / "config.toml"
    p.parent.mkdir(parents=True, exist_ok=True)
    if body is not None:
        p.write_bytes(body)
    return p


def test_no_file_and_a_good_file_add_no_row(tmp_path, monkeypatch):
    _cfg(tmp_path, monkeypatch, None)
    assert doctor.config_file_row() is None
    _cfg(tmp_path, monkeypatch, b"[ports]\nmomentum = 29001\n")
    assert doctor.config_file_row() is None


def test_broken_toml_is_a_warning_with_the_file_and_the_line(tmp_path, monkeypatch):
    p = _cfg(tmp_path, monkeypatch, b'[ports]\nmomentum = 29001\n[console\nx = "y\n')
    row = doctor.config_file_row()
    assert row is not None and row["status"] == "warn" and str(p) in row["detail"]
    assert "line 3" in row["detail"] and "ignored" in row["detail"] and "defaults" in row["detail"]


def test_bytes_that_are_not_text_and_a_folder_are_warnings_too(tmp_path, monkeypatch):
    _cfg(tmp_path, monkeypatch, b"\x00\xff\xfe garbage")
    row = doctor.config_file_row()
    assert row is not None and row["status"] == "warn" and "ignored" in row["detail"]
    p = _cfg(tmp_path, monkeypatch, None)
    p.unlink(missing_ok=True)
    p.mkdir()
    row = doctor.config_file_row()
    assert row is not None and row["status"] == "warn"


def test_doctor_lists_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    _cfg(tmp_path, monkeypatch, b"[ports\n")
    rows = asyncio.run(doctor.run_doctor(sources=False, apps=False, llm=False))
    assert [r for r in rows if r["name"] == "config.toml" and r["status"] == "warn"]
