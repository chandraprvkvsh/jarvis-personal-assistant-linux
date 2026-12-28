# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`pa doctor` shows the wiring: setup --check rows, plug-in trust, calendar/vault, the digest, rituals. Never a secret,
never a path, and it never creates or migrates the database."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from personal_assistant import cli, paths
from personal_assistant.firstrun import doctor_rows

KEY = "zz-CANARY-doctor-key-91f"
HELLO = Path(__file__).resolve().parents[2] / "src" / "personal_assistant" / "plugins" / "examples" / "hello"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(paths, "config_dir", lambda: tmp_path / "config")
    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "data" / "assistant.db")
    monkeypatch.setenv("LLM_API_KEY", KEY)
    return tmp_path


def _names(rows):
    return {r["name"] for r in rows}


def test_rows_cover_every_wiring_point_without_a_database(home):
    rows = doctor_rows.wiring_rows()
    names = _names(rows)
    for want in ("Plug-ins", "Calendar", "Notes vault", "Daily digest", "Rituals"):
        assert want in names, names
    assert any(n.startswith("First run: ") for n in names)
    assert not (home / "data" / "assistant.db").exists()  # never created by the doctor
    assert all(r["status"] in {"ok", "warn", "fail"} for r in rows)


def test_rows_with_a_database_plugin_calendar_and_vault(home, monkeypatch):
    from personal_assistant.data.db import connect
    from personal_assistant.plugins import cli as pcli
    from personal_assistant.plugins.catalog import default_catalog
    from personal_assistant.proactive.settings import update_settings

    conn = connect(paths.db_path())
    update_settings(conn, 0, digest_enabled=True, digest_time="08:30")
    root = Path(os.environ["PA_PLUGINS_DIR"])
    dst = root / "hello"
    shutil.copytree(HELLO, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for d, _ds, fs in os.walk(dst):
        os.chmod(d, 0o700)
        for f in fs:
            os.chmod(os.path.join(d, f), 0o600)
    assert pcli.trust(default_catalog(), "hello", conn, yes=True, out=lambda _l: None) == 0
    rows = {r["name"]: r for r in doctor_rows.wiring_rows()}
    assert "hello: disabled" in rows["Plug-ins"]["detail"]
    assert rows["Daily digest"]["detail"].startswith("on at 08:30")
    assert rows["Rituals"]["status"] == "ok"
    assert rows["Calendar"]["status"] in {"ok", "warn"} and rows["Notes vault"]["status"] in {"ok", "warn"}
    text = repr(rows)
    assert KEY not in text
    for var in ("PA_PLUGINS_DIR", "PA_CALENDAR_ICS", "PA_NOTES_VAULT"):
        assert os.environ[var] not in text  # counts and states only, never a path


def test_pa_doctor_prints_the_rows_and_no_secret(home, monkeypatch, capsys):
    async def no_core(**_kw):
        return []

    import personal_assistant.agent.doctor as core
    import personal_assistant.agent.doctor_system as system

    monkeypatch.setattr(core, "run_doctor", no_core)  # the core checks probe the sibling apps: not here
    monkeypatch.setattr(system, "system_checks", lambda: [])
    cli.main(["doctor"])
    out = capsys.readouterr().out
    for want in ("Plug-ins", "Calendar", "Notes vault", "Daily digest", "Rituals", "First run:"):
        assert want in out
    assert KEY not in out
