# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Jarvis reads everything the Planner holds, without the old cap of 20. The real Momentum schema, synthetic rows."""

from __future__ import annotations

import asyncio
import dataclasses
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.agent.context_pack import adapter_sources, build_pack
from personal_assistant.config import user_tz

NOW = datetime(2026, 12, 22, 15, 0, tzinfo=user_tz())
SCHEMA = Path(__file__).parents[1] / "fixtures/schemas/momentum/0001_init.sql"
ROWS = """
INSERT INTO context_sections(id,section,body,updated_utc) VALUES(1,'constraints','{pad} Never books flights before nine.',1);
INSERT INTO goals(id,statement,why,status,created_utc,updated_utc) VALUES(90,'Learn the cello','grandfather played it','paused',1,1);
INSERT INTO projects(id,title,outcome,created_utc,updated_utc) VALUES(1,'Orchard website','ten signups',1,1);
INSERT INTO tasks(id,title,next_action,status,completed_utc,created_utc,updated_utc) VALUES(900,'Paint the shed','buy primer','done',5,1,1);
INSERT INTO captures(id,source,raw_text,tz,status,created_utc) VALUES(1,'text','my knee pain is back after the shed work','UTC','done',1);
"""


@pytest.fixture
def mom(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "m.db"
    c = sqlite3.connect(db)
    c.executescript(SCHEMA.read_text() + ROWS.replace("{pad}", "Works from home. " * 60))
    for i in range(1, 61):
        c.execute(
            "INSERT INTO tasks(id,title,next_action,due_date,created_utc,updated_utc) VALUES(?,?,'go',?,1,1)",
            (i, f"Errand {i}" if i != 40 else "Order the marimba", f"2027-01-{i % 28 + 1:02d}"),
        )
        c.execute(
            "INSERT INTO goals(id,statement,created_utc,updated_utc) VALUES(?,?,1,1)",
            (i, f"Aim {i}" if i != 44 else "Sail around Corsica"),
        )
    c.commit()
    c.close()
    return MomentumAdapter(dataclasses.replace(SourceCfg.default("momentum"), db=db))


def pack(mom, q, consent=None, details=frozenset()):
    consent = consent or {"general": True, "startup": True}
    src = adapter_sources(momentum=mom, details=details)
    p = asyncio.run(build_pack(None, q, consent, lambda: NOW, src, details))
    assert not p.down
    return " | ".join(i.text for i in p.items), p


def test_goals_past_twenty_are_read(mom):
    assert len(asyncio.run(mom.goals())) == 60


@pytest.mark.parametrize(
    ("q", "want"),
    [
        ("should I buy the marimba now?", "Order the marimba"),
        ("is Corsica realistic next year?", "Sail around Corsica"),
        ("should I book the flights at eight?", "Never books flights before nine"),
        ("should I go back to the cello?", "grandfather played it"),
        ("how do I get the orchard going?", "Orchard website; ten signups"),
        ("which paint should I use?", "Paint the shed"),
    ],
)
def test_the_row_that_fits_reaches_the_answer(mom, q, want):
    got, _ = pack(mom, q)
    assert want in got


def test_rows_that_do_not_fit_stay_out(mom):
    got, _ = pack(mom, "what is a fair price for a lamp?")
    for other in ("marimba", "Corsica", "cello", "Orchard", "shed", "flights"):
        assert other not in got, other


def test_a_captured_note_about_health_stays_private_without_the_consent(mom):
    got, p = pack(mom, "what about the shed?")
    assert "knee" not in got and p.withheld_counts == {"health": 1}
    ok = {"general": True, "health": True, "relationship": True}
    assert "knee" not in pack(mom, "what about the shed?", ok)[0]
    assert "knee pain" in pack(mom, "what about the shed?", ok, frozenset({"health"}))[0]
