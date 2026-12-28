# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "log a decision: X" is saved at once with no confidence and no check-back; both can be added later.
Migration 17 lets the two columns be empty, keeping every existing row."""

from __future__ import annotations

import sqlite3

import pytest

from personal_assistant.data import db
from personal_assistant.rituals.models import RitualError


def test_quick_decision_has_no_confidence_and_no_check_back(svc):
    did = svc.decisions.add_decision("we will not raise prices until March", [], None, None)
    row = svc.decisions.get(did)
    assert row["confidence"] is None and row["check_back"] is None and row["options"] == []
    assert svc.decisions.overdue(svc.today()) == []  # no check-back: never "due"
    cal = svc.decisions.calibration()
    assert cal["reviewed"] == 0


def test_details_added_later_are_validated(svc, clock):
    did = svc.decisions.add_decision("use Postgres", [], None, None)
    later = (svc.today()).isoformat()
    svc.decisions.set_details(did, confidence=70, check_back=later)
    row = svc.decisions.get(did)
    assert (row["confidence"], row["check_back"]) == (70, later)
    with pytest.raises(RitualError):
        svc.decisions.set_details(did, confidence=150)
    with pytest.raises(RitualError):
        svc.decisions.set_details(did, check_back="2000-01-01")
    with pytest.raises(RitualError):
        svc.decisions.set_details(9999, confidence=50)


def test_full_decision_still_validated(svc):
    with pytest.raises(RitualError):
        svc.decisions.add_decision("x", ["a"], 0, None)


def test_calibration_ignores_decisions_without_confidence(svc):
    a = svc.decisions.add_decision("a", ["a"], 80, svc.today().isoformat())
    b = svc.decisions.add_decision("b", [], None, None)
    svc.decisions.review(a, "worked")
    svc.decisions.review(b, "worked")
    cal = svc.decisions.calibration()
    assert sum(x["n"] for x in cal["buckets"]) == 1


def test_migration_17_keeps_rows_and_allows_empty_details():
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    for m in db.MIGRATIONS[:16]:
        for stmt in db._split(m.sql):
            conn.execute(stmt)
    conn.execute("PRAGMA user_version=16")
    conn.execute(
        "INSERT INTO rit_decisions(decision,options_json,confidence,check_back,category,origin,created_utc) "
        "VALUES('old one','[\"a\"]',60,'2027-01-01','general','owner',1)"
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO rit_decisions(decision,options_json,confidence,check_back,created_utc) VALUES('x','[]',NULL,NULL,1)"
        )
    db.migrate(conn)
    assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == db.LATEST >= 17
    old = conn.execute("SELECT decision, confidence, check_back FROM rit_decisions").fetchone()
    assert tuple(old) == ("old one", 60, "2027-01-01")
    conn.execute(
        "INSERT INTO rit_decisions(decision,options_json,confidence,check_back,created_utc) VALUES('x','[]',NULL,NULL,1)"
    )
    with pytest.raises(sqlite3.IntegrityError):  # the range check stays
        conn.execute(
            "INSERT INTO rit_decisions(decision,options_json,confidence,check_back,created_utc) VALUES('y','[]',100,NULL,1)"
        )
    db.migrate(conn)  # a second run changes nothing
    assert conn.execute("SELECT COUNT(*) FROM rit_decisions").fetchone()[0] == 2
