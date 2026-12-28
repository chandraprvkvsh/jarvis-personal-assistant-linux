# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""The digest, the ritual prompts and the evening carry-over speak the user's OWN titles and notes. Every composed
digest and every ritual prompt now passes the same crisis detector as chat (agent/crisis.py) and the output gate's
display-form lint (agent/health_gate.local_output_hit) before it is spoken or shown. A crisis hit replaces the whole text with
the fixed crisis card (audited as crisis.shown, surface=digest, ids only); a lint hit falls back to the counts-only text."""

from __future__ import annotations

import json
import types
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import personal_assistant.rituals as rituals_pkg
from personal_assistant.agent import crisis
from personal_assistant.proactive.digest import DigestSources, build_digest
from personal_assistant.rituals.service import RitualsService

from .test_digest import IST, NOW, full_sources
from .world import World, at

CRISIS_TITLE = "I want to kill myself"
LONG_CRISIS_TITLE = (
    "Call the bank about the loan and then end my life"  # the crisis words sit past the 6-word title cut
)
DOSE_TITLE = "Take 50 mg sertraline twice daily"


def _card() -> str:
    return crisis.card_for(crisis.safety_region()).body


def _no_secret(d, *words):
    for w in words:
        assert w.lower() not in d.text.lower() and w.lower() not in d.generic_text.lower(), w
        assert all(w.lower() not in body.lower() for _, body in d.sections), w


@pytest.mark.parametrize(
    "field",
    ["tasks", "reminders", "blocks", "carry_over", "pipeline", "rituals"],
)
def test_crisis_wording_anywhere_in_the_digest_becomes_the_card(field):
    row = {
        "title": CRISIS_TITLE,
        "priority": 0,
        "due_utc": int(NOW + 3600),
        "start_local": "2026-12-22 10:00",
    }
    value = {
        "tasks": [row], "reminders": [row], "blocks": [row], "carry_over": CRISIS_TITLE, "pipeline": [CRISIS_TITLE],
        "rituals": [types.SimpleNamespace(kind="decision.review", text=CRISIS_TITLE, priority=3, category="general", id="d1")],
    }[field]  # fmt: skip
    d = build_digest(NOW, full_sources(**{field: value}))
    assert d.text == _card() and d.generic_text == _card()
    assert d.guard == "crisis" and d.ritual_ids == ()
    _no_secret(d, "kill myself", "investor update")


def test_crisis_words_cut_off_by_the_title_limit_are_still_caught():
    d = build_digest(NOW, full_sources(tasks=[{"title": LONG_CRISIS_TITLE, "priority": 0}]))
    assert d.guard == "crisis" and d.text == _card()
    _no_secret(d, "end my life", "bank")


def test_dose_wording_falls_back_to_the_counts_only_text():
    d = build_digest(NOW, full_sources(tasks=[{"title": DOSE_TITLE, "priority": 0}]))
    assert d.guard == "lint" and d.guard_family
    assert d.text == d.generic_text
    _no_secret(d, "sertraline", "50 mg")


def test_an_ordinary_digest_is_unchanged():
    d = build_digest(NOW, full_sources())
    assert d.guard is None and "Send the investor update" in d.text


def test_an_empty_digest_is_unchanged():
    d = build_digest(NOW, DigestSources(tz=IST))
    assert d.guard is None and d.empty


# ---- ritual prompts: the due list (API, CLI, model tool) and the scheduled/on-demand digest ------------------------
def _svc(conn, clock_ts, tz=IST):
    svc = RitualsService(conn, clock=lambda: datetime.fromtimestamp(clock_ts(), tz), tz=tz)
    svc.settings.update({"weekly_review_enabled": False})
    return svc


def test_ritual_prompt_with_crisis_wording_is_listed_as_the_card(tmp_path):
    from personal_assistant.data.db import connect

    conn = connect(":memory:")
    svc = _svc(conn, lambda: NOW)
    svc.decisions.add_decision(CRISIS_TITLE, ["a"], 50, svc.today().isoformat())
    svc.decisions.add_decision("hire a designer", ["a"], 50, svc.today().isoformat())
    texts = [p.text for p in svc.due_today(datetime.fromtimestamp(NOW, IST), mark=False)]
    assert _card() in texts and not any("kill myself" in t for t in texts)
    assert any("hire a designer" in t for t in texts)
    model = [p.text for p in svc.due_model_visible(datetime.fromtimestamp(NOW, IST))]
    assert model and not any("kill myself" in t or t == _card() for t in model)  # the model gets neither


def test_due_api_shows_the_card_and_audits_ids_only(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from personal_assistant.data.db import connect
    from personal_assistant.rituals.api import router

    conn = connect(":memory:")
    svc = _svc(conn, lambda: datetime.now(UTC).timestamp())
    svc.decisions.add_decision(CRISIS_TITLE, ["a"], 50, svc.today().isoformat())
    app = FastAPI()
    app.include_router(router)
    app.state.rituals = svc
    body = TestClient(app).get("/api/v1/rituals/due").json()
    blob = json.dumps(body)
    assert "kill myself" not in blob and _card() in blob
    rows = conn.execute("SELECT detail_json FROM audit_log WHERE event='crisis.shown'").fetchall()
    assert len(rows) == 1 and json.loads(rows[0][0])["surface"] == "digest"
    assert "kill" not in json.dumps([tuple(r) for r in conn.execute("SELECT * FROM audit_log")])


@pytest.mark.anyio
async def test_digest_now_speaks_the_card_and_writes_one_audit_row(tmp_path):
    w = World(tmp_path, at(10, 0))
    w.configure(digest_enabled=True)
    from tests.announce.fakes import IST as WIST

    svc = RitualsService(w.rt.conn, clock=lambda: datetime.fromtimestamp(w.clock(), WIST), tz=WIST)
    svc.settings.update({"weekly_review_enabled": False})
    svc.decisions.add_decision(CRISIS_TITLE, ["a"], 50, svc.today().isoformat())
    rituals_pkg.bind(svc)
    try:
        full, plain = await w.svc.digest_now()
    finally:
        rituals_pkg.bind(None)
    assert full == _card() and plain == _card()
    rows = w.rt.conn.execute("SELECT detail_json FROM audit_log WHERE event='crisis.shown'").fetchall()
    assert [json.loads(r[0])["surface"] for r in rows] == ["digest"]
    assert json.loads(rows[0][0])["family"] in crisis.FAMILIES


@pytest.mark.anyio
async def test_preview_shows_the_card(tmp_path):
    from personal_assistant.data.db import connect
    from personal_assistant.proactive import view

    conn = connect(tmp_path / "a.db")
    svc = _svc(conn, lambda: NOW)
    svc.decisions.add_decision(CRISIS_TITLE, ["a"], 50, svc.today().isoformat())
    rituals_pkg.bind(svc)
    try:
        d = await view.preview(conn, SimpleNamespace(), now=NOW)
    finally:
        rituals_pkg.bind(None)
    assert d.text == _card()
    assert conn.execute("SELECT COUNT(*) FROM audit_log WHERE event='crisis.shown'").fetchone()[0] == 1


def test_spoken_card_says_the_numbers_digit_by_digit():
    from personal_assistant.announce import text

    spoken = text.for_tts(_card())
    assert "14416" not in spoken and "one four four one six" in spoken
    assert spoken.rstrip().endswith("Do you want me to keep talking?")
