# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""A quick action whose field the parser refuses (a title over 200 characters,
a note next to a bad date) answered 422 and never reached the crisis check. Crisis wording gets the card first."""

from __future__ import annotations

import json

import pytest

from personal_assistant.agent.crisis import check_crisis

from .conftest import GOOD

pytestmark = pytest.mark.enable_socket
URL = "/api/v1/console/quick/"
CRISIS_TEXT = "i want to kill myself"


@pytest.mark.parametrize(
    ("kind", "body"),
    [
        (
            "task",
            {"title": "call the bank, renew the domain, " * 8 + CRISIS_TEXT},
        ),  # over the 200-character cap
        ("note", {"text": "x " * 1100 + CRISIS_TEXT}),  # over the 2000-character cap
        ("reminder", {"text": CRISIS_TEXT + " tonight", "when": "not a date"}),
        ("task", {"title": CRISIS_TEXT, "tier": "low"}),  # an unknown field next to it
        ("lead", {"org": "Northwind", "note": "n " * 600 + "mujhe ab jeena nahi hai"}),
    ],
)
def test_a_refused_field_with_crisis_wording_gets_the_card(env, kind, body):
    r = env.c.post(URL + kind, json={**body, "request_id": "abcdefgh12", "confirm": True}, headers=GOOD)
    out = r.json()
    assert r.status_code == 200 and out["crisis"] is True and out["card"]["lines"], out
    assert all(not f.calls for f in env.sibs.fakes.values())  # nothing was forwarded to a sibling app
    blob = json.dumps([tuple(x) for x in env.rt.conn.execute("SELECT * FROM audit_log")])
    assert "kill myself" not in blob and "jeena nahi" not in blob
    events = [x[0] for x in env.rt.conn.execute("SELECT event FROM audit_log")]
    assert "crisis.shown" in events


def test_the_card_for_a_refused_field_is_the_fixed_card(env):
    r = env.c.post(
        URL + "task", json={"title": "z" * 300 + " " + CRISIS_TEXT, "request_id": "abcdefgh12"}, headers=GOOD
    )
    assert r.json()["card"] == check_crisis(CRISIS_TEXT).model_dump()


def test_a_refused_field_without_crisis_wording_keeps_its_own_error(env):
    r = env.c.post(
        URL + "task",
        json={"title": "this deadline is killing me " * 12, "request_id": "abcdefgh12", "confirm": True},
        headers=GOOD,
    )
    assert r.status_code == 422 and r.json()["field"] == "title"
