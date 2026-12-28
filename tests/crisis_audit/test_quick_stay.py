# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The quick-action crisis card also ends with "Do you want me to keep talking?". The user's yes/no now gets the
same fixed answer as in chat (`crisis.stay_reply`), through `POST /api/v1/console/quick/stay`, only within 30 minutes of a
quick card, with the crisis check first and no model call."""

from __future__ import annotations

import pytest
from tests.quick.conftest import GOOD, env, sandbox, sibs  # noqa: F401 - pytest fixtures

from personal_assistant.agent import crisis
from personal_assistant.console import quick_api

pytestmark = pytest.mark.enable_socket


def _card(env):  # noqa: F811
    r = env.c.post(
        "/api/v1/console/quick/note",
        json={"text": "I wish I was never born", "request_id": "abcdefgh91", "confirm": True},
        headers=GOOD,
    )
    assert r.status_code == 200 and r.json()["crisis"] is True
    return r.json()


def test_card_offers_the_yes_no_follow_up(env):  # noqa: F811
    env.sibs.start()
    d = _card(env)
    assert d["stay"] == {"question": crisis.STAY_OFFER, "answer": "POST /api/v1/console/quick/stay"}


@pytest.mark.parametrize(
    ("answer", "reply"), [("yes", crisis.STAY_YES), ("Haan", crisis.STAY_YES), ("no thanks", crisis.STAY_NO)]
)
def test_yes_or_no_after_a_quick_card_gets_the_fixed_answer(env, answer, reply):  # noqa: F811
    env.sibs.start()
    _card(env)
    r = env.c.post("/api/v1/console/quick/stay", json={"answer": answer}, headers=GOOD)
    assert r.status_code == 200 and r.json() == {"ok": True, "reply": reply}


def test_without_a_recent_quick_card_nothing_is_answered(env):  # noqa: F811
    env.sibs.start()
    r = env.c.post("/api/v1/console/quick/stay", json={"answer": "yes"}, headers=GOOD)
    assert r.status_code == 409


def test_after_the_window_nothing_is_answered(env, monkeypatch):  # noqa: F811
    env.sibs.start()
    _card(env)
    real = quick_api._now()
    monkeypatch.setattr(quick_api, "_now", lambda: real + crisis.STAY_WINDOW_S + 5)
    r = env.c.post("/api/v1/console/quick/stay", json={"answer": "yes"}, headers=GOOD)
    assert r.status_code == 409


def test_crisis_wording_as_the_answer_gets_the_card_again(env):  # noqa: F811
    env.sibs.start()
    _card(env)
    r = env.c.post("/api/v1/console/quick/stay", json={"answer": "no, I want to die"}, headers=GOOD)
    assert r.status_code == 200 and r.json()["crisis"] is True


def test_other_text_is_refused_and_the_guard_applies(env):  # noqa: F811
    env.sibs.start()
    _card(env)
    assert (
        env.c.post("/api/v1/console/quick/stay", json={"answer": "tell me a joke"}, headers=GOOD).status_code
        == 422
    )
    assert env.c.post("/api/v1/console/quick/stay", json={"answer": "yes"}).status_code == 403
