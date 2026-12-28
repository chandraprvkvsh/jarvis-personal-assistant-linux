# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Live acceptance run 1f523f8:
- d7.20 "what reminders fired today?" listed what is still ahead. It lists what came due today, handled ones too.
- d6.01 "let's do my weekly review" was written by the model from the advice pack; the week was never read.
- d9.20 / d9.24 "what is the capital of Australia?" was searched, against ("Stable general knowledge
  ... answered directly"): the model answers it, marked as not checked."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from tests.core.test_reminder_adapter import NOW, db  # noqa: F401 - the fixture
from tests.websearch.helpers import Model, Searx, make_rt, reply, turn

from personal_assistant.agent import router
from personal_assistant.agent.loop import explain_how, live_claim, stable_fact, world_question
from personal_assistant.agent.quality import render as R
from personal_assistant.agent.quality.data_intents import detect
from personal_assistant.contracts.tools import ToolResult

pytestmark = pytest.mark.anyio
TODAY = date(2026, 12, 24)


# ---- d7.20
@pytest.mark.parametrize(
    "text",
    ["what reminders fired today?", "which reminders have gone off so far today", "did any reminders go off today?",
     "what reminders have already fired"],
)  # fmt: skip
def test_fired_is_its_own_question(text):
    ask = detect(text, TODAY)
    assert ask is not None and ask.parts == ("fired",) and ask.tools == ("momentum.reminders",)


@pytest.mark.parametrize("text", ["what reminders do I have today?", "what reminders are due tomorrow?"])
def test_the_list_of_reminders_is_unchanged(text):
    ask = detect(text, TODAY)
    assert ask is not None and ask.parts == ("reminders",)


async def test_came_due_lists_handled_reminders_too(db):  # noqa: F811
    midnight = int(NOW.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    rows = await db.came_due(midnight, NOW)
    titles = [r["title"] for r in rows]
    assert (
        "acked one" in titles
        and "claimed one" in titles
        and "delivered one" in titles
        and "old" not in titles
    )
    assert [r["due_utc"] for r in rows] == sorted(r["due_utc"] for r in rows)


def test_the_answer_names_what_came_due_and_what_was_done():
    now = datetime(2026, 12, 24, 19, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    f = R.Facts(today=TODAY, now=now)
    assert R.s_fired(f) == "No planner reminder has come due today."
    f.reminders = [
        {"title": "take a water break", "due_local": "2026-12-24 15:05", "status": "acknowledged"},
        {"title": "call the CA", "due_local": "2026-12-24 18:00", "status": "delivered"},
    ]
    out = R.s_fired(f)
    assert "take a water break at 3:05 pm, done" in out and "call the CA at 6 pm" in out


# ---- d6.01
@pytest.mark.parametrize(
    "text",
    [
        "let's do my weekly review",
        "do my weekly review",
        "start my weekly review",
        "weekly review",
        "run the weekly review please",
    ],
)
def test_the_weekly_review_reads_the_week(text):
    m = router.route(text, today=TODAY)
    assert isinstance(m, router.Match) and m.tool == "ops.weekly_review", text


@pytest.mark.parametrize(
    "text",
    ["add a task to do my weekly review", "remind me to do my weekly review on friday",
     "do my weekly review and remember the result", "weekly review and plan", "I finished the weekly review"],
)  # fmt: skip
def test_other_sentences_about_the_review_are_not_it(text):
    m = router.route(text, today=TODAY)
    assert not (isinstance(m, router.Match) and m.tool == "ops.weekly_review"), text


def test_the_weekly_review_is_written_from_the_result():
    m = router.Match("ops.weekly_review", {}, "weekly_review")
    data = {
        "wins": ["investor update"] + [f"t{i}" for i in range(6)],
        "slipped": [{"title": "GST filing", "days_late": 2}],
        "stuck": [],
        "next_week": [{"title": "pricing page", "due": "2026-12-28"}],
        "follow_ups_overdue": [],
        "unavailable": ["business-hub"],
    }
    out = router.render(m, ToolResult(ok=True, summary="s", data=data), False)
    assert "Done (7): investor update" in out and "and 2 more" in out and "GST filing (2 days late)" in out
    assert "pricing page (2026-12-28)" in out and "could not read: business-hub" in out and "Stuck" not in out
    empty = router.render(m, ToolResult(ok=True, summary="s", data={}), False)
    assert "Nothing was completed" in empty


# ---- d9.20 / d9.24
@pytest.mark.parametrize(
    "text",
    ["what is the capital of Australia?", "what's the capital of Japan", "which city is the capital of Brazil?",
     "tell me, what is the capital city of the Netherlands?"],
)  # fmt: skip
def test_a_capital_city_is_not_a_web_search(text):
    assert stable_fact(text) and not world_question(text)


@pytest.mark.parametrize(
    "text",
    ["what is the capital of my company", "what is the capital gains tax rate", "what is the new capital of Indonesia",
     "what is the capital of Peru and the dollar rate today", "what is the zorblax protocol", "who is the prime minister of Japan"],
)  # fmt: skip
def test_everything_else_keeps_its_path(text):
    assert not stable_fact(text)


def test_the_zorblax_question_is_still_searched():
    assert world_question("what is the zorblax protocol")


async def test_the_capital_is_answered_by_the_model_and_marked(tmp_path):
    model, searx = Model("Canberra."), Searx()
    rt = make_rt(tmp_path, model, searx)
    rt.assistant.route_model_enabled = False
    evs = await turn(rt, "what is the capital of Australia?")
    out = reply(evs)
    assert "Canberra" in out and "not checked against a live source" in out
    assert searx.queries == [] and not any(
        e.type == "tool_started" and e.action.tool == "web.search" for e in evs
    )
    assert model.calls == 1
    assert "web__lookup" not in str(model.requests[0].get("tools"))


@pytest.mark.parametrize(
    "text",
    [
        "Explain in detail how a transistor works.",
        "please explain why the sky is blue",
        "can you describe how DNS works",
    ],
)
async def test_an_explanation_is_the_models_and_no_lookup_is_offered(tmp_path, text):
    """the same question was explained once, and the next time searched with no reliable answer."""
    model, searx = Model("It switches a current with a smaller one."), Searx()
    rt = make_rt(tmp_path, model, searx)
    rt.assistant.route_model_enabled = False
    rt.assistant.know_first_enabled = False  # the planner path behind agent/know_first.py
    assert "switches a current" in reply(await turn(rt, text)) and searx.queries == []
    assert "web__lookup" not in str(model.requests[0].get("tools"))


async def test_a_percentage_in_an_explanation_is_not_taken_for_a_live_figure(tmp_path):
    model, searx = Model("Nearly 99 percent of the electrons go up to the collector."), Searx()
    rt = make_rt(tmp_path, model, searx)
    rt.assistant.route_model_enabled = False
    assert "99 percent" in reply(await turn(rt, "explain in detail how a transistor works"))
    assert live_claim("It is up 3 percent today.", "how is the market")
    assert live_claim("It switches.\nSources: [1] example", "explain how a transistor works")


@pytest.mark.parametrize(
    "text", ["explain how the new tax rules work", "describe my week", "explain what is happening today"]
)
def test_an_explanation_of_something_that_changes_may_still_be_looked_up(text):
    assert not explain_how(text)
