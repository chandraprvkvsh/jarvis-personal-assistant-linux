"""Catalogue MOR-03, FUP-04, FUP-05, FUP-08, FUP-10. Synthetic data only."""

from datetime import date

import pytest

from personal_assistant.agent import app_reads, crisis_history, followups
from personal_assistant.security.credentials import SECRET_PLACEHOLDER
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio


def shown(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


@pytest.mark.parametrize("said", ["brief me", "Brief me.", "jarvis brief me today", "brief me on my day"])
def test_brief_me_is_the_morning_overview(said):
    assert followups.overview(said) == followups.OVERVIEW_QUESTION


@pytest.mark.parametrize("said", ["brief me on Northwind", "brief me on the news", "debrief me"])
def test_other_briefing_requests_are_left_alone(said):
    assert followups.overview(said) == said


@pytest.mark.parametrize("said", ["what's the status of Northwind", "what is the update on Northwind?"])
def test_status_of_a_name_is_a_soft_deal_question(said):
    m = app_reads.match(said, date(2026, 12, 25))
    assert m is not None and m.tool == "business_hub.deal_status" and m.extra.get("soft")


async def test_what_did_i_just_say_repeats_the_last_message(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("Okay.")))
    await collect(rt, "the plumber was late")
    evs = await collect(rt, "what did I just say?")
    assert shown(evs) == 'You said: "the plumber was late"'


@pytest.mark.parametrize(
    ("content", "cats"),
    [
        (crisis_history.CRISIS_PLACEHOLDER, [crisis_history.CRISIS]),
        (crisis_history.CRISIS_PLACEHOLDER, []),
        ("an ordinary looking sentence", [crisis_history.CRISIS]),
        (SECRET_PLACEHOLDER, []),
        ("sunshine", ["secret"]),  # the user called it a password afterwards
    ],
)
def test_a_late_crisis_or_a_secret_is_never_repeated(tmp_path, content, cats):
    a = make_runtime(tmp_path, None).assistant
    a._ensure_conv("c", "t")
    mid = a._save("c", "user", content, source="text")
    a._tag(mid, cats)
    a._save(
        "c", "assistant", "An answer that came first.", source="text"
    )  # then no system note follows the row
    umid = a._save("c", "user", "what did I just say?", source="text")
    assert followups._last_said(a, "c", umid) is None


@pytest.mark.parametrize("private", ["my blood sugar was high today", "my girlfriend is upset with me"])
async def test_a_private_sentence_is_not_read_aloud(tmp_path, private):
    a = make_runtime(tmp_path, None).assistant
    a._ensure_conv("c", "t")
    a._save("c", "user", private, source="voice")
    rt_said = [e async for e in a.run_turn("c", "what did I just say?", source="voice")]
    assert shown(rt_said) == followups.NOT_ALOUD


async def test_a_sentence_tagged_private_is_not_read_aloud(tmp_path):
    a = make_runtime(tmp_path, None).assistant
    a._ensure_conv("c", "t")
    a._tag(a._save("c", "user", "it was worse again", source="voice"), ["health"])
    evs = [e async for e in a.run_turn("c", "what did I just say?", source="voice")]
    assert shown(evs) == followups.NOT_ALOUD


async def test_an_ordinary_sentence_is_still_repeated_by_voice(tmp_path):
    a = make_runtime(tmp_path, None).assistant
    a._ensure_conv("c", "t")
    a._save("c", "user", "the plumber was late", source="voice")
    evs = [e async for e in a.run_turn("c", "what did I just say?", source="voice")]
    assert shown(evs) == 'You said: "the plumber was late"'


async def test_the_other_one_asks_which(tmp_path):
    rt = make_runtime(tmp_path, None)
    evs = await collect(rt, "and the other one?")
    assert shown(evs) == followups.WHICH_ONE


async def test_the_other_one_goes_to_the_model_when_there_is_context(tmp_path):
    model = FakeModel(text_chunks("The deck."))
    rt = make_runtime(tmp_path, model)
    a = rt.assistant
    a._ensure_conv("c", "t")
    a._save("c", "user", "what is on my plate", source="text")
    a._save("c", "assistant", "Two things are due.", source="router")
    evs = await collect(rt, "and the other one?")
    assert model.requests and followups.WHICH_ONE not in shown(evs)


async def test_the_other_one_with_a_model_but_no_context_asks_which(tmp_path):
    model = FakeModel()
    evs = await collect(make_runtime(tmp_path, model), "and the other one?")
    assert shown(evs) == followups.WHICH_ONE and model.requests == []


class Mom:
    async def add_task(self, title, next_action, est, due):
        return {"id": 1}

    async def tasks(self, limit=20):
        return [{"id": 1, "title": "Prepare the board deck", "due_date": "2099-01-09"}]


async def test_the_evening_before_is_a_reminder_card_not_a_write(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    conn = rt.assistant.conn
    await collect(rt, "add a task prepare the board deck by 2099-01-09")
    assert conn.execute("SELECT COUNT(*) FROM actions WHERE status='succeeded'").fetchone()[0] == 1
    evs = await collect(rt, "remind me about it the evening before")
    assert [e for e in evs if e.type == "approval_required"]
    row = conn.execute("SELECT tool,args_json FROM actions WHERE status='proposed'").fetchone()
    assert row["tool"] == "momentum.add_reminder" and "2099-01-08T18:00" in row["args_json"]


async def test_with_no_task_to_point_at_nothing_is_proposed(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    evs = await collect(rt, "remind me about it the evening before")
    assert not [e for e in evs if e.type == "approval_required"]
