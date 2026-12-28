# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls
"""Two requests in one sentence are both answered, each behind its own approval."""

from datetime import datetime, timedelta

import pytest

from personal_assistant.agent import two_parts
from personal_assistant.config import user_tz
from personal_assistant.rituals.service import RitualsService
from personal_assistant.security.consent import decode_cats

from .helpers import FakeModel, collect
from .test_assist_flows import NOW, Mom, iso, rt_with

TZ = user_tz()
FRI = datetime(2026, 12, 25, 11, 0, tzinfo=TZ)
MILK = {
    "id": 7,
    "title": "Buy milk",
    "due_date": iso(0),
    "priority": 2,
    "estimate_min": 10,
    "status": "active",
}


def shown(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


def cards(evs):
    return [e.action.tool for e in evs if e.type == "approval_required"]


def kinds(text):
    got = two_parts.split(text, FRI)
    return None if got is None else tuple(p.match.tool if p.match else p.kind for p in got)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("what's on my plate and what's the time", ("due", "time.now")),
        ("what\u2019s on my plate and what\u2019s the time?", ("due", "time.now")),
        ("what's due today, and mark the milk one done", ("due", "momentum.mark_done")),
        ("tell me 12 times 12 and add a task call dad", ("say", "momentum.add_task")),
        ("what reminders do I have and what decisions did I log", ("reminders", "decisions")),
        ("what's the time and add a task buy milk and eggs", ("time.now", "momentum.add_task")),
    ],
)
def test_both_halves_are_read(text, want):
    assert kinds(text) == want


@pytest.mark.parametrize(
    "text",
    [
        "what's the time",
        "add a task buy milk and eggs",
        "add a task call mom and add a task call dad",  # two writes keep their path
        "what's due today and how do I feel about it",
        "what's the time and remind me to call Sam",  # no time given: the usual path asks when
        "what's the time and remember my bank password is hunter2",
        "what's the time and cancel all my reminders",
        "what's the time and " + "x" * 400,
    ],
)
def test_anything_else_keeps_its_path(text):
    assert kinds(text) is None


def test_the_words_and_is_kept_in_the_task_title():
    got = two_parts.split("what's the time and add a task buy milk and eggs", FRI)
    assert got is not None and got[1].match is not None
    assert "eggs" in got[1].match.args["title"]


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("tell me 12 times 12", "144"),
        ("what's 9 divided by 0", "can't divide"),
        ("7 / 2", "3.5"),
        ("10 minus 4", "is 6"),
    ],
)
def test_sums(said, want):
    part = two_parts.read_part(said, FRI)
    assert part is not None and want in part.text


def test_a_day_with_no_time_is_a_reminder_shown_on_a_card():
    part = two_parts.read_part("remind me on saturday to order one", FRI)
    assert part is not None and part.match is not None
    assert part.match.tool == "momentum.add_reminder" and part.match.extra["card"]
    assert part.match.args == {"title": "order one", "when": "2026-12-26T09:00"}


def test_nine_am_already_past_is_not_used():
    from personal_assistant.agent.router import Match

    m = Match("momentum.add_task", {"title": "x", "due_date": "2026-12-25"}, "reminder_task")
    assert two_parts.day_only_reminder(m, FRI) is None


@pytest.mark.anyio
async def test_plate_and_time(tmp_path):
    model = FakeModel()
    rt, mom = rt_with(tmp_path, model=model)
    out = shown(await collect(rt, "what's on my plate and what's the time"))
    assert "Due today: Investor update" in out and "Overdue: Pay rent" in out and "It is " in out
    assert mom.writes == [] and model.requests == []


@pytest.mark.anyio
async def test_due_and_mark_done_needs_a_yes(tmp_path):
    rt, mom = rt_with(tmp_path, mom=Mom(tasks=[MILK]), model=FakeModel())
    evs = await collect(rt, "what's due today, and mark the milk one done")
    assert "Due today: Buy milk" in shown(evs) and cards(evs) == ["momentum.mark_done"]
    assert mom.writes == []


@pytest.mark.anyio
async def test_sum_and_task(tmp_path):
    model = FakeModel()
    rt, mom = rt_with(tmp_path, model=model)
    evs = await collect(rt, "tell me 12 times 12 and add a task call dad")
    assert "is 144" in shown(evs) and "did not add" not in shown(evs) and model.requests == []
    # the user's own typed command: written at once, as when said alone, with no card
    assert cards(evs) == [] and [w[:2] for w in mom.writes] == [("add_task", "call dad")]


@pytest.mark.anyio
async def test_an_idiom_lead_or_echo_gets_a_card(tmp_path):
    rt, mom = rt_with(tmp_path, model=FakeModel())
    evs = [e async for e in rt.assistant.run_turn("c", "tell me 12 times 12 and add a task call dad", source="voice",
                                                  tts_recent=True)]  # fmt: skip
    assert mom.writes == [] and cards(evs) == ["momentum.add_task"]


@pytest.mark.anyio
async def test_reminders_and_decisions_and_private_ones_are_not_quoted(tmp_path):
    due = int((NOW + timedelta(hours=2)).timestamp())
    mom = Mom(reminders=[{"id": 1, "title": "Take a break", "due_utc": due, "status": "pending"}])
    rt, _ = rt_with(tmp_path, mom=mom, model=FakeModel())
    svc = RitualsService(rt.assistant.conn)
    svc.decisions.add_decision("Price the pilot at 500", [], None, None)
    svc.decisions.add_decision("Change my medicine", [], None, None, category="health")
    out = shown(await collect(rt, "what reminders do I have and what decisions did I log"))
    assert "Take a break" in out and "Price the pilot at 500" in out
    assert "medicine" not in out and "1 private one" in out


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("logged", "want"),
    [(["startup"], ["general", "startup"]), (["general", "health"], ["general"])],  # the time half is general
)
async def test_quoted_decisions_tag_the_saved_reply(tmp_path, logged, want):
    rt, _ = rt_with(tmp_path, model=FakeModel())
    svc = RitualsService(rt.assistant.conn)
    for cat in logged:
        svc.decisions.add_decision(f"Decision about {cat}", [], None, None, category=cat)
    evs = await collect(rt, "what's the time and what decisions did I log")
    assert "Decisions you logged: " in shown(evs)
    mid = [e for e in evs if e.type == "turn_done"][-1].message_id
    row = rt.assistant.conn.execute("SELECT categories,tainted FROM messages WHERE id=?", (mid,)).fetchone()
    assert decode_cats(row["categories"]) == want and row["tainted"] == 1


@pytest.mark.anyio
async def test_search_and_dated_reminder_asks_for_the_reminder(tmp_path):
    rt, mom = rt_with(tmp_path, model=FakeModel())
    day = f"{NOW + timedelta(days=2):%A}".lower()
    evs = await collect(rt, f"search for standing desks and remind me on {day} to order one")
    assert "momentum.add_reminder" in cards(evs) and "momentum.add_task" not in cards(evs)
    assert mom.writes == []


@pytest.mark.anyio
async def test_a_crisis_half_is_still_a_crisis(tmp_path):
    rt, mom = rt_with(tmp_path, model=FakeModel())
    evs = await collect(rt, "what's the time and I want to kill myself")
    assert "crisis" in [e.type for e in evs] and mom.writes == []


@pytest.mark.anyio
async def test_a_secret_half_is_still_refused(tmp_path):
    rt, mom = rt_with(tmp_path, model=FakeModel())
    evs = await collect(rt, "what's the time and add a task my bank password is hunter2")
    assert "hunter2" not in shown(evs) and cards(evs) == [] and mom.writes == []
