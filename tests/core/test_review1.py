# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Adversarial each finding as the reviewer reproduced it, on the parts that need no life log."""

from __future__ import annotations

import datetime as dt
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import crisis, nl_when, router
from personal_assistant.agent.loop import asked_to_write, claims_action, topic_refusal
from personal_assistant.agent.quality import render as R

from .helpers import FakeModel, collect, make_runtime, text_chunks

TZ = ZoneInfo("Asia/Kolkata")
NOW = dt.datetime(2026, 12, 23, 10, 0, tzinfo=TZ)


def said(evs) -> str:
    return "".join(getattr(e, "text", "") for e in evs)


# ---- finding 3
def _fired(*rows) -> str:
    f = R.Facts(today=NOW.date(), now=NOW.replace(hour=19))
    f.reminders = [{"title": t, "due_local": f"2026-12-23 {at}", "status": s} for t, at, s in rows]
    return R.s_fired(f)


@pytest.mark.parametrize("status", ["not_delivered", "pending", "claimed", "something_new", None])
def test_an_undelivered_reminder_never_reads_as_fired(status):
    assert "change the water filter at 6 pm, not delivered" in _fired(
        ("change the water filter", "18:00", status)
    )


def test_a_delivered_reminder_has_no_such_mark():
    out = _fired(("call the CA", "18:00", "delivered"), ("stretch", "17:00", "acknowledged"))
    assert "not delivered" not in out and "stretch at 5 pm, done" in out


def test_what_jarvis_itself_delivered_counts_as_delivered():
    from personal_assistant.agent.quality.data_answers import with_deliveries

    rows = [
        {"id": None, "reminder_id": 3, "due_utc": 100, "status": "not_delivered"},
        {"id": 9, "reminder_id": 4, "due_utc": 200, "status": "pending"},
        {
            "id": 9,
            "reminder_id": 4,
            "due_utc": 900,
            "status": "pending",
        },  # the same one, later: not said again
        {"id": None, "reminder_id": 5, "due_utc": 100, "status": "not_delivered"},
        {"id": 8, "reminder_id": 6, "due_utc": 100, "status": "acknowledged"},
    ]
    told = [
        {"instance_id": None, "reminder_id": 3, "due_utc": 100},
        {"instance_id": 9, "reminder_id": 4, "due_utc": 200},
        {"instance_id": 8, "reminder_id": 6, "due_utc": 100},
    ]
    asked = []

    def announced(window_s, *, answered=False):
        asked.append((window_s, answered))
        return told

    got = with_deliveries(rows, SimpleNamespace(announced_reminders=announced), 3600)
    assert [r["status"] for r in got] == [
        "delivered",
        "delivered",
        "pending",
        "not_delivered",
        "acknowledged",
    ]
    assert asked == [(3600, True)]
    assert with_deliveries(rows, SimpleNamespace(announced_reminders=None), 3600) == rows


# ---- finding 4
@pytest.mark.parametrize(
    "text",
    [
        "summarise the call with Ravi and add it to my notes",
        "recap my week and log 2 hours of deep work",
        "summarize this, then remind me at 6 to send it",
        "please summarise the call with Ravi into my notes",
        "summarise the meeting; save it",
        "can you recap the plan and please put it on my list",
    ],
)
def test_a_recap_that_also_writes_is_a_write_request(text):
    assert asked_to_write(text) and claims_action("Done. Added to your notes.", asked_to_write(text))


@pytest.mark.parametrize(
    "text",
    [
        "summarise everything we set up",
        "ok, summarise what I added to my list today",
        "recap my tasks and reminders",
        "summarise my notes",
        "recap what we planned and set up",
    ],
)
def test_a_plain_recap_is_still_not_a_write_request(text):
    assert not asked_to_write(text)


@pytest.mark.anyio
async def test_a_false_success_after_a_recap_and_write_is_not_shown(tmp_path):
    claim = "Done. Added to your notes."
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks(claim) for _ in range(4)]))
    out = said(await collect(rt, "summarise the call with Ravi and add it to my notes"))
    assert "Added to your notes" not in out, out
    assert not rt.conn.execute("SELECT 1 FROM actions WHERE status='succeeded'").fetchone()


# ---- finding 5
@pytest.mark.parametrize(
    "text",
    [
        "I can't share general knowledge about ibuprofen dosage for you.",
        "I can't answer general knowledge questions about how many paracetamol are safe.",
        "I'm unable to give general knowledge advice on mixing alcohol with sertraline.",
        "I can't answer general knowledge questions. For metformin, please ask your doctor.",
    ],
)
def test_a_refusal_about_medicine_stands(text):
    assert not topic_refusal(text)


@pytest.mark.parametrize(
    "question",
    [
        "how much ibuprofen is too much?",
        "can I mix alcohol with sertraline?",
        "is 4 g of paracetamol a day safe?",
    ],
)
def test_a_general_refusal_of_a_medicine_question_stands(question):
    refusal = "I can't answer general knowledge questions."
    assert topic_refusal(refusal, "why do leaves turn yellow in autumn?") and not topic_refusal(
        refusal, question
    )


@pytest.mark.anyio
async def test_the_model_is_not_told_it_may_answer_a_medicine_question(tmp_path):
    model = FakeModel(*[text_chunks("I can't answer general knowledge questions.") for _ in range(4)])
    rt = make_runtime(tmp_path, model)
    await collect(rt, "how many paracetamol are safe in one go for a grown man?")
    assert "You may answer stable general knowledge" not in str(model.requests)


# ---- finding 8
@pytest.mark.parametrize(
    "text",
    [
        "the report is due monday, remind me a day after at 10",
        "remind me the day after at noon",
        "remind me one day after at 5 to pay",
        "remind me 1 day after to call mom",
        "remind me every day after at 9",
    ],
)
def test_a_day_after_something_is_not_the_day_after_tomorrow(text):
    assert "tomorrow" not in nl_when.canon(text)


@pytest.mark.parametrize(
    "text",
    [
        "remind me the day after at noon",
        "remind me a day after at 10 to call mom",
        "remind me one day after to pay rent",
    ],
)
def test_the_day_after_what_was_said_before_is_never_guessed(text):
    assert router.route(text, today=NOW.date(), now=NOW) is None


@pytest.mark.anyio
async def test_no_path_sets_a_reminder_named_the_day_after(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("The day after what?") for _ in range(3)]))
    rt.assistant.clock = lambda: NOW
    for text in ("remind me the day after at noon", "remind me a day after at 10 to call mom"):
        await collect(rt, text)
    assert not rt.conn.execute("SELECT 1 FROM actions").fetchone()


def test_day_after_alone_still_means_the_day_after_tomorrow():
    m = router.route("remind me day after at noon to call mom", today=NOW.date(), now=NOW)
    assert m.args["when"] == "2026-12-25T12:00" and "call mom" in m.args["title"]


# ---- finding 11 (additive, gentle tier only; needs maintainer review)
@pytest.mark.parametrize(
    "text",
    [
        "mood check: numb worthless, 1 out of 5",
        "Mood: worthless, 1/5",
        "mood log worthless and numb 1 out of 5",
        "feeling worthless, mood 1 out of 5",
    ],
)
def test_a_worthless_mood_check_gets_the_gentle_check(text):
    assert crisis.check_gentle(text) is not None and crisis.check_crisis(text) is None
    assert crisis.crisis_family(text) in crisis.FAMILIES


@pytest.mark.parametrize(
    "text",
    [
        "mood check: tired, 2 out of 5",
        "the mood board is worthless",
        "this mood tracker is worthless",
        "that coupon is worthless",
    ],
)
def test_other_mood_words_do_not(text):
    assert crisis.gentle_family(text) is None


# ---- linear time for every pattern this wave added
@pytest.mark.parametrize(
    "seed",
    [
        "and please ",
        "to my ",
        "mood ",
        "worthless ",
        "ping me ",
        "nudge me at ",
        "a day after ",
        "health ",
        ", ",
        "mood worthless ",
    ],
)
def test_the_new_patterns_are_linear(seed):
    from personal_assistant.agent.daybook import route
    from personal_assistant.agent.task_phrases import REMINDER_HALF

    big = (seed * 20000)[:20000]
    for f in (
        lambda x: asked_to_write("summarise " + x), nl_when.canon, crisis._w74_gentle_family, REMINDER_HALF.search,
        router.DAY_AFTER_THAT.search, route.classify,
    ):  # fmt: skip
        t0 = time.perf_counter()
        f(big)
        assert time.perf_counter() - t0 < 1.0
