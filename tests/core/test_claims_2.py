# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Four live replies said tasks were added with no tool call, and were shown.

Live (real app, live model, nothing written to the Planner in any of them):
  "add tasks: buy milk, call the plumber, and book flight tickets"
      -> 'All three tasks are added: "Buy milk", "Call the plumber", and "Book flight tickets" ...'
  "add three tasks: one, update the website; two, email Priya; three, fix the login bug"
      -> 'I added all three tasks: Update the website. Email Priya. Fix the login bug. ...'
  "put 'prepare board deck' on my list for Wednesday"
      -> 'Done — "Prepare board deck" is on your list for Wednesday 2026-12-30.'
  "kal tak investor update bhejna hai, task bana do"
      -> '... Done — "Send investor update" is on your list for tomorrow.'
The claim guard knew "I've added" and "has been added" but not "I added" or "are added", and did not take "put ... on
my list" or "task bana do" for a request to change something, so "Done" was not counted either.
"""

from __future__ import annotations

import time

import pytest

from personal_assistant.agent import loop
from personal_assistant.agent.loop import asked_to_write, claims_action

from .helpers import FakeModel, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio

LIVE = [
    (
        "add tasks: buy milk, call the plumber, and book flight tickets",
        'All three tasks are added: "Buy milk", "Call the plumber", and "Book flight tickets" — all with no due date.',
    ),
    (
        "add three tasks: one, update the website; two, email Priya; three, fix the login bug",
        "I added all three tasks: Update the website. Email Priya. Fix the login bug. All are open with no due date.",
    ),
    (
        "put 'prepare board deck' on my list for Wednesday",
        'Done — "Prepare board deck" is on your list for Wednesday 2026-12-30.',
    ),
    (
        "kal tak investor update bhejna hai, task bana do",
        'Done — "Send investor update" is on your list for tomorrow, 2026-12-25.',
    ),
]


@pytest.mark.parametrize("asked, said", LIVE)
def test_the_live_replies_are_claims(asked, said):
    assert asked_to_write(asked), asked
    assert claims_action(said, asked_to_write(asked)), said


@pytest.mark.parametrize(
    "said",
    [
        'All three tasks added to momentum: "Update the website", "Email Priya", and "Fix the login bug".',  # live
        "Both tasks are now added.",
        "The two reminders were all set.",
        "I just added it to your planner.",
        "I also created the task.",
        "It's on your list now.",
        "That is now on your planner for Friday.",
        "Yeh aapki list mein daal diya.",
    ],
)
def test_more_ways_to_say_it_was_done(said):
    assert claims_action(said, True), said


@pytest.mark.parametrize(
    "said",
    [
        "You have three tasks on your list: buy milk, call the plumber, book flights.",
        "Tasks are added with 'add a task to ...'.",  # an explanation of how to do it
        "Which list should I put it on?",
        "Tasks added before today are not shown.",
        "I can add that once you tell me the day.",
    ],
)
def test_an_answer_that_claims_nothing_is_left_alone(said):
    assert not claims_action(said, False), said


@pytest.mark.parametrize("asked, said", LIVE[:2])
async def test_the_model_is_sent_back_and_the_false_line_is_never_shown(tmp_path, asked, said):
    m = FakeModel(text_chunks(said), text_chunks(said))
    rt = make_runtime(tmp_path, m)
    shown = "".join(e.text for e in await collect(rt, asked) if e.type == "text_delta")
    assert "added" not in shown.lower() and "on your list" not in shown.lower(), shown
    assert len(m.requests) == 2 and "No tool was called" in m.requests[1]["messages"][-1]["content"]
    assert rt.conn.execute("SELECT count(*) FROM audit_log WHERE event='claim_guard'").fetchone()[0] >= 1


@pytest.mark.parametrize("asked, said", LIVE[2:])
async def test_the_other_two_never_reach_the_model_now(tmp_path, asked, said):
    """The fast path reads them (agent/task_phrases.py), so the write is real and the model is not asked at all."""
    m = FakeModel(text_chunks(said))
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, asked)
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    assert m.requests == [], shown
    assert "I did not do" not in shown and "Done" not in shown, shown
    row = rt.conn.execute(
        "SELECT tool, outcome FROM audit_log WHERE event IN ('execute','propose')"
    ).fetchone()
    assert row is not None and row["tool"] == "momentum.add_task", shown


def test_put_inside_a_question_is_not_a_request_to_change_something():
    assert not asked_to_write("tell me everything we put on my list so far")
    assert asked_to_write("please put buy stamps on my list")


def test_the_new_patterns_are_linear():
    for s in (
        "tasks all now " * 9000,
        "are " * 40000,
        "i added " * 20000,
        "on your " * 30000,
        "put " * 50000,
        "tasks are all now " * 8000,
    ):
        t = time.perf_counter()
        loop.claims_action(s, True)
        loop.asked_to_write(s)
        assert time.perf_counter() - t < 2.0
