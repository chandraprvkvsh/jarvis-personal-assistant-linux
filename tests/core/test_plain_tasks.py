# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Things to do and things done, said as plain statements.

"also I need to buy curd and tomatoes and call the gas agency" added nothing (the model claimed it had, and was
corrected); "I paid the electricity bill" was taken as a spending log and the task stayed open. Now the first is
proposed as tasks and the second offers to close the one open task it is about: cards only, nothing written.
"""

from __future__ import annotations

from datetime import date

import pytest

from personal_assistant.agent import plain_tasks, router

pytestmark = pytest.mark.anyio
TODAY = date(2026, 12, 24)


class Env:
    def __init__(self, titles):
        rows = [{"id": i, "title": t, "status": "open"} for i, t in enumerate(titles, 1)]

        class Mom:
            async def tasks(self_inner, limit=50):
                return [dict(r) for r in rows]

        self.momentum = Mom()


def titles(text):
    got = plain_tasks.todo_items(text, TODAY)
    return None if got is None else [(m.tool, m.args.get("title"), m.args.get("due_date")) for m in got]


TODO = [
    ("also I need to buy curd and tomatoes and call the gas agency",
     [("momentum.add_task", "buy curd and tomatoes", None), ("momentum.add_task", "call the gas agency", None)]),
    ("I need to buy curd and call the gas agency",
     [("momentum.add_task", "buy curd", None), ("momentum.add_task", "call the gas agency", None)]),
    ("I have to pay the rent tomorrow", [("momentum.add_task", "pay the rent", "2026-12-25")]),
    ("oh, I've got to renew the life certificate", [("momentum.add_task", "renew the life certificate", None)]),
    ("I should book the gas cylinder, pay the school fees and pick up the laundry",
     [("momentum.add_task", "book the gas cylinder", None), ("momentum.add_task", "pay the school fees", None),
      ("momentum.add_task", "pick up the laundry", None)]),
    ("need to print the admit card", [("momentum.add_task", "print the admit card", None)]),
]  # fmt: skip


@pytest.mark.parametrize(("text", "want"), TODO)
def test_a_plain_statement_of_errands_names_its_tasks(text, want):
    assert titles(text) == want


def test_an_errand_with_a_clock_time_is_a_timed_reminder():
    got = plain_tasks.todo_items("I need to call the bank at 4 pm tomorrow", TODAY)
    assert got is not None and got[0].tool == "momentum.add_reminder"
    assert got[0].args["when"] == "2026-12-25T16:00" and "bank" in got[0].args["title"]


@pytest.mark.parametrize(
    "text",
    [
        "I need to talk to someone",  # a feeling, not an errand
        "I need to sleep",
        "I need to lose 5 kg before the wedding",
        "I need to stop taking my BP tablets",  # medicine: the health path
        "I need to buy paracetamol and take two tablets",
        "I need to call my doctor about the chest pain",
        "I need to call mom, I feel so alone",
        "do I need to pay the rent today?",  # a question
        "I need to buy curd but I have no money",  # a condition: the model reads it
        "I need to know what is due this week",
        "I need to think about the offer",
        "I want to start taking tuition classes from home",
        "I need to buy curd and feel better",
        "what do I need to buy",
        "add a task to buy curd",  # a command: the router's own rule
        "remind me to call the gas agency",
        "I need to end it all",
        "dard ki goli din me do baar leni h, list me jod do",
    ],
)
def test_anything_else_is_left_alone(text):
    assert plain_tasks.todo_items(text, TODAY) is None


OPEN = ["pay the electricity bill", "nappies and baby wipes", "renew the life certificate",
        "subah sabzi mandi jaana hai", "call the gas agency", "Finish the investor deck"]  # fmt: skip
DONE = [
    ("I paid the electricity bill", "pay the electricity bill"),
    ("got the nappies", "nappies and baby wipes"),
    ("the life certificate is renewed", "renew the life certificate"),
    ("sabzi mandi ho aayi", "subah sabzi mandi jaana hai"),
    ("ok, I've called the gas agency", "call the gas agency"),
    ("electricity bill bhar diya", "pay the electricity bill"),
    ("I just paid the electricity bill", "pay the electricity bill"),
]


@pytest.mark.parametrize(("text", "title"), DONE)
async def test_a_plain_done_statement_offers_to_close_the_one_task_it_is_about(text, title):
    res = await plain_tasks.done_statement(text, Env(OPEN))
    assert isinstance(res, router.Match), text
    assert res.tool == "momentum.mark_done" and res.extra["title"] == title and res.extra["card"] is True
    assert res.args == {"task_id": OPEN.index(title) + 1}


@pytest.mark.parametrize(
    "text",
    [
        "I paid 500 for groceries",  # an amount: a spending log, as before
        "I have not paid the electricity bill",
        "I haven't paid the electricity bill yet",
        "did I pay the electricity bill?",
        "I paid half of the electricity bill",
        "I paid the electricity bill but they charged a late fee",
        "I paid the water bill",  # no such task
        "I paid the bill",  # names nothing
        "got a headache",
        "I called my mother",
        "the meeting is done",
        "I need to pay the electricity bill",
        "electricity bill nahi bhara",
        "I took the tablet",
    ],
)
async def test_a_done_statement_about_nothing_on_the_list_is_left_alone(text):
    assert await plain_tasks.done_statement(text, Env(OPEN)) is None


async def test_two_tasks_about_the_same_thing_get_one_question_and_no_card():
    res = await plain_tasks.done_statement(
        "I paid the electricity bill",
        Env(["pay the electricity bill", "pay the electricity bill for the shop"]),
    )
    assert isinstance(res, router.Reply) and res.text.count("?") == 1 and "Nothing was changed" in res.text


async def test_a_planner_that_is_down_changes_nothing():
    class Down:
        class momentum:  # noqa: N801
            @staticmethod
            async def tasks(limit=50):
                raise ConnectionError("down")

    assert await plain_tasks.done_statement("I paid the electricity bill", Down()) is None


def test_the_offer_is_worded_as_an_offer_never_as_done():
    from personal_assistant.contracts.tools import ToolResult

    m = router.Match(
        "momentum.mark_done", {"task_id": 1}, "mark_done_offer", extra={"title": "pay the electricity bill"}
    )
    said = router.render(m, ToolResult(ok=True, summary="Awaiting your approval: Mark task 1 done"), True)
    assert "pay the electricity bill" in said and "?" in said and "Nothing is changed yet" in said
    assert "marked" not in said.lower()
