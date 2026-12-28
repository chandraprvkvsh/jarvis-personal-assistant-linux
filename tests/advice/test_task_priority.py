# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Changing a task's priority.

Seen live: "make the pitch deck high priority" took 49 s and the reply was the model thinking aloud ("Actually, let me
think ... (an edit - not possible)"); nothing changed, because no tool could edit a priority.

Now rules read the request, the task is found in the user's own list, one approval (on the screen: it is not on the
spoken-yes list) writes the priority through the Planner's direct route, and the reply names the task.
"""

from __future__ import annotations

import json

import pytest

from personal_assistant import rituals
from personal_assistant.agent import router, task_edit_nl

from .advice_helpers import NOW, Model, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio

CASES = [
    ("make the pitch deck high priority", "pitch deck", 1),
    ("make the pitch deck a high priority", "pitch deck", 1),
    ("set the investor update to low priority", "investor update", 3),
    ("mark the login bug as urgent", "login bug", 1),
    ("mark fix the login bug as important", "fix the login bug", 1),
    ("set the priority of the Q4 budget review to high", "Q4 budget review", 1),
    ("change the priority of call the landlord to low", "call the landlord", 3),
    ("raise the priority of the hiring plan", "hiring plan", 1),
    ("lower the priority of clean the garage", "clean the garage", 3),
    ("prioritise the pitch deck", "pitch deck", 1),
    ("prioritize the GST filing task", "GST filing", 1),
    ("deprioritize the garage cleanup", "garage cleanup", 3),
    ("make the vendor call normal priority", "vendor call", 2),
    ("pitch deck ko high priority kar do", "pitch deck", 1),
    ("GST filing ki priority high kar do", "GST filing", 1),
    ("bump the AWS bill to top priority", "AWS bill", 1),
    ("set priority of pitch deck to 1", "pitch deck", 1),
    ("set the priority of the pitch deck to p3", "pitch deck", 3),
    ("change priority for GST filing to 2", "GST filing", 2),
]


@pytest.mark.parametrize(("text", "query", "priority"), CASES)
def test_priority_requests_are_read_by_rules(text, query, priority):
    m = router.route(text, today=NOW.date(), now=NOW)
    assert isinstance(m, router.Match), m
    assert m.tool == "momentum.set_task_priority" and m.args == {"priority": priority}
    assert m.lookup == "task" and m.query == query


@pytest.mark.parametrize(
    "text",
    [
        "make it high priority",  # "it" is in the conversation: the planner reads it there
        "set the volume to low",
        "what is my top priority",
        "add a high priority task to call the bank",
        "mark the invoice task done",
        "make a high priority list",
        "is the pitch deck high priority?",
        "prioritise",
        "mark all tasks as urgent",  # one task at a time: a bulk edit is not guessed
        "make every task high priority",
    ],
)
def test_other_sentences_are_left_alone(text):
    assert task_edit_nl.match(text) is None


def _rt(tmp_path, tasks):
    rt, model = make_adv_rt(tmp_path, model=Model())
    rituals.bind_runtime(rt)
    mom = rt.env.momentum
    mom.tasks_ = tasks
    mom.priority_calls = []

    async def tasks_fn(limit=20):
        return [dict(t) for t in tasks]

    async def set_task_priority(task_id, priority):
        mom.priority_calls.append((task_id, priority))
        title = next(t["title"] for t in tasks if t["id"] == task_id)
        return {"task_id": task_id, "title": title, "priority": priority, "was": 2}

    mom.tasks = tasks_fn
    mom.set_task_priority = set_task_priority
    return rt


def acts(rt):
    return [
        {**dict(r), "args": json.loads(r["args_json"])}
        for r in rt.conn.execute(
            "SELECT id, tool, status, args_json FROM actions ORDER BY created_utc, rowid"
        )
    ]


TASKS = [
    {"id": 3, "title": "finish the pitch deck", "status": "active", "due_date": None},
    {"id": 4, "title": "call the landlord", "status": "active", "due_date": None},
    {"id": 5, "title": "call the vendor about the invoice", "status": "active", "due_date": None},
]


async def test_one_approval_changes_the_priority_and_the_reply_names_the_task(tmp_path):
    rt = _rt(tmp_path, TASKS)
    out = reply(await say(rt, "make the pitch deck high priority"))
    assert out == (
        "I need your approval for that: Set the priority of finish the pitch deck to high. Approve it on the screen."
    )
    (a,) = acts(rt)
    assert a["tool"] == "momentum.set_task_priority" and a["status"] == "proposed"
    assert a["args"] == {"task_id": 3, "priority": 1}
    assert rt.env.momentum.priority_calls == []  # nothing runs before the approval
    res = await rt.services.approvals.approve(a["id"])
    assert rt.env.momentum.priority_calls == [(3, 1)]
    assert "finish the pitch deck" in res.result.summary and "high" in res.result.summary


async def test_a_plain_yes_does_not_approve_a_priority_change(tmp_path):
    rt = _rt(tmp_path, TASKS)
    await say(rt, "make the pitch deck high priority")
    await say(rt, "yes")
    assert rt.env.momentum.priority_calls == []
    assert acts(rt)[0]["status"] == "proposed"


async def test_an_unknown_task_is_said_plainly_and_nothing_is_queued(tmp_path):
    rt = _rt(tmp_path, TASKS)
    out = reply(await say(rt, "make the unicorn launch high priority"))
    assert "no active task" in out and acts(rt) == []


async def test_an_ambiguous_task_asks_which_one(tmp_path):
    rt = _rt(tmp_path, TASKS)
    out = reply(await say(rt, "mark the call as urgent"))
    assert out.startswith("Which one:") and acts(rt) == []


def test_the_priority_tool_is_never_offered_to_the_model():
    from personal_assistant.tools.definitions import build_registry

    reg = build_registry()
    tool = reg.get("momentum.set_task_priority")
    assert tool is not None and tool.spec.model_callable is False
    for platform in ("linux", "darwin"):
        assert "momentum.set_task_priority" not in {t.spec.name for t in reg.model_tools(platform)}
