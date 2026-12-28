# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "delete the previous tasks" must delete them after one approval and say "Deleted 10 tasks. Say undo to
restore.", not read out every task. The names are on the card, and said when asked for."""

from __future__ import annotations

import pytest

from personal_assistant.agent import router
from personal_assistant.agent.policy import VoiceClass, voice_class
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.tools.definitions import build_registry
from personal_assistant.voice.speak.short import brief_lists

from .test_assist_flows import Mom, approvals, iso, rt_with, say, text

pytestmark = pytest.mark.anyio


class Planner(Mom):
    def __init__(self, late=10, open_=2, **kw):
        rows = [
            {
                "id": i,
                "title": f"Old thing {i}",
                "due_date": iso(-2),
                "priority": 2,
                "estimate_min": 30,
                "status": "active",
            }
            for i in range(1, late + 1)
        ] + [
            {
                "id": 100 + i,
                "title": f"New {w}",
                "due_date": iso(3),
                "priority": 2,
                "estimate_min": 30,
                "status": "active",
            }
            for i, w in zip(range(open_), ("printer paper", "pitch deck"), strict=False)
        ]
        super().__init__(tasks=rows, **kw)
        self.gone = {}

    async def drop_tasks(self, tasks):
        self.writes.append(("drop", [i for i, _ in tasks]))
        for i, _t in tasks:
            self.gone[i] = next(t for t in self._tasks if t["id"] == i)
        self._tasks = [t for t in self._tasks if t["id"] not in self.gone]
        return {"task_ids": [i for i, _ in tasks]}

    async def restore_tasks(self, ids):
        self.writes.append(("restore", list(ids)))
        self._tasks += [self.gone.pop(i) for i in ids if i in self.gone]
        return {"restored": len(ids), "left": 0}


async def approve(rt, evs):
    [card] = approvals(evs)
    return card, await rt.assistant.env.approvals.approve(card.id, via="ui")


@pytest.mark.parametrize(
    "said",
    ["delete the previous tasks", "Delete all my old tasks.", "clear my overdue tasks", "purane tasks delete kar do",
     "please remove the past tasks", "delete all tasks that are overdue"],
)  # fmt: skip
async def test_previous_tasks_one_card_short_answer_undo(tmp_path, said):
    rt, mom = rt_with(tmp_path, Planner())
    evs = await say(rt, said)
    out = text(evs)
    assert "10 open tasks whose date has passed" in out and "Old thing" not in out
    assert mom.writes == []  # nothing before the approval
    card, rec = await approve(rt, evs)
    assert card.args["titles"] == [f"Old thing {i}" for i in range(1, 11)]  # the card shows every one
    assert "Old thing 1" in card.preview
    assert rec.result.summary == "Deleted 10 tasks. Say undo to restore."
    assert mom.writes == [("drop", list(range(1, 11)))]
    names = text(await say(rt, "which ones?"))
    assert all(f"Old thing {i}" in names for i in range(1, 11))
    assert text(await say(rt, "undo")) == "Restored 10 tasks."
    assert mom.writes[-1] == ("restore", list(range(1, 11)))
    assert "nothing recent" in text(await say(rt, "undo"))


async def test_undo_works_when_the_card_was_made_in_another_chat(tmp_path):
    """ "Deleted 2 tasks. Say undo to restore.", then "undo" got "There is nothing recent to undo"."""
    rt, mom = rt_with(tmp_path, Planner())
    evs = await say(rt, "delete the previous tasks")
    await approve(rt, evs)
    rt.conn.execute("UPDATE actions SET conversation_id='older-chat'")
    assert "Old thing 3" in text(await say(rt, "which ones?"))
    assert text(await say(rt, "undo")) == "Restored 10 tasks."
    assert mom.writes[-1] == ("restore", list(range(1, 11)))
    assert "nothing recent" in text(await say(rt, "undo"))


async def test_a_typed_yes_does_not_delete(tmp_path):
    rt, mom = rt_with(tmp_path, Planner())
    evs = await say(rt, "delete all my tasks")
    assert "all 12 open tasks" in text(evs)
    await say(rt, "yes")
    assert mom.writes == []


async def test_one_named_task(tmp_path):
    rt, mom = rt_with(tmp_path, Planner())
    evs = await say(rt, "delete the printer paper task")
    assert "'New printer paper'" in text(evs)
    _card, rec = await approve(rt, evs)
    assert mom.writes == [("drop", [100])] and rec.result.summary == "Deleted 1 task. Say undo to restore."


@pytest.mark.parametrize(
    ("said", "planner", "want"),
    [
        ("delete the previous tasks", Planner(late=0), "No open task is past its date"),
        ("delete all my tasks", Planner(late=0, open_=0), "no open tasks"),
        ("delete the unicorn task", Planner(late=0), "found no open task"),
    ],
)
async def test_nothing_to_delete_is_said(tmp_path, said, planner, want):
    rt, _mom = rt_with(tmp_path, planner)
    evs = await say(rt, said)
    assert want in text(evs) and not approvals(evs)


@pytest.mark.parametrize(
    "said",
    ["delete the last task", "delete that task", "delete all my data", "delete the task list app", "how do I delete old tasks?",
     "remove the call mom reminder", "delete the task reminder", "clear my schedule", "drop the old pricing", "add a task to delete old tasks"],
)  # fmt: skip
def test_other_sentences_are_not_a_task_delete(said):
    found = router.route(said)
    assert getattr(found, "tool", None) != "momentum.drop_tasks"


def test_the_tool_needs_a_click_and_the_model_cannot_call_it():
    spec = build_registry().get("momentum.drop_tasks").spec
    assert spec.tier is RiskTier.CONFIRM and not spec.model_callable
    for origin in ("router", "assist", "planner", None):
        assert voice_class(spec, origin=origin, router_matched=True) is VoiceClass.PHYSICAL


async def test_a_large_batch_is_counted_and_listed_on_request(tmp_path):
    rt, mom = rt_with(tmp_path, Planner(late=0, open_=2))
    mom._tasks = [{**mom._tasks[0], "id": i, "title": f"Item {i}", "due_date": iso(0)} for i in range(1, 7)]
    evs = await say(rt, "move everything due today to tomorrow")
    assert all(f"Item {i}" in text(evs) for i in range(1, 7))  # the read-back before the yes names each one
    out = text(await say(rt, "yes"))
    assert "6 changes made" in out and "Item 2" not in out and "undo" in out
    assert all(f"Item {i}" in text(evs) for i in range(1, 7))
    assert "Item 5" in text(await say(rt, "which ones"))


def test_spoken_lists_name_three_and_count_the_rest():
    long = "8 open tasks: a one; b two; c three; d four; e five; f six; g seven; h eight. Next step: start a one now."
    assert brief_lists(long) == "8 open tasks: a one; b two; c three; and 5 more. Next step: start a one now."
    for same in (
        "Due today: a; b; c; d.",
        "I need your approval for that: a; b; c; d; e; f.",
        "Move a; b; c; d; e; f. Say yes to do it.",
        "Shall I move a; b; c; d; e; f?",
    ):
        assert brief_lists(same) == same


# ---- the adapter, against a Planner that answers like the real routes (planner/tests/web/test_web_task_drop.py)
async def test_the_adapter_deletes_and_restores_and_checks_the_titles(tmp_path, monkeypatch):
    import sqlite3

    import httpx

    from personal_assistant.adapters.base import SourceUnavailable

    from .test_momentum_reminder_d2 import Planner as Routes
    from .test_momentum_reminder_d2 import make

    monkeypatch.setenv("HOME", str(tmp_path))

    class Drops(Routes):
        def __call__(self, req):
            if req.method == "POST" and req.url.path in ("/tasks/drop", "/tasks/restore"):
                ids = req.content.decode().split("ids=")[1].split("&")[0].replace("%2C", ",")
                drop = req.url.path.endswith("drop")
                c = sqlite3.connect(self.db, isolation_level=None)
                c.execute(
                    f"UPDATE tasks SET status=? WHERE id IN ({ids})", ("dropped" if drop else "active",)
                )
                return httpx.Response(
                    303, headers={"location": "/", "x-task-dropped" if drop else "x-task-restored": "2"}
                )
            return super().__call__(req)

    a, _app, db = make(tmp_path)
    c = sqlite3.connect(db, isolation_level=None)
    ids = [
        c.execute(
            "INSERT INTO tasks(title,next_action,created_utc,updated_utc) VALUES(?,'x',0,0)", (t,)
        ).lastrowid
        for t in ("one", "two")
    ]
    with pytest.raises(SourceUnavailable, match="too old"):
        await a.drop_tasks([(ids[0], "one")])
    a.transport = httpx.MockTransport(Drops(db))
    with pytest.raises(SourceUnavailable, match="changed since"):
        await a.drop_tasks([(ids[0], "another name")])
    assert await a.drop_tasks([(ids[0], "one"), (ids[1], "two")]) == {"task_ids": ids}
    assert await a.restore_tasks(ids) == {"restored": 2, "left": 0}
