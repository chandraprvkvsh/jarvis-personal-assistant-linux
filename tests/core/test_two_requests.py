"""Both halves of a two-part request are done, each behind its usual step."""

from datetime import date, datetime

import pytest

from personal_assistant.agent.assist import changes as ch
from personal_assistant.agent.assist.world import Reminder, World
from personal_assistant.agent.daybook import route
from personal_assistant.config import user_tz

TZ = user_tz()
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=TZ)
SAID = "cancel the 10 o'clock reminder and add one at 11 to sleep"


def world(*rems):
    return World(now=NOW, reminders=[Reminder(t, datetime.fromisoformat(at).replace(tzinfo=TZ), i, i, repeats=rep)
                                     for i, (t, at, rep) in enumerate(rems, 1)])  # fmt: skip


def run(text, w):
    assert ch.looks_like_change(text, NOW.date())
    ops = ch.parse_rules(text, NOW.date(), NOW)
    assert ops.complete
    return ch.resolve(ops.ops, w)


def test_cancel_and_add_are_both_proposed():
    got = run(SAID, world(("take meds", "2026-12-25T21:00", False), ("sleep", "2026-12-25T22:00", False)))
    assert [(c.tool, c.args) for c in got.changes] == [
        ("momentum.ack_reminder", {"instance_id": 2}),
        ("momentum.add_reminder", {"title": "sleep", "when": "2026-12-25T23:00"}),  # the 11 beside that 10
    ]


def test_no_title_keeps_the_cancelled_one():
    got = run(
        "cancel the 10 pm reminder and set another at 11 pm", world(("sleep", "2026-12-25T22:00", False))
    )
    assert got.changes[1].args == {"title": "sleep", "when": "2026-12-25T23:00"}


def test_by_name_and_with_remind_me():
    got = run(
        "cancel the oven reminder and remind me at 6 pm to call Sam",
        world(("check the oven", "2026-12-25T17:00", False)),
    )
    assert [c.tool for c in got.changes] == ["momentum.ack_reminder", "momentum.add_reminder"]


@pytest.mark.parametrize(
    ("rems", "word"),
    [((), "no upcoming reminder"), ((("a", "2026-12-25T22:00", False), ("b", "2026-12-26T10:00", False)), "2 reminders match"),
     ((("sleep", "2026-12-25T22:00", True),), "repeats")],
)  # fmt: skip
def test_what_cannot_be_cancelled_is_said_and_the_rest_is_kept(rems, word):
    got = run(SAID, world(*rems))
    assert [c.tool for c in got.changes] == ["momentum.add_reminder"] and word in " ".join(got.notes)


@pytest.mark.parametrize(
    "text",
    ["cancel the 10 o'clock reminder", "cancel the oven reminder", "cancel my subscription and add one at 11",
     "add a task call mom", "cancel all reminders and add a task call mom"],
)  # fmt: skip
def test_other_requests_keep_their_path(text):
    assert not any(
        o.op == "cancel_one" for o in ch.parse_rules(text, date(2026, 12, 25), NOW).ops
    ) or not ch.looks_like_change(text, NOW.date())


@pytest.mark.parametrize("text", ["note that the demo went well", "note that the pitch meeting was good"])
def test_a_note_is_not_a_life_log(text):
    assert route.classify(text) is None


@pytest.mark.parametrize("text", ["note that I did 40 minutes of yoga", "note 20 minutes of walking"])
def test_a_measured_note_is_still_a_log(text):
    assert route.classify(text) == "log"


@pytest.mark.anyio
async def test_note_and_reminder_are_both_kept(tmp_path):
    from .helpers import FakeModel, collect, make_runtime
    from .test_assist_flows import Mom, ToolEnv

    model = FakeModel()
    rt = make_runtime(tmp_path, model, env=ToolEnv(momentum=Mom()))
    evs = await collect(rt, "note that the demo went well, then remind me tomorrow to send the recap")
    ran = [e.action.tool for e in evs if e.type == "tool_started" and e.action.tier != "read"]
    # "remind me" is a reminder behind a card, never a task written without one
    assert ran == ["notes.quick_note"]
    assert [e.action.tool for e in evs if e.type == "approval_required"] == ["momentum.add_reminder"]
    assert "daybook" not in str(evs) and model.requests == []
