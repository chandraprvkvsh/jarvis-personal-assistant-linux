"""Catalogue FUP-03, 06, 11, 12. Synthetic data only."""

from datetime import date
from uuid import uuid4

import pytest

from personal_assistant.agent import followups
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.security.consent import decode_cats
from personal_assistant.security.credentials import holds_secret
from personal_assistant.tools.base import ToolEnv

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio


def shown(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


def cards(evs):
    return [e.action for e in evs if e.type == "approval_required"]


class Mom:
    def __init__(self):
        self.rows = [{"id": 1, "title": "Prepare the board deck", "due_date": "2099-01-09"}]
        self.moved = []

    async def add_task(self, title, next_action, est, due):
        return {"id": 1}

    async def tasks(self, limit=20):
        return self.rows

    async def set_task_date(self, task_id, due_date):
        self.moved.append((task_id, due_date))


class Hub:
    def __init__(self):
        self.written = []

    async def deals(self, stage=None, limit=20):
        return [{"id": 3, "title": "Pilot", "org_name": "Northwind", "stage": "meeting"}]

    async def add_task(self, *args, **kw):
        self.written.append(args)


async def test_move_it_is_a_card_for_the_task_just_added(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=mom))
    await collect(rt, "add a task prepare the board deck by 2099-01-09")
    evs = await collect(rt, "move it to friday")
    assert [(c.tool, c.args["task_id"]) for c in cards(evs)] == [("momentum.set_task_date", 1)]
    assert date.fromisoformat(cards(evs)[0].args["due_date"]).weekday() == 4
    assert mom.moved == []


async def test_move_it_after_two_tasks_were_named_asks(tmp_path):
    mom = Mom()
    mom.rows.append({"id": 2, "title": "Call the plumber", "due_date": "2099-01-08"})
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=mom))
    rt.assistant._ensure_conv("c", "t")
    rt.assistant._save("c", "assistant", "Call the plumber and Prepare the board deck are open.")
    evs = await collect(rt, "move it to friday")
    assert not cards(evs) and mom.moved == []
    assert "Which one" in shown(evs)


async def test_follow_up_with_them_is_a_card_naming_the_deal(tmp_path):
    hub = Hub()
    rt = make_runtime(tmp_path, None, ToolEnv(business_hub=hub))
    await collect(rt, "what's the status of Northwind")
    evs = await collect(rt, "add a follow-up with them next tuesday")
    assert [c.tool for c in cards(evs)] == ["business_hub.add_task"]
    args = cards(evs)[0].args
    assert args["title"] == "Follow up with Northwind"
    assert date.fromisoformat(args["due_date"]).weekday() == 1
    assert hub.written == []


async def test_follow_up_with_no_deal_to_point_at_proposes_nothing(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(business_hub=Hub()))
    evs = await collect(rt, "add a follow-up with them next tuesday")
    assert not cards(evs)


async def test_summary_lists_only_what_was_really_done(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    evs = await collect(rt, "summarise what we did today")
    assert shown(evs) == followups.NOTHING_DONE
    await collect(rt, "add a task prepare the board deck by 2099-01-09")
    await collect(rt, "move it to friday")
    out = shown(await collect(rt, "summarise what we did today"))
    assert out.startswith("Done today:") and "board deck" in out
    assert "Waiting for your approval, not done: 1." in out


def _did(rt, title, preview=None):
    """A reminder that was really set today, as the actions table keeps it."""
    a = rt.assistant
    a._ensure_conv("c", "t")
    args = {"title": title, "when": "2099-01-09T09:00"}
    rec = a.store.create(
        uuid4(),
        "c",
        "momentum.add_reminder",
        args,
        preview or f"Set a reminder: {title}",
        RiskTier.LOW,
        "running",
    )
    a.conn.execute(
        "UPDATE actions SET status='succeeded', executed_utc=? WHERE id=?",
        (int(a.clock().timestamp()), str(rec.id)),
    )


@pytest.mark.parametrize(
    ("title", "category"),
    [("take metformin after lunch", "health"), ("call the divorce lawyer", "relationship")],
)
async def test_summary_never_quotes_a_private_title(tmp_path, title, category):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    _did(rt, title)
    out = shown(await collect(rt, "summarise what we did today"))
    assert out == "Done today: a private entry."
    row = rt.assistant.conn.execute(
        "SELECT categories FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert category in decode_cats(row["categories"])


@pytest.mark.parametrize("cut_preview", [False, True])
async def test_summary_finds_a_secret_across_the_cut(tmp_path, cut_preview):
    secret = "sk-" + "Ab3dE6gH9j" * 4  # synthetic
    title = "x" * 80 + " " + secret
    full = f"Set a reminder: {title}"
    assert holds_secret(full)
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    _did(rt, title, full[:100] if cut_preview else full)
    out = shown(await collect(rt, "summarise what we did today"))
    assert out == "Done today: a private entry."


async def test_summary_never_quotes_words_the_owner_later_called_a_password(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    _did(rt, "sunshine")
    a = rt.assistant
    mid = a._save("c", "user", "sunshine", source="text")
    a._tag(mid, ["secret"])
    out = shown(await collect(rt, "summarise what we did today"))
    assert out == "Done today: a private entry."


async def test_do_the_same_asks_what_and_writes_nothing(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    evs = await collect(rt, "do the same for Friday")
    assert not cards(evs)
    assert shown(evs) == "Same as what? Tell me what to do for Friday."
    assert rt.assistant.conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0
