# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, check-untyped-defs=False
"""Replies that claimed something the tool had not done or could not know."""

from __future__ import annotations

import sqlite3
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.contracts.tools import UndoToken
from personal_assistant.tools import extra
from personal_assistant.tools.base import Ctx, ToolRegistry
from personal_assistant.tools.definitions import build_registry
from personal_assistant.tools.devtools import build_devtools

pytestmark = pytest.mark.anyio


def ctx(**env):
    base = {"settings": None, "business_hub": None, "momentum": None}
    return Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=SimpleNamespace(**{**base, **env}))


def token(tool, **payload):
    return UndoToken(tool=tool, payload=payload, expires_utc=int(time.time()) + 60)


class Daybook:
    def __init__(self, error, status="committed"):
        self.error, self.status = error, status

    async def undo(self, batch_id, key):
        raise SourceUnavailable(self.error)

    async def get_batch(self, batch_id):
        if self.status is None:
            raise SourceUnavailable("the app is not reachable")
        return {"id": batch_id, "status": self.status}


async def undo_log(ll):
    return (
        await build_registry().get("daybook.log").undo(token("daybook.log", batch_id="b1"), ctx(daybook=ll))
    )


async def test_a_refused_log_undo_is_not_called_already_undone():
    res = await undo_log(Daybook("app returned 409 conflict"))  # what daybook answers past its undo window
    assert not res.ok and "already undone" not in res.summary and "still logged" in res.summary


async def test_a_log_undone_before_is_still_reported_as_such():
    res = await undo_log(Daybook("app returned 409 conflict", "undone"))
    assert res.ok and res.summary == "That was already undone."


@pytest.mark.parametrize(
    ("error", "status"),
    [("app returned 500 already broken", "undone"), ("app returned 409 conflict", None)],
)
async def test_a_log_undo_with_no_clear_answer_fails(error, status):
    with pytest.raises(SourceUnavailable):
        await undo_log(Daybook(error, status))


async def test_removing_a_note_that_is_gone_is_not_a_removal():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE documents(id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO documents VALUES(1)")
    tool, c = build_registry().get("notes.quick_note"), ctx(settings=SimpleNamespace(conn=conn))
    first = await tool.undo(token("notes.quick_note", document_id=1), c)
    again = await tool.undo(token("notes.quick_note", document_id=1), c)
    assert first.ok and first.summary == "Note removed."
    assert not again.ok and "nothing was removed" in again.summary


@pytest.mark.parametrize(
    ("name", "payload"),
    [("proactive.set_budget", {}), ("settings.set_voice", {}), ("profile.set_about", {"field": "name"})],
)
async def test_an_undo_without_the_old_value_changes_nothing(name, payload):
    # any use of these settings beyond `conn` raises: nothing may be written
    c = ctx(settings=SimpleNamespace(conn=object()))
    res = await build_registry().get(name).undo(token(name, **payload), c)
    assert not res.ok and "nothing was changed" in res.summary


class Hub:
    def __init__(self, down=False):
        self.down = down

    async def applications(self, limit=50):
        if self.down:
            raise SourceUnavailable("the app is not reachable")
        return []


class Planner:
    async def goals(self):
        return [{"statement": "Launch the beta", "target_date": "2099-01-01"}]

    async def tasks(self, limit=50):
        return []


async def test_a_date_is_not_called_missing_when_its_app_is_down():
    res = await extra.days_until(ctx(business_hub=Hub(down=True)), "the Techstars cutoff")
    assert not res.ok and "could not read Business Hub" in res.summary and "found no date" not in res.summary
    res = await extra.days_until(ctx(business_hub=Hub()), "the Techstars cutoff")
    assert not res.ok and "found no date" in res.summary


async def test_another_goal_is_not_given_as_the_fellowship_deadline_when_the_hub_is_down():
    res = await extra.days_until(
        ctx(business_hub=Hub(down=True), momentum=Planner()), "the Fellowship deadline"
    )
    assert not res.ok and "Launch the beta" not in res.summary and "Business Hub" in res.summary


@pytest.mark.parametrize(
    ("body", "timeout", "ok", "said"),
    [
        ("sleep 30", 0.5, False, "did not finish"),
        ("echo 'mic missing'; exit 1", 10, True, "reported a problem"),
        ("echo fine", 10, True, "checks passed"),
    ],
)
async def test_jarvis_checks_that_never_finished_reported_nothing(tmp_path, body, timeout, ok, said):
    from personal_assistant.adapters.jarvis_computer_use_agent import DeskAdapter

    script = tmp_path / "jarvis"
    script.write_text(f"#!/bin/sh\n{body}\n")
    script.chmod(0o755)
    reg = ToolRegistry()
    build_devtools(reg, desk=True)
    tool = reg.get("desk.status")
    res = await tool.run(tool.spec.args_model(), ctx(jarvis_computer_use_agent=DeskAdapter(str(script), timeout=timeout)))
    assert res.ok is ok and said in res.summary
    if not ok:
        assert "reported a problem" not in res.summary and "in time" in res.summary
