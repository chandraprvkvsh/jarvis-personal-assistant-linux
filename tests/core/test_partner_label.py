# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Model- and user-facing text (planner system prompt, `focus_shield__log_life` description and schema, weekly review)
names the relationship target with the work app's configurable label ("Partner time" by default, Work settings
`partner_label`), never with the work app's wire key. The stored kind id stays `relationship_time` (renaming it needs a
Work data migration, which is not done)."""

from __future__ import annotations

import json
from datetime import datetime
from uuid import uuid4

import pytest

from personal_assistant.agent import focus_status
from personal_assistant.agent.loop import PLATFORM
from personal_assistant.agent.prompt import advice_system_prompt, system_prompt
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import FgLife, build_registry

from .helpers import FakeModel, call_chunks, collect, grant_bound, make_runtime, text_chunks

pytestmark = pytest.mark.anyio
NOW = datetime(2026, 12, 23, 10, 0)


def _status(label=None):
    partner = {"key": "girlfriend", "done": 0, "target": 1, "pace": "on_track", "needed": 1, "days_left": 5}
    if label is not None:
        partner["label"] = label
    return {
        "schema_version": 1,
        "date": "2026-12-23",
        "targets": [
            {"key": "gym", "done": 1, "target": 2, "pace": "on_track", "needed": 1, "days_left": 5},
            partner,
        ],
    }


class Focus:
    def __init__(self, label=None):
        self.label, self.logged = label, []

    async def status(self):
        return _status(self.label)

    async def log_life(self, body, key):
        self.logged.append(body)
        return {"id": 1, "write_id": 7, "undo_until_utc": 9999999999}


def test_no_model_facing_prompt_or_tool_text_says_girlfriend():
    texts = [system_prompt(NOW), system_prompt(NOW, voice=True), advice_system_prompt("Jarvis", NOW)]
    texts.append(json.dumps(build_registry().openai_schemas(PLATFORM)))
    for t in texts:
        assert "girlfriend" not in t.lower()
    tool = next(
        s
        for s in build_registry().openai_schemas(PLATFORM)
        if s["function"]["name"] == "focus_shield__log_life"
    )
    assert tool["function"]["parameters"]["properties"]["kind"]["enum"] == ["gym", "partner_time"]
    assert "partner time" in tool["function"]["description"].lower()


def test_the_old_kind_is_still_accepted_and_the_stored_id_is_unchanged():
    assert FgLife(kind="relationship_time").kind == "partner_time"  # the fast path and old callers still work
    assert FgLife(kind="partner_time").wire_kind() == "relationship_time"  # what the work app stores


def test_neutral_status_carries_the_label_from_work_settings():
    st = focus_status.neutral(_status())
    t = st["targets"][1]
    assert t["key"] == "partner" and focus_status.display(t) == "partner time"
    t2 = focus_status.neutral(_status("Family time"))["targets"][1]
    assert focus_status.display(t2) == "family time"
    assert focus_status.display({"key": "gym"}) == "gym"


async def test_log_life_writes_the_stored_kind_and_says_the_label():
    fg = Focus()
    tool = build_registry().get("focus_shield.log_life")
    res = await tool.run(FgLife(kind="partner_time", minutes=30), Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False,
                                                                     env=ToolEnv(focus_shield=fg)))  # fmt: skip
    assert res.ok and fg.logged == [{"kind": "relationship_time", "minutes": 30}]
    assert res.summary == "Logged partner time."


def _tool_msg(m):
    return next(x for x in m.requests[1]["messages"] if x["role"] == "tool")["content"]


@pytest.mark.parametrize("label,want", [(None, "partner time"), ("Family time", "family time")])
async def test_weekly_review_uses_the_label(tmp_path, label, want):
    m = FakeModel(call_chunks("ops__weekly_review", ["{}"]), text_chunks("Here is your week."))
    rt = make_runtime(tmp_path, m, ToolEnv(focus_shield=Focus(label)))
    grant_bound(rt.conn, "relationship")
    await collect(rt, "give me a weekly review")
    msg = _tool_msg(m)
    assert "girlfriend" not in msg.lower() and want in msg.lower(), msg


async def test_weekly_review_holds_back_the_target_without_relationship_consent(tmp_path):
    m = FakeModel(call_chunks("ops__weekly_review", ["{}"]), text_chunks("Here is your week."))
    rt = make_runtime(tmp_path, m, ToolEnv(focus_shield=Focus()))
    await collect(rt, "give me a weekly review")
    msg = _tool_msg(m)
    assert "girlfriend" not in msg.lower() and "partner" not in msg.lower() and "gym" in msg.lower(), msg
