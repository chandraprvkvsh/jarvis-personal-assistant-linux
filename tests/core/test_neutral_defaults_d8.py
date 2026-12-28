# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Defaults are neutral: no preset countdown, relationship focus target or personal balance title, and the Focus Shield
status card does not reach the model with a relationship target labelled as general data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from personal_assistant.contracts.settings import AppSettings
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, grant_bound, make_runtime, text_chunks

pytestmark = pytest.mark.anyio
NOT_NEUTRAL = ("girlfriend", "boyfriend", "love life")
JS = Path(__file__).resolve().parents[2] / "src/personal_assistant/web/static/js/consolelib.js"
STATUS = {
    "schema_version": 1,
    "date": "2026-12-22",
    "targets": [
        {"key": "gym", "done": 1, "target": 2, "pace": "on_track", "needed": 1, "days_left": 5},
        {"key": "relationship_time", "done": 0, "target": 1, "pace": "behind", "needed": 1, "days_left": 5},
    ],
}


def test_fresh_settings_have_neutral_defaults(tmp_path):
    rt = make_runtime(tmp_path, None)
    dumped = json.dumps(rt.settings.get_sync().model_dump(mode="json")).lower()
    assert AppSettings().countdowns == []
    assert not any(w in dumped for w in NOT_NEUTRAL), dumped


def test_console_balance_titles_are_neutral():
    assert "love life" not in JS.read_text().lower()


class Focus:
    async def status(self):
        return json.loads(json.dumps(STATUS))


def _tool_msg(m):
    return next(x for x in m.requests[1]["messages"] if x["role"] == "tool")["content"]


async def test_focus_status_holds_back_the_relationship_target_without_consent(tmp_path):
    m = FakeModel(call_chunks("focus_shield__status", ["{}"]), text_chunks("Gym is on track."))
    rt = make_runtime(tmp_path, m, ToolEnv(focus_shield=Focus()))
    rt.assistant.quality_hooks = False  # the model path is what is tested
    await collect(rt, "how is my focus pace?")
    msg = _tool_msg(m)
    assert (
        "gym" in msg and "relationship_time" not in msg and "relationship" in msg
    )  # a withheld note names the category


async def test_focus_status_includes_it_when_relationship_is_allowed(tmp_path):
    m = FakeModel(call_chunks("focus_shield__status", ["{}"]), text_chunks("Gym is on track."))
    rt = make_runtime(tmp_path, m, ToolEnv(focus_shield=Focus()))
    rt.assistant.quality_hooks = False  # the model path is what is tested
    grant_bound(rt.conn, "relationship")
    await collect(rt, "how is my focus pace?")
    assert '"partner"' in _tool_msg(m)  # included, under a neutral key
