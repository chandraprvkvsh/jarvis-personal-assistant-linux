"""what was said, what came back, and what must come back."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import claim_guard, router
from personal_assistant.tools import extra

from .helpers import FakeModel, collect, make_runtime, text_chunks

NOW = datetime(2026, 12, 25, 15, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


@pytest.mark.anyio
async def test_a_pause_with_no_tool_call_is_corrected_in_the_chat_and_in_the_stored_reply(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("The Planner has been paused for 10 minutes.")] * 4))
    evs = await collect(rt, "pause for 10 minutes")
    said = "".join(e.text for e in evs if e.type == "text_delta")
    assert claim_guard.NOT_ACTED in said
    row = rt.conn.execute("SELECT content FROM messages WHERE role='assistant' ORDER BY id DESC").fetchone()
    assert claim_guard.NOT_ACTED in row[0]


@pytest.mark.parametrize(
    ("said", "title", "when"),
    [
        ("remind me at 5 to send the invoice, actually make it 6", "send the invoice", "2026-12-25T18:00"),
        ("remind me at 5 pm to send the invoice, no make it 6 pm", "send the invoice", "2026-12-25T18:00"),
        ("remind me at 5 to ask what actually happened", "ask what actually happened", "2026-12-25T17:00"),
        ("remind me at 5 to tell Raj, no discount", "tell Raj, no discount", "2026-12-25T17:00"),
    ],
)
def test_a_time_corrected_in_the_same_sentence(said, title, when):
    m = router.route(said, today=NOW.date(), now=NOW)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_reminder"
    assert (m.args["title"], m.args["when"]) == (title, when)


@pytest.mark.parametrize(
    ("said", "day"),
    [
        ("15 january", "2027-01-15"),
        ("January 15th", "2027-01-15"),
        ("new year", "2027-01-01"),
        ("christmas", "2026-12-25"),
        ("the 3rd of March 2028", "2028-03-03"),
        ("29 february", "2028-02-29"),
        ("31 february", None),
        ("the pitch", None),
    ],
)
def test_a_calendar_day_is_counted_without_the_planner(said, day):
    got = extra._calendar_day(said, date(2026, 12, 25))
    assert (got.isoformat() if got else None) == day
