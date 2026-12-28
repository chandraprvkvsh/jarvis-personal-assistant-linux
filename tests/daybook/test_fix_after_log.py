# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs, disable-error-code="type-arg,no-any-return,attr-defined,arg-type"
""" "spent 1200 on a new stylus", yes, then "actually it was 1500". With other amounts logged the same day the
life logger cannot tell which entry is meant, and the sentence has no activity word, so it went to the chat model
("I could not read that as a log entry"). A bare number put right just after a read-back is about what was just
logged; with no log just before it in the conversation it stays with the chat."""

from __future__ import annotations

from datetime import datetime

import pytest
from tests.daybook.helpers import TZ, click, make_rt, needs_daybook, reply, say

from personal_assistant.agent.daybook import route

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]
WED = datetime(2026, 12, 23, 21, 0, tzinfo=TZ)


@pytest.mark.parametrize(
    "said",
    [
        "actually it was 1500",
        "no, it was 1500",
        "sorry, make that 1500",
        "oops, it was 1500 not 1200",
        "no wait, it was 1500 rupees",
    ],
)
def test_the_shape_of_a_bare_number_put_right(said):
    assert route.bare_fix(said), said


@pytest.mark.parametrize(
    "said",
    ["actually it was fun", "it was 1500 people at the event", "no, it was Rohan", "make that a reminder"],
)
def test_other_sentences_are_not_that(said):
    assert not route.bare_fix(said), said


async def test_a_number_put_right_just_after_a_log_corrects_that_entry(tmp_path, srv):
    rt, _m, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "paid 180 for the cab home")
    await click(rt, "daybook.log")
    await say(rt, "spent 1200 on a new stylus")
    await click(rt, "daybook.log")
    out = reply(await say(rt, "actually it was 1500"))
    assert "1500" in out and "1200" in out and "Say yes" in out, (
        out
    )  # the read-back names the old and the new
    await click(rt, "daybook.log")
    spends = sorted(e["qty"] for e in srv.live() if e["type"] == "spend")
    assert spends == [180, 1500]


async def test_with_no_log_just_before_it_the_sentence_stays_with_the_chat(tmp_path, srv):
    rt, m, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "actually it was 1500")
    assert srv.live() == [] and not [r for r in rt.conn.execute("SELECT 1 FROM actions")]
