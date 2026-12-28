# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Routing's own Project Wellbeing ask, seen live on main 5b154e2.

"I feel lonely since moving to Bangalore" waited 60 s, then said "Project Wellbeing couldn't answer just now, so here's
a general answer." followed by "Should I log that, or give you advice on it?"; and an answer that did come back was
flattened to one paragraph with "#", "---" and "##" inline. A timeout says so and offers the retry; a Wellbeing that is
down never ends in a log-or-advice question; the answer keeps its lines."""

from __future__ import annotations

import pytest
from tests.wellbeing.slow_server import SlowWellbeing
from tests.wellbeing.test_slow_protocol import ACK, SCALE, STILL, notes, runtime, text_of, timed

from personal_assistant.adapters import wellbeing as wbad
from personal_assistant.agent import slow
from personal_assistant.agent.routing import dispatch as rd

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]
ASK = "I feel lonely since moving to Bangalore"
CLARIFY = "Should I log that"
LAYOUT = (
    "## Yeh sach mein bura lagta hai\n\n"
    "Naye sheher mein akela lagna **normal** hai.\n\n"
    "---\n\n"
    "## Do chhoti cheezein\n\n"
    "- Hafte mein ek baar kisi se milo.\n"
    "- Ghar par roz ek call karo."
)


@pytest.fixture
def scaled(monkeypatch):
    monkeypatch.setattr(slow, "ACK_GRACE_S", 0.4 * SCALE)
    monkeypatch.setattr(slow, "STILL_AFTER_S", 15.0 * SCALE)
    monkeypatch.setattr(wbad, "QUICK_DEADLINE_S", 75.0 * SCALE)
    monkeypatch.setattr(wbad, "BUDGET_MARGIN_S", 5.0 * SCALE)


async def test_a_timeout_says_so_offers_the_retry_and_asks_nothing(tmp_path, scaled):
    async with SlowWellbeing(delay=200 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        evs = await timed(rt, ASK)
        out = text_of(evs)
        assert out == rd.WELLBEING_TIMEOUT and rd.RETRY_HINT in out and "too long" in out
        assert CLARIFY not in out and "general answer" not in out and not out.rstrip().endswith("?")
        assert [n for _, n in notes(evs, "slow")] == [ACK] and [n for _, n in notes(evs, "still")] == [STILL]
        assert [e.type for _, e in evs].count("turn_done") == 1 and evs[-1][1].type == "turn_done"
        assert 70 * SCALE <= evs[-1][0] < 140 * SCALE  # the quick deadline, not a second wait after it


async def test_the_retry_after_a_timeout_sends_the_same_question_again(tmp_path, scaled):
    async with SlowWellbeing(delay=200 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        await timed(rt, ASK)
        srv.delay = 0.0
        out = text_of(await timed(rt, "ask Wellbeing again"))
        assert "ten slow breaths" in out and out.rstrip().endswith("Asked: Project Wellbeing")
        assert [c["message"] for c in srv.chats] == [ASK, ASK]


async def test_a_wellbeing_that_is_down_never_ends_in_a_log_or_advice_question(tmp_path, scaled):
    async with SlowWellbeing() as srv:
        url = srv.url
    evs = await timed(runtime(tmp_path, url), ASK)  # the port is closed now
    out = text_of(evs)
    assert "isn't reachable right now" in out and rd.RETRY_HINT in out
    assert CLARIFY not in out and rd.CLARIFY_QUESTION not in out
    assert [e.type for _, e in evs].count("turn_done") == 1


async def test_an_error_from_wellbeing_never_ends_in_a_log_or_advice_question(tmp_path, scaled):
    async with SlowWellbeing(mode="error") as srv:
        out = text_of(await timed(runtime(tmp_path, srv.url), ASK))
    assert "couldn't answer just now" in out and CLARIFY not in out


async def test_the_answer_keeps_its_headings_lists_and_line_breaks(tmp_path, scaled):
    async with SlowWellbeing(answer=LAYOUT) as srv:
        out = text_of(await timed(runtime(tmp_path, srv.url), ASK))
    assert out.startswith(LAYOUT) and out.rstrip().endswith("Asked: Project Wellbeing")


def test_trim_keeps_line_breaks_and_ends_on_a_sentence():
    long = LAYOUT + "\n\n" + " ".join(f"Sentence number {i} is here." for i in range(60))
    cut = rd._trim(long, 60)
    assert cut.startswith(LAYOUT) and "\n- Ghar par roz ek call karo." in cut
    assert len(cut.split()) <= 60 and cut.endswith(".")
    assert rd._trim(LAYOUT, 120) == LAYOUT
