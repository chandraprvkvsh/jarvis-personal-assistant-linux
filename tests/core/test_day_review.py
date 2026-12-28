# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "how did today go" and "evening review": done, not done, time used, one question. Synthetic data only."""

from __future__ import annotations

import pytest

from personal_assistant.agent.assist import dayreview

from .test_assist_flows import NOW, Mom, approvals, iso, say, text
from .test_day_brief import brief_rt, done, spoken

pytestmark = pytest.mark.anyio
BLOCKS = [
    {"title": "Deck", "start_local": f"{iso(0)} 09:00", "end_local": f"{iso(0)} 10:30", "status": "done"},
    {
        "title": "Email",
        "start_local": f"{iso(0)} 11:00",
        "end_local": f"{iso(0)} 12:00",
        "status": "committed",
    },
]


class Day(Mom):
    finished = ("Send the deck",)

    async def completed_between(self, a, b):
        return [{"id": 90 + i, "title": t} for i, t in enumerate(self.finished)]


class Private(Day):
    finished = ("Send the deck", "Blood pressure checkup")


async def rt_at_night(tmp_path, mom, **kw):
    rt, mom = await brief_rt(tmp_path, mom=mom, **kw)
    rt.assistant.clock = lambda: NOW.replace(hour=20)
    return rt, mom


@pytest.mark.parametrize(
    "said", ["how did today go", "How did today go?", "evening review", "how did my day go"]
)
async def test_done_not_done_time_and_one_question(tmp_path, said):
    rt, mom = await rt_at_night(tmp_path, Day(blocks=BLOCKS))
    evs = await say(rt, said)
    out = text(evs)
    assert "Done 1: Send the deck." in out and "Not done 2: Investor update and Pay rent." in out, out
    assert "1 h 30 min of 2 h 30 min" in out and out.count("?") == 1 and "tomorrow" in out, out
    assert mom.writes == [] and approvals(evs) == []


async def test_guests_never_hear_a_private_title(tmp_path):
    rt, _ = await rt_at_night(tmp_path, Private())
    evs = await say(rt, "how did today go", source="voice")
    assert "Blood pressure checkup" in spoken(evs) and done(evs).private
    assert done(await say(rt, "read it again", source="voice")).private


async def test_without_the_consent_a_private_title_is_only_counted(tmp_path):
    rt, _ = await rt_at_night(tmp_path, Private(), details=False)
    out = text(await say(rt, "how did today go"))
    assert "lood pressure" not in out and "Done 2: Send the deck and 1 private." in out, out


@pytest.mark.parametrize(
    "said",
    [
        "how did today's call go",
        "start evening review",
        "how was my day",
        "how did the day trip go",
        "wrap up my day",
    ],
)
def test_other_requests_are_not_the_review(said):
    assert not dayreview.asks(said)
