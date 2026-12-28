"""ops.days_until: a named program deadline (nothing else to match on) and bare weekdays in spoken requests."""

from datetime import timedelta
from uuid import uuid4

import pytest

from personal_assistant.tools import extra
from personal_assistant.tools.base import Ctx, ToolEnv

pytestmark = pytest.mark.anyio


class FH:
    def __init__(self, deadline):
        self.deadline = deadline

    async def applications(self, limit=50):
        return [{"program": "Fellowship Program", "cycle_label": "Summer", "deadline_date": self.deadline}]


class Mom:
    async def goals(self):
        return []

    async def tasks(self, limit=50):
        return [
            {"title": "Finish Fellowship deck", "due_date": (extra._today() + timedelta(days=2)).isoformat()}
        ]


def ctx(deadline):
    env = ToolEnv(business_hub=FH(deadline), momentum=Mom())
    return Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=env)


@pytest.mark.parametrize(
    "target",
    [
        "fellowship deadline",
        "the Fellowship deadline",
        "Fellowship",
        "fellowship program application deadline",
    ],
)
async def test_fellowship_deadline_phrasings_find_the_application(target):
    d = (extra._today() + timedelta(days=41)).isoformat()
    r = await extra.days_until(ctx(d), target)
    assert r.ok and r.data["days"] == 41, r.summary


async def test_weekday_and_tomorrow_resolve_without_a_countdown():
    today = extra._today()
    r = await extra.days_until(ctx(today.isoformat()), "Wednesday")
    assert r.ok and 1 <= r.data["days"] <= 7
    r = await extra.days_until(ctx(today.isoformat()), "tomorrow")
    assert r.ok and r.data["days"] == 1
