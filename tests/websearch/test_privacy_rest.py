"""Privacy audit 2026-12-25, findings 5 and 8: business and contact words ask first; a yes sends only what was shown."""

# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import pytest

from personal_assistant.agent import websearch

from .helpers import Extra, Model, Searx, call_sse, make_rt, reply, result, turn

pytestmark = pytest.mark.anyio
LONG = "A long enough result text about the subject that was searched. " * 6


class Hub:
    def __init__(self, down=False):
        self.down = down

    async def deals(self, stage=None, limit=20):
        if self.down:
            raise RuntimeError("down")
        if stage == "won":
            return [{"org_name": "Contoso", "title": "Contoso renewal"}]
        return [
            {"org_name": "Northwind", "title": "Northwind pilot"},
            {"org_name": None, "title": "Scanner beta"},
        ]


def rt_with(tmp_path, model, *, hub=None, extra=None):
    searx = Searx(*[{"results": [result(1, content=LONG)]}] * 3)
    rt = make_rt(tmp_path, model, searx, extra=extra)
    rt.assistant.env.business_hub = hub
    return rt, searx


@pytest.mark.parametrize("q", ["Northwind funding round", "contoso layoffs", "scanner beta reviews"])
async def test_a_business_hub_name_is_asked_about_first(tmp_path, q):
    rt, searx = rt_with(tmp_path, Model(), hub=Hub())
    out = reply(await turn(rt, f"search the web for {q}"))
    assert "Say yes" in out and searx.queries == []


async def test_a_business_hub_that_is_down_does_not_break_a_search(tmp_path):
    rt, searx = rt_with(tmp_path, Model("Go compiles faster [1]."), hub=Hub(down=True))
    await turn(rt, "search the web for golang")
    assert searx.queries == ["golang"]


async def test_a_planned_query_with_a_business_name_is_dropped(tmp_path):
    model = Model('{"queries": ["latest news Pune metro", "Pune metro Northwind"]}', "Line 3 opened [1].")
    rt, searx = rt_with(tmp_path, model, hub=Hub())
    await turn(rt, "search the web for the latest Pune metro news")
    assert searx.queries and all("Northwind" not in q for q in searx.queries)


async def test_contact_details_need_a_yes_and_ordinary_numbers_do_not(tmp_path):
    rt, _ = rt_with(tmp_path, Model())
    for q in ("who is asha@example.com", "who called from +91 98765 43210", "caller 9876543210"):
        assert websearch.private_reason(rt.conn, q) == "contact"
    for q in ("events on 2026-12-25", "phones under 50000 rupees", "population of 1,400,000,000"):
        assert websearch.private_reason(rt.conn, q) is None


async def test_our_asks_first_when_no_search_was_named(tmp_path):
    rt, searx = rt_with(tmp_path, Model(call_sse("web__lookup", {})))
    q = "what is our runway if a big customer leaves"
    assert reply(await turn(rt, q)) == websearch.CONFIRM.format(query=q) and searx.queries == []


async def test_after_a_yes_only_the_query_shown_is_sent(tmp_path):
    extra = Extra()
    model = Model('{"queries": ["Priya Sharma author", "2026 book prize winners"]}', "She won [1].")
    rt, searx = rt_with(tmp_path, model, extra=extra)
    rt.conn.execute("INSERT INTO rel_people(name, created_utc) VALUES('Priya Sharma', 0)")
    first = reply(await turn(rt, "search the web for the latest Priya Sharma book prize"))
    assert '"the latest Priya Sharma book prize"' in first and searx.queries == []
    await turn(rt, "yes")
    assert set(searx.queries) == {"the latest Priya Sharma book prize"}
    assert set(extra.kinds("wiki")) <= {"the latest Priya Sharma book prize"}
