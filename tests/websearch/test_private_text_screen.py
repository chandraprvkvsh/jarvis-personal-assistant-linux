"""Saved memories and Business Hub contacts and amounts ask before a web search; a check that cannot run asks too."""

# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.adapters.business_hub import BusinessHubScreen
from personal_assistant.agent import websearch
from personal_assistant.agent.search_screen import quotes_memory
from personal_assistant.contracts.settings import SourcePolicy

from .helpers import Model, Searx, make_rt, reply, result, turn

pytestmark = pytest.mark.anyio
LONG = "A long enough result text about the subject that was searched. " * 6


class Hub:
    def __init__(self, rule=None, down=False):
        self.rule, self.down, self.seen = rule or (lambda t: []), down, []

    async def screen(self, texts):
        if self.down:
            raise SourceUnavailable("the app is not reachable")
        self.seen += texts
        return [self.rule(t) for t in texts]


def rt_with(tmp_path, model=None, hub=None):
    searx = Searx(*[{"results": [result(1, content=LONG)]}] * 3)
    rt = make_rt(tmp_path, model or Model("Go is fast [1]."), searx)
    rt.assistant.env.business_hub_screen = hub
    return rt, searx


@pytest.mark.parametrize("kind", ["contact", "business", "amount"])
async def test_a_business_hub_match_asks_first(tmp_path, kind):
    rt, searx = rt_with(tmp_path, hub=Hub(lambda t: [kind]))
    out = reply(await turn(rt, "search the web for asha rao 45000 pilot"))
    assert out == websearch.CONFIRM.format(query="asha rao 45000 pilot") and searx.queries == []


async def test_no_match_searches(tmp_path):
    hub = Hub()
    rt, searx = rt_with(tmp_path, hub=hub)
    await turn(rt, "search the web for golang compiler speed")
    assert searx.queries == ["golang compiler speed"] == hub.seen[:1]


async def test_an_unreachable_business_hub_asks_unless_it_is_switched_off(tmp_path):
    rt, searx = rt_with(tmp_path, hub=Hub(down=True))
    assert "Say yes" in reply(await turn(rt, "search the web for golang compiler speed"))
    assert searx.queries == []
    s = rt.settings.get_sync()
    s.sources["business_hub"] = SourcePolicy(enabled=False, share_with_llm=False)
    await rt.settings.put(s)
    await turn(rt, "search the web for golang compiler speed")
    assert searx.queries == ["golang compiler speed"]


async def test_a_planned_query_that_matches_is_dropped(tmp_path):
    model = Model('{"queries": ["Pune metro line 3", "Pune metro Asha"]}', "Line 3 opened [1].")
    rt, searx = rt_with(tmp_path, model, Hub(lambda t: ["contact"] if "Asha" in t else []))
    await turn(rt, "search the web for the latest Pune metro news")
    assert searx.queries and all("Asha" not in q for q in searx.queries)


async def test_memory_text_asks_first_and_yes_sends_it(tmp_path):
    rt, searx = rt_with(tmp_path)
    await rt.assistant.memory.create("My cofounder is Arjun")
    assert "Say yes" in reply(await turn(rt, "search the web for arjun conference talks"))
    assert searx.queries == []
    await turn(rt, "yes")
    assert searx.queries == ["arjun conference talks"]


async def test_memories_that_cannot_be_read_ask_first(tmp_path, monkeypatch):
    rt, searx = rt_with(tmp_path)

    async def locked(**_):
        raise PermissionError("vault locked")

    monkeypatch.setattr(rt.assistant.memory, "list_items", locked)
    assert "Say yes" in reply(await turn(rt, "search the web for golang compiler speed"))
    assert searx.queries == []


def test_which_words_count():
    cafe = "I prefer quiet cafes near the harbour"
    assert quotes_memory("quiet cafes in lisbon", cafe, "general")
    assert not quotes_memory("quiet keyboards", cafe, "general")
    assert quotes_memory("quiet keyboards", cafe, "health")  # one word is enough for a private memory
    assert quotes_memory("flat 4021 rent", "The door code is 4021", "general")
    assert not quotes_memory("what is the best way to work", "I always work best at night", "general")
    assert not quotes_memory("weather in pune", "I live in Pune", "general", frozenset({"pune"}))


async def test_the_client_posts_the_texts_and_refuses_an_odd_answer(tmp_path):
    token = tmp_path / "t"
    token.write_text("tok")
    token.chmod(0o600)
    cfg = SourceCfg("business_hub", "http://127.0.0.1:8767", write_token_file=token)
    seen, answer = [], {"schema_version": 1, "matches": [["contact"]]}

    def handler(req):
        seen.append((req.method, req.url.path, req.url.query, req.content))
        return httpx.Response(200, json=answer)

    c = BusinessHubScreen(cfg, transport=httpx.MockTransport(handler))
    assert await c.screen(["asha"]) == [["contact"]]
    assert seen[0][:3] == ("POST", "/api/assistant/v1/screen", b"") and b"asha" in seen[0][3]
    answer["matches"] = "none"
    with pytest.raises(SourceUnavailable):
        await c.screen(["asha"])


def test_the_real_app_has_the_check():
    import inspect

    from personal_assistant import app

    assert "business_hub_screen=BusinessHubScreen(" in inspect.getsource(app.build_real_runtime)
