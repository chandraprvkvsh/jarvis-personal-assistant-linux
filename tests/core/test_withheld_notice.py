"""Item 1: when stored items exist but consent withholds them, the model and the user are told so,
neutrally, with category counts only (never text, never ids), and never "nothing stored"."""

import json
import re

import pytest

from personal_assistant.agent import balance_brief as bb
from personal_assistant.security import consent as c
from personal_assistant.tools.base import ToolEnv

from .balance_fakes import FakePlanner, week_json
from .helpers import FakeModel, call_chunks, collect, grant_bound, make_runtime, text_chunks

pytestmark = pytest.mark.anyio
LOVE = "MARBLEOAK synthetic relationship fixture"
HEALTH = "QUILLFERN synthetic health fixture"
GENERAL = "PEBBLEMINT synthetic general fixture"
NOTICE = re.compile(
    r"Some memories are withheld by your privacy settings \((\d+) hidden, categories: ([a-z, ]+)\)\."
)  # `pa consent set` is named only for categories it can allow; health/relationship name `pa advice setup`


async def seed(rt, **cats):
    ids = {}
    for cat, text in cats.items():
        m = await rt.assistant.memory.create(text)
        await rt.assistant.memory.update(m.id, pinned=True, share_with_llm=True)
        rt.assistant.memory.set_category(m.id, cat)
        ids[cat] = m.id
    return ids


def test_notice_helper_is_counts_only():
    assert c.withheld_notice({}) == ""
    n = c.withheld_notice({"relationship": 1})
    assert "(1 hidden, categories: relationship)" in n and "`pa advice setup`" in n
    n2 = c.withheld_notice({"health": 2, "relationship": 1})
    assert "(3 hidden, categories: health, relationship)" in n2


async def test_memory_search_result_says_withheld_not_none(tmp_path):
    model = FakeModel(call_chunks("memory.search", ['{"query": "synthetic fixture"}']), text_chunks("done"))
    rt = make_runtime(tmp_path, model, env=ToolEnv())
    ids = await seed(rt, relationship=LOVE)
    await collect(rt, "what do you remember about my relationship")
    second = json.dumps(model.requests[1])
    assert "MARBLEOAK" not in json.dumps(model.requests)
    m = NOTICE.search(second.replace("\\`", "`"))
    assert m and m.group(1) == "1" and m.group(2) == "relationship"
    assert "No memories" not in second and "0 memories" not in second
    assert f"memory:{ids['relationship']}" not in NOTICE.pattern


async def test_memory_search_notice_counts_by_category_and_allowed_text_still_flows(tmp_path):
    model = FakeModel(call_chunks("memory.search", ['{"query": "synthetic fixture"}']), text_chunks("done"))
    rt = make_runtime(tmp_path, model, env=ToolEnv())
    await seed(rt, relationship=LOVE, health=HEALTH, general=GENERAL)
    await collect(rt, "find my fixtures")
    second = json.dumps(model.requests[1])
    assert "MARBLEOAK" not in second and "QUILLFERN" not in second and "PEBBLEMINT" in second
    m = NOTICE.search(second)
    assert m and m.group(1) == "2" and m.group(2) == "health, relationship"


async def test_unclassified_is_named_and_allowing_the_category_removes_the_notice(tmp_path):
    model = FakeModel(call_chunks("memory.search", ['{"query": "synthetic fixture"}']), text_chunks("done"))
    rt = make_runtime(tmp_path, model, env=ToolEnv())
    await seed(rt, relationship=LOVE)
    grant_bound(rt.conn, "relationship")
    await collect(rt, "find my fixtures")
    second = json.dumps(model.requests[1])
    assert "withheld by your privacy settings" not in second
    # allowed relationship memories reach the model as a count only (planner/advice parity, memory/model_view.py)
    assert "MARBLEOAK" not in second and "1 saved relationship note on file" in second


async def test_context_block_has_the_notice_and_no_denied_text(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    await seed(rt, relationship=LOVE, general=GENERAL)
    await collect(rt, "what do you know about me and my work")
    dump = json.dumps(model.requests)
    assert "MARBLEOAK" not in dump and "PEBBLEMINT" in dump
    m = NOTICE.search(dump)
    assert m and m.group(1) == "1" and m.group(2) == "relationship"


async def test_context_block_has_no_notice_when_nothing_is_withheld(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    await seed(rt, general=GENERAL)
    await collect(rt, "hello")
    assert "withheld by your privacy settings" not in json.dumps(model.requests)


async def test_local_memory_views_are_unchanged(tmp_path):
    rt = make_runtime(tmp_path, None)
    await seed(rt, relationship=LOVE)
    items = await rt.assistant.memory.list_items()
    assert [i.text for i in items] == [LOVE]  # the user's own view still shows everything
    found = await rt.assistant.memory.search("MARBLEOAK")
    assert found and found[0].text == LOVE


async def test_balance_week_says_which_areas_are_withheld(tmp_path):
    model = FakeModel(call_chunks("balance__week", ["{}"]), text_chunks("ok"))
    p = FakePlanner(week_json())
    rt = make_runtime(tmp_path, model, env=ToolEnv(balance=p.adapter()))
    await collect(rt, "how is my balance this week")
    second = json.dumps(model.requests[1])
    assert bb.WITHHELD_NOTE in second
    assert re.search(r"withheld by your privacy settings \(\d+ hidden, categories: [a-z, ]+\)", second)
    assert "`pa advice setup`" in second
    for w in ("Relationship time", "Exercise sessions", "Sleep nights"):
        assert w not in second
