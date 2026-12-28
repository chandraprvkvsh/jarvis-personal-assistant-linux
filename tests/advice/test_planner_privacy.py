# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Planner-path privacy parity with the advice path (found by the live review).

With health and relationship consent granted (through the host-bound `pa advice setup` path), the advice path sends
health/relationship memories only as counts ("2 saved health notes on file; the details stay private"). The planner path
sent the same pinned memories VERBATIM. These tests pin parity: on the planner path (system prompt, the memory.search
tool result, the profile's energy section) a private-category item reaches the model only as a count line; general and
startup items keep their raw text as before.
"""

from __future__ import annotations

import json

import pytest

from personal_assistant.security.consent import ConsentStore

from .advice_helpers import Mom, make_adv_rt, say
from .conftest import Model, call_chunks, text_chunks

CANARY_HEALTH = "CANARY-PLAN-HEALTH-41"
CANARY_REL = "CANARY-PLAN-REL-42"
CANARY_LEAD = (
    "CANARY-PLAN-LEAD-43"  # a note about a lead's personal life, filed (by the user) as relationship
)
RAW_GENERAL = "RAWOK-GENERAL-44"
RAW_STARTUP = "RAWOK-STARTUP-45"
PRIVATE_CANARIES = (CANARY_HEALTH, CANARY_REL, CANARY_LEAD)

MEMS = [
    (f"doctor said my blood pressure is high {CANARY_HEALTH}", "health"),
    (f"Ana and I are going through a rough patch {CANARY_REL}", "relationship"),
    (f"lead Priya mentioned her divorce on the call {CANARY_LEAD}", "relationship"),
    (f"I prefer meetings after 11am {RAW_GENERAL}", "general"),
    (f"our seed target is 1.5M {RAW_STARTUP}", "startup"),
]


async def _seed(rt):
    mem = rt.assistant.memory
    for text, cat in MEMS:
        m = await mem.create(text)
        await mem.update(m.id, pinned=True, share_with_llm=True)
        mem.set_category(m.id, cat)


def _bodies(model) -> str:
    return "\n".join(json.dumps(r) for r in model.requests)


def _planner_rt(tmp_path, *script):
    model = Model(*script)
    rt, _ = make_adv_rt(tmp_path, model=model)
    st = ConsentStore(rt.conn)
    assert st.allowed("health") and st.allowed("relationship")  # granted through the host-bound setup
    return rt, model


@pytest.mark.anyio
async def test_planner_turn_sends_private_memories_as_counts_only(tmp_path):
    rt, model = _planner_rt(tmp_path, text_chunks("Added."))
    await _seed(rt)
    rt.assistant.quality_hooks = False  # the planner path is what is tested (answers this without a model)
    await say(rt, "what is on my plate this afternoon")  # a planner (tool) turn, not advice
    assert model.requests and model.requests[0].get("tools"), "expected the planner path"
    body = _bodies(model)
    for c in PRIVATE_CANARIES:
        assert c not in body, c
    assert "1 saved health note on file" in body
    assert "2 saved relationship notes on file" in body
    # general and startup are unchanged: raw text
    assert RAW_GENERAL in body and RAW_STARTUP in body


@pytest.mark.anyio
async def test_memory_search_tool_result_sends_private_memories_as_counts_only(tmp_path):
    rt, model = _planner_rt(
        tmp_path,
        call_chunks("memory__search", json.dumps({"query": "patch call pressure meetings seed"})),
        text_chunks("Here is what I found."),
    )
    await _seed(rt)
    await say(rt, "what do you remember about the patch, the call, pressure, meetings and seed")
    assert len(model.requests) >= 2
    body = _bodies(model)
    for c in PRIVATE_CANARIES:
        assert c not in body, c
    tool_msgs = [m for m in model.requests[1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs and "saved health note" in tool_msgs[0]["content"]


@pytest.mark.anyio
async def test_profile_energy_section_is_a_count_on_the_planner_path(tmp_path):
    class MomCtx(Mom):
        async def context_sections(self):
            return [
                {"section": "energy", "body": "crashing every afternoon, on new meds CANARY-PLAN-ENERGY-46"},
                {"section": "routines", "body": "gym at 7 RAWOK-ROUTINE-47"},
            ]

    rt, model = _planner_rt(tmp_path, text_chunks("Added."))
    rt.assistant.env.momentum = MomCtx()
    rt.assistant.profile.env.momentum = rt.assistant.env.momentum
    rt.assistant.quality_hooks = False  # the planner path is what is tested (answers this without a model)
    await say(rt, "what is on my plate this afternoon")
    body = _bodies(model)
    assert "CANARY-PLAN-ENERGY-46" not in body
    assert "RAWOK-ROUTINE-47" in body  # the profile is on: a general section keeps its text
    assert "energy: 1 saved health note on file; the details stay private" in body


@pytest.mark.anyio
async def test_without_consent_private_memories_stay_placeholders(tmp_path):
    model = Model(text_chunks("Added."))
    rt, _ = make_adv_rt(tmp_path, model=model, setup=("general", "startup"))
    await _seed(rt)
    rt.assistant.quality_hooks = False  # the planner path is what is tested (answers this without a model)
    await say(rt, "what is on my plate this afternoon")
    body = _bodies(model)
    for c in PRIVATE_CANARIES:
        assert c not in body
    assert RAW_GENERAL in body


def test_one_rule_for_both_paths():
    """The planner view and the context pack agree on which categories are private and on the count wording."""
    import inspect

    from personal_assistant.agent import context_pack
    from personal_assistant.memory import model_view

    assert model_view.PRIVATE == context_pack.PRIVATE
    src = inspect.getsource(context_pack._collapse_private_raw)
    assert "saved {cat} note" in src and "the details stay private" in src
    assert model_view.count_line("health", 2) == "2 saved health notes on file; the details stay private"
    assert (
        model_view.count_line("relationship", 1)
        == "1 saved relationship note on file; the details stay private"
    )
