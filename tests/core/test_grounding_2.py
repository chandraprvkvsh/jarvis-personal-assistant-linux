""" "what is due this week" style questions are grounded in a tool result. Without this a model
may answer them from imagination ("Follow up with Anil on term sheet", "12 active deals"). The loop already holds a
no-lookup answer and sends the model back once (agent/loop.py `lookup_hold`); these tests pin that down for due,
overdue and this-week phrasings and cover the strengthened case: a model that insists a second time with invented items
is never shown (the user gets a plain "could not look that up" instead)."""

import json

import pytest

from personal_assistant.agent.loop import NO_LOOKUP, invented_items, wants_lookup
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks, types

pytestmark = pytest.mark.anyio
INVENTED = (
    "Follow up with Anil on term sheet by Friday; 12 active deals; Fellowship application due in 43 days."
)
DUE_REQUESTS = [
    "what is due this week",
    "what's overdue",
    "anything due this week?",
    "what is due today",
    "show my deadlines this week",
]  # "today" is answered by the router (0 model calls)

# "what is due this week" is a rule now and asks no model; these wordings still reach it
MODEL_REQUESTS = ["which tasks are due this week?", "what's overdue", "is anything due later this week?"]


class Fh:
    async def tasks(self, **kw):
        return [{"id": 1, "title": "Follow up with Meera", "due_date": "2026-12-09"}]


def said(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


@pytest.mark.parametrize("req", DUE_REQUESTS + MODEL_REQUESTS)
def test_due_style_requests_need_a_lookup(req):
    assert wants_lookup(req)


def test_invented_items_detector():
    assert invented_items(INVENTED)
    assert invented_items("Send invoice on 2026-12-12.")
    assert invented_items("You have Prep Board Deck and Call Sam.")
    assert not invented_items("Still nothing overdue.")
    assert not invented_items("Nothing is due this week.")
    assert not invented_items("I could not look that up.")


@pytest.mark.parametrize("req", MODEL_REQUESTS)
async def test_invented_first_answer_is_never_shown_and_a_tool_is_called(tmp_path, req):
    m = FakeModel(
        text_chunks(INVENTED),
        call_chunks("business_hub__tasks", ["{}"]),
        text_chunks("Follow up with Meera is due."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(business_hub=Fh()))
    rt.assistant.quality_hooks = False  # the model path is what is tested
    evs = await collect(rt, req)
    out = said(evs)
    assert "Anil" not in out and "43 days" not in out and "12 active deals" not in out
    assert "tool_started" in types(evs) and "Follow up with Meera is due." in out
    assert "without calling a tool" in m.requests[1]["messages"][-1]["content"]


@pytest.mark.parametrize("req", MODEL_REQUESTS)
async def test_a_model_that_invents_twice_is_blocked_not_shown(tmp_path, req):
    m = FakeModel(text_chunks(INVENTED), text_chunks("Sure: " + INVENTED))
    rt = make_runtime(tmp_path, m, ToolEnv(business_hub=Fh()))
    rt.assistant.quality_hooks = False  # the model path is what is tested
    evs = await collect(rt, req)
    out = said(evs)
    assert "Anil" not in out and "43 days" not in out
    assert out.strip().endswith(NO_LOOKUP) and "tool_started" not in types(evs)
    stored = rt.conn.execute(
        "SELECT content FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
    ).fetchone()[0]
    assert "Anil" not in stored and NO_LOOKUP in stored  # the invented text is not stored either


async def test_a_plain_none_answer_is_still_shown_after_the_nudge(tmp_path):
    m = FakeModel(text_chunks("Nothing is overdue."), text_chunks("Still nothing overdue."))
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "what follow-ups are overdue")
    assert len(m.requests) == 2 and said(evs).strip().endswith("Still nothing overdue.")


async def test_items_after_a_real_lookup_are_untouched(tmp_path):
    m = FakeModel(
        call_chunks("business_hub__tasks", ["{}"]), text_chunks("Due: Follow up with Meera on 2026-12-09.")
    )
    rt = make_runtime(tmp_path, m, ToolEnv(business_hub=Fh()))
    rt.assistant.quality_hooks = False  # the model path is what is tested
    evs = await collect(rt, "which tasks are due this week?")
    assert len(m.requests) == 2 and "Follow up with Meera" in said(evs)
    assert "tool:business_hub.tasks" in json.dumps(m.requests[1])
