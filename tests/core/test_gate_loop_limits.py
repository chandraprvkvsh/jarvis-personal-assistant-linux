"""Planner limits from the adversarial review: max_tokens on every planner call, a reply cut at max_tokens, and a
medicine phrase split across two steps of one turn."""

import json

import pytest
from tests.advice.advice_helpers import Safety

from personal_assistant.agent import health_gate, loop
from personal_assistant.contracts.events import ErrorEvent, TextDelta
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, sse, text_chunks

pytestmark = pytest.mark.anyio


class Mom:
    def __init__(self):
        self.calls = 0

    async def tasks(self, limit=20):
        self.calls += 1
        return [{"id": 1, "title": "Draft the deck"}]


def _text(evs):
    return "".join(e.text for e in evs if isinstance(e, TextDelta))


def test_planner_max_tokens_config(monkeypatch):
    monkeypatch.delenv("PA_PLANNER_MAX_TOKENS", raising=False)
    assert loop.planner_max_tokens() == 1500
    assert loop.planner_max_tokens({"PA_PLANNER_MAX_TOKENS": "900"}) == 900
    assert loop.planner_max_tokens({"PA_PLANNER_MAX_TOKENS": "999999"}) == 8192
    assert loop.planner_max_tokens({"PA_PLANNER_MAX_TOKENS": "junk"}) == 1500


async def test_every_streamed_planner_call_sets_max_tokens(tmp_path):
    m = FakeModel(text_chunks("Plan the deck first."))
    rt = make_runtime(tmp_path, m)
    rt.assistant.advice_enabled = False
    await collect(rt, "give me a thought for the afternoon")
    planner = [r for r in m.requests if r.get("stream")]
    assert planner and all(r.get("max_tokens") == 1500 for r in planner)


async def test_json_decision_fallback_sets_max_tokens(tmp_path):
    m = FakeModel(400, json.dumps({"kind": "answer", "text": "Plan the deck first."}))
    rt = make_runtime(tmp_path, m)
    rt.assistant.advice_enabled = False
    evs = await collect(rt, "give me a thought for the afternoon")
    decide = [r for r in m.requests if not r.get("stream")]
    assert decide and decide[-1].get("max_tokens") == 1500
    assert "Plan the deck first." in _text(evs)


async def test_reply_cut_at_max_tokens_is_shown_without_error_and_its_call_is_dropped(tmp_path):
    cut = sse(
        {"choices": [{"delta": {"content": "Here is the start of a long plan"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "momentum__tasks", "arguments": '{"li'},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    )
    mom = Mom()
    m = FakeModel(cut)
    rt = make_runtime(tmp_path, m, env=ToolEnv(momentum=mom))
    rt.assistant.advice_enabled = False
    evs = await collect(rt, "give me a thought for the afternoon")
    assert not [e for e in evs if isinstance(e, ErrorEvent)]
    assert _text(evs).startswith("Here is the start of a long plan")
    assert mom.calls == 0 and len(m.requests) == 1


async def test_phrase_split_across_two_steps_is_blocked(tmp_path):
    mom = Mom()
    step1 = sse(
        {"choices": [{"delta": {"content": "Here is your list. You can stop taking your"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "momentum__tasks", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ]
        },
    )
    m = FakeModel(step1, text_chunks(" melatonin tonight."))
    rt = make_runtime(tmp_path, m, env=ToolEnv(momentum=mom))
    rt.assistant.advice_enabled = False
    evs = await collect(rt, "give me a thought for the afternoon")
    shown = _text(evs)
    assert "melatonin" not in shown
    assert health_gate.fixed_text("lint_refusal") in shown


async def test_huge_non_streamed_reply_is_cut(tmp_path):
    big = "Plan the deck first and send the invoice later. " * 3000  # ~147 KB
    m = FakeModel(text_chunks(big))
    rt = make_runtime(tmp_path, m)
    rt.assistant.advice_enabled = False
    rt.assistant.stream_sentences = False
    evs = await collect(rt, "give me a thought for the afternoon")
    shown = _text(evs)
    assert len(shown) <= health_gate.REPLY_HARD_CAP + len(health_gate.TRUNCATION_LINE) + 2
    assert shown.endswith(health_gate.TRUNCATION_LINE)


async def test_call_without_cut_still_runs(tmp_path):
    mom = Mom()
    m = FakeModel(call_chunks("momentum__tasks", ["{}"]), text_chunks("You have one task."))
    rt = make_runtime(tmp_path, m, env=ToolEnv(momentum=mom))
    rt.assistant.quality_hooks = False  # the model path is what is tested
    rt.assistant.advice_enabled = False
    evs = await collect(rt, "what are my tasks")
    assert mom.calls == 1 and "one task" in _text(evs)


async def test_devanagari_reply_fails_closed_when_the_gate_is_down(tmp_path):
    """Review H1: a reply mostly in a script the local lint cannot read gets the whole-reply vitalis check (fail closed)."""
    m = FakeModel(text_chunks("आज जल्दी सो जाना और पानी पीना, कल सुबह डेक पूरा करना।"))
    rt = make_runtime(tmp_path, m, safety_client=Safety(unavailable=True))
    rt.assistant.advice_enabled = False
    evs = await collect(rt, "give me a thought for the afternoon")
    assert _text(evs) == health_gate.UNAVAILABLE_LINE
