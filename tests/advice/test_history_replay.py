# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""History replay redaction (open item from the planner-privacy pass).

With health/relationship consent granted, the context pack sends private items to the model only as counts. But an earlier
assistant reply that QUOTED a private item was replayed verbatim from chat history on every later turn (and fed to the
conversation summariser). Now a stored assistant message whose `message_context` marks an included health or relationship
item is replayed as a count line only, the same rule as the context pack."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from personal_assistant.memory import message_context

from .advice_helpers import make_adv_rt, say
from .conftest import Model, text_chunks

CANARY_H = "CANARY-REPLAY-HEALTH-81"
CANARY_R = "CANARY-REPLAY-REL-82"
RAW_OK = "RAWOK-REPLAY-GENERAL-83"


def _pack(*items):
    return SimpleNamespace(
        items=[
            SimpleNamespace(cid=f"c{i + 1}", source=s, ref=r, category=c) for i, (s, r, c) in enumerate(items)
        ],
        withheld=[],
    )


def _seed(rt, cid="c"):
    a = rt.assistant
    a._ensure_conv(cid, "Conversation")
    a._save(cid, "user", "how have I been sleeping")
    m1 = a._save(
        cid, "assistant", f"You slept badly on three nights, the doctor note says {CANARY_H}.", tainted=True
    )
    message_context.record_context(
        rt.conn, m1, _pack(("balance", "sleep", "health"), ("momentum", "task:1", "startup"))
    )
    a._save(cid, "user", "and with Ana?")
    m2 = a._save(cid, "assistant", f"You noted a rough patch with Ana {CANARY_R}.", tainted=True)
    message_context.record_context(
        rt.conn, m2, _pack(("memory", "m7", "relationship"), ("memory", "m8", "relationship"))
    )
    a._save(cid, "user", "what about work")
    m3 = a._save(cid, "assistant", f"Two tasks are open {RAW_OK}.", tainted=True)
    message_context.record_context(rt.conn, m3, _pack(("momentum", "task:2", "startup")))


@pytest.mark.anyio
async def test_planner_turn_replays_private_answers_as_counts_only(tmp_path):
    model = Model(text_chunks("Okay."))
    rt, _ = make_adv_rt(tmp_path, model=model)
    _seed(rt)
    rt.assistant.quality_hooks = False  # the planner path is what is tested (answers this without a model)
    await say(rt, "what is on my plate this afternoon")
    body = "\n".join(json.dumps(r) for r in model.requests)
    assert model.requests, "expected a model call"
    assert CANARY_H not in body and CANARY_R not in body
    assert RAW_OK in body  # an answer built from general/startup items only is replayed as before
    assert "1 saved health note on file; the details stay private" in body
    assert "2 saved relationship notes on file; the details stay private" in body


def test_history_helper_redacts_only_private_assistant_messages(tmp_path):
    rt, _ = make_adv_rt(tmp_path)
    _seed(rt)
    hist = rt.assistant._history("c")
    blob = json.dumps(hist)
    assert CANARY_H not in blob and CANARY_R not in blob and RAW_OK in blob
    assert [h["role"] for h in hist] == ["user", "assistant"] * 3
    assert hist[0]["content"] == "how have I been sleeping"  # the user's own words are untouched


@pytest.mark.anyio
async def test_summariser_input_is_redacted_too(tmp_path):
    rt, _ = make_adv_rt(tmp_path)
    _seed(rt)
    seen = []

    class LLM:
        async def stream(self, messages, tools):
            seen.append(json.dumps(messages))
            yield "text", "summary"

    s = rt.assistant.summarizer
    s.llm, s.keep, s.threshold = LLM(), 0, 0
    assert await s.run("c")
    assert seen and CANARY_H not in seen[0] and CANARY_R not in seen[0] and RAW_OK in seen[0]
