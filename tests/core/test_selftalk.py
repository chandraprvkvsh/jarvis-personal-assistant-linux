# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Model self-talk seen live on main 5b154e2 must never reach the user.

"kaise ho jarvis" was answered "This is a simple greeting, not a task request. I should respond naturally and briefly in
a friendly way. No tools needed here." before the greeting; "my favourite colour is teal. what did I just tell you?" was
answered with a made-up "I've saved that preference for you." and then "I cannot call tools. You did not ask me to save
or remember anything. ..." (the claim guard's own push-back, answered aloud)."""

from __future__ import annotations

import pytest
from tests.websearch.helpers import Model, Searx, make_rt, reply, turn

from personal_assistant.agent.reasoning import ReasoningFilter, strip_reasoning

pytestmark = pytest.mark.anyio

GREETING = (
    'The user is greeting me in Hindi/Hinglish - "kaise ho jarvis" means "how are you, Jarvis" in Hindi.\n\n'
    "This is a simple greeting, not a task request. I should respond naturally and briefly in a friendly way. "
    "No tools needed here.\n\n"
    "I should respond in a conversational manner, maybe in Hinglish to match their style, and keep it brief and "
    "direct as per my instructions.\n\n"
    "Sab badhiya! Aap kaise ho?"
)
META = (
    "I cannot call tools. You did not ask me to save or remember anything. You only asked what you told me. I answered "
    "based on your previous message. I will not call memory.remember unless you explicitly ask me to remember or keep "
    "something."
)
CASES = [
    (GREETING, "Sab badhiya! Aap kaise ho?"),
    ("This is a simple greeting, not a task request.\nHello! How can I help?", "Hello! How can I help?"),
    ("No tools needed here.\nAll good, thanks.", "All good, thanks."),
    (META, ""),
    ("The user wants a joke.\nNo tool call is needed for this.\nWhy did the chicken cross the road?",
     "Why did the chicken cross the road?"),
]  # fmt: skip
KEEP = [
    "This is a simple question with a long answer: it depends on the tax slab.",
    "I should mention that the deadline moved to Friday.",
    "No tools are needed to change a tyre: a jack and a wrench come with the car.",
    "I cannot call Sam for you, but I can remind you to.",
    "You did not ask me to remind you, so nothing is set.",
]


@pytest.mark.parametrize(("raw", "want"), CASES)
def test_self_talk_is_removed(raw, want):
    assert strip_reasoning(raw) == want
    f = ReasoningFilter()
    assert ("".join(f.feed(raw[i : i + 4]) for i in range(0, len(raw), 4)) + f.flush()).strip() == want


@pytest.mark.parametrize("raw", KEEP)
def test_ordinary_answers_survive(raw):
    assert strip_reasoning(raw) == raw


async def test_greeting_turn_shows_only_the_greeting(tmp_path):
    rt = make_rt(tmp_path, Model(GREETING), Searx())
    rt.assistant.route_model_enabled = False
    out = reply(await turn(rt, "kaise ho jarvis"))
    assert out.strip() == "Sab badhiya! Aap kaise ho?"


@pytest.mark.parametrize("stream", ["1", "0"])
async def test_recall_in_the_same_message_drops_the_made_up_save_and_never_argues(
    tmp_path, monkeypatch, stream
):
    monkeypatch.setenv("PA_STREAM_SENTENCES", stream)
    model = Model(
        "You told me your favourite colour is teal. Since you said it directly, I've saved that preference for you.",
        META,
    )
    rt = make_rt(tmp_path, model, Searx())
    rt.assistant.route_model_enabled = False
    out = reply(await turn(rt, "my favourite colour is teal. what did I just tell you?"))
    assert "teal" in out and "saved" not in out and "cannot call tools" not in out
    assert out.strip() == "You told me your favourite colour is teal."
    row = rt.conn.execute(
        "SELECT content FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row[0].strip() == "You told me your favourite colour is teal."


async def test_a_claim_with_nothing_else_is_still_sent_back_and_never_shown(tmp_path):
    model = Model("I've saved that for you.", "I've saved that for you.")
    rt = make_rt(tmp_path, model, Searx())
    rt.assistant.route_model_enabled = False
    out = reply(await turn(rt, "my favourite colour is teal. what did I just tell you?"))
    assert "saved" not in out.lower() or "not" in out.lower()


async def test_a_write_request_keeps_the_claim_guard(tmp_path):
    model = Model("I've added the task.", "I've added the task.")
    rt = make_rt(tmp_path, model, Searx())
    rt.assistant.route_model_enabled = False
    out = reply(await turn(rt, "please add something for the thing we discussed"))
    assert "I've added the task" not in out


async def test_memory_within_the_session_is_sent_to_the_model(tmp_path):
    model = Model("Noted.", "Teal.")
    rt = make_rt(tmp_path, model, Searx())
    rt.assistant.route_model_enabled = False
    await turn(rt, "my favourite colour is teal")
    out = reply(await turn(rt, "which colour did I say I like?"))
    assert out.strip() == "Teal."
    sent = [m["content"] for m in model.requests[-1]["messages"] if m["role"] == "user"]
    assert any("teal" in str(c) for c in sent)
