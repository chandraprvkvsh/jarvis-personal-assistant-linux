# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A general how-to question is not a question about the user's data.

Live on main ffb83ff: "how do I kill a stuck python process on linux" got a correct answer from the model, which was
held back because "stuck" is a data word and "how" asks; the model was sent to "look it up", had nothing to look up,
and the user was told "I could not look that up just now, so I will not guess." The guard stays for every
question about tasks, deals, deadlines, reminders, goals and the user's day."""

from __future__ import annotations

import pytest

from personal_assistant.agent.loop import NO_LOOKUP, general_howto, wants_lookup

from .helpers import FakeModel, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio

GENERAL = [
    "how do I kill a stuck python process on linux",
    "how to focus a camera lens manually",
    "why is the top of a mountain colder than the bottom",
    "how can you tell which rust crate is the biggest in a build",
    "explain how the next token is picked in a transformer?",
]
DATA = [
    "what is due this week",
    "what's overdue",
    "how many tasks are stuck",
    "how do I stand on my goals this week",
    "why is the Globex deal stuck?",
    "what's next",
    "what is important today",
    "which follow-ups are the oldest",
    "how many days until the fellowship deadline",
    "how do my reminders look today",
    "what did I tell you about the top priority",
    "explain my pipeline?",
    "how is my focus today",
    "how do we stand on investors",
]


@pytest.mark.parametrize("text", GENERAL)
def test_general_how_to_needs_no_lookup(text):
    assert general_howto(text) and not wants_lookup(text)


@pytest.mark.parametrize("text", DATA)
def test_data_questions_still_need_a_lookup(text):
    assert not general_howto(text) and wants_lookup(text)


async def test_general_how_to_answer_is_shown_with_one_model_call(tmp_path):
    answer = "Find the PID with pgrep python, then kill 1234 or kill -9 1234."
    m = FakeModel(text_chunks(answer))
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "how do I kill a stuck python process on linux")
    out = "".join(e.text for e in evs if e.type == "text_delta")
    assert "pgrep python" in out and NO_LOOKUP not in out and len(m.requests) == 1


def test_general_howto_is_linear():
    import time

    for bad in ("how do I " + "kill " * 20000, "why is " + "a" * 50000, "explain " + "the top " * 20000):
        t0 = time.perf_counter()
        general_howto(bad)
        assert time.perf_counter() - t0 < 0.5
