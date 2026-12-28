"""Spoken-mode addendum (speech-text builder): added to the system prompt only for run_turn(source='voice')."""

from datetime import datetime

import pytest

from personal_assistant.agent.prompt import VOICE_ADDENDUM, system_prompt, voice_addendum, work_on_line

from .helpers import FakeModel, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 10, 9, 0)


def test_addendum_text_and_screen_variants() -> None:
    a = voice_addendum()
    assert "at most 2 short sentences" in a and "about 40 words" in a
    assert "No markdown" in a and "at most one question" in a
    assert "I've put the details on screen." in a
    assert "Want me to read them?" in voice_addendum(screen=False)
    assert "Spoken mode" not in system_prompt(NOW)
    assert system_prompt(NOW, voice=True).endswith(a)
    assert "{more}" not in VOICE_ADDENDUM.format(more="x")


async def test_voice_turn_gets_the_addendum_and_text_turn_does_not(tmp_path) -> None:
    m = FakeModel(text_chunks("Fine."), text_chunks("Fine."), text_chunks("Fine."))
    rt = make_runtime(tmp_path, m)
    await collect(rt, "hello there my friend", source="voice")
    await collect(rt, "hello again my friend", cid="c2", source="text")
    await collect(rt, "hello once more my friend", cid="c3", source="voice")
    sys0 = m.requests[0]["messages"][0]["content"]
    sys1 = m.requests[1]["messages"][0]["content"]
    sys2 = m.requests[2]["messages"][0]["content"]
    assert "Spoken mode" in sys0 and "Spoken mode" not in sys1 and "Spoken mode" in sys2


def test_addendum_forbids_reading_tool_structure_aloud() -> None:
    # day eval: the pipeline answer was spoken as "schema version: one; generated utc: ..." (the raw tool result)
    a = voice_addendum()
    assert "never read field names" in a and "never repeat a tool result" in a


def test_planner_prompt_covers_messy_speech_rules() -> None:
    p = system_prompt(NOW, voice=True)
    # reminders with a clock time go to momentum.add_reminder, never to memory or the clock tools
    assert "momentum.add_reminder" in p and "memory.remember" in p
    assert "never" in p.split("momentum.add_reminder", 1)[1][:400].lower()
    # self-corrections: only the final version counts
    assert "no wait" in p and "final" in p
    # speech that is not for the assistant is ignored with the sentinel, before any tool call
    a = voice_addendum()
    assert "(ignore)" in a and "not meant for you" in a
    # reasoning is never spoken
    assert "never" in a.lower() and "reasoning" in a.lower()
    assert "(ignore)" not in system_prompt(NOW)  # text chat has no such sentinel


@pytest.mark.parametrize(
    "text",
    [
        "Turn this into an agenda, pricing, hiring, and the board update.",
        "turn this into an agenda: pricing, hiring",
        "make this into a list. milk, eggs",
    ],
)
def test_text_carried_in_the_request_is_pointed_out(text: str) -> None:
    line = work_on_line(text)
    assert "is not missing" in line
    assert "pricing" not in line and "milk" not in line  # the user's words never enter the system prompt


@pytest.mark.parametrize(
    "text", ["turn this into an agenda", "Turn this into an agenda.", "what is on my list, today"]
)
def test_no_line_when_no_text_was_given(text: str) -> None:
    assert work_on_line(text) == ""
