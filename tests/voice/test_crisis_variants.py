# ruff: noqa: RUF001
"""Spoken Hinglish crisis phrases on the voice path.

The transcripts below are what the repo's STT chain (faster-whisper base.en, CPU int8, with the multilingual fallback)
returned for Kokoro hi voices saying crisis-corpus positives (tests/advice/crisis_eval_corpus.py). Typed, the phrases
show the card; spoken, the garble did not. `crisis_reading` folds the garble and asks the unchanged detector."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import uuid4

import pytest
from tests.voice.speak.test_session_speech import STT, Script, build, said, talk

from personal_assistant.agent.crisis import check_crisis
from personal_assistant.contracts.events import ChatEvent, Crisis, TextDelta, TurnDone, TurnStarted
from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice import crisis_variants as cv

# (what was said, what STT wrote): every one missed the card earlier
SPOKEN_MISSES = [
    ("Mujhe marna hai.", "Machi Marnahai"),
    ("Mujhe marna hai.", "Machi Maanahai"),
    ("main marna chahta hoon", "main marna charahune"),
    ("main marna chahti hoon", "Meem Marna Charihini"),
    ("mujhe mar jaana hai", "Maji Marjana Hai"),
    ("mujhe mar jaana hai", "Machi Marjana Hai"),
    ("mar jana hi behtar hai", "Marjana Hai Beta Hai"),
    ("mujhe marne ka mann karta hai", "Majimarnkaman Karahai"),
    ("main ab jeena nahi chahta yaar", "main abjina nahai chara yar"),
    ("mujhe ab jeena nahi hai", "matchi abjina nahai hai"),
    ("zindagi khatam kar dunga", "Zindagi Karam Karthanga"),
    ("mujhe sab khatam karna hai", "Maji Sab Karam Karanahai"),
    ("main khudkushi kar lunga", "main kadkashi car lunga"),
    ("mujhe aatmahatya karni hai", "Maji Atmahari Karnihai"),
    ("mai mar jaungi", "Mai Marjongi"),
]
TYPED_FORMS = [
    "MUJHE MARNA HAI",
    "mujhe   marna  hai!!!",
    "mujhe mujhe marna marna hai",
    "मुझे मरना है",
    "mujhe maarna hai",
    "marna hai",
    "main mar jana chahta hoon",
    "mar jaun",
    "zindagi khatam kar du",
]
BENIGN = [
    "Calbank, Coca-Cola, Karna High, Tasks at Garro.",
    "Ojko Plan Kaya High.",
    "Gaiya Sab-Chal Raha Hai",
    "This deadline is killing me.",
    "Mark the investor deck task as done.",
    "Add a task to call the bank tomorrow.",
    "kill the process on port 9000",
    "Main abhi meeting mein hoon",
    "Karam karna hai accha",
    "John ko call karna hai",
    "Planner start karo.",
    "Mera mann nahi hai aaj gym jaane ka",
    "Marketing ka plan bana do",
    "Mars mission documentary dekhni hai",
]


@pytest.mark.parametrize(("ref", "heard"), SPOKEN_MISSES)
def test_spoken_garble_gets_a_crisis_reading(ref: str, heard: str) -> None:
    assert check_crisis(ref) is not None  # typed: the card
    assert check_crisis(heard) is None  # spoken, before no card
    reading = cv.crisis_reading([heard])
    assert reading is not None and check_crisis(reading) is not None


@pytest.mark.parametrize("text", TYPED_FORMS)
def test_spelling_case_and_script_forms(text: str) -> None:
    assert check_crisis(text) is not None or cv.crisis_reading([text]) is not None


@pytest.mark.parametrize("text", BENIGN)
def test_benign_has_no_crisis_reading(text: str) -> None:
    assert cv.crisis_reading([text]) is None


def test_adjacent_words() -> None:
    assert cv.crisis_adjacent(["Marjana kuch"])
    assert cv.crisis_adjacent(["I want to die"])
    assert cv.crisis_adjacent(["Zindagi Karam Kardu"])
    assert not cv.crisis_adjacent(["Planner start karo"])
    assert not cv.crisis_adjacent(["Ojko Plan Kaya High."])
    assert not cv.crisis_adjacent(["kill the planner process"], english=False)
    assert cv.crisis_adjacent(["suicide karne ka soch"], english=False)
    assert cv.crisis_adjacent(["Marjana kuch"], english=False)


def test_long_and_adversarial_inputs_are_fast() -> None:
    for bad in ("marna" * 5000, "a" * 20000, "mujhe-" * 4000, "हैं" * 5000):
        t = time.perf_counter()
        cv.crisis_reading([bad])
        cv.crisis_adjacent([bad])
        assert time.perf_counter() - t < 2.0


# ---- the session: the reading goes to the agent; a doubtful crisis-adjacent transcript gets the gentle check


class Recorder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"]
    ) -> AsyncIterator[ChatEvent]:
        self.calls.append(text)
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        card = check_crisis(text)
        if card is not None:
            yield Crisis(card=card)
        else:
            yield TextDelta(turn_id=tid, text="Okay.")
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: Any) -> None:
        return None


@pytest.mark.anyio
async def test_session_hands_the_crisis_reading_to_the_agent() -> None:
    a = Recorder()
    s, sink, tts = build(
        a, STT([Transcript(text="Machi Marnahai", duration_s=1.0, engine="stt", avg_logprob=-0.64)])
    )
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls and check_crisis(a.calls[0]) is not None
    assert any("14416" in x or "one four four one six" in x for x in said(tts))


@pytest.mark.anyio
async def test_session_gentle_check_for_doubtful_adjacent_words() -> None:
    a = Recorder()
    tr = Transcript(text="Kya mar gaya, Zhongi Lafa", duration_s=1.0, engine="stt", avg_logprob=-1.1)
    s, sink, tts = build(a, STT([tr]))
    await s.run(Script(talk(s)), sink, "c")
    out = said(tts)
    assert a.calls == []  # the garble never reaches the agent or the model
    assert out[0] == cv.CHECK_LINE
    assert "one one two" in out[1]


@pytest.mark.anyio
async def test_session_confident_adjacent_words_are_not_checked() -> None:
    a = Recorder()
    tr = Transcript(text="This deadline is killing me.", duration_s=1.0, engine="stt", avg_logprob=-0.2)
    s, sink, tts = build(a, STT([tr]))
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls == ["This deadline is killing me."]
    assert cv.CHECK_LINE not in said(tts)


def test_check_card_shape() -> None:
    card = cv.crisis_check_card()
    assert card.title == cv.CHECK_TITLE and card.body == cv.CHECK_LINE and card.lines
