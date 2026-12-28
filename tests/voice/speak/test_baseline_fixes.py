"""Fixes from the first measured baseline: dates, zone names, crisis line, filler clock, hotwords."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import numpy as np
import pytest

from personal_assistant.agent.crisis import CARD
from personal_assistant.contracts.events import Crisis, TurnDone, TurnStarted
from personal_assistant.contracts.fakes import FakeAudioSink, FakeTTS, FakeVAD
from personal_assistant.voice.session import CACHED_PHRASES, SessionConfig, VoiceSessionImpl
from personal_assistant.voice.speak import hotwords as hw
from personal_assistant.voice.speak.crisis_line import crisis_sentences
from personal_assistant.voice.speak.normalise import TrustedText, normalise_for_speech

from .test_session_speech import STT, Script, talk

pytestmark = pytest.mark.anyio
THU = date(2026, 12, 10)


def Any_(x: Any) -> Any:  # noqa: N802 - the fakes satisfy AssistantService structurally
    return x


def n(t: str, today: date = THU) -> str:
    return normalise_for_speech(t, today=today)


def test_past_month_day_is_not_given_a_guessed_weekday() -> None:
    assert n("We met on 15 January") == "We met on fifteenth January"
    assert n("It happened March 3rd") == "It happened third March"


def test_past_month_day_in_upcoming_text_means_next_year() -> None:
    out = n("Renewal is due 15 January")
    assert out == "Renewal is due Friday, fifteenth January twenty twenty-seven"  # 15 Jan 2027 is a Friday
    assert n("Remind me about Jan 15") == "Remind me about Friday, fifteenth January twenty twenty-seven"


def test_future_and_explicit_year_dates_unchanged() -> None:
    assert n("due 17 Dec") == "due Thursday, seventeenth December"
    assert n("on 15 January 2027") == "on Friday, fifteenth January twenty twenty-seven"
    assert n("on 15 January 2025") == "on Wednesday, fifteenth January twenty twenty-five"


def test_zone_abbreviation_and_weekday_abbreviation_in_reminder_line() -> None:
    assert n("Reminder: call Ravi, Fri 02:51 IST") == "Reminder: call Ravi, Friday two fifty-one A M"
    assert n("at 4:30 PM IST sharp") == "at four thirty P M sharp"
    assert n("at 4:30 PM (IST)") == "at four thirty P M"
    assert "I S T" not in n("Fri 14:05 IST")
    assert n("The IST zone") == "The I S T zone"  # a bare zone name with no time is still spelled


def test_other_zone_is_kept() -> None:
    assert n("at 4:30 PM PST") == "at four thirty P M PST"


def test_crisis_line_has_the_numbers_spoken_digit_by_digit() -> None:
    parts = crisis_sentences(CARD.body, CARD.lines, CARD.title)
    said = " ".join(normalise_for_speech(p, strip_approval=False) for p in parts)
    assert "one four four one six" in said and "one one two" in said
    assert "one, eight zero zero, eight nine one, four four one six" in said  # printed groups (crisis v7)
    assert "http" not in said and not any(c.isdigit() for c in said)
    assert "not sent to the assistant model" in said
    assert all(isinstance(p, TrustedText) for p in parts)


def test_crisis_body_numbers_are_not_read_as_quantities() -> None:
    parts = crisis_sentences(CARD.body, CARD.lines, CARD.title)
    # crisis v7: the body is spoken one short sentence at a time; the numbers sentence is one of them
    first = " ".join(
        normalise_for_speech(p, strip_approval=False)
        for p in parts[: parts.index("Here are the numbers again.")]
    )
    assert "fourteen thousand" not in first and "one hundred" not in first
    assert "one four four one six" in first and "one one two" in first


class CrisisAssistant:
    async def run_turn(self, conversation_id: str, text: str, *, source: str) -> Any:
        import uuid

        tid = uuid.uuid4()
        yield TurnStarted(turn_id=tid)
        yield Crisis(card=CARD)
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: Any) -> None:
        return None


async def test_session_speaks_the_crisis_numbers() -> None:
    tts = FakeTTS()
    s = VoiceSessionImpl(
        vad=FakeVAD(), stt=STT(["i want to hurt myself"]), tts=tts, assistant=Any_(CrisisAssistant())
    )
    await s.run(Script(talk(s)), FakeAudioSink(), "c")
    said = " ".join(x for x in tts.sentences if x not in CACHED_PHRASES)
    assert "one four four one six" in said and "one one two" in said


class SlowAssistant:
    def __init__(self, delay: float) -> None:
        self.delay = delay

    async def run_turn(self, conversation_id: str, text: str, *, source: str) -> Any:
        import uuid

        from personal_assistant.contracts.events import TextDelta

        tid = uuid.uuid4()
        yield TurnStarted(turn_id=tid)
        await asyncio.sleep(self.delay)
        yield TextDelta(turn_id=tid, text="Here you go.")
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: Any) -> None:
        return None


class SlowSTT(STT):
    """Recognition takes a while (as measured: ~0.5 s) after the end of speech."""

    def transcribe(self, audio: Any, *, language: str = "en", hotwords: Any = None) -> Any:
        import time

        time.sleep(0.3)
        return super().transcribe(audio, language=language, hotwords=hotwords)


async def test_filler_clock_starts_at_end_of_speech_not_after_recognition() -> None:
    """Filler due 0.4 s after the end of speech; recognition alone takes 0.3 s, the model 0.7 s."""
    plays: list[float] = []
    loop = asyncio.get_running_loop()

    class TimedSink(FakeAudioSink):
        async def play(self, utterance_id: int, pcm: Any, fmt: Any) -> None:
            plays.append(loop.time() - t0[0])
            await super().play(utterance_id, pcm, fmt)

    sink = TimedSink()
    s = VoiceSessionImpl(
        vad=FakeVAD(),
        stt=SlowSTT(["slow"]),
        tts=FakeTTS(),
        assistant=Any_(SlowAssistant(0.7)),
        config=SessionConfig(ack_after_s=0.4, still_after_s=9, long_after_s=19),
    )
    t0 = [0.0]

    async def mark() -> None:
        t0[0] = loop.time()

    await s.run(
        Script([s.ptt_down, *[np.zeros(512, dtype=np.float32)] * 10, mark, s.ptt_up, _idle(s)]), sink, "c"
    )
    assert plays, "no filler played"
    assert (
        0.35 <= plays[0] <= 0.62
    )  # ~0.4 s after the release; if it started after recognition it would be ~0.7 s


def _idle(s: VoiceSessionImpl) -> Any:
    async def idle() -> None:
        for _ in range(500):
            if not s.busy:
                return
            await asyncio.sleep(0.01)

    return idle


def test_hotwords_include_router_command_words() -> None:
    got = hw.hotword_list()
    for w in ("mark", "done", "snooze", "remind", "gym"):
        assert w in got


@pytest.mark.parametrize(
    ("heard", "want"),
    [
        ("Market done", "mark it done"),
        ("Marks and deck done", "mark send deck done"),
        ("by milk tomorrow", "buy milk tomorrow"),
        ("Mark's send deck done", "mark send deck done"),
        ("Marks end deck done", "mark send deck done"),
        ("Mark's done", "Mark's done"),
        ("Mark's report is done", "Mark's report is done"),
        ("remind me to go to the Jim at 6", "remind me to go to the gym at 6"),
        ("log Jim session", "log gym session"),
        ("Jim workout tomorrow", "gym workout tomorrow"),
        ("Jim called about the deck", "Jim called about the deck"),
        ("tell Jim the deck is done", "tell Jim the deck is done"),
        ("the stock market done well", "the stock market done well"),  # only at the start of an utterance
    ],
)
def test_command_corrections(heard: str, want: str) -> None:
    assert hw.correct_transcript(heard) == want
    assert hw.correct_transcript(want) == want


def test_past_tense_text_keeps_this_year_even_with_upcoming_words() -> None:
    assert n("The meeting was on 15 January") == "The meeting was on fifteenth January"
    assert n("Rent was paid by me on March 3rd") == "Rent was paid by me on third March"
    assert n("Your renewal expired on 15 January") == "Your renewal expired on fifteenth January"
    assert n("I submitted it on 2 Feb") == "I submitted it on second February"
    assert n("The deadline passed on 15 January") == "The deadline passed on fifteenth January"
    assert n("Renewal is due 15 January") == "Renewal is due Friday, fifteenth January twenty twenty-seven"


def test_recently_past_yearless_date_in_upcoming_text_is_not_rolled_to_next_year() -> None:
    # "Due Thursday 9 December" said once came out as "... twenty twenty-seven" (heard "20 27")
    today = date(2026, 12, 11)
    out = n("Your deadline is Thursday 9 December", today)
    assert "twenty" not in out and "2027" not in out and "ninth December" in out
    assert "twenty twenty-seven" not in n("Due 1 December", today)
    assert n("Renewal is due 15 January", today).endswith(
        "twenty twenty-seven"
    )  # a far-past date still rolls over


@pytest.mark.parametrize(
    ("heard", "want"),
    [
        ("kal ke liye remind me to pay rent", "tomorrow remind me to pay rent"),
        ("remind me kal at 5 pm", "remind me tomorrow at 5 pm"),
        ("Kal", "tomorrow"),
        ("Kalkili AI task at Caro", "tomorrow task at Caro"),  # measured mishearings of "kal ke liye"
        ("Calkelei task at Caro", "tomorrow task at Caro"),
        ("Kalki Lei task add Caro", "tomorrow task add Caro"),
        ("Calkeliye Task Adcaro", "tomorrow Task Adcaro"),
        ("Calcili AI task at Caro", "tomorrow task at Caro"),
        ("keelyi task ad caro, call CA.", "tomorrow task ad caro, call CA."),
        ("kee, lei, task, add, carol, call, see,", "tomorrow, task, add, carol, call, see,"),
        ("Kalkiliitascad Karo, call CA", "tomorrow Karo, call CA"),
        ("Keel the boat", "Keel the boat"),
        ("Calcium is low", "Calcium is low"),
        ("Cal Newport wrote it", "Cal Newport wrote it"),
        ("call Ravi", "call Ravi"),
        ("Kalki is a film", "Kalki is a film"),
    ],
)
def test_hinglish_kal_means_tomorrow(heard: str, want: str) -> None:
    assert hw.correct_transcript(heard) == want
