# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls
"""with guests present nothing built from the user's own details is spoken, and unclear
speech that may write anything is read back whatever its verb."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import numpy as np
import pytest
from tests.voice.test_session import FRAME, wait_for
from tests.voice.test_session_never_silent import make as make_unclear
from tests.voice.test_session_never_silent import tr

from personal_assistant.contracts.events import TextDelta, Thinking, TurnDone, TurnStarted
from personal_assistant.contracts.fakes import FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice.conversation.settings import ConversationSettings
from personal_assistant.voice.session import VoiceSessionImpl
from personal_assistant.voice.speak import readback as rb

pytestmark = pytest.mark.anyio
SECRET = "Your fight with Anu and your insomnia come first."


class Agent:
    """No health tool event anywhere: only the end of the turn says that the answer is the user's own."""

    def __init__(self, private=True, phase="advice", ends=True, on_text=None):
        self.private, self.phase, self.ends, self.on_text = private, phase, ends, on_text

    async def run_turn(self, cid, text, *, source, **kw):
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        if self.phase:
            yield Thinking(
                turn_id=tid,
                elapsed_s=0.0,
                phase=self.phase,
                note="Let me look." if self.phase == "slow" else None,
            )
        yield TextDelta(turn_id=tid, text=SECRET + " Then ")  # an early sentence, and half of the next one
        if self.on_text:
            self.on_text()
        yield TextDelta(turn_id=tid, text="call the counsellor. Sources: https://headache.example.org/x")
        if self.ends:
            yield TurnDone(turn_id=tid, message_id=1, private=self.private)

    async def cancel(self, turn_id):
        return None


async def spoken(agent, guests, texts=("what should I do first",), after=None):
    tts = FakeTTS()
    s = VoiceSessionImpl(
        vad=FakeVAD(), stt=FakeSTT(list(texts)), tts=tts, assistant=agent, settings=VoiceSettings(),
        privacy_lookup=guests, conversation=ConversationSettings(),
    )  # fmt: skip

    class Turns:
        async def frames(self):
            for n in range(len(texts)):
                if n and after:
                    after()
                    tts.sentences.clear()
                await s.ptt_down()
                for _ in range(10):
                    yield FRAME
                await s.ptt_up()
                await asyncio.wait_for(asyncio.gather(s._turn_task, return_exceptions=True), 5)
                await wait_for(lambda: not s._slow.active)

    await s.run(Turns(), FakeAudioSink(), "c")
    return " ".join(tts.sentences).lower()


def leaks(said):
    return [w for w in ("anu", "insomnia", "counsellor", "headache") if w in said]


@pytest.mark.parametrize("phase", ["advice", "slow", None])
async def test_the_owners_own_details_are_not_spoken_with_guests(phase):
    said = await spoken(Agent(phase=phase), lambda: True)
    assert not leaks(said) and "on screen" in said


@pytest.mark.parametrize("phase", ["advice", "slow"])
async def test_an_answer_with_no_end_of_turn_is_not_spoken_with_guests(phase):
    assert not leaks(await spoken(Agent(phase=phase, ends=False), lambda: True))


async def test_an_ordinary_answer_is_spoken_and_so_is_everything_without_guests():
    assert "anu" in await spoken(Agent(private=False), lambda: True)
    assert "anu" in await spoken(Agent(), lambda: False)
    assert "anu" in await spoken(Agent(phase="slow"), lambda: False)


async def test_guests_who_come_while_a_slow_answer_is_made():
    here = []
    assert not leaks(await spoken(Agent(phase="slow", on_text=lambda: here.append(1)), lambda: bool(here)))


@pytest.mark.parametrize("again", ["repeat that", "say that again", "go on", "shorter", "show me the answer"])
async def test_an_earlier_private_answer_is_not_said_again_to_guests(again):
    here = []
    said = await spoken(
        Agent(), lambda: bool(here), ("what should I do first", again), after=lambda: here.append(1)
    )
    assert not leaks(said)


@pytest.mark.parametrize(
    "heard",
    [
        "open a new task to pay Ravi", "do add the rent task", "pay Ravi tomorrow", "jot down the gate code",
        "put eggs on the list", "do the rent task", "what about a task to pay Ravi", "can you stick milk on it",
        "what's due today and pay Ravi", "read 20 pages", "list eggs under groceries", "book the dentist",
        "will you put milk down", "zorp the invoice", "I need to pay Ravi tomorrow", "my list needs milk",
        "why don't you add the rent", "have the rent task done",
    ],
)  # fmt: skip
async def test_unclear_words_that_may_write_are_read_back_whatever_the_verb(heard):
    assert rb.may_write(heard) and not rb.only_reads(heard)
    s, a, tts, _ = make_unclear([tr(heard, -0.7)])
    s._start_turn(np.zeros(16000 * 3, np.float32), ptt=True)
    await s._turn_task
    assert (
        a.texts == []
    )  # nothing runs: read back, or "I didn't catch that" when too doubtful with no plain request in it
    assert tts.said[0].startswith("Did you say") or not rb.plainly_writes(heard)
    s, a, tts, _ = make_unclear([tr(heard, -0.2)])  # the recogniser sounded sure, the room was noisy
    s._noise_db = 0.0
    s._last_tr = tr(heard, -0.2)
    if not s._safe_line_due(heard):
        assert (s._readback(heard)[1] or "").startswith("Did you say")


@pytest.mark.parametrize("heard", ["open a new task to pay Ravi", "do add the rent task"])
async def test_the_two_sentences_of_the_review_are_repeated(heard):
    s, a, tts, _ = make_unclear([tr(heard, -0.7)])
    s._start_turn(np.zeros(16000 * 3, np.float32), ptt=True)
    await s._turn_task
    assert a.texts == [] and tts.said[0].startswith("Did you say")


@pytest.mark.parametrize(
    "heard",
    [
        "what are my tasks today", "what's on today and tomorrow", "do I have any meetings", "show me my reminders",
        "what is the difference between a SAFE and a convertible note", "plan my day", "yes", "no", "thanks",
        "good night", "I had two coffees after lunch", "read my reminders"
    ],
)  # fmt: skip
def test_questions_remarks_and_small_talk_are_not_held_up(heard):
    assert not rb.may_write(heard)
