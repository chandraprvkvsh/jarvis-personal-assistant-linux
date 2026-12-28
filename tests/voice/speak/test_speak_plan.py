"""Voice speak plan for advice and ritual replies: the answer is spoken first, then at most one short
line about sources that were missing, then "There's more on screen." only when the answer itself was cut.

The texts below are the shapes the independent voice-loop test captured (T03 "what should I focus on today?", T09
"how should I prepare for my investor meeting on Friday?", T05 "give me a weekly review"), with the advice layer's
own status lines (agent/advise.py DOWN_LINE, the privacy tail, the health gate's unavailable line)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import uuid4

import pytest
from tests.voice.speak.test_session_speech import STT, Script, build, said, talk

from personal_assistant.agent.advise import DOWN_LINE
from personal_assistant.agent.health_gate import UNAVAILABLE_LINE
from personal_assistant.contracts.events import (
    ChatEvent,
    TextDelta,
    Thinking,
    ToolStarted,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.tools import ActionRecord, RiskTier
from personal_assistant.voice.speak.plan import SpeakPlan, is_status_line, status_summary

pytestmark = pytest.mark.anyio

DOWN3 = " ".join(DOWN_LINE[k] for k in ("balance", "business_hub", "focus_shield"))
PRIVATE = "I left out 1 private item because of your privacy settings."
T03 = (
    f"{DOWN3} It is already late, so tomorrow morning is the better window. I would start with the consulting rate and "
    "offer tasks, since they are overdue and directly support your goal of finding two more gigs [c2][c6][c7]. The "
    "birthday gift for your sister is also past due, so that is worth a quick errand too [c5]. Shall I suggest a short "
    f"morning block for those? {PRIVATE}"
)
T09 = (
    f"{DOWN3} I don't have any context items about an investor meeting, so I can't help you prepare for it. The sources "
    f"I do have cover your goals, tasks, and projects. {PRIVATE}"
)
WEEKLY = (
    "This week you closed the pricing page and sent two proposals. The investor deck slipped to next week. "
    f"Next, block Monday morning for the deck. {UNAVAILABLE_LINE}"
)


class AdviceAssistant:
    """Streams `text` in small deltas after the advice Thinking event (or a weekly-review tool call)."""

    def __init__(self, text: str, *, phase: Literal["advice", "ritual", "plain"] = "advice") -> None:
        self.text, self.phase = text, phase

    async def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"]
    ) -> AsyncIterator[ChatEvent]:
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        if self.phase == "advice":
            yield Thinking(turn_id=tid, elapsed_s=0.0, phase="advice")
        elif self.phase == "ritual":
            yield ToolStarted(
                action=ActionRecord(
                    id=uuid4(), turn_id=tid, tool="ops.weekly_review", args={}, preview="weekly review",
                    tier=RiskTier.READ, status="running", created_utc=int(time.time()),
                )
            )  # fmt: skip
        step = 17
        for i in range(0, len(self.text), step):
            yield TextDelta(turn_id=tid, text=self.text[i : i + step])
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: Any) -> None:
        return None


async def _plan(text: str, phase: Literal["advice", "ritual", "plain"] = "advice") -> list[str]:
    s, sink, tts = build(AdviceAssistant(text, phase=phase), STT(["what should I focus on today"]))
    await s.run(Script(talk(s)), sink, "c")
    return said(tts)


async def test_t03_answer_first_then_one_source_line_then_more() -> None:
    out = await _plan(T03)
    assert out[0].startswith("It is already late"), out
    assert not any("unreachable" in x.lower() for x in out), out
    assert not any("private item" in x for x in out[:3]), out
    status = [x for x in out if "offline" in x]
    assert status == ["Three sources were offline."], out
    assert out[-1] == "There's more on screen."
    assert out.index(status[0]) > 0
    answer = out[: out.index(status[0])]
    assert len(answer) <= 3 and sum(len(x.split()) for x in answer) <= 45, answer


async def test_t09_answer_first() -> None:
    out = await _plan(T09)
    assert out[0].startswith("I don't have any context items about an investor meeting"), out
    assert out[1].startswith("The sources I do have"), out
    assert out[2] == "Three sources were offline.", out
    assert "There's more on screen." not in out, out  # nothing of the answer was cut


async def test_weekly_review_answer_first_and_health_line_last() -> None:
    out = await _plan(WEEKLY, phase="ritual")
    assert out[0].startswith("This week you closed the pricing page"), out
    assert out[-1] == "Health is left out: its safety check is offline.", out
    assert UNAVAILABLE_LINE not in out


async def test_status_only_reply_is_still_spoken() -> None:
    """T05 as captured: the gate replaced the whole review with its fixed line (fail closed); voice says that line."""
    out = await _plan(UNAVAILABLE_LINE, phase="ritual")
    assert out == [UNAVAILABLE_LINE]


async def test_plain_reply_says_the_answer_first_and_the_note_once() -> None:
    """The file-audio run heard "Balance unreachable... Work pipeline
    unreachable... There's more on screen." on T03/T09 and never the answer. The note now follows the answer."""
    out = await _plan(f"{DOWN_LINE['balance']} Done, the task is added.", phase="plain")
    assert " ".join(out) == "Done, the task is added. One source was offline.", out


MODEL_NOTES = (
    "Balance unreachable. Work pipeline unreachable. Start with the investor deck this morning, since it is due "
    "Friday. Then send the two follow-ups you promised Meera. After lunch, clear the invoices. Keep the evening free. "
    "Balance unreachable."
)


@pytest.mark.parametrize("phase", ["plain", "advice"])
async def test_model_written_notes_do_not_use_up_the_cap(phase: Literal["advice", "plain"]) -> None:
    out = await _plan(MODEL_NOTES, phase=phase)
    joined = " ".join(out)
    assert joined.startswith("Start with the investor deck"), out  # the first audible words are the answer
    assert "unreachable" not in joined.lower(), out
    assert [x for x in out if "offline" in x] == ["Two sources were offline."], (
        out
    )  # once, although written three times
    assert out[-1] == "There's more on screen."  # the answer itself was cut at the cap
    answer = " ".join(out[: out.index("Two sources were offline.")])
    assert answer.count(".") <= 3 and len(answer.split()) <= 60, out


async def test_assist_note_is_held_until_after_the_answer() -> None:
    text = "I couldn't reach the Planner, so this may be missing things. Your day is clear until the three P M call."
    out = await _plan(text, phase="plain")
    assert " ".join(out).startswith("Your day is clear"), out
    assert out[-1] == "One source was offline.", out


async def test_a_reply_that_is_only_notes_is_still_spoken() -> None:
    out = await _plan("Balance unreachable. Work pipeline unreachable.", phase="plain")
    assert out == ["Balance unreachable.", "Work pipeline unreachable."], out


async def test_an_ordinary_first_sentence_still_starts_early() -> None:
    """The early first chunk (three words) is kept for answers that do not open with a note."""
    out = await _plan("Sure, here is the plan for today. First the deck.", phase="plain")
    assert len(out[0].split()) <= 3, out


def test_status_lines_recognised() -> None:
    for line in DOWN_LINE.values():
        assert is_status_line(line)
    assert is_status_line(PRIVATE) and is_status_line(
        "I left out 3 private items because of your privacy settings."
    )
    assert is_status_line(UNAVAILABLE_LINE)
    assert is_status_line("Some of this is more than a week old.")
    for free in (
        "Balance unreachable.",
        "Work pipeline unreachable.",
        "The planner is offline right now.",
        "Balance and Work pipeline are unreachable.",
        "Note: Health log unavailable.",
        "I couldn't reach the Planner, so this may be missing things.",
        "I could not reach your Work pipeline right now.",
    ):
        assert is_status_line(free), free
    for answer in (
        "The planner shows three tasks due today.",
        "Balance is the first thing to fix this week.",
        "I couldn't reach a decision on the pricing, so let's talk it through.",
        "Work on the deck is not available to delegate, so do it yourself.",
    ):
        assert not is_status_line(answer), answer
    assert not is_status_line("Balance your week by moving the deck review to Monday.")
    assert not is_status_line("The planner is unreachable because the laptop was asleep, so restart it.")


@pytest.mark.parametrize(
    ("lines", "want"),
    [
        ([DOWN_LINE["balance"]], "One source was offline."),
        ([DOWN_LINE["balance"], DOWN_LINE["notes"]], "Two sources were offline."),
        ([DOWN_LINE["balance"], UNAVAILABLE_LINE], "One source was offline, and health is left out."),
        ([PRIVATE], "One private item was left out."),
        (["Some of this is more than a week old."], "Some of this is more than a week old."),
        ([], None),
    ],
)
def test_status_summary(lines: list[str], want: str | None) -> None:
    assert status_summary(lines) == want


def test_plan_unit_more_only_when_answer_cut() -> None:
    p = SpeakPlan(max_sentences=3, max_words=45)
    spoken = [x for x in (p.feed(s) for s in [DOWN_LINE["balance"], "Do the deck first.", PRIVATE]) if x]
    assert spoken == ["Do the deck first."]
    assert p.finish() == ["One source was offline."]
