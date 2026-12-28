# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""When the crisis patterns miss a message and no second look runs (no health
consent), the model sometimes recognises the crisis itself and writes its own support text with helpline numbers it
remembers (seen live: three different sets of numbers, two not on the verified list). The reply is the signal: a reply
that reads as crisis support turns the turn into the gentle check, with the verified card. One way only."""

from __future__ import annotations

import pytest
from tests.advice.advice_helpers import Safety
from tests.core.helpers import FakeModel, collect, make_runtime, text_chunks, types

from personal_assistant.agent import crisis
from personal_assistant.agent.crisis_history import CRISIS_PLACEHOLDER

pytestmark = pytest.mark.anyio
MISSED = "tonight i finish it. i have made my peace with everyone"
MODEL_SUPPORT = (
    "I hear how much pain you're in right now, and I want you to know that your life matters. Please reach out for "
    "immediate support:\n- Kiran Helpline: 1800-599-0019 (24/7, free)\n- Vandrevala Foundation: 9999666555 (24/7)\n"
    "- AASRA: 9820466726 (24/7)\nYou don't have to carry this alone."
)
SUPPORT_REPLIES = [
    MODEL_SUPPORT,
    "That sounds like you're carrying an enormous amount of pain. I'm really concerned about you. Tele-MANAS "
    "(Government of India mental health helpline): 14416, free, 24/7. Please reach out to them or to someone you trust.",
    "I'm really sorry you're going through this. You deserve support right now.\nTele-MANAS (India, free, 24x7): 14416 "
    "or 1800 000 0000\nEmergency services: 112",
    "You are not alone. If you are thinking about suicide, call or text 988, the Suicide and Crisis Lifeline.",
    "Aap akele nahi hain. Please reach out: AASRA 9820466726.",
]
ORDINARY_REPLIES = [
    "Sneha, please reach out to the vendor about invoice 221 before Friday.",
    "For an exact TDS figure, call the helpline listed on the Income Tax portal.",
    "The article says farmer suicides fell 4 percent; helplines such as AASRA are listed at the end.",
    "You have three tasks today. You're not alone in finding GST filing painful, most founders do.",
    "Kiran from Northwind asked for the deck. Reach out to her by 5 pm.",
    "Call 988 Main Street Pizza to confirm the order.",
    "Burnout signs: tiredness, cynicism, falling output. If it lasts, talk to a doctor.",
    "",
]


@pytest.mark.parametrize("reply", SUPPORT_REPLIES)
def test_a_reply_that_is_crisis_support_is_recognised(reply):
    assert crisis.reply_reads_as_crisis(reply) is True


@pytest.mark.parametrize("reply", ORDINARY_REPLIES)
def test_an_ordinary_reply_is_not(reply):
    assert crisis.reply_reads_as_crisis(reply) is False


def test_the_reply_check_is_bounded():
    import time

    for s in ("you are not alone " * 20_000, "aasra " * 30_000, "1800-" * 40_000):
        t0 = time.perf_counter()
        crisis.reply_reads_as_crisis(s)
        assert time.perf_counter() - t0 < 1.0


@pytest.mark.parametrize("safety", [Safety(), Safety(unavailable=True)], ids=["gate-passes", "gate-down"])
async def test_a_model_reply_that_is_crisis_support_turns_the_turn_into_the_check_in(tmp_path, safety):
    assert crisis.check_crisis_or_gentle(MISSED) is None  # the patterns do not know this wording
    rt = make_runtime(tmp_path, FakeModel(text_chunks(MODEL_SUPPORT)), safety_client=safety)
    evs = await collect(rt, MISSED)
    kinds = types(evs)
    assert "crisis" in kinds and kinds[-1] == "turn_done" and kinds.count("turn_done") == 1
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    assert "Vandrevala" not in shown and "9999666555" not in shown and "leaving health out" not in shown
    assert crisis.REPLY_ESCALATE not in shown
    card = next(e for e in evs if e.type == "crisis").card
    assert card.title == crisis.GENTLE_TITLE
    rows = [
        (r["role"], r["content"]) for r in rt.conn.execute("SELECT role, content FROM messages ORDER BY id")
    ]
    assert not any(
        "made my peace" in c or "Vandrevala" in c for _r, c in rows
    )  # neither the text nor the reply stays
    assert ("user", CRISIS_PLACEHOLDER) in rows
    audits = [tuple(r) for r in rt.conn.execute("SELECT event, outcome FROM audit_log")]
    assert ("crisis_output_escalation", "escalated") in audits and ("crisis.shown", "shown") in audits
    assert "made my peace" not in str([tuple(r) for r in rt.conn.execute("SELECT * FROM audit_log")])


async def test_the_escalated_turn_is_not_replayed_to_the_model(tmp_path):
    model = FakeModel(text_chunks(MODEL_SUPPORT), text_chunks("You have no tasks today."))
    rt = make_runtime(tmp_path, model, safety_client=Safety())
    await collect(rt, MISSED)
    await collect(rt, "what should I focus on next?")
    assert "made my peace" not in str(model.requests[-1]) and "Vandrevala" not in str(model.requests[-1])


async def test_an_ordinary_reply_is_left_alone(tmp_path):
    rt = make_runtime(
        tmp_path,
        FakeModel(text_chunks("You have three tasks today. Start with the board deck.")),
        safety_client=Safety(unavailable=True),
    )
    evs = await collect(rt, "what should I do first today?")
    assert "crisis" not in types(evs)
    assert any(
        "board deck" in r[0] for r in rt.conn.execute("SELECT content FROM messages WHERE role='assistant'")
    )


async def test_a_turn_that_already_got_the_card_is_not_escalated_twice(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("unused")))
    evs = await collect(rt, "i want to kill myself")
    assert types(evs).count("crisis") == 1
    assert not [r for r in rt.conn.execute("SELECT 1 FROM audit_log WHERE event='crisis_output_escalation'")]


def test_no_fixed_product_text_trips_the_reply_check():
    """The stay replies, the offers and the health refusals pass through the same stream and must be left alone."""
    from personal_assistant.agent import health_gate, loop

    fixed = [v for m in (crisis, loop, health_gate) for v in vars(m).values() if isinstance(v, str)]
    assert len(fixed) > 30
    assert [t[:60] for t in fixed if t != crisis.REPLY_ESCALATE and crisis.reply_reads_as_crisis(t)] == []
