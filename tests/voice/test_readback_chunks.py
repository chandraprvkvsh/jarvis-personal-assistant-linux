"""Approval read-back is synthesised sentence by sentence: the voice-loop test measured ~3.6 s before the
first audio because the whole read-back was one TTS chunk. With CPU Kokoro at ~20 ms of synthesis per character, the
first chunk must be short enough to start under 1.5 s. Fake TTS timing: synthesis cost = characters x 20 ms."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import uuid4

import pytest
from tests.voice.speak.test_session_speech import STT, Script, build, said, talk

from personal_assistant.contracts.events import ApprovalRequired, ChatEvent, TurnDone, TurnStarted
from personal_assistant.contracts.tools import ActionRecord, RiskTier
from personal_assistant.voice.session import split_readback
from personal_assistant.voice.speak.normalise import TrustedText

pytestmark = pytest.mark.anyio
MS_PER_CHAR = 20
# measured with CPU Kokoro int8 at 2 threads while another 2-thread job ran (the slow case): ~0.6 s fixed plus
# ~47 ms per character ("Add a task," 1.10 s; 22 characters 1.41 s; 46 characters 2.27 s; the old 55-58 character first
# chunk 2.6-2.8 s; a whole one-sentence read-back 3.8-4.5 s)
FIXED_S, S_PER_CHAR = 0.6, 0.047
READBACK = TrustedText(
    "Send an email to Priya Sharma with the subject Investor deck for Friday and the body Hi Priya, the deck is "
    "attached. This cannot be undone. To approve, say confirm, followed by the code: maple tiger."
)


class Approval:
    def __init__(self) -> None:
        self.sent_utts: list[int] = []
        self.spoken_items: list[str] = []

    async def heard(self, text: str, tr: Any, *, started_ago: float) -> None:
        return None

    async def readback(self, action: Any, user_text: str = "", turn_id: Any = None) -> str:
        return READBACK

    def spoken(self, text: str) -> None:
        self.spoken_items.append(text)

    def sent(self, utt: int) -> None:
        self.sent_utts.append(utt)


class Assistant:
    async def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"]
    ) -> AsyncIterator[ChatEvent]:
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        rec = ActionRecord(
            id=uuid4(), turn_id=tid, tool="mail.send", args={}, preview="email", tier=RiskTier.CONFIRM,
            status="proposed", created_utc=int(time.time()),
        )  # fmt: skip
        yield ApprovalRequired(action=rec)
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: Any) -> None:
        return None


def test_split_keeps_trust_and_text() -> None:
    parts = split_readback(READBACK)
    assert len(parts) >= 3 and len(parts[0]) <= 60
    assert all(isinstance(p, TrustedText) for p in parts)
    assert " ".join(parts) == READBACK
    assert (
        parts[-1] == "To approve, say confirm, followed by the code: maple tiger."
    )  # the code stays in one chunk
    assert split_readback(TrustedText("Add the task. Yes or no.")) == ["Add the task.", "Yes or no."]


def test_split_plain_text_untouched() -> None:
    assert split_readback("I need your approval for that.") == ["I need your approval for that."]


async def test_first_readback_audio_under_1_5_s() -> None:
    s, sink, tts = build(Assistant(), STT(["send priya the deck"]))
    ap = Approval()
    s.approval = ap
    await s.run(Script(talk(s)), sink, "c")
    spoken = said(tts)
    assert " ".join(spoken).endswith("maple tiger.")
    first_cost_s = len(spoken[0]) * MS_PER_CHAR / 1000
    assert first_cost_s < 1.5, (first_cost_s, spoken[0])
    assert FIXED_S + len(spoken[0]) * S_PER_CHAR < 1.5, spoken[0]  # at the measured CPU rate too
    assert len(READBACK) * MS_PER_CHAR / 1000 > 3.0  # one chunk would have been over 3 s
    plays = [c for c in sink.calls if c[0] == "play"]
    assert len(plays) >= 3 and len({c[1] for c in plays}) == 1  # one utterance: the client acks it once
    assert ap.sent_utts and set(ap.sent_utts) == {plays[0][1]}


REAL_READBACKS = [
    "Add a task, call Rahul about the Series A deck tomorrow at ten A M. Yes or no.",
    "Set a reminder, pay the GST by Friday at 6 pm. Yes or no.",
    "Log 90 minutes of deep work on the pricing model in the Planner's Balance. Yes or no.",
    "Pay 2 lakh rupees to Amit Kumar from the savings account today. Yes or no.",
    "Call +91 98765 43210 now. Yes or no.",
    str(READBACK),
]


@pytest.mark.parametrize("text", REAL_READBACKS)
def test_first_chunk_starts_under_1_5_s_at_the_measured_rate(text: str) -> None:
    """Before the first chunk was up to 60 characters: 2.6-3.3 s measured, not the 1.2 s that was assumed."""
    parts = split_readback(TrustedText(text))
    assert " ".join(parts) == text and all(isinstance(p, TrustedText) for p in parts)
    first = parts[0]
    if "+91" not in first:  # a phone number is never cut, whatever it costs
        assert FIXED_S + len(first) * S_PER_CHAR < 1.5, first
        assert len(first.split()) <= 4, first
    for p in parts:
        assert len(p) <= 60 or "followed by the code" in p or "+91" in p, p


def test_numbers_stay_with_their_units_and_the_code_stays_whole() -> None:
    parts = split_readback(TrustedText("Call +91 98765 43210 now. Yes or no."))
    assert parts == ["Call +91 98765 43210 now.", "Yes or no."]
    parts = split_readback(TrustedText("Set a reminder, pay the GST by Friday at 6 pm. Yes or no."))
    assert parts[0] == "Set a reminder," and any(p.endswith("6 pm.") for p in parts)
    parts = split_readback(
        TrustedText("Pay 2 lakh rupees to Amit Kumar from the savings account today. Yes or no.")
    )
    assert parts[0] == "Pay 2 lakh rupees"
    assert split_readback(READBACK)[-1] == "To approve, say confirm, followed by the code: maple tiger."
    assert not any(len(p.split()) == 1 for p in split_readback(READBACK))
