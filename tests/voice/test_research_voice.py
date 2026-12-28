# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A research turn by voice: the start is said, then only the short summary; the findings stay on screen."""

from __future__ import annotations

from uuid import uuid4

import pytest

from personal_assistant.contracts.events import (
    TextDelta,
    Thinking,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.tools import ActionRecord, RiskTier
from personal_assistant.voice.slow_turn import SUMMARY_TOOLS
from personal_assistant.voice.speak.normalise import normalise_for_speech


def test_the_summary_is_what_is_spoken():
    from personal_assistant.agent import slow

    assert slow.WEB_RESEARCH in SUMMARY_TOOLS


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("According to goodreturns.in, petrol is up.", "According to goodreturns, petrol is up."),
        ("I could not confirm it on amazon.in itself.", "I could not confirm it on amazon itself."),
    ],
)
def test_a_site_in_a_sentence_is_said_by_name(text, said):
    assert normalise_for_speech(text) == said


@pytest.mark.parametrize(
    "text", ["Go to bbc.com now.", "Read it on evil.com/login now.", "Write from me@evil.example now."]
)
def test_an_address_is_still_never_read_out(text):
    out = normalise_for_speech(text)
    assert "evil" not in out and "bbc" not in out


class _Assistant:
    def __init__(self):
        self.tid = uuid4()

    async def run_turn(self, cid, text, source="voice", **kw):
        act = ActionRecord(
            id=uuid4(), turn_id=self.tid, tool="web.research", args={}, preview="x", tier=RiskTier.READ, status="running",
            created_utc=0,
        )  # fmt: skip
        yield TurnStarted(turn_id=self.tid)
        yield Thinking(turn_id=self.tid, elapsed_s=0, phase="slow", note="I'm researching that now.")
        yield ToolStarted(action=act)
        yield ToolResultEvent(action_id=act.id, ok=True, summary="Pick the Volt One. I'm fairly sure.")
        yield TextDelta(
            turn_id=self.tid, text="Pick the Volt One [1].\n\n**What I found**\n- Secret long findings [2]."
        )
        yield TurnDone(turn_id=self.tid, message_id=1)


@pytest.mark.anyio
async def test_the_findings_are_shown_but_not_read_out(monkeypatch):
    from personal_assistant.voice import slow_turn

    class S:  # what SlowTurns needs from the session
        speech = type("Sp", (), {"short_answers": True, "max_sentences": 3, "max_words": 45})()
        shown: list = []

        def _configured_wake(self):
            return None

        async def _emit(self, ev):
            self.shown.append(ev)

    s = S()
    said: list[str] = []

    async def say(self, job, lines, *, wait):
        said.extend(lines)

    monkeypatch.setattr(slow_turn.SlowTurns, "_say", say)
    turns = slow_turn.SlowTurns(s)
    events = _Assistant().run_turn("c", "x")
    await events.__anext__()
    await events.__anext__()
    turns.adopt(events, None, private=False)
    await turns._jobs[0].task
    assert said == ["Pick the Volt One.", "I'm fairly sure."]
    assert any("Secret long findings" in getattr(e, "text", "") for e in s.shown)
