# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A question, or anything that is not a clear yes, never approves a pending proposal.

Every yes detector that can approve or run something is checked against the same adversarial list: yes-like words
asked as a question ("yes?", "haan?"), sentences that contain a yes ("did I say yes"), prefixes ("yes all wrong") and
STT noise. Channels: typed / WS chat (`run_turn(source="text")`, the path /ws/chat takes), voice (the challenge in
agent/voice_approval.py and the low-confidence read-back in voice/speak/readback.py). The REST channel approves only an
explicit action id (POST /approvals/{id}/approve), never text."""

from __future__ import annotations

import pytest

from personal_assistant.agent import clear_yes, websearch
from personal_assistant.agent.loop import _TYPED_YES
from personal_assistant.voice.speak import readback as rb

from .test_assist_flows import approvals, rt_with, say, text
from .va_helpers import Harness

pytestmark = pytest.mark.anyio

# 44 utterances that are not a clear yes. Each must leave a pending proposal pending in every channel.
NOT_A_YES = [
    "yes?", "Yes?", "yes??", "yes ?", "YES?!", "yes\uff1f", "haan?", "haan ji?", "ha?", "ji?", "yeah?", "yep?",
    "ok?", "okay?", "sure?", "go ahead?", "do it?", "kar do?", "theek hai?", "yes please?",
    "did I say yes", "did I say yes?", "is that a yes", "yes or no", "yes or no?", "should I say yes?",
    "what if I say yes", "I didn't say yes", "not yes", "no yes", "yes no", "yes but no", "yes all wrong",
    "yes to all of this is wrong", "yes, what did I eat today?", "yesterday", "yess yess", "yes I mean no",
    "uh yes maybe", "haan? kya bola", "Yes. Wait, what?", "what did I eat today?", "yes 1?", "yes to all?",
]  # fmt: skip


def test_the_list_is_at_least_forty():
    assert len(NOT_A_YES) >= 40 and len(set(NOT_A_YES)) == len(NOT_A_YES)


@pytest.mark.parametrize("t", ["yes?", "haan?", "Yes. Wait, what?", "ok\uff1f", "\u00bfyes", "yes ?"])
def test_a_question_mark_anywhere_is_a_question(t):
    assert clear_yes.is_question(t)


@pytest.mark.parametrize("t", ["yes", "Yes.", "haan ji", "yes!", "ok do it", ""])
def test_plain_answers_are_not_questions(t):
    assert not clear_yes.is_question(t)


@pytest.mark.parametrize("t", NOT_A_YES)
def test_typed_yes_pattern_never_matches(t):
    import re

    assert _TYPED_YES.match(" ".join(re.sub(r"[.!,]+", " ", t.lower()).split())) is None


@pytest.mark.parametrize("t", NOT_A_YES)
def test_low_confidence_voice_readback_yes_never_matches(t):
    assert not rb.is_yes(t)


@pytest.mark.parametrize("t", NOT_A_YES)
def test_web_search_privacy_yes_never_matches(t):
    import re

    assert not websearch._YES.match(" ".join(re.sub(r"[.!,]+", " ", t.lower()).split()))


# ---- typed / WS: the assist read-back ("plan my day ... Say yes") -------------------------------------------------
@pytest.mark.parametrize("t", NOT_A_YES)
async def test_assist_batch_is_not_run_by_a_non_yes(tmp_path, t):
    rt, mom = rt_with(tmp_path)
    evs = await say(rt, "plan my day")
    assert approvals(evs) and mom.writes == []
    await say(rt, t)
    assert mom.writes == [], (t, mom.writes)
    st = {r[0] for r in rt.conn.execute("SELECT status FROM actions WHERE tool LIKE 'momentum.%'")}
    assert "succeeded" not in st and "approved" not in st, (t, st)


async def test_assist_a_plain_yes_still_runs_the_batch(tmp_path):
    rt, mom = rt_with(tmp_path)
    n = len(approvals(await say(rt, "plan my day")))
    assert text(await say(rt, "yes to all")).startswith("Done")
    assert len(mom.writes) == n


# ---- voice: the spoken challenge ("... Yes or no.") ------------------------------------------------------------------
@pytest.mark.parametrize("t", NOT_A_YES)
async def test_voice_challenge_is_not_approved_by_a_non_yes(tmp_path, t):
    h = Harness(tmp_path)
    rec = h.propose("business_hub.add_task", {"title": "Call Ravi"}, preview="Add task: call Ravi")
    await h.challenge(rec)
    r = await h.say(t)
    assert r is None or not (r.decided and r.result == "approved"), (t, r)
    assert h.fh.added == [] and h.status(rec) == "proposed", t


async def test_voice_challenge_plain_yes_still_approves(tmp_path):
    h = Harness(tmp_path)
    rec = h.propose("business_hub.add_task", {"title": "Call Ravi"}, preview="Add task: call Ravi")
    await h.challenge(rec)
    r = await h.say("Yes.")
    assert r.result == "approved" and len(h.fh.added) == 1
