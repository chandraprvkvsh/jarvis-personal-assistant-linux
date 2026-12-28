# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Rough edges the re-test found in replies.

- "I left out N private items because of your privacy settings." ended almost every advice reply: it is said once per
  conversation and category now ("What I used" still lists what was withheld under every answer);
- an advice answer ran to 97 words although the prompt asks for at most 90: a deterministic cut at a sentence end keeps
  it at 100 words or fewer, citations kept on their sentence;
- the Today / Fellowship card replies of the fast path still began with "(instant)".
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from personal_assistant.agent import advise as advise_mod
from personal_assistant.agent import router
from personal_assistant.contracts.tools import ToolResult
from personal_assistant.tools.base import ToolEnv

from .advice_helpers import FG, FH, Mom, Safety, Vit, make_adv_rt, reply, say
from .test_review_fixes import FakeLLM, _ctx

pytestmark = pytest.mark.anyio
PRIVATE = re.compile(r"I left out \d+ private items? because of your privacy settings\.")
Q = "what should I focus on this afternoon?"


# ------------------------------------------------------------------------------------------------ privacy line


async def test_private_line_not_on_an_unrelated_question(tmp_path):
    """The line is noise on a question that does not touch the withheld category (re-test: 9 of 15 answers)."""
    env = ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=FG(), vitalis=Vit())
    rt, _m = make_adv_rt(tmp_path, "Start with the deck.", env=env, setup=("general", "startup"))
    st = rt.settings.get_sync()
    st.sources["vitalis"].share_with_llm = True
    await rt.settings.put(st)
    out = reply(await say(rt, Q, cid="a"))
    assert not PRIVATE.search(out), out


# ------------------------------------------------------------------------------------------------ word cap
def test_trim_words_cuts_at_a_sentence_end_and_keeps_citations():
    s = "Finish the investor deck first because it unblocks the round [c1]. "
    text = s * 12  # 12 x 11 words
    out = advise_mod.trim_words(text)
    words = len(advise_mod._CITE.sub(" ", out).split())
    assert words <= 100 and out.endswith("[c1].") and out.count("[c1]") == words // 10
    assert advise_mod.trim_words("Short one [c2].") == "Short one [c2]."


async def test_a_long_answer_is_cut_to_100_words():
    words = (
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
    )  # 7 x 16 words, under the 8-sentence cap
    long = " ".join(
        f"Point {w} is about the deck and the review and the plan for later today." for w in words
    )
    res = await advise_mod.advise(
        "what first?", SimpleNamespace(domains=(), sensitivities=()), _ctx(FakeLLM(long), Safety())
    )
    answer = res.text[res.text.index("Point alpha") :]
    assert len(answer.split()) <= 100 and answer.endswith("today.") and "Point golf" not in answer, res.text


# ------------------------------------------------------------------------------------------------ "(instant)"
@pytest.mark.parametrize("kind,state", [("today", "ok"), ("fellowship", "ok")])
def test_card_replies_have_no_instant_label(kind, state):
    m = router.Match("ops.card", {}, kind)
    res = ToolResult(ok=True, summary="ok", data=[{"id": kind, "state": state, "items": ["deck due"]}])
    out = router.render(m, res, pending=False)
    assert "(instant)" not in out and out.startswith("deck due"), out
