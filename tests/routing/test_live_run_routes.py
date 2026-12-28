# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Live acceptance run 1f523f8:
- d9.09 "ask Vitalis whether my resting heart rate is ok": Vitalis's check was asked, but the answer ended with a
  question, so the "Asked: Vitalis" line was dropped.
- d6.13 "I'm wiped out after this week" had no route by rules (its siblings "exhausted", "worn out" go to Wellbeing)."""

from __future__ import annotations

import pytest
from tests.websearch.helpers import Model, Safety, Searx, make_rt, reply, turn

from personal_assistant.agent.routing.classify import classify_rules

pytestmark = pytest.mark.anyio
ASK = "ask Vitalis whether my resting heart rate is ok"


async def test_an_app_the_owner_named_and_that_was_asked_is_named_even_when_the_answer_ends_with_a_question(
    tmp_path,
):
    model = Model(*["I can't judge that from here. Want me to list your open tasks?"] * 4)
    rt = make_rt(tmp_path, model, Searx())
    rt.assistant.route_model_enabled = False
    out = reply(await turn(rt, ASK))
    assert out.rstrip().endswith("Asked: Vitalis"), out


async def test_vitalis_that_could_not_be_asked_is_never_named(tmp_path):
    model = Model(*["I can't judge that from here. Want me to list your open tasks?"] * 4)
    rt = make_rt(tmp_path, model, Searx(), safety=Safety(lambda _t, _p: ("unavailable", None, None)))
    rt.assistant.route_model_enabled = False
    assert "Asked: Vitalis" not in reply(await turn(rt, ASK))


@pytest.mark.parametrize(
    "text",
    ["I'm wiped out after this week", "I am totally knackered", "i'm really shattered after today"],
)
def test_worn_out_goes_where_exhausted_goes(text):
    assert (
        classify_rules(text).domains
        == classify_rules("I'm exhausted after this week").domains
        == ("wellbeing",)
    )


@pytest.mark.parametrize(
    "text", ["the storm wiped out our server", "wiped out my inbox today", "the glass is shattered"]
)
def test_wiped_out_things_are_not_feelings(text):
    assert "wellbeing" not in classify_rules(text).domains
