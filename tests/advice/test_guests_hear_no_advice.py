# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""an advice answer is marked as the user's own, so the voice never reads it out to guests."""

from __future__ import annotations

import pytest

from .advice_helpers import Model, make_adv_rt, say
from .test_advice_stream import ADVICE_Q

pytestmark = pytest.mark.anyio


def done(evs):
    return [e for e in evs if e.type == "turn_done"][-1]


@pytest.mark.parametrize("answer", ["Hold off on the client until the deck [c1] is done.", 500])
async def test_every_advice_answer_is_private(tmp_path, answer):
    rt, _ = make_adv_rt(tmp_path, model=Model(answer, answer))
    assert done(await say(rt, ADVICE_Q, source="voice")).private
    assert not rt.assistant._advised


async def test_a_fixed_answer_is_not(tmp_path):
    rt, _ = make_adv_rt(tmp_path)
    assert not done(await say(rt, "what is 12 * 7", source="voice")).private
