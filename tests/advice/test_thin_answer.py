# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""With almost no data, an answer that points at none of it still shows what there is.

Live (m23): "help me plan what to do this week for [tuition classes]" was answered "I don't have details on your
tuition plans ..." from a planner holding one task. When the pack is thin and the model's answer cites nothing, the
"I only have N items of data" line now lists them. An answer that cites its data is as it was."""

from __future__ import annotations

import pytest

from personal_assistant.tools.base import ToolEnv

from .advice_helpers import FG, FH, Mom, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio
ONE = [{"id": 1, "title": "pay the electricity bill", "due_date": "2026-12-25"}]


def env():
    return ToolEnv(
        momentum=Mom(tasks=ONE, goals=[]), business_hub=FH(empty=True), focus_shield=FG(empty=True)
    )


async def test_a_thin_answer_that_cites_nothing_becomes_one_question(tmp_path):
    """an unrelated bill is no context for tuition classes; what is missing is asked for."""
    rt, _m = make_adv_rt(
        tmp_path, "I don't have details on your tuition plans, so I can't schedule specifics yet.", env=env()
    )
    out = reply(await say(rt, "help me plan what to do this week for my tuition classes"))
    assert "can't see anything saved" in out and out.count("?") == 1 and "electricity" not in out


async def test_a_thin_answer_that_cites_its_data_is_as_it_was(tmp_path):
    rt, _m = make_adv_rt(tmp_path, "Clear the electricity bill first [c1].", env=env())
    out = reply(await say(rt, "help me plan what to do this week for my tuition classes"))
    assert "[c1]" in out and "I only have" in out
    assert (
        "pay the electricity bill" not in out.split("Clear the")[0]
    )  # the list is not repeated in front of it
