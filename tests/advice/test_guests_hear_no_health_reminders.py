# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""with guests present no reminder title is read out, and unusual medicines are health text."""

from __future__ import annotations

from uuid import uuid4

import pytest

from personal_assistant.security import content_category

from .advice_helpers import make_adv_rt

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "text",
    [
        "Take rivaroxaban tonight",
        "Pick up the tacrolimus",
        "Collect methotrexate from the chemist",
        "Dialysis at five",
        "Collect the HIV report",
        "Ring the oncologist",
        "Chemo on Friday",
        "Buy clopidogrel",
        "Order Rybelsus",
    ],
)
def test_unusual_medicines_and_treatments_are_health(text):
    assert content_category.classify(text) == content_category.HEALTH


@pytest.mark.parametrize(
    "reply",
    [
        "Your next reminder is Take Zyxtor at 9 pm.",
        "I will remind you: Zyxtor, tonight.",
    ],
)
def test_a_reply_about_reminders_is_not_for_guests(tmp_path, reply):
    rt, _ = make_adv_rt(tmp_path)
    a = rt.assistant
    a._ensure_conv("g", "g")
    a._save("g", "assistant", reply)
    assert a._not_for_guests("g", 0, uuid4())


def test_a_turn_that_read_reminders_is_not_for_guests(tmp_path):
    rt, _ = make_adv_rt(tmp_path)
    turn = uuid4()
    rt.assistant._note_read(turn, "momentum.reminders")
    assert rt.assistant._not_for_guests("g", 0, turn)
