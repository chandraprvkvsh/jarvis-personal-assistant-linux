# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""An advice answer said a task due 2026-12-28 (a Monday) was "due Sunday" and "due the next
day". The pack now gives every dated item its weekday and how many days away it is, plus today's date and weekday, and a
sentence whose weekday or relative-day phrase is not in what it cites (or the question, or the clock) is replaced like a
sentence with an unchecked number."""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from personal_assistant.agent import advise as advise_mod
from personal_assistant.agent import context_pack as cp

from .advice_helpers import Safety

pytestmark = pytest.mark.anyio
NOW = datetime(2026, 12, 23, 10, 0)  # a Wednesday
CLOCK = NOW.strftime("%A %Y-%m-%d %H:%M")
_INTENT = SimpleNamespace(domains=(), sensitivities=())
ITEM = "Open task: Finish the investor deck (due Monday 2026-12-28, in 5 days)"


class FakeLLM:
    def __init__(self, answer: str) -> None:
        self.answer, self.calls = answer, 0
        self.messages: list[list[dict[str, Any]]] = []

    async def stream(self, messages, tools):
        self.calls += 1
        self.messages.append(messages)
        yield ("done", {"text": self.answer})


def _sources(due="2026-12-28"):
    async def mom(_q):
        return {"goals": [], "tasks": [{"id": 1, "title": "Finish the investor deck", "due_date": due}],
                "stale_count": 0, "blocks": []}  # fmt: skip

    return {"momentum": mom}


def _ctx(llm, **kw):
    return advise_mod.AdviseCtx(
        llm=llm,
        consent={"general": True, "startup": True},
        clock=lambda: NOW,
        sources=_sources(),
        safety_client=Safety(),
        **kw,
    )


# ------------------------------------------------------------------------------------------------ the pack
def test_date_words_gives_weekday_and_relative_days():
    t = date(2026, 12, 23)
    assert (
        cp.date_words("Open task: deck (due 2026-12-28)", t)
        == "Open task: deck (due Monday 2026-12-28, in 5 days)"
    )
    assert cp.date_words("due 2026-12-24", t) == "due Thursday 2026-12-24, tomorrow"
    assert cp.date_words("due 2026-12-23", t) == "due Wednesday 2026-12-23, today"
    assert cp.date_words("on 2026-12-22", t) == "on Tuesday 2026-12-22, yesterday"
    assert cp.date_words("Weekly review (2026-12-14)", t) == "Weekly review (Monday 2026-12-14, 9 days ago)"
    # already has its weekday, or not a real date: left as it is
    assert (
        cp.date_words("Deadline: X, in 5 days (Monday 2026-12-28)", t)
        == "Deadline: X, in 5 days (Monday 2026-12-28)"
    )
    assert cp.date_words("build 2026-13-45", t) == "build 2026-13-45"


async def test_pack_items_and_render_carry_today_and_weekdays():
    pack = await cp.build_pack(
        _INTENT, "what first?", {"general": True, "startup": True}, lambda: NOW, _sources()
    )
    assert [i.text for i in pack.items] == [ITEM]
    out = cp.render_for_model(pack, "n0nce")
    assert "Today is Wednesday 2026-12-23." in out
    assert "Monday 2026-12-28, in 5 days" in out


async def test_founder_deadline_carries_its_weekday():
    async def fh(_q):
        return {
            "summary": {},
            "deadlines": [{"title": "Grant A", "days_left": 5, "deadline_date": "2026-12-28"}],
        }

    pack = await cp.build_pack(
        _INTENT, "grant", {"startup": True, "general": True}, lambda: NOW, {"business_hub": fh}
    )
    assert any("in 5 days" in i.text and "Monday 2026-12-28" in i.text for i in pack.items), [
        i.text for i in pack.items
    ]


# ------------------------------------------------------------------------------------------------ the check
@pytest.mark.parametrize(
    "sentence",
    [
        "The deck is due Sunday [c1].",
        "The deck is due the next day [c1].",
        "The deck is due tomorrow [c1].",
        "The deck is due in 3 days [c1].",
        "The deck is due in three days [c1].",
        "The deck was due yesterday [c1].",
        "The deck is due Friday.",  # no citation: only the question or the clock can ground it
    ],
)
def test_ungrounded_weekday_or_relative_phrase(sentence):
    assert advise_mod.ungrounded_date_sentences(sentence, {"c1": ITEM}, "what first?", CLOCK) == [sentence]


@pytest.mark.parametrize(
    "sentence,question",
    [
        ("The deck is due Monday [c1].", "what first?"),
        ("The deck is due in 5 days [c1].", "what first?"),
        ("The deck is due in five days [c1].", "what first?"),
        ("The deck is due Monday, so start today [c1].", "what first?"),
        ("Today is Wednesday, so you have time.", "what first?"),  # the clock line
        ("Sunday is free for it.", "can I do the deck on Sunday?"),  # the user's own words
        ("Plan the deck for Friday.", "what first?"),  # uncited advice, not a claim about the data
        ("Block an hour tomorrow for the deck.", "what first?"),
        ("Keep Sundays for rest.", "what first?"),  # a habit, not a date
    ],
)
def test_grounded_weekday_or_relative_phrase(sentence, question):
    assert advise_mod.ungrounded_date_sentences(sentence, {"c1": ITEM}, question, CLOCK) == []


def test_weekday_of_a_relative_item_is_grounded():
    item = "Open task: Ship it (due Thursday 2026-12-24, tomorrow)"
    assert (
        advise_mod.ungrounded_date_sentences("Ship it is due Thursday [c1].", {"c1": item}, "x", CLOCK) == []
    )
    assert (
        advise_mod.ungrounded_date_sentences("Ship it is due tomorrow [c1].", {"c1": item}, "x", CLOCK) == []
    )
    assert (
        advise_mod.ungrounded_date_sentences("Ship it is due the next day [c1].", {"c1": item}, "x", CLOCK)
        == []
    )


# ------------------------------------------------------------------------------------------------ end to end
async def test_wrong_weekday_from_the_model_is_replaced():
    llm = FakeLLM("Start with the investor deck. It is due Sunday [c1].")
    res = await advise_mod.advise("what should I do first?", _INTENT, _ctx(llm))
    assert "Sunday" not in res.text and "Start with the investor deck." in res.text
    assert advise_mod.NO_DATE in res.text and "date_replaced" in res.flags
    sent = llm.messages[0][-1]["content"]
    assert "Today is Wednesday 2026-12-23." in sent and "Monday 2026-12-28, in 5 days" in sent


async def test_next_day_from_the_model_is_replaced():
    llm = FakeLLM("Start with the investor deck. It is due the next day [c1].")
    res = await advise_mod.advise("what should I do first?", _INTENT, _ctx(llm))
    assert "next day" not in res.text and advise_mod.NO_DATE in res.text


async def test_right_weekday_is_kept():
    llm = FakeLLM("Start with the investor deck: it is due Monday, in 5 days [c1].")
    res = await advise_mod.advise("what should I do first?", _INTENT, _ctx(llm))
    assert "due Monday, in 5 days [c1]" in res.text and advise_mod.NO_DATE not in res.text


async def test_only_wrong_dates_regenerates_once_then_replaces():
    llm = FakeLLM("The deck is due Sunday [c1].")
    res = await advise_mod.advise("what should I do first?", _INTENT, _ctx(llm))
    assert llm.calls == 2 and "Sunday" not in res.text and res.text.count("?") == 1


@pytest.mark.parametrize(
    "sentence",
    [
        "A little: finish the investor deck [c1] first and leave the rest for tomorrow.",  # evals natural_overdoing
        "You could move the review to Friday [c1].",
        "Start with the deck [c1], then do the review on Friday.",
    ],
)
def test_advice_clauses_are_not_date_claims(sentence):
    assert advise_mod.ungrounded_date_sentences(sentence, {"c1": ITEM}, "what first?", CLOCK) == []


def test_a_claim_clause_after_advice_is_still_checked():
    s = "Start with the deck: it is due Sunday [c1]."
    assert advise_mod.ungrounded_date_sentences(s, {"c1": ITEM}, "what first?", CLOCK) == [s]
