# mypy: allow-untyped-defs, allow-incomplete-defs
""" "when is the next Indian public holiday?" found no answer and "did India win the last cricket match?" gave
the World Cup final of March. Both are placed by today's date, so the month is searched too."""

from __future__ import annotations

from datetime import datetime

import pytest

from personal_assistant.agent import websearch_read as wsread
from personal_assistant.agent.websearch import (
    SYSTEM_PROMPT,
    detect,
    event_queries,
    event_window,
    with_country,
)

from .helpers import Model, Searx, make_rt, reply, result, turn

pytestmark = pytest.mark.anyio
LATE, EARLY, MID = datetime(2026, 12, 27, 9), datetime(2026, 12, 3, 9), datetime(2026, 6, 12, 9)


@pytest.mark.parametrize(
    ("asked", "now", "searched"),
    [
        ("When is the next Indian public holiday?", LATE, ["Indian public holiday list 2027 dates", "Indian public holiday list 2026 dates"]),
        ("next public holiday", MID, ["public holiday list 2026 dates"]),
        ("When is the next full moon?", LATE, ["full moon January 2027", "full moon December 2026"]),
        ("When is the next full moon?", MID, ["full moon June 2026", "full moon July 2026"]),
        ("Did India win the last cricket match?", LATE, ["India cricket match result December 2026"]),
        ("Did India win the last cricket match?", EARLY, ["India cricket match result November 2026", "India cricket match result December 2026"]),
        ("who won the last cricket match between India and Australia", MID, ["cricket match between India and Australia result June 2026"]),
    ],
)  # fmt: skip
def test_the_month_is_searched_with_the_event(asked, now, searched):
    assert event_queries(asked, now) == searched


@pytest.mark.parametrize(
    "asked",
    [
        "what is the latest version of Python",
        "who won the election last year",
        "last date to file income tax",
        "best phones of the last five years",
        "who is the next CEO of Infosys",
        "capital of Australia",
        "what happened in the match last week",
    ],
)
def test_other_questions_are_searched_as_before(asked):
    assert event_queries(asked, LATE) == []


def test_the_model_is_told_what_next_and_last_mean():
    assert (
        "first one after today's date" in SYSTEM_PROMPT
        and "most recent one up to today's date" in SYSTEM_PROMPT
    )


async def test_after_a_yes_only_the_two_queries_that_were_shown_are_sent(tmp_path):
    searx = Searx({"results": [result(1)]}, {"results": [result(2)]})
    rt = make_rt(tmp_path, Model("India won [1]."), searx)
    asked = reply(await turn(rt, "Did India win the last cricket match?", tts_recent=True))
    assert 'last cricket match" and "India cricket match result ' in asked and searx.queries == []
    await turn(rt, "yes")
    assert len(searx.queries) == 2 and all(f'"{q}"' in asked for q in searx.queries)


async def test_another_question_still_shows_and_sends_one_query(tmp_path):
    searx = Searx({"results": [result(1)]})
    rt = make_rt(tmp_path, Model("Canberra [1]."), searx)
    asked = reply(await turn(rt, "search the web for the tallest tower in Sydney", tts_recent=True))
    assert '" and "' not in asked
    await turn(rt, "yes")
    assert len(searx.queries) == 1


def test_the_passage_with_the_coming_dates_is_read_not_last_years():
    """The page listed 2026 and then 2027; the model was given the 2026 rows and said "26 January 2027, a Monday"."""
    old = "2026 public holiday calendar India: 2026-01-26 | Monday | Republic Day public holiday India. " * 6
    new = "Announced: 2027-01-26 | Tuesday | Republic Day. 2027-03-22 | Monday | Holi. " * 6
    window = event_window("next Indian public holiday", LATE)
    got = wsread.pick("Indian public holiday January 2027", [old + "\n\n" + new], per_page=1, near=window)
    assert "2027-01-26 | Tuesday" in got[0].text


@pytest.mark.parametrize(
    ("text", "near"),
    [
        ("won on 16 December 2026", True),
        ("Dec 16, 2026", True),
        ("2026-12-16", True),
        ("16th Dec 2026", True),
        ("8 March 2026", False),
        ("30 December 2026", False),
        ("99 December 2026", False),
        ("16 December", False),
    ],
)
def test_a_day_in_the_window(text, near):
    window = event_window("the last cricket match", LATE)
    assert wsread.names_a_day(text, *window) is near


@pytest.mark.parametrize(
    "said",
    [
        "Did India win the last cricket match?",
        "has Arsenal lost their last match",
        "when's the next public holiday",
        "When is the next Indian public holiday?",
        "when is the next full moon",
    ],
)
def test_the_worlds_next_or_last_event_is_a_web_question(said):
    it = detect(said)
    assert it is not None and it.explicit is False


@pytest.mark.parametrize(
    "said",
    [
        "did I win the last match",
        "when is my next holiday",
        "when is our next race",
        "when is the next meeting",
        "when is the next launch",
        "what is the next task",
        "did you play the last match",
        "what was the last thing I logged",
    ],
)
def test_the_owners_own_things_are_not_searched(said):
    assert detect(said) is None


async def test_a_holiday_that_has_passed_is_asked_again_and_never_given(tmp_path, monkeypatch):
    """three of four answers named Christmas, two days ago."""
    from personal_assistant.agent import websearch

    past, right = "It is Christmas, 25 December 2026 [1].", "It is Republic Day, 26 January 2027 [1]."
    for answers, said, calls in (
        ([past, right], "Republic Day", 2),
        ([past, past], websearch.NO_NEXT, 2),
        ([right], "Republic Day", 1),
    ):
        left, asked = list(answers), []

        async def fake(asst, turn_id, query, items, clock, *, quick=False, follows=None, _l=left, _a=asked):
            _a.append(query)
            return _l.pop(0), "answered"

        monkeypatch.setattr(websearch, "_summarise", fake)
        got = await websearch._summarise_next(
            None, None, "when is the next public holiday", [], "c", LATE, quick=False, follows=None
        )
        assert said in got[0] and "Christmas" not in got[0] and len(asked) == calls


@pytest.mark.parametrize(
    ("asked", "searched"),
    [
        ("when is the next public holiday", "when is the next public holiday in India"),
        ("When's the next bank holiday?", "When's the next bank holiday in India"),
        ("next long weekend", "next long weekend in India"),
        ("what is the next public holiday coming up?", "what is the next public holiday coming up in India"),
        ("when is the next public holiday in Germany", None),
        ("when is the next Indian public holiday?", None),
        ("when is the next US holiday", None),
        ("how do I plan my next holiday", None),
        ("when is the next full moon", None),
    ],
)
def test_a_holiday_with_no_country_is_looked_up_for_india(monkeypatch, asked, searched):
    """It found Prague, the United States and Singapore, and no answer."""
    monkeypatch.setenv("PA_TIMEZONE", "Asia/Kolkata")
    assert with_country(asked) == (searched or asked)
    monkeypatch.setenv("PA_TIMEZONE", "Europe/Berlin")
    assert with_country(asked) == asked


async def test_the_country_is_in_what_is_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_TIMEZONE", "Asia/Kolkata")
    searx = Searx({"results": [result(1)]}, {"results": [result(2)]})
    rt = make_rt(tmp_path, Model("New Year's Day, 1 January 2027 [1]."), searx)
    await turn(rt, "when is the next public holiday")
    assert searx.queries and all("india" in q.lower() for q in searx.queries)


async def test_the_last_match_is_not_an_earlier_one_of_the_series(monkeypatch):
    """ "who won the last cricket match India played" gave the first of three matches, 14 days old."""
    from personal_assistant.agent import websearch

    first, third = "Sri Lanka won on 13 December 2026 [1].", "India won on 19 December 2026 [2]."
    for answers, said, calls in (
        ([first, third], f"{third} {websearch.LAST_FOUND}", 2),
        ([first, "India won on 26 December 2026 [2]."], "India won on 26 December 2026 [2].", 2),
        ([first, "The pages do not say."], f"{first} {websearch.LAST_FOUND}", 2),
        (["India won on 26 December 2026 [1]."], "India won on 26 December 2026 [1].", 1),
    ):
        left, asked = list(answers), []

        async def fake(asst, turn_id, query, items, clock, *, quick=False, follows=None, _l=left, _a=asked):
            _a.append(query)
            return _l.pop(0), "answered"

        monkeypatch.setattr(websearch, "_summarise", fake)
        got = await websearch._summarise_next(
            None,
            None,
            "Who won the last cricket match India played",
            [],
            "c",
            LATE,
            quick=False,
            follows=None,
        )
        assert got[0] == f"{said} {websearch.MENS_ASSUMED}" and len(asked) == calls


def test_the_added_country_keeps_the_search_for_the_years_list(monkeypatch):
    """ " in India" was added and the year's list no longer searched, so no page had a coming date."""
    monkeypatch.setenv("PA_TIMEZONE", "Asia/Kolkata")
    asked = with_country("When is the next public holiday?")
    assert event_queries(asked, LATE) == [
        "public holiday in India list 2027 dates",
        "public holiday in India list 2026 dates",
    ]


async def ask_last(monkeypatch, query, *answers):
    from personal_assistant.agent import websearch

    left, asked = list(answers), []

    async def fake(asst, turn_id, q, items, clock, *, quick=False, follows=None):
        asked.append(q)
        return left.pop(0), "answered"

    monkeypatch.setattr(websearch, "_summarise", fake)
    got = await websearch._summarise_next(None, None, query, [], "c", LATE, quick=False, follows=None)
    return got[0], asked


@pytest.mark.parametrize(
    "query",
    ["Who won the last cricket match India played?", "last cricket match", "Did India win the last ODI?"],
)
async def test_which_kind_of_match_is_said_when_the_question_does_not(monkeypatch, query):
    """the same question gave a men's match, then a women's one, and never said which."""
    from personal_assistant.agent.websearch import MENS_ASSUMED

    said, asked = await ask_last(monkeypatch, query, "India won the 2nd ODI on 26 December 2026 [1].")
    assert "men's" in asked[0] and said == f"India won the 2nd ODI on 26 December 2026 [1]. {MENS_ASSUMED}"


async def test_a_womens_match_is_not_given_as_the_mens(monkeypatch):
    from personal_assistant.agent.websearch import MENS_ASSUMED, OTHER_KIND

    q, women = (
        "Who won the last cricket match India played?",
        "India Women won the third T20I on 26 December 2026 [1].",
    )
    said, asked = await ask_last(monkeypatch, q, women, "India won the 2nd ODI on 26 December 2026 [2].")
    assert said == f"India won the 2nd ODI on 26 December 2026 [2]. {MENS_ASSUMED}" and len(asked) == 2
    said, asked = await ask_last(monkeypatch, q, women, women)
    assert said == f"{women} {OTHER_KIND}" and len(asked) == 2


@pytest.mark.parametrize(
    "query",
    ["Who won the last women's cricket match India played?", "Who won the last men's cricket match?", "who won the last IPL match",
     "Who won the last under-19 cricket match India played?", "who won the last football match"],
)  # fmt: skip
async def test_a_kind_that_was_named_is_left_alone(monkeypatch, query):
    said, asked = await ask_last(monkeypatch, query, "They won on 26 December 2026 [1].")
    assert asked == [query] and said == "They won on 26 December 2026 [1]."


async def test_a_last_match_without_a_date_is_not_taken_as_the_last(monkeypatch):
    """the World Cup final of March came back as "their last match ... the exact date is
    not specified", so nothing noticed that it was old."""
    from personal_assistant.agent.websearch import LAST_FOUND, MENS_ASSUMED, NO_DAY_FOUND, NOTHING_CLEAR

    q, final = "Did India win the last cricket match?", "Yes, India won the T20 World Cup final [1]."
    newest = "India won the 3rd T20I on 26 December 2026 [2]."
    said, asked = await ask_last(monkeypatch, q, final, newest)
    assert said == f"{newest} {MENS_ASSUMED}" and len(asked) == 2 and "27 December 2026" in asked[1]
    old = "India won the 1st T20I on 22 December 2026 [2]."
    said, asked = await ask_last(monkeypatch, q, final, old)
    assert said == f"{old} {LAST_FOUND} {MENS_ASSUMED}" and len(asked) == 2
    for second in (final, NOTHING_CLEAR):
        said, asked = await ask_last(monkeypatch, q, final, second)
        assert said == f"{final} {NO_DAY_FOUND} {MENS_ASSUMED}" and len(asked) == 2
    said, asked = await ask_last(monkeypatch, q, NOTHING_CLEAR)
    assert said == NOTHING_CLEAR and len(asked) == 1
    said, asked = await ask_last(monkeypatch, "Who won the last election?", "They won in May 2026 [1].")
    assert said == "They won in May 2026 [1]." and len(asked) == 1
