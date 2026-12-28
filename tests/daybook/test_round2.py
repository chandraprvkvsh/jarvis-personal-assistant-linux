"""Second round of simulated days (a night nurse, a grandmother): ways of asking for the day's log that fell
through to the chat model, which then said "I could not look that up"."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent.daybook import route

NOW = datetime(2026, 12, 23, 21, 0, tzinfo=ZoneInfo("Asia/Kolkata"))  # Wednesday


@pytest.mark.parametrize(
    ("said", "day"),
    [
        ("show me today's log", "2026-12-23"),
        ("show today's log", "2026-12-23"),
        ("read me yesterday's log", "2026-12-22"),
        ("what's in today's log", "2026-12-23"),
        ("show me the log for today", "2026-12-23"),
        ("aaj ka log dikhao", "2026-12-23"),
    ],
)
def test_the_days_log_can_be_asked_for_with_a_possessive_day(said, day):
    assert route.classify(said) == "query", said
    got = route.listing(said, NOW)
    assert got is not None and got["kind"] == "all" and str(got["day"]) == day, got


@pytest.mark.parametrize(
    "said", ["show me today's news", "show me the server log", "today's log file is huge", "log today's run"]
)
def test_other_sentences_with_a_day_and_a_log_word_are_not_a_listing(said):
    assert route.listing(said, NOW) is None


@pytest.mark.parametrize(
    "said",
    [
        "called mum for 20 minutes",
        "maa se aadha ghanta baat ki",
        "poti ke saath do ghante bitaye",
        "spent an hour with my grandson",
        "nashte mein do paratha aur dahi khaya",
        "aadha ghanta pranayam kiya",
    ],
)
def test_family_and_hinglish_day_sentences_reach_the_life_logger(said):
    assert route.classify(said) == "log", said


@pytest.mark.parametrize("said", ["is hafte kitni baar pranayam kiya", "is mahine kitne din yoga kiya"])
def test_a_hinglish_count_question_is_asked_of_the_life_logger(said):
    assert route.classify(said) in ("ask", "query"), said


@pytest.mark.parametrize(
    "said",
    [
        "my mum is visiting tomorrow",
        "mum said I should rest more",
        "should I call mum tonight",
        "remind me to call mum at 6",
        "what should I get my grandson for his birthday",
    ],
)
def test_talk_about_family_that_is_not_a_log_stays_with_the_chat(said):
    assert route.classify(said) is None, said


def test_tea_is_read_back_as_tea_not_coffee():
    from personal_assistant.agent.daybook import readback

    def e(t, qty=None, unit=None, **attrs):
        return {"type": t, "qty": qty, "unit": unit, "attrs": attrs, "date": "2026-12-23"}

    assert readback.entry_words(e("drink.caffeine", 2, "cups", item="tea")) == "2 cups of tea"
    assert readback.entry_words(e("drink.caffeine", 1, "cups", item="tea")) == "1 cup of tea"
    assert readback.entry_words(e("drink.caffeine", 2, "cups", item="coffee")) == "2 coffees"


@pytest.mark.parametrize(
    "said", ["no wait, the cab was 210", "nahi, wo dopahar ka khana tha", "nahi, wo raat ka khana tha"]
)
def test_corrections_said_this_way_reach_the_life_logger(said):
    assert route.classify(said) == "log", said


def test_forget_the_tea_is_about_the_log():
    assert route.classify("forget the tea") == "forget"
    assert route.classify("delete the chai entry") == "forget"
    assert route.classify("forget the meeting") != "forget"


@pytest.mark.parametrize(
    "said", ["is hafte kitna dauda", "last baar kab daud lagayi thi", "pichhli baar gym kab gaya tha"]
)
def test_hinglish_questions_about_running_and_the_gym_are_asked_of_the_life_logger(said):
    assert route.classify(said) in ("ask", "query"), said


@pytest.mark.parametrize("said", ["kab milna hai", "train kab aayegi", "kab tak office khula hai"])
def test_when_questions_about_other_things_are_not(said):
    assert route.classify(said) is None, said
