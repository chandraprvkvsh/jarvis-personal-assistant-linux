# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""(part 2): Hinglish day words in the local reminder parser.

- "parso" means both the day after tomorrow and the day before yesterday (and "narso" three days either way): a reminder
  with one of them is not guessed; the assistant lists both readings and asks which day (and what time) it should use.
- aaj, kal, subah, shaam, raat, dopahar are read; a day-part at the END of the sentence ("call mom aaj shaam") counts.
"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import intent, router

TZ = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 23, 10, 0, tzinfo=TZ)  # a Wednesday morning
TODAY = NOW.date()


@pytest.mark.parametrize(
    "text,due,clock",
    [
        ("call mom aaj shaam", "2026-12-23", "18:00"),
        ("aaj raat 10 baje mom ko call", "2026-12-23", "22:00"),
        ("kal subah gym", "2026-12-24", "09:00"),
        ("bank kal subah", "2026-12-24", "09:00"),
        ("kal dopahar 3 baje bank", "2026-12-24", "15:00"),
        ("dopahar 2 baje lunch", "2026-12-23", "14:00"),
        ("dawai raat ko", "2026-12-23", "21:00"),
        ("kal shaam ko 7 baje", "2026-12-24", "19:00"),
    ],
)
def test_hinglish_day_words_are_read(text, due, clock):
    _title, d, c = router.split_reminder_when(text, TODAY, NOW)
    assert (d, c) == (due, clock), text


async def _classify(text):
    return await intent.classify(text, [], None, today=TODAY, now=NOW)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "text,later,earlier",
    [
        (
            "mujhe parso 11 baje investor call ke liye remind karna",
            "Friday 25 December",
            "Monday 21 December",
        ),
        ("parso shaam 5 baje dentist ko call karna yaad dilana", "Friday 25 December", "Monday 21 December"),
        ("narso subah bank jaana yaad dilana", "Saturday 26 December", "Sunday 20 December"),
    ],
)
async def test_parso_is_asked_not_guessed(text, later, earlier):
    it = await _classify(text)
    assert it.kind == "REMIND" and "when" in it.missing and "when" not in it.args, it
    assert it.reply and later in it.reply and earlier in it.reply and "?" in it.reply, it.reply


@pytest.mark.parametrize(
    "text", ["remind me parso at 11 to call the bank", "remind me to call the bank parso at 11 am"]
)
def test_router_asks_for_parso_too(text):
    m = router.route(text, today=TODAY, now=NOW)
    assert isinstance(m, router.Reply), m
    assert "Friday 25 December" in m.text and "Monday 21 December" in m.text


def test_kal_in_a_reminder_is_still_tomorrow():
    m = router.route("remind me to call the bank kal at 11 am", today=TODAY, now=NOW)
    assert isinstance(m, router.Match) and m.args["when"] == "2026-12-24T11:00"


def test_parso_for_a_task_due_date_is_unchanged():
    assert router.parse_date("parso", date(2026, 12, 23)) == "2026-12-25"
