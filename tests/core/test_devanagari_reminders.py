# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Reminders and tasks typed in Devanagari are read by the rules.

"परसों सुबह 9 बजे बैंक जाना याद दिलाना" set nothing (the model said it had; the claim was corrected). The shapes already knew are pinned here too ("कल सुबह 7 बजे दवा याद दिलाना"); the others are now read as the same sentence in Roman
Hinglish, so they get exactly what that sentence gets."""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from personal_assistant.agent import hinglish_route, intent, router
from personal_assistant.config import user_tz

NOW = datetime(2026, 12, 24, 8, 0, tzinfo=user_tz())


def read(text):
    t = hinglish_route.for_turn(text, NOW) or text
    got = router.route(t, NOW.date(), NOW)
    if isinstance(got, router.Match):
        return got.tool, got.args
    it = asyncio.run(intent.classify(t, None, None, today=NOW.date(), now=NOW))
    return it.kind, dict(it.args), tuple(it.missing), it.reply


def test_the_sentence_from_the_brief_sets_a_reminder_for_tomorrow_at_seven():
    tool, args = read("कल सुबह 7 बजे दवा याद दिलाना")
    assert tool == "momentum.add_reminder" and args["when"] == "2026-12-25T07:00" and args["title"] == "दवा"


@pytest.mark.parametrize(
    ("text", "when"),
    [
        ("कल 10 बजे डॉक्टर के पास जाना है याद दिला देना", "2026-12-25T10:00"),
        ("आज रात 9 बजे दूध लाना याद दिला देना", "2026-12-24T21:00"),
        ("कल शाम 5 बजे मम्मी को फोन करना याद दिलाना", "2026-12-25T17:00"),
        ("10 मिनट बाद गैस बंद करना याद दिलाना", "2026-12-24T08:10"),
    ],
)
def test_a_devanagari_reminder_with_a_time_is_read(text, when):
    got = read(text)
    assert (got[0] in ("momentum.add_reminder", "REMIND")) and got[1].get("when") == when, got


def test_a_daily_reminder_in_devanagari_repeats():
    tool, args = read("रोज़ सुबह 7 बजे दवा याद दिलाना")
    assert (
        tool == "momentum.add_reminder" and args.get("repeat") == "daily" and args["when"].endswith("T07:00")
    )


def test_parso_gets_the_same_question_as_the_latin_sentence_and_is_never_guessed():
    dev = read("परसों सुबह 9 बजे बैंक जाना याद दिलाना")
    lat = read("parson subah 9 baje bank jaana yaad dilana")
    assert dev[0] == lat[0] == "REMIND" and dev[2] == lat[2] == ("when",)
    assert dev[3] == lat[3] and "day after tomorrow" in dev[3] and dev[1]["title"] == "bank jana"


def test_a_devanagari_task_with_a_due_day_is_a_task():
    tool, args = read("बिजली का बिल शुक्रवार तक भरना है, टास्क बना दो")
    assert (
        tool == "momentum.add_task" and args["due_date"] == "2026-12-25" and "bijli ka bill" in args["title"]
    )


@pytest.mark.parametrize(
    "text",
    [
        "मुझे बहुत अकेला लग रहा है",  # a feeling: Project Wellbeing's, as before
        "आज मौसम कैसा है",
        "क्या मैं बुखार के लिए एंटीबायोटिक ले सकती हूँ?",  # a medicine question: the health path
        "नमस्ते",
        "मेरी नींद पूरी नहीं हुई",
    ],
)
def test_any_other_hindi_sentence_stays_as_typed(text):
    assert hinglish_route.for_turn(text, NOW) is None
