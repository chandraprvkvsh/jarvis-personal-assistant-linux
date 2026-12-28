# ruff: noqa: RUF001
"""Spoken forms table: Indian money units, phone numbers, signed percentages, ranges, versions, k/M
suffixes, dates and times. The voice-loop test heard "₹3.2L" as "three rupees twenty paise L" and "+91 98765 43210" as
quantities. Dates keep the plan's Indian-English day-month form ("Thursday, thirty-first December"; near dates are
relative), which 21 earlier tests pin. Long digit strings and phone numbers stay private on speakers ("on screen")."""

from __future__ import annotations

import time
from datetime import date

import pytest

from personal_assistant.voice.speak.normalise import normalise_for_speech

TODAY = date(2026, 12, 22)  # a Tuesday

TABLE: list[tuple[str, str]] = [
    # rupees with lakh / crore units
    ("₹3.2L", "three point two lakh rupees"),
    ("₹3.2 L", "three point two lakh rupees"),
    ("Rs. 3.2L", "three point two lakh rupees"),
    ("Rs 3.2L", "three point two lakh rupees"),
    ("INR 3.2L", "three point two lakh rupees"),
    ("₹3.2L.", "three point two lakh rupees."),
    ("ARR is ₹3.2L now", "A-R-R is three point two lakh rupees now"),
    ("₹12L", "twelve lakh rupees"),
    ("₹1.5Cr", "one point five crore rupees"),
    ("₹ 2 Cr", "two crore rupees"),
    ("Rs 4 crore", "four crore rupees"),
    ("₹50 lac", "fifty lakh rupees"),
    ("₹5 lakh", "five lakh rupees"),
    ("₹3,20,000", "three lakh twenty thousand rupees"),
    ("₹45.50", "forty-five rupees fifty paise"),
    ("₹1", "one rupee"),
    ("Rs 500", "five hundred rupees"),
    ("INR 40,000", "forty thousand rupees"),
    ("₹10k", "ten thousand rupees"),
    ("₹5 lunch", "five rupees lunch"),
    # bare lakh / crore and k / M / bn suffixes
    ("3.2 lakh", "three point two lakh"),
    ("3.2 Cr", "three point two crore"),
    ("2Cr", "two crore"),
    ("10k users", "ten thousand users"),
    ("1.5k", "one point five thousand"),
    ("5K", "five thousand"),
    ("2M downloads", "two million downloads"),
    ("3.5M", "three point five million"),
    ("2bn", "two billion"),
    ("45m", "forty-five minutes"),
    # other currencies
    ("$2M", "two million dollars"),
    ("$1.2M", "one point two million dollars"),
    ("$500k", "five hundred thousand dollars"),
    ("$20", "twenty dollars"),
    ("€15", "fifteen euros"),
    # percentages
    ("45%", "forty-five percent"),
    ("12.5%", "twelve point five percent"),
    ("+5%", "plus five percent"),
    ("-3%", "minus three percent"),
    ("up 20 % this week", "up twenty percent this week"),
    # ranges and multipliers
    ("10-12 people", "ten to twelve people"),
    ("2–3 days", "two to three days"),
    ("2x faster", "two times faster"),
    # versions
    ("v3", "version three"),
    ("v3.2", "version three point two"),
    ("V2", "version two"),
    ("v1.2.3", "version one point two point three"),
    ("ship v3 today", "ship version three today"),
    ("iPhone 15", "iPhone fifteen"),
    # ordinals
    ("1st", "first"),
    ("2nd", "second"),
    ("3rd", "third"),
    ("21st", "twenty-first"),
    ("100th", "one hundredth"),
    # dates (relative when near, Indian-English day-month otherwise)
    ("2026-12-22", "today"),
    ("2026-12-23", "tomorrow"),
    ("2026-12-31", "Thursday, thirty-first December"),
    ("2027-01-15", "Friday, fifteenth January twenty twenty-seven"),
    ("23/12/2026", "tomorrow"),
    ("due 2026-12-25", "due this Friday"),
    ("2026-12-23T18:30", "tomorrow at six thirty P M"),
    # times
    ("6pm", "six P M"),
    ("6 pm", "six P M"),
    ("6:30pm", "six thirty P M"),
    ("10 am", "ten A M"),
    ("18:30", "six thirty P M"),
    ("9:05", "nine oh five"),
    ("at 7:00 AM", "at seven A M"),
    # plain numbers
    ("3 tasks", "three tasks"),
    ("1,200 users", "one thousand two hundred users"),
    ("3 of 5", "three of five"),
    ("24/7", "twenty-four seven"),
    # URLs are not read
    ("see https://x.com/v3?a=1 now", "see link on screen now"),
    ("docs at example.com/v2", "docs at link on screen"),
]

# phone numbers: digit groups with pauses on headphones; on speakers they stay on screen
PHONES: list[tuple[str, str]] = [
    ("+91 98765 43210", "plus nine one, nine eight seven six five, four three two one zero"),
    ("+91-98765-43210", "plus nine one, nine eight seven six five, four three two one zero"),
    ("+1 415-555-0100", "plus one, four one five, five five five, zero one zero zero"),
    ("98765 43210", "nine eight seven six five, four three two one zero"),
    ("1800-891-4416", "one eight zero zero, eight nine one, four four one six"),
    ("080 4567 8901", "zero eight zero, four five six seven, eight nine zero one"),
]


@pytest.mark.parametrize(("raw", "spoken"), TABLE)
def test_spoken_form(raw: str, spoken: str) -> None:
    assert normalise_for_speech(raw, today=TODAY) == spoken


@pytest.mark.parametrize(("raw", "spoken"), PHONES)
def test_phone_headphones_digit_groups(raw: str, spoken: str) -> None:
    assert normalise_for_speech(f"Call {raw}.", today=TODAY, headphones=True) == f"Call {spoken}."


@pytest.mark.parametrize(("raw", "spoken"), PHONES)
def test_phone_on_speakers_stays_on_screen(raw: str, spoken: str) -> None:
    assert normalise_for_speech(f"Call {raw}.", today=TODAY) == "Call a phone number on screen."


def test_table_size() -> None:
    assert len(TABLE) + len(PHONES) >= 80


def test_no_digits_left_and_idempotent() -> None:
    for raw, _ in TABLE + PHONES:
        for hp in (False, True):
            out = normalise_for_speech(raw, today=TODAY, headphones=hp)
            assert not any(c.isdigit() for c in out), (raw, out)
            assert normalise_for_speech(out, today=TODAY, headphones=hp) == out


def test_long_inputs_stay_linear() -> None:
    """Adversarial runs for the new patterns (digit groups, signs, suffixes) finish fast."""
    for bad in ("1 " * 20000, "+1 " * 15000, "12-" * 15000, "v1." * 15000, "1x" * 20000, "₹1 " * 10000):
        t = time.perf_counter()
        normalise_for_speech(bad, today=TODAY)
        assert time.perf_counter() - t < 3.0, bad[:12]
