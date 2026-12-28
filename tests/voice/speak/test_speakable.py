# ruff: noqa: RUF001
"""The speakable-text table for the forms the file-audio voice run heard wrong, and the safety net at the engines.

Measured on main with the raw text handed to Kokoro (no normaliser): "₹3.2L" was read "three rupees twenty paise L" and
"+91 98765 43210" as quantities. In the session those were already spelled out; the gap was text reaching an engine
without the normaliser, plus forms with no rule ("12/03", "CA", a PIN, "Rs 5000/-", "24x7", "FY26")."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from personal_assistant.voice.speak.normalise import normalise_for_speech, speakable

TODAY = date(2026, 12, 23)  # a Wednesday

TABLE: list[tuple[str, str]] = [
    # the two reported defects
    ("₹3.2L", "three point two lakh rupees"),
    ("Runway is ₹3.2L this month", "Runway is three point two lakh rupees this month"),
    # the forms the task names
    ("Rs 5,000", "five thousand rupees"),
    ("Rs 5000/-", "five thousand rupees"),
    ("₹5,000/- only", "five thousand rupees only"),
    ("12/03", "twelfth March"),
    ("due 12/03", "due Friday, twelfth March twenty twenty-seven"),
    ("due on 05/01", "due on Tuesday, fifth January twenty twenty-seven"),
    ("pay by 27/12", "pay by this Sunday"),
    ("3pm", "three P M"),
    ("at 3 pm", "at three P M"),
    ("7:05am", "seven oh five A M"),
    ("GST", "G S T"),
    ("ask the CA", "ask the C-A"),
    ("call the CA about GST", "call the C-A about G S T"),
    ("Q3", "quarter three"),
    ("Q3 revenue", "quarter three revenue"),
    ("H1 plan", "half one plan"),
    ("2026-12-27", "this Sunday"),
    ("due 2026-12-24", "due tomorrow"),
    ("Series A", "Series A"),
    # digit strings: codes are said digit by digit, never as a quantity (item 8)
    ("pin 70395", "pin seven zero three nine five"),
    ("PIN code 560001", "PIN code five six zero zero zero one"),
    ("OTP 703995", "O T P seven zero three nine nine five"),
    ("OTP is 4821", "O T P is four eight two one"),
    ("code 404", "code four zero four"),
    ("flight number 6045", "flight number six zero four five"),
    ("order no. 88213", "order number eight eight two one three"),
    ("id #4471", "id four four seven one"),
    ("order 500 units", "order five hundred units"),  # a quantity stays a quantity
    ("account number 123456789012", "account number a number on screen"),  # long: private on speakers
    # fractions, scores, always-on
    ("1/2", "one half"),
    ("3/4 done", "three quarters done"),
    ("9/10", "nine out of ten"),
    ("24x7", "twenty-four seven"),
    ("24/7 support", "twenty-four seven support"),
    ("100+ leads", "one hundred plus leads"),
    # fiscal years, measures, abbreviations
    ("FY26", "financial year twenty-six"),
    ("FY 2026-27", "financial year twenty twenty-six twenty-seven"),
    ("50 kg", "fifty kilograms"),
    ("1 kg", "one kilogram"),
    ("5km", "five kilometres"),
    ("w.r.t. the PR", "with respect to the P R"),
    ("by EOD", "by end of day"),
    ("EMI of ₹12,500", "E-M-I of twelve thousand five hundred rupees"),
    ("TDS and ITR", "T-D-S and I-T-R"),
    ("the KPI", "the K-P-I"),
    ("CEO and CTO", "C-E-O and C-T-O"),
    ("A/B test", "A B test"),
    ("3-4 days", "three to four days"),
]


def test_table_has_at_least_forty_cases():
    assert len(TABLE) >= 40


@pytest.mark.parametrize(("written", "spoken"), TABLE)
def test_spoken_form(written, spoken):
    out = normalise_for_speech(written, today=TODAY)
    assert out == spoken
    assert not any(c.isdigit() for c in out)
    assert normalise_for_speech(out, today=TODAY) == out  # idempotent


def test_phone_number_digit_by_digit_with_headphones_and_private_on_speakers():
    assert (
        normalise_for_speech("+91 98765 43210", headphones=True)
        == "plus nine one, nine eight seven six five, four three two one zero"
    )
    assert normalise_for_speech("Call +91 98765 43210", headphones=False) == "Call a phone number on screen"
    assert normalise_for_speech("account number 123456789012", headphones=True).endswith(
        "one two three four five six seven eight nine zero one two"
    )


def test_speakable_is_the_net_for_text_nobody_normalised():
    assert speakable("Pay ₹3.2L to +91 98765 43210 by 3pm") == (
        "Pay three point two lakh rupees to plus nine one, nine eight seven six five, four three two one zero by three P M"
    )
    assert "paise" not in speakable("₹3.2L")
    for clean in (
        "Done.",
        "Call a phone number on screen",
        "To approve, say confirm, followed by the code: maple tiger.",
    ):
        assert speakable(clean) is clean  # no digits: untouched, the session's own choices stand


class _FakeKokoro:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def create(self, text, *, voice, speed, lang):
        self.seen.append(text)
        return np.zeros(240, dtype=np.float32), 24000


@pytest.mark.parametrize(
    "raw", ["₹3.2L", "+91 98765 43210", "Rs 5,000 due 12/03", "PIN 560001", "2026-12-27 at 3pm"]
)
def test_kokoro_engine_never_sees_digits_or_currency_signs(raw):
    """Before the raw string went to the phonemiser as it was (measured: "three rupees twenty paise L")."""
    from personal_assistant.voice.tts import KokoroTTS

    tts = KokoroTTS("model.onnx", "voices.bin")
    tts._k = _FakeKokoro()
    tts.synthesize(raw, voice="af_heart")
    (seen,) = tts._k.seen
    assert not any(c.isdigit() or c in "₹$€£%" for c in seen), seen
