from __future__ import annotations

import pytest

from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.speak import hotwords as hw
from personal_assistant.voice.speak import readback as rb
from personal_assistant.voice.speak.settings import SpeechSettings, load_speech_settings
from personal_assistant.voice.speak.short import MORE_NOTE, ShortAnswer, shorten, strip_instant


def test_hotword_list_has_the_names_and_the_wake_phrase() -> None:
    got = hw.hotword_list("hey computer", extra=["Globex", "globex", *[f"Org{i}" for i in range(30)]])
    for name in (
        "Momentum",
        "Vitalis",
        "business hub",
        "focus shield",
        "Jarvis",
    ):
        assert name in got
    assert "hey computer" in got
    assert got.count("Globex") + got.count("globex") == 1
    assert len(got) <= 9 + len(hw.COMMAND_HOTWORDS) + 1 + hw.MAX_EXTRA
    assert hw.hotword_string()[:8] == "Momentum"
    assert hw.hotword_list(None, ["a;rm -rf", "x" * 200])[-1] == "x" * hw.MAX_WORD_LEN


@pytest.mark.parametrize(
    ("heard", "want"),
    [
        ("why see is a nice question", "why see is a nice question"),
        ("check business hub and focus shields", "check business hub and focus shield"),
        ("hello jarvis", "hello Jarvis"),
    ],
)
def test_correction_table(heard: str, want: str) -> None:
    assert hw.correct_transcript(heard) == want
    assert hw.correct_transcript(want) == want  # idempotent


def test_short_answer_trims_to_three_sentences_and_adds_note() -> None:
    text = "One. Two. Three. Four is dropped. Five too."
    out, trimmed = shorten(text)
    assert trimmed and out == f"One. Two. Three. {MORE_NOTE}"
    out, trimmed = shorten("Just one. And two.")
    assert not trimmed and out == "Just one. And two."


def test_short_answer_word_budget_and_markdown() -> None:
    long = "word " * 80
    out, trimmed = shorten(f"**Bold** start. {long}.")
    assert trimmed and out.endswith(MORE_NOTE) and "*" not in out
    assert len(out.split()) <= 60 + len(MORE_NOTE.split())
    sa = ShortAnswer(3, 10)
    first = sa.feed("a b c d e f g h i j k l m n.")
    assert first is not None and len(first.split()) <= 10
    assert sa.feed("More.") is None and sa.finish() == MORE_NOTE


def test_no_note_when_model_already_pointed_to_the_screen() -> None:
    sa = ShortAnswer()
    sa.feed("Here is the headline. I've put the details on screen.")
    for s in ("a.", "b.", "c."):
        sa.feed(s)
    assert sa.trimmed and sa.finish() is None


def test_instant_prefix_is_not_spoken() -> None:
    assert strip_instant("(instant) Added the task.") == "Added the task."
    assert shorten("(instant) Done and dusted.")[0] == "Done and dusted."


def test_write_intent_and_confidence_helpers() -> None:
    assert rb.is_write_intent("add a task to call Ravi tomorrow")
    assert rb.is_write_intent("remind me to pay rent")
    assert not rb.is_write_intent("what is on my plate")
    assert not rb.is_write_intent("what's the pipeline looking like")
    cfg = SpeechSettings()
    mk = lambda **k: Transcript(text="x", duration_s=1.0, engine="e", **k)  # noqa: E731
    assert rb.is_low_confidence(mk(avg_logprob=-1.0), cfg)
    assert rb.is_low_confidence(mk(compression_ratio=2.6), cfg)
    assert not rb.is_low_confidence(mk(avg_logprob=-0.3, compression_ratio=1.5), cfg)
    assert not rb.is_low_confidence(None, cfg) and not rb.is_low_confidence(mk(), cfg)
    assert rb.is_probably_silence(mk(no_speech_prob=0.7), cfg)
    assert rb.is_yes("Yes.") and rb.is_yes("yeah") and rb.is_no("No!") and not rb.is_yes("yes add it")
    assert rb.readback_phrase("add a task.") == "Did you say: add a task?"


def test_transcript_fields_are_additive() -> None:
    t = Transcript(text="a", duration_s=1.0, engine="e")
    assert t.avg_logprob is None and t.no_speech_prob is None and t.compression_ratio is None


def test_speech_settings_defaults_and_loading() -> None:
    import sqlite3

    assert SpeechSettings().readback_low_confidence is True and SpeechSettings().short_answers
    assert load_speech_settings(None) == SpeechSettings()
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE settings(key TEXT PRIMARY KEY, value_json TEXT, updated_utc TEXT)")
    c.execute("INSERT INTO settings VALUES('speech','{\"readback_low_confidence\": false}','t')")
    assert load_speech_settings(c).readback_low_confidence is False
    c.execute("UPDATE settings SET value_json='not json'")
    assert load_speech_settings(c) == SpeechSettings()
