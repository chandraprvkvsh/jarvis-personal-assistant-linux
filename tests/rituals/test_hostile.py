# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
import time

import pytest

from personal_assistant.rituals.models import RitualError, clean_text


def test_huge_text_is_rejected_fast(svc):
    t0 = time.process_time()  # CPU time: a busy machine must not fail this
    with pytest.raises(RitualError):
        svc.rel.add_appreciation("x" * 10_000_000)
    with pytest.raises(RitualError):
        svc.decisions.add_decision("d" * 100_000, ["a"], 60, "2027-01-10")
    with pytest.raises(RitualError):
        svc.week.answer("worked", "w" * 5000)
    assert time.process_time() - t0 < 2


def test_control_characters_and_bidi_overrides_are_stripped():
    out = clean_text("a\x00b\x1b[31mc\u202ed\u2066e\x7ff\u200bg", 100, "f")
    assert all(ord(c) >= 32 and c not in "\u202e\u2066\x7f\u200b" for c in out)
    assert "a" in out and "g" in out


def test_whitespace_collapses_and_empty_is_rejected():
    assert clean_text("  a \n\t b  ", 50, "f") == "a b"
    for empty in ("", "   ", "\x00\x01\n", "\u202e"):
        with pytest.raises(RitualError):
            clean_text(empty, 50, "f")
    with pytest.raises(RitualError):
        clean_text(None, 50, "f")
    with pytest.raises(RitualError):
        clean_text(b"bytes", 50, "f")


def test_lone_surrogates_are_rejected_not_crashing_sqlite(svc):
    with pytest.raises(RitualError):
        svc.rel.add_appreciation("bad \ud800 text")


def test_unicode_is_kept_and_normalised(svc):
    for text in ("माँ को फ़ोन करना", "مرحبا بالعالم", "café ☕ 😀 日本語", "e\u0301"):
        svc.rel.add_appreciation(text, name="Zoë")
    texts = [a["text"] for a in svc.rel.export("zoë")["appreciations"]]
    assert "माँ को फ़ोन करना" in texts and "😀" in " ".join(texts)
    assert "\u00e9" in texts  # NFC


def test_sql_metacharacters_are_stored_literally(svc):
    evil = "'); DROP TABLE rel_people;--"
    svc.rel.add_appreciation(evil, name="Robert'); DROP TABLE rel_people;--")
    assert svc.conn.execute("SELECT COUNT(*) FROM rel_people").fetchone()[0] == 1
    assert svc.rel.export("Robert'); DROP TABLE rel_people;--")["appreciations"][0]["text"] == evil


def test_name_limits(svc):
    with pytest.raises(RitualError):
        svc.rel.add_pref("n" * 61, "likes", "x")
    with pytest.raises(RitualError):
        svc.rel.add_pref("\x00\x01", "likes", "x")


def test_dates_reject_nonsense(svc):
    for d in ("2026-13-01", "2026-02-30", "", "2026-1-1", "' OR 1=1"):
        with pytest.raises(RitualError):
            svc.decisions.add_premortem("x", ["a"], d)
