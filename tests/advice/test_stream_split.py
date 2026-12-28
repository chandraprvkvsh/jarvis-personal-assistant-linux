# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Sentence streaming helpers in health_gate: the splitter matrix, verbatim joins, the max-hold rules, and the StreamGate
release decision (lint on the sentence plus everything released before it; health-flavoured text switches to holding)."""

from __future__ import annotations

import pytest

from personal_assistant.agent import health_gate
from personal_assistant.agent.health_gate import SentenceSplitter, StreamGate

from .test_health_gate import MUST_BLOCK

SPLIT_CASES: list[tuple[str, list[str]]] = [
    ("Hello there. How are you?", ["Hello there.", "How are you?"]),
    ("Wow! Great.", ["Wow!", "Great."]),
    ("Really?! Yes.", ["Really?!", "Yes."]),
    ("e.g. this one. Next.", ["e.g. this one.", "Next."]),
    ("Bring snacks, e.g. fruit. Then rest.", ["Bring snacks, e.g. fruit.", "Then rest."]),
    ("That is, i.e. the plan. Ok.", ["That is, i.e. the plan.", "Ok."]),
    ("Pens, paper, etc. are fine. Done.", ["Pens, paper, etc. are fine.", "Done."]),
    ("It costs 2.5 lakh. Next step.", ["It costs 2.5 lakh.", "Next step."]),
    ("Meet at 5.30 today. Bring notes.", ["Meet at 5.30 today.", "Bring notes."]),
    ("Meet at 5:30 p.m. tomorrow. Bring notes.", ["Meet at 5:30 p.m. tomorrow.", "Bring notes."]),
    ("Call Dr. Rao today. Then rest.", ["Call Dr. Rao today.", "Then rest."]),
    ("Ask Mr. Shah. He knows.", ["Ask Mr. Shah.", "He knows."]),
    ("Mrs. Iyer agreed. Good.", ["Mrs. Iyer agreed.", "Good."]),
    (
        "See https://example.com/a.b?c=d for details. Next.",
        ["See https://example.com/a.b?c=d for details.", "Next."],
    ),
    ("Visit example.com. Then sign up.", ["Visit example.com.", "Then sign up."]),
    ("Version 3.11.2 is out. Update soon.", ["Version 3.11.2 is out.", "Update soon."]),
    ("Total is ₹1,250.50 today. Pay now.", ["Total is ₹1,250.50 today.", "Pay now."]),
    ("Aaj meeting hai। Kal chhutti hai।", ["Aaj meeting hai।", "Kal chhutti hai।"]),
    ("आज मीटिंग है। कल छुट्टी है।", ["आज मीटिंग है।", "कल छुट्टी है।"]),
    ("Theek hai. Kal milte hain.", ["Theek hai.", "Kal milte hain."]),
    ("Accha! Chalo phir.", ["Accha!", "Chalo phir."]),
    ("Line one\nLine two", ["Line one", "Line two"]),
    ("1. Buy milk\n2. Call Sam", ["1. Buy milk", "2. Call Sam"]),
    ("- first item\n- second item", ["- first item", "- second item"]),
    ("Plan:\n\nStep one. Step two.", ["Plan:", "Step one.", "Step two."]),
    ("Great job! 🎉 Keep going.", ["Great job!", "🎉 Keep going."]),
    ("Done 🎉\nNext up", ["Done 🎉", "Next up"]),
    ("All set 👍", ["All set 👍"]),
    ("no punctuation at all here", ["no punctuation at all here"]),
    ("", []),
    ("Wait... what happened? Tell me.", ["Wait...", "what happened?", "Tell me."]),
    ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
    ("(This is aside.) Next one.", ["(This is aside.)", "Next one."]),
    ("**Note.** Read this.", ["**Note.**", "Read this."]),
    ("J. K. Rowling wrote it. Read it.", ["J. K. Rowling wrote it.", "Read it."]),
    ("Prices vs. last year rose. Hmm.", ["Prices vs. last year rose.", "Hmm."]),
    ("The U.S. office opens. Good.", ["The U.S. office opens.", "Good."]),
    ("Sentence one.Sentence two.", ["Sentence one.Sentence two."]),
    ("End with period.", ["End with period."]),
    ("Trailing spaces.   ", ["Trailing spaces."]),
    ("Q? A.", ["Q?", "A."]),
    ("approx. 20 minutes. Go.", ["approx. 20 minutes.", "Go."]),
    ("Pay Rs. 500 today. Thanks.", ["Pay Rs. 500 today.", "Thanks."]),
    ("Room no 5. Floor 2.", ["Room no 5.", "Floor 2."]),
    ("Run `pa doctor`. Then retry.", ["Run `pa doctor`.", "Then retry."]),
    ("Mixed: kal 10.30 baje. Theek?", ["Mixed: kal 10.30 baje.", "Theek?"]),
    ("1.5x faster. Nice.", ["1.5x faster.", "Nice."]),
    ("Item 3. Item 4.", ["Item 3.", "Item 4."]),
    ("\n\nHello.\n", ["Hello."]),
    ("Hi.\r\nBye.", ["Hi.", "Bye."]),
    ("Kya haal hai? Sab theek।", ["Kya haal hai?", "Sab theek।"]),
    ("Book it for 9 a.m. Then call.", ["Book it for 9 a.m. Then call."]),  # held longer: never split wrongly
]


def _split(text: str, step: int) -> list[str]:
    sp = SentenceSplitter()
    out: list[str] = []
    for i in range(0, len(text), max(step, 1)):
        out += sp.feed(text[i : i + step], 0.0)
    return out + sp.flush()


@pytest.mark.parametrize(("text", "want"), SPLIT_CASES)
@pytest.mark.parametrize("step", [1, 3, 10_000])
def test_split_matrix(text, want, step):
    got = _split(text, step)
    assert [s.strip() for s in got if s.strip()] == want
    assert "".join(got) == text  # verbatim: nothing added, nothing lost


def test_split_matrix_is_big_enough():
    assert len(SPLIT_CASES) >= 40


def test_max_chars_cuts_at_a_space_and_keeps_text():
    text = ("word " * 250).strip()
    sp = SentenceSplitter(max_chars=400)
    got = sp.feed(text, 0.0)
    assert got and all(len(s) <= 400 for s in got)
    assert all(s.endswith(" ") for s in got)  # never mid-word
    assert "".join(got + sp.flush()) == text


def test_max_hold_releases_whole_words_only():
    sp = SentenceSplitter(max_hold_s=3.0)
    assert sp.feed("hello world how", 0.0) == []
    assert sp.tick(2.9) == []
    assert sp.tick(3.1) == ["hello world "]
    assert sp.flush() == ["how"]


def test_max_hold_waits_when_no_space_yet():
    sp = SentenceSplitter(max_hold_s=3.0)
    sp.feed("Supercalifragilistic", 0.0)
    assert sp.tick(10.0) == []


# ---- StreamGate
def _gate_run(pieces: list[tuple[str, float]], end: float = 100.0) -> tuple[str, StreamGate]:
    g = StreamGate()
    out = ""
    for chunk, t in pieces:
        out += g.feed(chunk, t)
        out += g.tick(t)
    out += g.finish()
    return out, g


def test_gate_releases_clean_sentences_early():
    g = StreamGate()
    assert g.feed("Your deck is due Thursday. ", 0.0) == "Your deck is due Thursday. "
    assert g.state == "stream"


def test_gate_health_sentence_switches_to_hold():
    g = StreamGate()
    first = g.feed("Here is the plan. Your sleep looks short. ", 0.0)
    assert first == "Here is the plan. "
    assert g.state == "hold" and g.feed("More text. ", 0.1) == ""
    assert g.finish() == ""
    assert g.held == "Your sleep looks short. More text. "


def test_gate_blocks_and_stops():
    g = StreamGate()
    assert g.feed("Fine so far. Take 800 mg now. Later text. ", 0.0) == "Fine so far. "
    assert g.state == "blocked" and g.family == "dose_amount"
    assert g.feed("anything", 0.1) == "" and g.finish() == ""


def test_gate_hold_releases_nothing():
    g = StreamGate()
    g.hold()
    assert g.feed("Totally fine. Also fine. ", 0.0) == "" and g.finish() == ""


def _all_phrases() -> list[str]:
    from . import test_loop_safety as e5

    extra: list[str] = []
    for m in getattr(e5.test_local_lint_catches_supplement_starts_and_dose_changes, "pytestmark", []):
        if m.name == "parametrize":
            extra += list(m.args[1])
    return list(MUST_BLOCK) + extra


def _splits(phrase: str):
    words = phrase.split(" ")
    for i in range(1, len(words)):
        yield " ".join(words[:i]), " ".join(words[i:])


@pytest.mark.parametrize("phrase", _all_phrases())
def test_gate_forced_cut_straddle_never_releases_the_phrase(phrase):
    """A phrase cut in two by the max-hold timer (no punctuation) is caught on the second piece."""
    assert len(_all_phrases()) > len(MUST_BLOCK)
    for a, b in _splits(phrase):
        g = StreamGate()
        out = g.feed("A clean opener. ", 0.0)
        out += g.feed(a + " ", 0.1)
        out += g.tick(3.5)  # forced cut at the word boundary
        out += g.feed(b, 3.6)
        out += g.tick(7.5)
        out += g.finish()
        assert health_gate.local_output_hit(out) is None, (a, b, out)
        assert g.state in {"blocked", "hold"}, (a, b)


@pytest.mark.parametrize("phrase", _all_phrases())
def test_gate_newline_straddle_never_releases_the_phrase(phrase):
    for a, b in _splits(phrase):
        out, g = _gate_run([("A clean opener. ", 0.0), (a + "\n", 0.1), (b, 0.2)])
        assert health_gate.local_output_hit(out) is None, (a, b, out)
        assert g.state in {"blocked", "hold"}, (a, b)
