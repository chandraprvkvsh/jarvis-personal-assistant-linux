# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A search answer is spoken first, then 'Sources: <site names>'. No URL, no domain suffix, no '[1]' is read
aloud; the screen keeps the links."""

from __future__ import annotations

import pytest

from personal_assistant.voice.segmenter import SentenceSegmenter
from personal_assistant.voice.speak.normalise import normalise_for_speech
from personal_assistant.voice.speak.plan import SpeakPlan, is_status_line
from personal_assistant.voice.speak.stream import SecureStream

REPLY = (
    "India beat Australia by 6 wickets in the final [1]. Australia were all out early [2]. It was a close game [1][2].\n\n"
    "Sources: [1] [bbc.com](https://www.bbc.com/sport/cricket/1?a=b) · [2] [espncricinfo.com](https://www.espncricinfo.com/x/2) "
    "· [3] [en.wikipedia.org](https://en.wikipedia.org/wiki/Final)"
)


def _sentences(text):
    seg, sec = SentenceSegmenter(), SecureStream(lambda: None)
    return seg.feed(sec.feed(text)) + seg.feed(sec.flush()) + seg.flush()


def _spoken(text, plan=None):
    plan = plan or SpeakPlan(3, 45)
    out = [x for x in (plan.feed(s) for s in _sentences(text)) if x]
    out += plan.finish()
    return [normalise_for_speech(x) for x in out]


def test_citation_markers_are_not_spoken():
    assert normalise_for_speech("India won the final [1].") == "India won the final."
    assert normalise_for_speech("It was close [1][2].") == "It was close."
    assert normalise_for_speech("It was close [1], [2].") == "It was close."


def test_sources_line_speaks_site_names():
    said = normalise_for_speech("Sources: [1] bbc.com · [2] espncricinfo.com · [3] en.wikipedia.org")
    assert said == "Sources: bbc, espncricinfo, wikipedia."
    assert normalise_for_speech("Sources: [1] www.thehindu.co.uk") == "Sources: thehindu."
    assert normalise_for_speech("Searched: [1] bbc.com") == "Searched: bbc."


def test_a_domain_elsewhere_is_still_a_link_note():
    assert "link on screen" in normalise_for_speech("Go to bbc.com now.")


def test_sources_line_is_held_and_said_last():
    assert is_status_line("Sources: [1] bbc.com · [2] espncricinfo.com")
    spoken = _spoken(REPLY)
    assert spoken[-1] == "Sources: bbc, espncricinfo, wikipedia."
    assert spoken[0].startswith("India beat Australia by six wickets")
    assert not any("http" in s or "link on screen" in s or " one." in s for s in spoken)


def test_sources_line_is_said_even_when_the_answer_was_cut():
    long = (
        " ".join(["India played very well in the final today."] * 8)
        + "\n\nSources: [1] [bbc.com](https://bbc.com/x)"
    )
    spoken = _spoken(long)
    assert "Sources: bbc." in spoken


@pytest.mark.parametrize(
    "line", ["Sources: see below", "Sources say the deal is off.", "Sources: http://x.example/a"]
)
def test_other_sources_sentences_are_not_status_lines(line):
    assert not is_status_line(line)
