"""The spoken-style rewriter on 100 sample answers: no markdown, URLs, IDs or citation markers are ever spoken,
"Sources: <names>." is the last spoken line, and long sentences are split where a natural break exists."""

from __future__ import annotations

import re

import pytest

from personal_assistant.voice.conversation.rewrite import (
    SpokenStyle,
    clean_sentence,
    source_names,
    spoken_style,
)
from personal_assistant.voice.speak.normalise import normalise_for_speech

HAND = [
    "**Today** you have three tasks: call Ravi, review the deck, and gym.",
    "## Plan\n- 9:00 deep work\n- 11:00 call with Meera\n- 17:00 gym",
    "Done. I added *Call the CA* for Friday (id: 8f3a2b91).",
    "Task `task_8f3a2b9c` is marked done.",
    "Your reminder 3f2504e0-4f89-11d3-9a0c-0305e82c3301 fires at 6 pm.",
    "See https://example.com/very/long/path?q=1 for details.",
    "The Fellowship deadline is in 12 days [1]. Sources: fellowships.com, https://www.livemint.com/startups/fellowship",
    "Runway is about 14 months at the current burn; revenue grew 12% last month, and churn stayed flat at 2%, which is good.",
    "I moved the gym to 7 pm — the investor call now sits at 5 pm, and your evening is free after 8.",
    "Here is the link: https://calendar.example.com/event/abc123",
    "Ticket #4821 was closed yesterday.",
    "Source: Economic Times",
    "1. Call Ravi\n2. Email Priya\n3. Book the venue",
    "> Quote: ship it today.\nOk, shipped.",
    "Your balance is ₹1,25,000 (ref: TXN-99812) as of today.",
    "| Day | Task |\n|---|---|\n| Mon | Deck |",
    "I found two leads: Acme Corp (id 77ab12cd) and Zeta Labs.",
    "Note saved [2][3].",
    "Read more at www.example.org.",
    "References: Mint; Reuters; https://www.bloomberg.com/news",
]
SUBJECTS = ["call with Meera", "deck review", "gym session", "investor update", "CA meeting", "Momentum sync",
            "Vitalis check-in", "board prep", "tax filing", "hiring call"]  # fmt: skip
TEMPLATES = [
    "**{s}** is at 4 pm today (id: {h}).",
    "I added {s} for tomorrow. See https://app.example.com/t/{h}",
    "Your {s} moved to Friday [1]. Sources: example.com, https://news.example.org/a/{h}",
    "- {s} at 10\n- lunch at 1\n- {s} follow-up at 3",
    "Okay; {s} is now at 6 pm, and the gym moves to 7 pm, and dinner is at 9 pm, and you have nothing after that tonight at all.",
    "{s} ({h}) is done — next is the weekly review, and after that the evening is free for you to rest.",
    "Reminder {u} for {s} fires at 9 am.",
    "_{s}_ has 3 subtasks: draft, review, send.",
]  # fmt: skip
HEXES = ["8f3a2b91", "a1b2c3d4e5", "77ab12cd", "deadbeef42", "0a9f8e7d"]
UUIDS = ["3f2504e0-4f89-11d3-9a0c-0305e82c3301", "123e4567-e89b-12d3-a456-426614174000"]


def corpus() -> list[str]:
    out = list(HAND)
    i = 0
    while len(out) < 100:
        t = TEMPLATES[i % len(TEMPLATES)]
        out.append(
            t.format(
                s=SUBJECTS[(i // len(TEMPLATES)) % len(SUBJECTS)],
                h=HEXES[i % len(HEXES)],
                u=UUIDS[i % len(UUIDS)],
            )
        )
        i += 1
    return out


ANSWERS = corpus()
_BAD = re.compile(
    r"https?://|www\.|\[\d\]|[*_`#|>]|\b[0-9a-f]{8}-[0-9a-f]{4}|\b(?=\w*\d)(?=\w*[a-f])[0-9a-f]{7,}\b"
)


def test_corpus_has_100() -> None:
    assert len(ANSWERS) == 100 and len(set(ANSWERS)) == 100


@pytest.mark.parametrize("answer", ANSWERS)
def test_nothing_unspeakable_survives(answer: str) -> None:
    lines = spoken_style(answer)
    assert lines, answer
    for line in lines:
        assert not _BAD.search(line), (answer, line)
        assert line[-1] in ".!?", line
        spoken = normalise_for_speech(line, today=None)
        assert not _BAD.search(spoken), (answer, spoken)


@pytest.mark.parametrize(
    "answer", [a for a in ANSWERS if re.search(r"(?im)^\s*(sources?|references?)\s*:|Sources:", a)]
)
def test_sources_line_is_last(answer: str) -> None:
    lines = spoken_style(answer)
    assert lines[-1].startswith(("Source:", "Sources:")), lines
    assert sum(1 for x in lines if x.startswith(("Source:", "Sources:"))) == 1


def test_sources_names() -> None:
    assert spoken_style(
        "Fellowship is in 12 days [1]. Sources: fellowships.com, https://www.livemint.com/startups/fellowship"
    ) == [
        "Fellowship is in 12 days.",
        "Sources: fellowships, livemint.",
    ]
    assert source_names("Mint; Reuters; https://www.bloomberg.com/news") == ["Mint", "Reuters", "bloomberg"]


def test_long_sentences_are_split() -> None:
    long = ANSWERS[7]
    lines = spoken_style(long)
    assert len(lines) >= 2 and all(len(x.split()) <= 26 for x in lines), lines


def test_ids_removed_words_kept() -> None:
    assert (
        clean_sentence("Done. I added Call the CA for Friday (id: 8f3a2b91).")
        == "Done. I added Call the CA for Friday."
    )
    assert clean_sentence("Ticket #4821 was closed yesterday.") == "Ticket was closed yesterday."
    assert clean_sentence("See link.") == "The link is on screen."
    assert clean_sentence("Read more.") == ""
    assert clean_sentence("Gym at 7 pm.") == "Gym at 7 pm."  # plain numbers are not ids


def test_streaming_holds_sources_until_finish() -> None:
    st = SpokenStyle()
    assert st.feed("Sources: Mint, Reuters.") == []
    assert st.feed("You have two calls.") == ["You have two calls."]
    assert st.finish() == ["Sources: Mint, Reuters."]
    assert st.finish() == []
