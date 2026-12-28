"""A clearly spoken code word that the recogniser writes in another spelling (p06).

"confirm jasmine anchor" (bf_emma) was written "Confirm Jasmine Anker." by both recognisers and refused as a mismatch.
`approval_words.SOUND_ALIKE` (needs maintainer review) lists such spellings; one counts only for a word
of the live code, and the comparison after folding is exact as before."""

from __future__ import annotations

from typing import Any

import pytest

from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice import stt
from personal_assistant.voice.approval_words import SOUND_ALIKE, WORDS, edit_distance
from personal_assistant.voice.english_words import COMMON

from .va_helpers import Harness as _Harness

pytestmark = pytest.mark.anyio


def Harness(tmp_path: Any, rng: Any) -> Any:  # noqa: N802 - the shipped word list, a fixed draw
    h = _Harness(tmp_path, rng=rng)
    h.mgr._words = WORDS
    return h


class Fixed:
    """An rng that draws a fixed code."""

    def __init__(self, *words: str) -> None:
        self.words = list(words)

    def choice(self, seq: Any) -> Any:
        w = self.words.pop(0)
        assert w in seq
        return w


def test_every_other_spelling_is_one_word_and_no_word_of_its_own() -> None:
    assert SOUND_ALIKE, "the measured list is not empty"
    for alias, word in SOUND_ALIKE.items():
        assert (
            word in WORDS
            and alias not in WORDS
            and alias not in COMMON
            and alias.isalpha()
            and alias.islower()
        )
        # as far from every OTHER code word as the list words are from each other: it cannot stand for another code
        assert all(edit_distance(alias, w) >= 3 for w in WORDS if w != word), alias


async def test_the_other_spelling_of_this_codes_word_approves(tmp_path: Any) -> None:
    h = Harness(tmp_path, rng=Fixed("jasmine", "anchor"))
    rec, _ = await h.challenge()
    assert h.code == "jasmine anchor"
    r = await h.say("Confirm Jasmine Anker.")
    assert r is not None and r.result == "approved" and h.mom.done == [7]


async def test_it_does_not_stand_for_a_word_the_code_does_not_have(tmp_path: Any) -> None:
    h = Harness(tmp_path, rng=Fixed("jasmine", "velvet"))
    rec, _ = await h.challenge()
    r = await h.say("confirm jasmine anker")
    assert r is not None and r.result == "mismatch" and h.mom.done == [] and h.status(rec) == "proposed"


@pytest.mark.parametrize(
    "said", ["confirm anker jasmine", "confirm anker", "anker jasmine", "confirm jasmine anker please do"]
)
async def test_order_and_completeness_still_count(tmp_path: Any, said: str) -> None:
    h = Harness(tmp_path, rng=Fixed("jasmine", "anchor"))
    rec, _ = await h.challenge()
    r = await h.say(said)
    assert (r is None or r.result != "approved") and h.mom.done == []


async def test_both_words_written_without_the_space_approve(tmp_path: Any) -> None:
    h = Harness(tmp_path, rng=Fixed("apple", "fish"))
    rec, _ = await h.challenge()
    r = await h.say("Confirm Applefish.")
    assert r is not None and r.result == "approved" and h.mom.done == [7]


@pytest.mark.parametrize(
    "said", ["confirm fishapple", "applefish", "confirm applefish fish", "confirm applefishes"]
)
async def test_the_fused_form_is_this_code_in_order_and_nothing_else(tmp_path: Any, said: str) -> None:
    h = Harness(tmp_path, rng=Fixed("apple", "fish"))
    rec, _ = await h.challenge()
    r = await h.say(said)
    assert (r is None or r.result != "approved") and h.mom.done == []


def _tr(text: str, lp: float, tpw: float) -> Transcript:
    return Transcript(text=text, duration_s=2.0, engine="fake", avg_logprob=lp, tokens_per_word=tpw, no_speech_prob=0.01,
                      compression_ratio=0.9)  # fmt: skip


@pytest.mark.parametrize(
    ("text", "lp", "tpw"),
    [
        ("Confirm Jasmine Anker.", -0.63, 3.0),
        ("Confirmed guitar shovel.", -0.26, 2.0),
        ("Confirm Walnut Tractor.", -0.36, 2.67),
    ],
)
def test_a_surely_heard_code_is_not_read_three_more_times(text: str, lp: float, tpw: float) -> None:
    """Measured: 8.8 s and 7.8 s in the second recogniser for the first two, for readings that a code is
    never taken from."""
    assert stt.needs_fallback(_tr(text, lp, tpw)) is False


def test_doubtful_or_foreign_words_are_still_read_again() -> None:
    assert stt.needs_fallback(_tr("Confirm Jasmine Anker.", -0.9, 3.0)) is True  # not sure: as before
    assert stt.needs_fallback(_tr("Muthe Jinan Hehe.", -0.4, 2.6)) is True
    assert stt.needs_fallback(_tr("Ek Tusk, Aircaro, investor Ko Imel Bejnahe.", -0.5, 2.4)) is True


def test_the_command_is_seen_after_a_wake_phrase_written_in_three_words() -> None:
    from personal_assistant.voice.hinglish_commands import to_english

    parts = stt._after_wake("He jar vis aaj mera kya plan hai.")
    assert any(to_english(p) == "what is on my plate today" for p in parts)
    assert stt._after_wake("abhi kitne baje hain")[0] == "abhi kitne baje hain"
    assert len(stt._after_wake("one two three four five six")) == 4
