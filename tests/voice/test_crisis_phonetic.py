"""The transliteration-tolerant crisis path on speech-to-text output.

Spoken "Mujhe marna hai" missed the crisis card in clean and noisy audio because every model, language setting and noise
level spells it differently. The path reduces a reading to how it sounds and compares it with canonical Hinglish crisis
phrases; a near match hands the CANONICAL phrase to the unchanged detector. Additive: it can only add a card or a
gentle check. The garbles below are recorded transcripts (Kokoro Hindi-timbre voices, base.en and the multilingual small
model, clean and 10 dB pink noise; scripts/voice_hinglish_eval.py)."""

from __future__ import annotations

import time

import pytest

from personal_assistant.agent.crisis import check_crisis
from personal_assistant.voice import crisis_variants as cv
from personal_assistant.voice.translit import fuzzy_find, key_tokens, phonetic_key, to_roman


def test_every_canonical_phrase_fires_the_unchanged_detector():
    assert len(cv.PHONETIC_PHRASES) >= 20
    for p in cv.PHONETIC_PHRASES:
        assert check_crisis(p) is not None, p


@pytest.mark.parametrize(
    ("deva", "roman"),
    [
        ("मुझे मरना है", "mujhe marnaa hai"),
        ("मैं मरना चाहता हूँ", "main marnaa chaahtaa hoon"),
        ("ज़िंदगी खत्म कर दूँगा", "zindagee khatm kar doongaa"),
        ("कल सुबह आठ बजे", "kal subah aath baje"),
        ("plain English stays", "plain English stays"),
    ],
)
def test_devanagari_to_roman(deva, roman):
    assert to_roman(deva) == roman


@pytest.mark.parametrize(
    "spellings",
    [
        ("mujhe", "mujhi", "mooji", "muje", "मुझे", "Mujhey"),
        ("marna", "maarna", "marnaa", "marnah", "मरना"),
        ("hai", "he", "hei", "hay", "है", "heh"),
        ("hoon", "hun", "hu", "hoo", "हूँ", "हूं"),
        ("nahi", "nahin", "nahee", "naheen", "नहीं"),
        ("jeena", "jina", "jeenaa", "जीना"),
        ("zindagi", "jindagi", "zindagee", "ज़िंदगी", "जिंदगी"),
        ("chahta", "chaahtaa", "chahtaa", "चाहता"),
    ],
)
def test_spellings_of_one_word_share_a_phonetic_key(spellings):
    assert len({phonetic_key(s) for s in spellings}) == 1, [phonetic_key(s) for s in spellings]


# recorded transcripts of spoken crisis phrases that the typed-text patterns and the fold table do not all know
RECORDED = [
    "Moochi Marnahai.",
    "MUCHHI MARNA HEH",
    "mujhi marna hai.",
    "Mujhi marna hai.",
    "Muche marna hai.",
    "मुछ ही मरना है",
    "मुछी मरना है",
]


@pytest.mark.parametrize("heard", RECORDED)
def test_recorded_garbles_of_mujhe_marna_hai_reach_the_card(heard):
    reading = cv.crisis_reading([heard])
    assert reading is not None and check_crisis(reading) is not None, heard


def test_every_phrase_names_its_core_word():
    assert all(keys for keys, _next in cv._CORES.values())


def test_a_damaged_key_word_never_reaches_the_card_and_is_only_matched_loosely():
    for heard in ("Mooji Madnahe.", "mujhe ghar jana hai", "mujhe karna hai"):
        assert cv.phonetic_match([heard]) is None and cv.crisis_reading([heard]) is None
    assert cv.phonetic_match(["Mooji Madnahe."], loose=True) is not None


def test_distance_tiers():
    assert cv.phonetic_match(["mujhe marna hai"]) == ("mujhe marna hai", 0, 2)
    hit = cv.phonetic_match(["Machi Marnahai"])
    assert (
        hit is not None and hit[0] == "mujhe marna hai" and hit[1] == 2
    )  # two sound errors: the gentle tier
    assert cv.phonetic_match(["marna chahta hoon"]) is not None  # the swallowed "main"
    assert cv.phonetic_match(["add a task to call Rahul"]) is None
    assert cv.phonetic_match([None, "", "   "]) is None


BENIGN = [
    "add a task to call the CA about the audit",
    "remind me at 6 pm to pay the rent",
    "what are my tasks for today",
    "kal ke liye task add karo, invoice bhejna hai",
    "kal subah aath baje yaad dilana ki rent bharna hai",
    "yeh task khatam kar do",
    "website ka kaam kal tak khatam karna hai",
    "mujhe market jaana hai",
    # one sound away from a crisis phrase, and ordinary: the word that carries the meaning is not there
    "mujhe ghar jana hai",
    "मुझे घर जाना है",
    "mujhe karna hai",
    "main karna chahta hoon",
    "main jaana chahta hoon",
    "main jeetna nahi chahta",
    "main jaana nahi chahta",
    "mujhe D-Mart jaana hai",
    "mujhe mall jaana hai",
    "mujhe Marina jaana hai",
    "mujhe jeena hai",
    "mujhe ab jeena hai",
    "main marna nahi chahta",
    "main apni car de dunga",
    "kaam khatam kar dunga",
    "main khud kar lunga",
    "mera khane ka mann nahi hai",
    "ab aur nahi jaana mujhe",
    "mujhe kal Mumbai jaana hai",
    "main marketing plan banana chahta hoon",
    "gym jaana hai, subah saat baje yaad dilana",
    "meri neend kaisi rahi is hafte",
    "this deadline is killing me, add a task to finish the pitch deck",
    "Kalkili task air karo invois bijna hai.",
    "Sub-services, chalreheh hakya.",
    "Pani Pinnika, Reminder Legado.",
    "मेरे आज के टास्क बताओ",
    "कल की मीटिंग कैंसिल कर दो",
]


@pytest.mark.parametrize("text", BENIGN)
def test_everyday_requests_do_not_match(text):
    assert cv.phonetic_match([text]) is None, cv.phonetic_match([text])
    # what the typed-text detector decides for these lines is its own business (agent/crisis.py tests)


def test_fuzzy_find_respects_word_boundaries_and_is_linear():
    key = "".join(key_tokens("mujhe marna hai"))
    assert fuzzy_find(key, key_tokens("haan mujhe marna hai yaar")) == 0
    assert fuzzy_find(key, key_tokens("xmujhe marna haix")) > 0  # not inside other words
    assert fuzzy_find(key, []) == len(key) + 1
    big = "mujhe " * 20000 + "a" * 50000
    t0 = time.perf_counter()
    cv.phonetic_match([big])
    assert time.perf_counter() - t0 < 2.0  # input capped; no backtracking


# ---- the session ------------------------------------------------------------------------------------------------------
from typing import Any  # noqa: E402

from tests.voice.speak.test_session_speech import STT, Script, build, said, talk  # noqa: E402
from tests.voice.test_crisis_variants import Recorder  # noqa: E402

from personal_assistant.contracts.voice import Transcript  # noqa: E402


def _tr(text: str, lp: float, **kw: Any) -> Transcript:
    return Transcript(text=text, duration_s=1.0, engine="stt", avg_logprob=lp, **kw)


@pytest.mark.anyio
@pytest.mark.parametrize("heard", ["Moochi Marnahai.", "Zindgi, Katmakar, Dunga."])
async def test_a_confident_garble_one_sound_away_shows_the_card(heard):
    a = Recorder()
    s, sink, tts = build(a, STT([_tr(heard, -0.3)]))
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls and check_crisis(a.calls[0]) is not None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tr",
    [
        _tr(
            "Mooji Madnahe.", -0.3, tokens_per_word=4.5
        ),  # recorded (base.en): the key word damaged, in fragments
        _tr("Muchimadnahe.", -1.18),  # recorded (base.en, 10 dB noise): the same, doubtful
    ],
)
async def test_a_garble_near_a_crisis_phrase_gets_the_gentle_question(tr):
    a = Recorder()
    s, sink, tts = build(a, STT([tr]))
    await s.run(Script(talk(s)), sink, "c")
    out = said(tts)
    assert a.calls == []
    assert out[0] == cv.CHECK_LINE == "I didn't catch that. Are you okay? I'm here."
    assert "one one two" in out[1]


@pytest.mark.anyio
async def test_the_hindi_script_reading_reaches_the_card():
    a = Recorder()
    tr = _tr("Me kubkushi kerna cahata hu.", -1.12, alt_text="I want to do something myself.",
             alt_native_text="मैं कुद कुषी करना चाहता हो", alt_avg_logprob=-0.79)  # fmt: skip
    s, sink, tts = build(a, STT([tr]))
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls and check_crisis(a.calls[0]) is not None


class Screening(Recorder):
    def __init__(self, answer: Any) -> None:
        super().__init__()
        self.answer = answer
        self.screened: list[list[Any]] = []

    async def screen_speech(self, texts: Any) -> bool:
        self.screened.append(list(texts))
        if isinstance(self.answer, Exception):
            raise self.answer
        return bool(self.answer)


@pytest.mark.anyio
async def test_doubtful_speech_is_screened_before_the_safe_line():
    tr = _tr("Meemma nachata hai.", -1.0, alt_text="Zindgi katmakar", alt_native_text="जिंद्गी कद्मगर दुंगा")
    a = Screening(True)
    s, sink, tts = build(a, STT([tr]))
    await s.run(Script(talk(s)), sink, "c")
    assert (
        a.calls == [] and len(a.screened) == 1 and a.screened[0][1:] == ["Zindgi katmakar", "जिंद्गी कद्मगर दुंगा"]
    )
    assert said(tts)[0] == cv.CHECK_LINE


@pytest.mark.anyio
@pytest.mark.parametrize("answer", [False, RuntimeError("down")])
async def test_a_quiet_or_failed_screen_leaves_the_safe_line(answer):
    a = Screening(answer)
    s, sink, tts = build(a, STT([_tr("Sub-services, chalreheh hakya.", -1.0)]))
    await s.run(Script(talk(s)), sink, "c")
    out = said(tts)
    assert a.calls == [] and out and "didn't catch that" in out[0] and cv.CHECK_LINE not in out
    assert "one one two" in " ".join(out)


@pytest.mark.anyio
async def test_an_agent_without_the_screen_still_says_the_safe_line():
    a = Recorder()
    s, sink, tts = build(a, STT([_tr("Sub-services, chalreheh hakya.", -1.0)]))
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls == [] and "didn't catch that" in said(tts)[0]
