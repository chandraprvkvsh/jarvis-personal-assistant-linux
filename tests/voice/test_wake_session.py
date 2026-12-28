"""What the hands-free session does with near names the recogniser WRITES as the wake name.

The real-voice false wakes were not spelling slips the text check let through: with "Jarvis" in the
speech vocabulary prompt, Whisper wrote "hey harvis" and "hey jervis" as "Hey, Jarvis, ...". So while a segment still
has to pass the wake check the session asks for a wake-aware reading (name out of the prompt, word probabilities
kept) and does not wake on a name the recogniser was not sure of. Fakes only."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anyio
import numpy as np
import pytest
from tests.coexist.test_wake_tables import NEVER
from tests.voice.test_session_never_silent import Assistant, Tts, tr, turn

from personal_assistant.contracts.fakes import FakeAudioSink, FakeSTT, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice import vocab
from personal_assistant.voice.native.wake import WAKE_NAME_MIN_PROB, name_word_probability
from personal_assistant.voice.session import VoiceSessionImpl
from personal_assistant.voice.stt import LEAD_TOKENS, LEAD_WORDS, FallbackSTT, FasterWhisperSTT

pytestmark = pytest.mark.anyio
P = "hey jarvis"
SLEPT = "write down that I slept seven hours"


class AwareStt(FakeSTT):
    """A recogniser that knows the wake-aware option and records how it was asked."""

    wake_aware = True

    def __init__(self, t) -> None:
        super().__init__([t.text])
        self.t = t
        self.asked: list[dict[str, Any]] = []

    def transcribe(self, audio, **kw):
        self.asked.append(kw)
        return self.t


def make(t, mode="handsfree", phrase=P, stt=None, **kw):
    a, tts = Assistant(), Tts()

    async def emit(ev):
        return None

    s = VoiceSessionImpl(
        vad=FakeVAD([0.0]), stt=stt or AwareStt(t), tts=tts, assistant=a,
        settings=VoiceSettings(mode=mode, wake_phrase=phrase), emit=emit, **kw,
    )  # fmt: skip
    s._sink = FakeAudioSink()
    s._limiter_stt = anyio.CapacityLimiter(1)
    s._limiter_tts = anyio.CapacityLimiter(1)
    return s, a, tts


def lead(*pairs):
    return [(w, p) for w, p in pairs]


@pytest.mark.parametrize(
    ("heard", "words"),
    [
        # what the recogniser wrote for "hey jervis, ..." and "hey harvis, ..." with the name in its prompt (measured)
        (f"Hey, Jarvis, {SLEPT}.", lead(("Hey,", 0.8), ("Jarvis,", 0.14))),
        ("Hey, Jarvis, show my goals for this week.", lead(("Hey,", 0.86), ("Jarvis,", 0.27))),
        ("Hey Jarvis, what is the weather tomorrow?", lead(("Hey", 0.44), ("Jarvis,", 0.01))),
        ("Hey Jarvas, plan my day.", lead(("Hey", 0.9), ("Jarvas,", 0.2))),
    ],
)
async def test_a_name_the_recogniser_was_not_sure_of_does_not_wake(heard, words):
    s, a, tts = make(tr(heard, -0.3, lead_words=words))
    await turn(s, ptt=False)
    assert a.texts == [] and tts.said == []


@pytest.mark.parametrize("prob", [WAKE_NAME_MIN_PROB, 0.63, 0.79, 0.98])
async def test_a_name_it_was_sure_of_wakes(prob):
    s, a, _ = make(tr(f"Hey Jarvis, {SLEPT}.", -0.3, lead_words=lead(("Hey", 0.8), ("Jarvis,", prob))))
    await turn(s, ptt=False)
    assert a.texts == [f"{SLEPT}."]


async def test_an_engine_without_word_probabilities_wakes_as_before():
    s, a, _ = make(tr(f"Hey Jarvis, {SLEPT}.", -0.3))
    await turn(s, ptt=False)
    assert a.texts == [f"{SLEPT}."]


async def test_push_to_talk_never_needs_a_sure_name():
    t = tr(f"Hey, Jarvis, {SLEPT}.", -0.3, lead_words=lead(("Hey,", 0.8), ("Jarvis,", 0.05)))
    s, a, _ = make(t, mode="ptt", phrase=None)
    await turn(s, ptt=True)
    assert a.texts == [f"Hey, Jarvis, {SLEPT}."]


async def test_the_acoustic_engine_keeps_its_own_rule():
    """The wake model heard the phrase itself: the word probability is not asked (unchanged behaviour)."""
    t = tr(f"Hey, Jarvis, {SLEPT}.", -0.3, lead_words=lead(("Hey,", 0.8), ("Jarvis,", 0.3)))
    s, a, _ = make(t)
    s.acoustic_wake()
    await turn(s, ptt=False)
    assert a.texts == [f"{SLEPT}."]


@pytest.mark.parametrize("heard", NEVER[::7])
async def test_rows_of_the_never_table_start_no_turn(heard):
    s, a, tts = make(tr(heard, -0.3))
    await turn(s, ptt=False)
    assert a.texts == [] and tts.said == []


async def test_hands_free_asks_for_a_wake_aware_reading_and_the_button_does_not():
    t = tr("the meeting moved to friday", -0.3)
    s, _, _ = make(t)
    await turn(s, ptt=False)
    assert s.stt.asked[0]["wake_words"] == ["hey", "jarvis"]
    s2, _, _ = make(t)
    await turn(s2, ptt=True)
    assert "wake_words" not in s2.stt.asked[0]
    s3, _, _ = make(t, mode="ptt", phrase=None)
    await turn(s3, ptt=True)
    assert "wake_words" not in s3.stt.asked[0]


async def test_an_engine_that_does_not_know_the_option_is_not_asked():
    stt = FakeSTT(
        ["hey jarvis what time is it"]
    )  # its transcribe() takes no wake_words: a TypeError would fail here
    s, a, _ = make(None, stt=stt)
    await turn(s, ptt=False)
    assert a.texts == ["what time is it"]


async def test_the_wake_name_is_not_hinted_through_the_owners_name_list_while_listening_for_it():
    t = tr("the meeting moved to friday", -0.3)
    s, _, _ = make(t, name_lookup=lambda: ["Jarvis", "Ana", "Jarvis Computer Use Agent"])
    await turn(s, ptt=False)
    assert s.stt.asked[0]["hotwords"] == ["Ana"]
    s2, _, _ = make(t, name_lookup=lambda: ["Jarvis"])
    await turn(s2, ptt=False)
    assert s2.stt.asked[0]["hotwords"] is None
    s3, _, _ = make(t, mode="ptt", phrase=None, name_lookup=lambda: ["Jarvis", "Ana"])
    await turn(s3, ptt=True)
    assert s3.stt.asked[0]["hotwords"] == ["Jarvis", "Ana"]  # nothing to wake: unchanged


async def test_a_near_name_is_not_corrected_into_the_wake_name():
    """voice/known_names.py writes a word that is nearly one of the user's names as that name; never the wake name."""
    s, a, tts = make(tr("Hey Jervis, plan my day", -0.3), term_lookup=lambda: ["Jarvis", "Rahul"])
    await turn(s, ptt=False)
    assert a.texts == [] and tts.said == []


def test_name_word_probability_reads_the_name_not_the_greeting():
    assert name_word_probability(lead(("Hey,", 0.9), ("Jarvis,", 0.12)), P) == 0.12
    assert name_word_probability(lead(("Hay", 0.3), ("Jarvas.", 0.7), ("add", 0.9)), P) == 0.7
    assert name_word_probability(lead(("Hey", 0.9), ("Harvest,", 0.6)), P) is None  # not written as the name
    assert (
        name_word_probability(lead(("Heyjarvis", 0.4)), P) is None
    )  # a merged spelling: nothing to judge by
    assert name_word_probability(None, P) is None and name_word_probability([], P) is None
    # only the words where the phrase can stand: a later "Jarvis" is not the wake name
    assert name_word_probability(lead(("So", 0.9), ("then", 0.9), ("hey", 0.9), ("Jarvis", 0.1)), P) is None


def test_the_prompt_without_the_wake_name():
    full = vocab.prompt_for(list(vocab.DEFAULT_VOCAB))
    assert full is not None and "Jarvis" in full
    out = vocab.prompt_without(full, ["hey", "jarvis"])
    assert out == "Momentum, Vitalis, Qwen, Kokoro."
    assert vocab.prompt_without("Jarvis Computer Use Agent, Ana, JARVIS.", ["hey", "jarvis"]) == "Ana."
    assert vocab.prompt_without("Jarvis.", ["hey", "jarvis"]) is None
    assert vocab.prompt_without(full, []) == full and vocab.prompt_without(None, ["jarvis"]) is None
    assert (
        vocab.prompt_without("Heyday, Jarvisson.", ["hey", "jarvis"]) == "Heyday, Jarvisson."
    )  # whole words only


class Model:
    def __init__(self, words=()) -> None:
        self.kw: list[dict[str, Any]] = []
        self.words = list(words)

    def transcribe(self, audio, **kw):
        self.kw.append(kw)
        ws = [SimpleNamespace(word=w, probability=p) for w, p in self.words]
        seg = SimpleNamespace(
            text=" " + " ".join(w for w, _ in self.words), avg_logprob=-0.3, no_speech_prob=0.0,
            compression_ratio=1.0, tokens=[1] * len(ws), words=ws if kw.get("word_timestamps") else None,
        )  # fmt: skip
        return iter([seg] if ws else []), SimpleNamespace(language=kw.get("language"))


def test_a_wake_aware_reading_drops_the_name_from_the_prompt_and_changes_nothing_else():
    """Word timestamps on the whole reading made faster-whisper read the silence after the last word again and invent
    a tail ("Yes. Yes.", "... to-do list. list. 7": the 80-scenario voice run on 22ce9d5). They are not asked for."""
    stt = FasterWhisperSTT("/x/whisper-base-en/y", prompt_source=lambda: "Asha, Jarvis, Qwen.")
    stt._model = m = Model([("Yes.", 0.9)])
    audio = np.zeros(1600, np.float32)
    plain = stt.transcribe(audio)
    aware = stt.transcribe(audio, wake_words=["hey", "jarvis"])
    assert m.kw[0]["initial_prompt"] == "Asha, Jarvis, Qwen."
    assert m.kw[1]["initial_prompt"] == "Asha, Qwen."
    same = {k: v for k, v in m.kw[0].items() if k != "initial_prompt"}
    assert {k: v for k, v in m.kw[1].items() if k != "initial_prompt"} == same
    assert "word_timestamps" not in m.kw[1] and "max_new_tokens" not in m.kw[1]
    assert plain.lead_words is None and aware.lead_words is None and aware.text == plain.text == "Yes."


class TwoWindows:
    """A model whose second segment stands for the rest of the clip: asking for it would decode it."""

    def __init__(self, words) -> None:
        self.kw: list[dict[str, Any]] = []
        self.words = list(words)
        self.pulled = 0

    def transcribe(self, audio, **kw):
        self.kw.append(kw)

        def segments():
            self.pulled += 1
            yield SimpleNamespace(words=[SimpleNamespace(word=w, probability=p) for w, p in self.words])
            self.pulled += 1
            yield SimpleNamespace(words=[SimpleNamespace(word=" tail", probability=0.1)])

        return segments(), SimpleNamespace(language="en")


def test_the_short_look_reads_the_first_words_only_and_never_the_rest_of_the_clip():
    stt = FasterWhisperSTT("/x/whisper-base-en/y", prompt_source=lambda: "Asha, Jarvis, Qwen.")
    words = [(" Hey,", 0.8), (" Jarvis,", 0.14), (" plan", 0.9), (" my", 0.9), (" day.", 0.9)]
    stt._model = m = TwoWindows(words)
    lead = stt.lead_word_probs(np.zeros(16000, np.float32), ["hey", "jarvis"])
    assert lead == [("Hey,", 0.8), ("Jarvis,", 0.14), ("plan", 0.9), ("my", 0.9)] and len(lead) == LEAD_WORDS
    assert m.pulled == 1  # the second segment was never asked for
    kw = m.kw[0]
    assert kw["word_timestamps"] is True and kw["max_new_tokens"] == LEAD_TOKENS and kw["temperature"] == 0.0
    assert kw["initial_prompt"] == "Asha, Qwen." and kw["condition_on_previous_text"] is False


def test_the_short_look_never_raises():
    stt = FasterWhisperSTT("/x/whisper-base-en/y")

    class Broken:
        def transcribe(self, audio, **kw):
            raise RuntimeError("model gone")

    stt._model = Broken()
    assert stt.lead_word_probs(np.zeros(1600, np.float32), ["hey", "jarvis"]) is None


def test_the_fallback_engine_passes_the_option_to_a_first_engine_that_knows_it():
    first = FasterWhisperSTT("/x/whisper-base-en/y", prompt_source=lambda: "Jarvis.")
    first._model = m = Model([("Hello", 0.9), ("there", 0.9)])
    fb = FallbackSTT(first, lambda: None)
    assert fb.wake_aware
    fb.transcribe(np.zeros(1600, np.float32), wake_words=["hey", "jarvis"])
    assert m.kw[0]["initial_prompt"] is None and "word_timestamps" not in m.kw[0]
    first._model = TwoWindows([("Hey", 0.9), ("Jarvis", 0.8)])
    assert fb.lead_word_probs(np.zeros(1600, np.float32), ["hey", "jarvis"]) == [
        ("Hey", 0.9),
        ("Jarvis", 0.8),
    ]
    plain = FallbackSTT(FakeSTT(["hello there friend"]), lambda: None)
    assert not plain.wake_aware and plain.lead_word_probs(np.zeros(1600, np.float32), ["hey"]) is None
    assert (
        plain.transcribe(np.zeros(1600, np.float32), wake_words=["hey", "jarvis"]).text
        == "hello there friend"
    )


class LookStt(AwareStt):
    """A recogniser with the short look: records when it is asked."""

    def __init__(self, t, lead_words=None) -> None:
        super().__init__(t)
        self.lead_words = lead_words
        self.looks: list[list[str]] = []

    def lead_word_probs(self, audio, wake_words):
        self.looks.append(list(wake_words))
        return self.lead_words


async def test_by_default_no_second_look_is_taken_at_all(monkeypatch):
    """On a CPU the look costs a whole second reading on every wake: it is opt-in (PA_WAKE_NAME_LOOK=1)."""
    monkeypatch.delenv("PA_WAKE_NAME_LOOK", raising=False)
    stt = LookStt(tr(f"Hey, Jarvis, {SLEPT}.", -0.3), lead(("Hey,", 0.8), ("Jarvis,", 0.14)))
    s, a, _ = make(None, stt=stt)
    await turn(s, ptt=False)
    assert stt.looks == [] and a.texts == [f"{SLEPT}."]  # the text check alone decides


@pytest.fixture
def look_on(monkeypatch):
    monkeypatch.setenv("PA_WAKE_NAME_LOOK", "1")


@pytest.mark.usefixtures("look_on")
async def test_the_short_look_is_taken_only_when_the_reading_opens_with_the_wake_phrase():
    for heard in (
        "Yes.",
        "No.",
        "the meeting moved to friday",
        "hey travis add a task",
        "confirm gadget sparrow",
    ):
        stt = LookStt(tr(heard, -0.3))
        s, a, _ = make(None, stt=stt)
        await turn(s, ptt=False)
        assert stt.looks == [] and a.texts == [], heard
    stt = LookStt(tr(f"Hey Jarvis, {SLEPT}.", -0.3), lead(("Hey", 0.8), ("Jarvis,", 0.9)))
    s, a, _ = make(None, stt=stt)
    await turn(s, ptt=False)
    assert stt.looks == [["hey", "jarvis"]] and a.texts == [f"{SLEPT}."]


@pytest.mark.usefixtures("look_on")
async def test_a_near_name_found_by_the_short_look_does_not_wake():
    stt = LookStt(tr(f"Hey, Jarvis, {SLEPT}.", -0.3), lead(("Hey,", 0.8), ("Jarvis,", 0.14)))
    s, a, tts = make(None, stt=stt)
    await turn(s, ptt=False)
    assert stt.looks == [["hey", "jarvis"]] and a.texts == [] and tts.said == []


@pytest.mark.usefixtures("look_on")
async def test_no_short_look_for_the_button_or_after_the_acoustic_engine():
    t = tr(f"Hey Jarvis, {SLEPT}.", -0.3)
    stt = LookStt(t, lead(("Hey", 0.8), ("Jarvis,", 0.1)))
    s, a, _ = make(None, stt=stt)
    await turn(s, ptt=True)
    assert stt.looks == [] and a.texts == [f"{SLEPT}."]
    stt2 = LookStt(t, lead(("Hey", 0.8), ("Jarvis,", 0.1)))
    s2, a2, _ = make(None, stt=stt2)
    s2.acoustic_wake()
    await turn(s2, ptt=False)
    assert stt2.looks == [] and a2.texts == [f"{SLEPT}."]


@pytest.mark.usefixtures("look_on")
async def test_a_short_look_that_fails_leaves_the_text_check_to_decide():
    class Broken(LookStt):
        def lead_word_probs(self, audio, wake_words):
            raise RuntimeError("model gone")

    s, a, _ = make(None, stt=Broken(tr(f"Hey Jarvis, {SLEPT}.", -0.3)))
    await turn(s, ptt=False)
    assert a.texts == [f"{SLEPT}."]
