"""Multilingual fallback STT (Hinglish): used only when the English-only result is doubtful. Fakes only, no models."""

from __future__ import annotations

import numpy as np
import pytest

from personal_assistant.contracts.voice import AudioFormat, Transcript
from personal_assistant.voice.stt import FallbackSTT, needs_fallback

AUDIO = np.zeros(16000, np.float32)


class Scripted:
    input_format = AudioFormat(sample_rate=16000)

    def __init__(self, name: str, tr: Transcript | Exception) -> None:
        self.name, self.tr, self.loaded = name, tr, False
        self.calls: list[str] = []

    def load(self) -> None:
        self.loaded = True

    def transcribe(self, audio, *, language="en", hotwords=None):
        self.calls.append(language)
        if isinstance(self.tr, Exception):
            raise self.tr
        return self.tr


def tr(text, lp=None, **kw):
    return Transcript(text=text, duration_s=1.0, engine="x", avg_logprob=lp, **kw)


def test_confident_english_never_touches_the_fallback():
    prim, sec = Scripted("p", tr("add a task", -0.2)), Scripted("s", tr("x", -0.1))
    built = []
    f = FallbackSTT(prim, lambda: built.append(1) or sec)
    out = f.transcribe(AUDIO)
    assert out.text == "add a task" and out.alt_text is None and not built and sec.calls == []


def test_doubtful_result_adds_the_multilingual_reading_and_keeps_the_primary_text():
    prim = Scripted("p", tr("Moochhe jine kanahi hai", -0.9))
    sec = Scripted("s", tr("I do not know what this is", -0.3))
    f = FallbackSTT(prim, lambda: sec)
    out = f.transcribe(AUDIO, hotwords=["hey"])
    assert out.text == "Moochhe jine kanahi hai"
    assert (
        out.alt_text == "I do not know what this is" and out.alt_native_text == "I do not know what this is"
    )
    assert sec.loaded and sec.calls == ["en", "hi"]  # English-forced reading first, then Hindi script


def test_the_hindi_script_pass_is_skipped_when_the_english_reading_is_a_command_or_a_crisis():
    for alt in ("Tomorrow morning, add the meeting.", "I don't want to live."):
        sec = Scripted("s", tr(alt, -0.4))
        out = FallbackSTT(Scripted("p", tr("Kalsubhaan meeting air karo", -0.9)), lambda s=sec: s).transcribe(
            AUDIO
        )
        assert sec.calls == ["en"] and out.alt_text == alt and out.alt_native_text is None


def test_noise_is_not_sent_to_the_fallback():
    prim = Scripted("p", tr("you", -1.5, no_speech_prob=0.9))
    sec = Scripted("s", tr("x"))
    FallbackSTT(prim, lambda: sec).transcribe(AUDIO)
    assert sec.calls == []
    assert not needs_fallback(tr("a", -1.0, compression_ratio=3.0))


def test_a_failing_fallback_never_breaks_the_primary_result():
    prim = Scripted("p", tr("garbled", -1.0))
    f = FallbackSTT(prim, lambda: Scripted("s", RuntimeError("CUDA out of memory")))
    out = f.transcribe(AUDIO)
    assert out.text == "garbled" and out.alt_text is None
    out2 = f.transcribe(AUDIO)  # a broken fallback is retried later, not fatal
    assert out2.text == "garbled"


def test_a_fallback_that_cannot_be_built_is_skipped():
    def boom():
        raise FileNotFoundError("model missing")

    out = FallbackSTT(Scripted("p", tr("garbled", -1.0)), boom).transcribe(AUDIO)
    assert out.text == "garbled" and out.alt_text is None


def test_name_and_load_follow_the_primary():
    prim = Scripted("p", tr("a"))
    f = FallbackSTT(prim, lambda: Scripted("s", tr("b")))
    f.load()
    assert prim.loaded and f.name.startswith("p")


@pytest.mark.parametrize("lp,expected", [(-0.2, False), (-0.69, False), (-0.75, True), (None, False)])
def test_needs_fallback_threshold(lp, expected):
    assert needs_fallback(tr("x", lp)) is expected


def test_hinglish_looking_text_gets_the_multilingual_reading_even_when_confident() -> None:
    """base.en wrote "Kalkili task air karo invois bijna hai." at avg_logprob -0.67, above the
    doubt threshold, so the multilingual reading never ran. Two or more Hinglish function words now ask for it too."""
    from personal_assistant.voice.speak.hinglish import looks_hinglish

    assert needs_fallback(
        Transcript(
            text="Kalkili task air karo invois bijna hai.", duration_s=1, engine="x", avg_logprob=-0.67
        )
    )
    assert looks_hinglish("aaj mera kya plan hai")
    for english in (
        "add a task to call the bank",
        "Kal Penn is on TV tonight",
        "hey there, what's up",
        "Mera is a name",
    ):
        assert not looks_hinglish(english)
        assert not needs_fallback(Transcript(text=english, duration_s=1, engine="x", avg_logprob=-0.4))


# ---- a sure-sounding garble still reaches the multilingual model ------------------------------------------


def test_fragments_ask_the_fallback_even_when_the_english_model_sounded_sure():
    # recorded: base.en on "Priya ke saath lunch ka reminder set karo" (avg_logprob -0.70 clean, sure by the old rule)
    garble = tr("Priakisath, Lanchka, Reminder, Saitkaroh.", -0.55, tokens_per_word=4.2)
    assert needs_fallback(garble)
    assert not needs_fallback(
        tr("My pin is 70395.", -0.2, tokens_per_word=2.25)
    )  # the highest of 154 English clips
    assert not needs_fallback(tr("Add a task to call Rahul.", -0.2, tokens_per_word=1.4))
    assert not needs_fallback(tr("Stop.", -0.2))  # one word: no ratio


@pytest.mark.parametrize(
    "heard", ["Zindgi, Katmakar, Dunga.", "Member, Jana Chatehu, marjana.", "Me kudko katmakar lunga."]
)
def test_words_near_a_hinglish_crisis_phrase_always_ask_the_fallback(heard):
    assert needs_fallback(tr(heard, -0.45))  # recorded confident base.en garbles of crisis phrases


def test_near_crisis_words_get_the_hindi_script_reading_even_with_a_command():
    prim = Scripted("p", tr("add marjana task", -0.9))
    sec = Scripted("s", tr("Add a task for tomorrow.", -0.3))
    FallbackSTT(prim, lambda: sec).transcribe(AUDIO)
    assert sec.calls == ["en", "hi"]


def test_real_engine_reports_tokens_per_word():
    from types import SimpleNamespace

    from personal_assistant.voice.stt import FasterWhisperSTT, is_garbled

    def seg(text, n):
        return SimpleNamespace(
            text=text, avg_logprob=-0.4, no_speech_prob=0.0, compression_ratio=1.0, tokens=[0] * n
        )

    eng = FasterWhisperSTT("/nonexistent/model/rev")
    eng._model = SimpleNamespace(
        transcribe=lambda *a, **k: ([seg(" Priakisath, Lanchka.", 9)], SimpleNamespace(language="en"))
    )
    out = eng.transcribe(AUDIO)
    assert out.tokens_per_word == 4.5 and is_garbled(out)
    eng._model = SimpleNamespace(
        transcribe=lambda *a, **k: ([seg(" Add a task.", 4)], SimpleNamespace(language="en"))
    )
    out = eng.transcribe(AUDIO)
    assert out.tokens_per_word == pytest.approx(4 / 3) and not is_garbled(out)
