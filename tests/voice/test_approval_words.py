"""The approval code-word list: distinct, safe against the grammar, and (when models are cached) heard correctly."""

from __future__ import annotations

import os
import re

import pytest

from personal_assistant.announce import grammar
from personal_assistant.voice.approval_words import WORDS, edit_distance, min_distance
from personal_assistant.voice.session import STOP_WORDS

GRAMMAR_WORDS = (
    set().union(
        *(
            set(w.split())
            for w in (
                grammar.ACK | grammar.MORE | grammar.LATER | grammar.NOT_TODAY | grammar.YES | grammar.NO
            )
        )
    )
    | {w for s in STOP_WORDS for w in s.split()}
    | {
        "confirm",
        "cancel",
        "approve",
        "reject",
        "yes",
        "no",
        "stop",
        "done",
        "later",
        "more",
        "okay",
        "please",
    }
)
WAKE_NEIGHBOURS = {"jarvis", "computer", "assistant", "hey", "jar", "service"}


def test_exactly_128_unique_lowercase_words() -> None:
    assert len(WORDS) == 128 == len(set(WORDS))
    assert all(re.fullmatch(r"[a-z]{4,9}", w) for w in WORDS)


def test_every_pair_is_at_least_3_edits_apart() -> None:
    assert min_distance(WORDS) >= 3
    assert edit_distance("maple", "apple") == 2 and edit_distance("tiger", "tiger") == 0


def test_no_word_is_a_grammar_word_a_stop_word_or_near_one() -> None:
    for w in WORDS:
        assert w not in GRAMMAR_WORDS, w
        assert all(edit_distance(w, g) >= 2 for g in GRAMMAR_WORDS if len(g) >= 3), w
        assert all(edit_distance(w, n) >= 3 for n in WAKE_NEIGHBOURS), w


def test_default_wake_phrase_and_its_fuzzy_neighbours_are_excluded() -> None:
    from personal_assistant.contracts.settings import VoiceSettings

    phrase = (VoiceSettings().wake_phrase or "").lower().split()
    for tok in phrase:
        assert all(edit_distance(w, tok) >= 3 for w in WORDS), tok


def test_draw_is_two_distinct_words_from_the_list() -> None:
    from personal_assistant.agent.voice_approval import draw_code

    for _ in range(200):
        a, b = draw_code()
        assert a != b and a in WORDS and b in WORDS


# ---- round trip, skipped when the models are not cached
def _have_models() -> bool:
    try:
        from personal_assistant.voice import models as mm

        man = mm.load_manifest()
        return all(mm.verify(man[n]).status == "verified" for n in ("kokoro-int8", "whisper-base-en"))
    except Exception:
        return False


@pytest.mark.skipif(not _have_models(), reason="Kokoro or whisper-base-en not cached")
@pytest.mark.parametrize("start", range(0, 128, 16), ids=lambda i: f"words{i}-{i + 15}")
def test_words_round_trip_through_kokoro_and_whisper(start: int) -> None:
    pytest.importorskip("kokoro_onnx")
    pytest.importorskip("faster_whisper")
    from personal_assistant.voice import models as mm
    from personal_assistant.voice.audio import resample
    from personal_assistant.voice.stt import FasterWhisperSTT
    from personal_assistant.voice.tts import KokoroTTS

    man = mm.load_manifest()
    spec = man["kokoro-int8"]
    tts = KokoroTTS(
        mm.path_for(spec, "kokoro-v1.0.int8.onnx"), mm.path_for(spec, "voices-v1.0.bin"), threads=2
    )
    stt = FasterWhisperSTT(mm.path_for(man["whisper-base-en"]), device="cpu", cpu_threads=2)
    voices = ["af_heart", "af_bella", "bf_emma"] if os.environ.get("PA_WORDS_FULL") else ["af_heart"]
    chunk = WORDS[start : start + 16]
    bad: list[str] = []
    for a, b in zip(chunk[::2], chunk[1::2], strict=True):
        for v in voices:
            heard = re.findall(
                r"[a-z]+",
                stt.transcribe(
                    resample(tts.synthesize(f"confirm {a}, {b}.", voice=v), 24000, 16000)
                ).text.lower(),
            )
            if heard[1:3] != [a, b]:
                bad.append(f"{v}: {a} {b} -> {heard}")
    assert not bad, bad
