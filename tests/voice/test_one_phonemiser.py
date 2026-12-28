# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""every spoken sentence left a copy of the speech library in /tmp until it was full and no answer was
spoken any more."""

from __future__ import annotations

import sys
import tempfile
import types

import pytest

from personal_assistant.voice import tts

LINES = [
    "Stand up, and gently tilt your head: ear toward each shoulder!",
    "Is it due Thursday, or twenty-one days ago?",
    '"Hi Name, quick update - we missed our target this quarter."',
    "First line.\nSecond line.",
]


def test_many_sentences_use_one_copy_and_sound_the_same(tmp_path, monkeypatch):
    kokoro = pytest.importorskip("kokoro_onnx.tokenizer")
    before = [kokoro.Tokenizer().phonemize(x) for x in LINES]
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(tts, "_BACKENDS", {})

    class K:
        tokenizer = kokoro.Tokenizer()

    tts.reuse_phonemiser(K)
    assert [K.tokenizer.phonemize(x) for x in LINES] == before
    assert K.tokenizer.phonemize("  ") == ""
    assert len(list(tmp_path.iterdir())) == 1


def test_the_library_is_loaded_once_per_language(monkeypatch):
    """The same without the speech packages: a backend is made once, and only known phonemes come out."""
    made = []

    class Backend:
        def __init__(self, lang, **kw):
            made.append((lang, kw))

        def phonemize(self, lines):
            return [x.lower() + "#" for x in lines]

    module = types.ModuleType("phonemizer.backend")
    module.EspeakBackend = Backend
    monkeypatch.setitem(sys.modules, "phonemizer", types.ModuleType("phonemizer"))
    monkeypatch.setitem(sys.modules, "phonemizer.backend", module)
    monkeypatch.setattr(tts, "_BACKENDS", {})
    k = types.SimpleNamespace(tokenizer=types.SimpleNamespace(vocab=set("abcdef ")))
    tts.reuse_phonemiser(k)
    assert [k.tokenizer.phonemize(x) for x in ("A cab.", "Dead\n\nbeef")] == ["a cab", "deadbeef"]
    k.tokenizer.phonemize("fed", "en-gb")
    assert [m[0] for m in made] == ["en-us", "en-gb"]
    assert made[0][1] == {"preserve_punctuation": True, "with_stress": True}
