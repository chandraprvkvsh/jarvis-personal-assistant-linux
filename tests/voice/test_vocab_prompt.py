"""the user-editable speech vocabulary reaches the English speech model as its initial prompt (default: the six
names), never the multilingual fallback, and can be edited, reset and turned off."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from personal_assistant.data.db import connect, migrate
from personal_assistant.voice import vocab
from personal_assistant.voice.stt import FasterWhisperSTT


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "a.db")
    migrate(c)
    return c


def test_default_list_and_prompt(conn) -> None:
    assert vocab.load_vocab(conn) == ["Momentum", "Vitalis", "Qwen", "Jarvis", "Kokoro"]
    assert vocab.prompt_for(vocab.load_vocab(conn)) == "Momentum, Vitalis, Qwen, Jarvis, Kokoro."


def test_add_remove_off_reset(conn) -> None:
    assert vocab.add_word(conn, "  Sharma   ji ") and not vocab.add_word(conn, "sharma ji")
    assert vocab.load_vocab(conn)[-1] == "Sharma ji"
    assert vocab.remove_word(conn, "QWEN") and "Qwen" not in vocab.load_vocab(conn)
    vocab.turn_off(conn)
    assert vocab.load_vocab(conn) == [] and vocab.prompt_for([]) is None
    vocab.reset(conn)
    assert vocab.load_vocab(conn) == list(vocab.DEFAULT_VOCAB)
    rows = conn.execute("SELECT detail_json FROM audit_log WHERE event=?", (vocab.SETTINGS_KEY,)).fetchall()
    assert rows and all("Sharma" not in r[0] for r in rows)  # counts only, never the words


@pytest.mark.parametrize("bad", ["", "a" * 41, "one two three four five", "<script>", "-dash"])
def test_bad_entries_are_refused(conn, bad) -> None:
    with pytest.raises(ValueError):
        vocab.add_word(conn, bad)


def test_prompt_is_capped() -> None:
    p = vocab.prompt_for([f"Name{i:03d}" for i in range(100)])
    assert p is not None and len(p) <= vocab.MAX_PROMPT_CHARS


class Model:
    def __init__(self) -> None:
        self.kw: list[dict[str, Any]] = []

    def transcribe(self, audio, **kw):
        self.kw.append(kw)
        return iter(()), SimpleNamespace(language=kw.get("language"))


def test_english_decoding_gets_the_prompt_other_languages_do_not() -> None:
    stt = FasterWhisperSTT("/nonexistent/whisper-base-en/x", prompt_source=lambda: "Asha, Qwen.")
    stt._model = m = Model()
    stt.transcribe(np.zeros(1600, np.float32), language="en")
    stt.transcribe(np.zeros(1600, np.float32), language="hi")
    assert [k["initial_prompt"] for k in m.kw] == ["Asha, Qwen.", None]


def test_a_broken_prompt_source_never_costs_the_transcript() -> None:
    def boom() -> str:
        raise RuntimeError("db gone")

    stt = FasterWhisperSTT("/x/whisper-base-en/y", prompt_source=boom)
    stt._model = m = Model()
    assert stt.transcribe(np.zeros(1600, np.float32)).text == ""
    assert m.kw[0]["initial_prompt"] is None


def test_select_gives_the_prompt_to_english_only_models(monkeypatch) -> None:
    from personal_assistant.voice import models as mm
    from personal_assistant.voice import select as sel

    man = mm.load_manifest()
    monkeypatch.setattr(mm, "path_for", lambda spec, *a, **k: "/m")
    en = sel.build_stt(sel.EngineChoice("faster-whisper", "whisper-base-en", "cpu", "int8"), man)
    multi = sel.build_stt(sel.EngineChoice("faster-whisper", "whisper-small", "cpu", "int8"), man)
    assert (
        getattr(en, "prompt_source", 0) is vocab.stored_prompt and getattr(multi, "prompt_source", 0) is None
    )
