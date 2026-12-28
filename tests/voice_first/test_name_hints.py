# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Item 5: names the user allowed (`pa speech names add`) bias the local speech-to-text, so "call Ana at eight"
is not heard as "Call Honor at 8". Names are relationship information: none is used until the user adds it (default
empty: no hint at all, which is also the measured-best setting for plain speech), the list stays in the local database,
it is capped at 200 and de-duplicated, and it never reaches the model host."""

from __future__ import annotations

import json
from typing import Any

import anyio
import numpy as np
import pytest

from personal_assistant.contracts.fakes import FakeSTT, FakeTTS
from personal_assistant.contracts.voice import Transcript
from personal_assistant.data.db import connect
from personal_assistant.voice import name_hints as nh

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def conn(tmp_path):
    from personal_assistant.data.db import migrate

    c = connect(tmp_path / "a.db")
    migrate(c)
    return c


class CaptureSTT(FakeSTT):
    def __init__(self, text: str) -> None:
        super().__init__([text])
        self.hints: list[Any] = []

    def transcribe(self, audio, *, language="en", hotwords=None) -> Transcript:
        self.hints.append(hotwords)
        return super().transcribe(audio, language=language, hotwords=hotwords)


async def _stt_with(lookup, text="call Ana at eight") -> tuple[str, CaptureSTT]:
    from personal_assistant.voice.session import VoiceSessionImpl

    stt = CaptureSTT(text)
    s = VoiceSessionImpl(vad=object(), stt=stt, tts=FakeTTS(), assistant=object(), name_lookup=lookup)  # type: ignore[arg-type]
    s._limiter_stt = anyio.CapacityLimiter(1)
    out = await s._stt(np.zeros(16000, dtype=np.float32))
    return out, stt


def test_default_is_empty_and_no_hint_is_sent(conn):
    assert nh.allowed_names(conn) == [] and nh.hint_names(conn) == []


async def test_no_allowed_names_means_no_hotwords_at_all():
    _, stt = await _stt_with(lambda: [])
    assert stt.hints == [None]


async def test_allowed_names_reach_the_stt_as_hotwords():
    _, stt = await _stt_with(lambda: ["Ana", "Acme"])
    assert stt.hints == [["Ana", "Acme"]]


async def test_a_failing_lookup_never_breaks_speech():
    def boom():
        raise RuntimeError("db gone")

    out, stt = await _stt_with(boom)
    assert out and stt.hints == [None]


def test_add_list_remove_dedupe_and_validation(conn):
    assert nh.add_name(conn, "Ana") is True
    assert nh.add_name(conn, "  ana ") is False  # same name, any case
    assert nh.add_name(conn, "Priya Sharma") is True
    for bad in ("", "a" * 41, "Ana; rm -rf", "<b>x</b>", "one two three four five"):
        with pytest.raises(ValueError):
            nh.add_name(conn, bad)
    assert nh.allowed_names(conn) == ["Ana", "Priya Sharma"]
    assert nh.remove_name(conn, "ANA") is True and nh.remove_name(conn, "Ana") is False
    assert nh.allowed_names(conn) == ["Priya Sharma"]


def test_cap_200(conn):
    for i in range(205):
        word = "".join(chr(ord("a") + int(d)) for d in f"{i:03d}")
        if len(nh.allowed_names(conn)) < nh.MAX_NAMES:
            nh.add_name(conn, f"Name {word}")
    assert len(nh.allowed_names(conn)) == nh.MAX_NAMES
    with pytest.raises(ValueError, match="200"):
        nh.add_name(conn, "One More")


def test_people_from_the_rituals_table_only_when_allowed(conn):
    conn.execute("INSERT INTO rel_people(name,created_utc) VALUES('Ana',1),('Rahul',1)")
    assert nh.hint_names(conn) == [] and nh.people_not_allowed(conn) == ["Ana", "Rahul"]
    nh.add_name(conn, "Ana")
    assert nh.hint_names(conn) == ["Ana"] and nh.people_not_allowed(conn) == ["Rahul"]
    # project names are offered as hints only together with what the user allowed, never on their own
    assert nh.hint_names(conn, projects=["Acme", "ana", "Acme"]) == ["Ana", "Acme"]
    nh.remove_name(conn, "Ana")
    assert nh.hint_names(conn, projects=["Acme"]) == []


def test_changes_are_audited_without_the_name(conn):
    nh.add_name(conn, "Ana")
    nh.remove_name(conn, "Ana")
    rows = [json.dumps(list(r)) for r in conn.execute("SELECT * FROM audit_log")]
    assert rows and not any("Ana" in r for r in rows)


def test_cli_add_list_remove(conn, tmp_path, monkeypatch, capsys):
    from personal_assistant.cli import main

    monkeypatch.setattr(nh, "_conn", lambda: connect(tmp_path / "a.db"))  # the CLI closes its connection
    assert main(["speech", "names", "add", "Ana"]) == 0
    assert main(["speech", "names", "list"]) == 0
    out = capsys.readouterr().out
    assert "Ana" in out and "local" in out.lower()
    assert main(["speech", "names", "remove", "Ana"]) == 0
    assert nh.allowed_names(conn) == []


async def test_names_never_reach_the_model_host(tmp_path):
    from tests.core.helpers import FakeModel, collect, make_runtime, text_chunks

    m = FakeModel(text_chunks("hello"))
    rt = make_runtime(tmp_path, m)
    nh.add_name(rt.conn, "Zubeida")
    rt.conn.commit()
    await collect(rt, "tell me something nice about the weather")
    assert m.requests and not any("Zubeida" in json.dumps(r) for r in m.requests)
