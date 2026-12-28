from __future__ import annotations

import argparse

import pytest

from personal_assistant.data.db import connect
from personal_assistant.memory.store import SettingsStore
from personal_assistant.voice import wake_cli
from personal_assistant.voice.native.wake import clean_wake_phrase


def _args(*phrase: str, default: bool = False, clear: bool = False) -> argparse.Namespace:
    return argparse.Namespace(phrase=list(phrase), default=default, clear=clear)


def test_clean_wake_phrase() -> None:
    assert clean_wake_phrase("  Hey   PETRA ") == "hey petra"
    assert clean_wake_phrase("") is None and clean_wake_phrase(None) is None
    for bad in ("petra", "a b c d e", "hey p3tra", "hey; rm", "x" * 41 + " y"):
        with pytest.raises(ValueError):
            clean_wake_phrase(bad)


def test_pa_wake_show_set_default_clear(tmp_path, capsys) -> None:
    conn = connect(tmp_path / "a.db")
    f = lambda: conn  # noqa: E731
    assert wake_cli.run(_args(), f) == 0 and "not set" in capsys.readouterr().out
    assert wake_cli.run(_args("Hey", "Nova"), f) == 0
    assert SettingsStore(conn).get_sync().voice.wake_phrase == "hey nova"
    assert "push to talk" in capsys.readouterr().out
    assert wake_cli.run(_args(default=True), f) == 0
    assert SettingsStore(conn).get_sync().voice.wake_phrase == "hey jarvis"
    assert wake_cli.run(_args(clear=True), f) == 0
    assert SettingsStore(conn).get_sync().voice.wake_phrase is None
    assert wake_cli.run(_args("one"), f) == 2 and wake_cli.run(_args("a", "b", default=True), f) == 2


def test_pa_wake_default_warns_only_when_the_other_jarvis_tool_is_installed(
    tmp_path, capsys, monkeypatch
) -> None:
    """`pa wake --default` sets the product phrase "hey jarvis" (as the wizard does). The collision warning
    is printed only when a tool that listens for "jarvis" is really installed or running here."""
    from personal_assistant.voice.native import wake

    conn = connect(tmp_path / "a.db")
    f = lambda: conn  # noqa: E731
    monkeypatch.setattr(wake, "active_other_wake_words", lambda words, **kw: [])
    assert wake_cli.run(_args(default=True), f) == 0
    out = capsys.readouterr().out
    assert "hey jarvis" in out and "another tool" not in out
    monkeypatch.setattr(
        wake, "active_other_wake_words", lambda words, **kw: [("jarvis", "program on PATH: /usr/bin/jarvis")]
    )
    assert wake_cli.run(_args(default=True), f) == 0
    out = capsys.readouterr().out
    assert "another tool" in out and "hey petra" in out
