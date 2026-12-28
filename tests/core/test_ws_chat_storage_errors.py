# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""when Jarvis's own database is busy or the disk is full, the chat says so.

Seen on the installed app with another process holding assistant.db: the answer was "Something went wrong." and the log
had nothing. The user could not tell a busy database (try again in a moment) from a full disk (free space first)."""

from __future__ import annotations

import logging
import sqlite3

import pytest

from personal_assistant.api import ws_chat

from .test_api_auth import WH, login, real_client


@pytest.mark.parametrize(
    ("exc", "code", "words"),
    [
        (sqlite3.OperationalError("database is locked"), "storage_busy", "busy"),
        (sqlite3.OperationalError("database table is locked"), "storage_busy", "busy"),
        (sqlite3.OperationalError("database or disk is full"), "storage_full", "disk is full"),
        (OSError(28, "No space left on device"), "storage_full", "disk is full"),
        (
            sqlite3.OperationalError("disk I/O error"),
            "storage_error",
            "disk error",
        ),  # a write past a size limit
        (OSError(27, "File too large"), "storage_error", "disk error"),
        (
            sqlite3.OperationalError("attempt to write a readonly database"),
            "storage_readonly",
            "cannot write",
        ),
        (sqlite3.DatabaseError("database disk image is malformed"), "storage_damaged", "pa doctor"),
        (RuntimeError("anything else"), "internal", "Something went wrong."),
    ],
)
def test_failure_event_names_the_storage_problem(exc, code, words):
    ev = ws_chat.failure_event(exc)
    assert ev.code == code and words in ev.message and ev.retryable is (code in ("storage_busy", "internal"))
    assert "Traceback" not in ev.message and "sqlite" not in ev.message.lower() and str(exc) not in ev.message


def test_a_wrapped_cause_is_found():
    try:
        try:
            raise sqlite3.OperationalError("database is locked")
        except sqlite3.OperationalError as e:
            raise RuntimeError("turn failed") from e
    except RuntimeError as outer:
        assert ws_chat.failure_event(outer).code == "storage_busy"


def test_chat_says_the_database_is_busy_and_logs_the_error_class(tmp_path, caplog):
    c, _ = real_client(tmp_path)
    login(c)

    async def boom(*a, **k):
        raise sqlite3.OperationalError("database is locked")
        yield  # pragma: no cover

    c.app.state.services.assistant.run_turn = boom
    with caplog.at_level(logging.WARNING), c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        ws.send_json(
            {"type": "user_message", "conversation_id": "c1", "client_msg_id": "m1", "text": "hello"}
        )
        ev = ws.receive_json()
    assert ev["type"] == "error" and ev["code"] == "storage_busy" and ev["retryable"] is True
    assert "busy" in ev["message"] and "try again" in ev["message"].lower()
    assert "chat turn failed: OperationalError" in caplog.text and "hello" not in caplog.text
