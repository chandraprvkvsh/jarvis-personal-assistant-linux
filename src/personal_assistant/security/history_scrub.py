"""Vault: plaintext copies of `memory.remember` text outside the memories table (D-B2).

With the vault on, the remembered sentence must not sit in plaintext in the chat transcript (`messages`, the conversation
title and summary) or in the action log. Two entry points: `scrub_text` (one sentence, right after it was remembered) and
`scrub_history` (everything already stored, run by `pa vault seal`). Both end with a WAL truncate and a VACUUM so the old
bytes leave free pages and the write-ahead log. Texts shorter than MIN_LEN are left alone: replacing a three-letter word
everywhere would shred ordinary messages (documented limit).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

MIN_LEN = 4
REDACTION = "[remembered text withheld by the vault]"
NEUTRAL_TITLE = "Conversation"
_ARGS_AAD = "pa-vault:actions.args:{}"  # the same binding agent/actions.py uses


def scrub_text(conn: sqlite3.Connection, text: str) -> int:
    """Replace `text` in messages.content and conversations.summary; give a conversation whose title was cut from it a
    neutral title. Returns the number of rows changed."""
    text = text.strip()
    if len(text) < MIN_LEN:
        return 0
    n = 0
    for sql in (
        "UPDATE messages SET content=replace(content,?,?) WHERE instr(content,?)>0",
        "UPDATE conversations SET summary=replace(summary,?,?) WHERE instr(summary,?)>0",
    ):
        n += conn.execute(sql, (text, REDACTION, text)).rowcount
    head = text[
        :12
    ]  # the title is the first 60 characters of the first message, so it may hold only the start
    n += conn.execute(
        "UPDATE conversations SET title=? WHERE title IS NOT NULL AND instr(title,?)>0", (NEUTRAL_TITLE, head)
    ).rowcount
    return n


def finalize(conn: sqlite3.Connection) -> None:
    """Drop the old bytes from free pages and the write-ahead log. Best effort when another connection holds a lock."""
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.OperationalError:  # busy: the next clean shutdown checkpoints anyway
        pass


def scrub_history(conn: sqlite3.Connection, vault: Any) -> int:
    """Move the plaintext arguments of every stored `memory.remember` action into the encrypted column, redact the plain
    columns, and scrub the remembered texts out of the transcript. Returns the number of actions + transcript rows changed."""
    changed = 0
    texts: list[str] = []
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute(
            "SELECT id,args_json,preview,result_json FROM actions WHERE tool='memory.remember' AND args_enc IS NULL"
        ).fetchall()
        for r in rows:
            try:
                args = json.loads(r["args_json"])
            except ValueError:
                continue
            if not isinstance(args, dict) or args.get("withheld"):
                continue
            text = str(args.get("text", ""))
            n = len(text)
            enc = vault.seal(
                json.dumps({"args": args, "preview": r["preview"]}), _ARGS_AAD.format(r["id"]).encode()
            )
            result = r["result_json"]
            if result:
                try:
                    obj = json.loads(result)
                    obj["summary"] = f"Remembered (text withheld, {n} chars)"
                    result = json.dumps(obj)
                except ValueError:
                    result = None
            conn.execute(
                "UPDATE actions SET args_json=?, preview=?, result_json=?, args_enc=? WHERE id=?",
                (
                    json.dumps({"withheld": True, "chars": n}),
                    f"Remember: <text withheld, {n} chars>",
                    result,
                    enc,
                    r["id"],
                ),
            )
            texts.append(text)
            changed += 1
        from personal_assistant.memory import suggest  # here: suggest imports this module

        for accepted in suggest.redact(conn, "status='accepted'"):  # its memory is sealed; this copy was not
            texts += suggest.said_forms(accepted)
            changed += 1
        for t in texts:
            changed += scrub_text(conn, t)
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return changed
