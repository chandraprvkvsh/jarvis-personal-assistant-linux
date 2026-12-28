"""Memory suggestions: the assistant proposes durable facts it heard the user state; the user accepts or dismisses.

Only the user's own typed or spoken words are mined (never tool output, notes or other apps' text), so a poisoned
document cannot plant a suggestion. Accepting creates a normal memory (origin 'assistant'); nothing is saved silently.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterator
from typing import Any

from personal_assistant.contracts.services import MemoryItem
from personal_assistant.data.db import audit, now
from personal_assistant.security import history_scrub
from personal_assistant.security import vault as vaultmod

MAX_PENDING = 5
REDACTED = "[withheld]"  # what a suggestion's text becomes once the sentence itself is no longer needed there
_PATTERNS = [
    re.compile(
        r"\bi (?:always|usually|never|prefer|like|love|hate|dislike|can'?t stand|don'?t like|do not like|work best|only)\b[^.!?\n]{3,160}",
        re.I,
    ),
    re.compile(
        r"\bi(?:'m| am) (?:allergic|vegetarian|vegan|based in|living in|a (?:morning|night) person|an? (?:founder|engineer|developer))\b[^.!?\n]{0,120}",
        re.I,
    ),
    re.compile(
        r"\bi (?:live in|work (?:at|for|on)|wake up|go to (?:bed|sleep)|sleep)\b[^.!?\n]{3,140}", re.I
    ),
    re.compile(
        r"\bmy (?:name|birthday|timezone|wife|husband|girlfriend|boyfriend|cofounder|co-founder|company|startup|favou?rite [a-z]+|work hours?|sleep schedule|diet|goal)\b[^.!?\n]{0,12}\b(?:is|are)\b[^.!?\n]{2,140}",
        re.I,
    ),
]
_PREF = re.compile(r"\b(prefer|like|love|hate|dislike|always|never|work best|can'?t stand|only)\b", re.I)


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _digest(n: str) -> str:
    return (
        "#" + hashlib.sha256(n.encode()).hexdigest()
    )  # '#' never occurs in norm(): a digest is not taken for words


def redact(conn: sqlite3.Connection, where: str, params: tuple[Any, ...] = ()) -> list[str]:
    """Drop the sentence from the matching suggestions, keeping a digest so that the exact same words are not suggested
    again. `where` is a constant fragment. Returns the removed texts."""
    rows = conn.execute(
        f"SELECT id,text,norm FROM memory_suggestions WHERE substr(norm,1,1)<>'#' AND ({where})",  # noqa: S608
        params,
    ).fetchall()
    for r in rows:
        conn.execute(
            "UPDATE memory_suggestions SET text=?, norm=? WHERE id=?", (REDACTED, _digest(r["norm"]), r["id"])
        )
    return [str(r["text"]) for r in rows]


def said_forms(text: str) -> tuple[str, ...]:
    """The suggestion as stored and as it may stand in the message (extract() capitalises the first letter)."""
    return tuple(dict.fromkeys((text, text[:1].lower() + text[1:])))


def extract(user_text: str) -> list[tuple[str, str]]:
    """[(text, kind)] candidates from one user message. Questions and long dumps yield nothing."""
    if "?" in user_text or len(user_text) > 600:
        return []
    out: list[tuple[str, str]] = []
    for pat in _PATTERNS:
        m = pat.search(user_text)
        if m:
            text = m.group(0).strip(" ,;:")
            text = text[0].upper() + text[1:]
            if 8 <= len(text) <= 200:
                out.append((text, "preference" if _PREF.search(text) else "fact"))
    return out[:1]  # at most one suggestion per message


class SuggestionStore:
    def __init__(self, conn: sqlite3.Connection, memory: Any = None) -> None:
        self.conn = conn
        self.memory = memory  # the MemoryStore: its vault opens sealed memories for the duplicate check

    def _known_norms(self) -> Iterator[str]:
        vault = getattr(self.memory, "vault", None)
        for r in self.conn.execute("SELECT id,text,text_enc FROM memories WHERE deleted_utc IS NULL"):
            if r["text_enc"] is None:
                yield norm(r["text"])
            elif vault is not None:  # the plain column holds only a placeholder
                try:
                    yield norm(vault.open(r["text_enc"], vaultmod.memory_aad(r["id"])))
                except vaultmod.VaultError:  # damaged, or sealed under another key: cannot be compared
                    continue
        for r in self.conn.execute("SELECT norm FROM memory_suggestions WHERE substr(norm,1,1)<>'#'"):
            yield r["norm"]

    def _known(self, n: str) -> bool:
        if self.conn.execute(
            "SELECT 1 FROM memory_suggestions WHERE norm IN (?,?)", (n, _digest(n))
        ).fetchone():
            return True
        head = " ".join(n.split()[:6])
        for other in self._known_norms():
            if (
                n
                and other
                and (
                    n == other
                    or n in other
                    or other in n
                    or (len(head.split()) >= 5 and other.startswith(head))
                )
            ):
                return True
        return False

    def propose_from(self, user_text: str, message_id: int | None = None) -> list[dict[str, Any]]:
        made: list[dict[str, Any]] = []
        pending = self.conn.execute(
            "SELECT COUNT(*) FROM memory_suggestions WHERE status='proposed'"
        ).fetchone()[0]
        for text, kind in extract(user_text):
            n = norm(text)
            if pending >= MAX_PENDING or not n or self._known(n):
                continue
            cur = self.conn.execute(
                "INSERT INTO memory_suggestions(text,kind,norm,source_message_id,created_utc) VALUES(?,?,?,?,?)",
                (text, kind, n, message_id, now()),
            )
            pending += 1
            made.append({"id": cur.lastrowid, "text": text, "kind": kind})
        return made

    def pending(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id,text,kind,source_message_id,created_utc FROM memory_suggestions WHERE status='proposed' ORDER BY id DESC LIMIT 20"
        )
        return [dict(r) for r in rows]

    async def accept(self, sid: int, memory: Any) -> MemoryItem:
        row = self.conn.execute(
            "SELECT * FROM memory_suggestions WHERE id=? AND status='proposed'", (sid,)
        ).fetchone()
        if row is None:
            raise KeyError(sid)
        claim = self.conn.execute(
            "UPDATE memory_suggestions SET status='accepted', decided_utc=? WHERE id=? AND status='proposed'",
            (now(), sid),
        )
        if claim.rowcount != 1:
            raise KeyError(sid)
        try:
            item: MemoryItem = await memory.create(row["text"], kind=row["kind"], origin="assistant")
        except BaseException:  # nothing was saved (e.g. the vault is locked): the user can accept it again
            self.conn.execute(
                "UPDATE memory_suggestions SET status='proposed', decided_utc=NULL WHERE id=? AND status='accepted'",
                (sid,),
            )
            raise
        # the memory holds the sentence now: a second copy here would outlive its deletion, and the vault
        redact(self.conn, "id=?", (sid,))
        if (
            getattr(memory, "vault", None) is not None
        ):  # as for memory.remember: not in the transcript either (D-B2)
            for form in said_forms(row["text"]):
                history_scrub.scrub_text(self.conn, form)
            history_scrub.finalize(self.conn)
        audit(self.conn, "user", "memory.suggestion.accept", outcome="ok")
        return item

    def dismiss(self, sid: int) -> None:
        cur = self.conn.execute(
            "UPDATE memory_suggestions SET status='dismissed', decided_utc=? WHERE id=? AND status='proposed'",
            (now(), sid),
        )
        if cur.rowcount != 1:
            raise KeyError(sid)
        redact(
            self.conn, "id=?", (sid,)
        )  # the user said no: only the digest stays, so the same words are not proposed again
        audit(self.conn, "user", "memory.suggestion.dismiss", outcome="ok")
