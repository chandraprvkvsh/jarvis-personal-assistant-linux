"""Memories and the SettingsService over the assistant database."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Literal

from personal_assistant.contracts.services import MemoryItem
from personal_assistant.contracts.settings import AppSettings, SourcePolicy
from personal_assistant.data.db import audit, now
from personal_assistant.memory import suggest
from personal_assistant.security import vault as vaultmod
from personal_assistant.security.consent import UNCLASSIFIED
from personal_assistant.security.content_category import memory_category

__all__ = ["MemoryStore", "SettingsStore", "PURGED_TEXT"]

PURGED_TEXT = "[purged]"


def _item(r: sqlite3.Row, vault: vaultmod.Vault | None = None, *, unavailable: bool = False) -> MemoryItem:
    text = r["text"]
    if unavailable:
        text = vaultmod.UNAVAILABLE_TEXT
    elif r["text_enc"] is not None:  # sealed: needs the vault key, and fails closed without it
        if vault is None:
            raise vaultmod.VaultLockedError(
                f"stored memories are encrypted; set {vaultmod.ENV_KEY_FILE} to the vault key file to read them"
            )
        text = vault.open(r["text_enc"], vaultmod.memory_aad(r["id"]))
    return MemoryItem(
        id=r["id"],
        text=text,
        kind=r["kind"],
        origin=r["origin"],
        pinned=bool(r["pinned"]),
        share_with_llm=bool(r["share_with_llm"]),
        created_utc=r["created_utc"],
        updated_utc=r["updated_utc"],
    )


def fts_query(text: str) -> str:
    words = re.findall(r"[A-Za-z0-9]{2,}", text)[:12]
    return " OR ".join(f'"{w}"' for w in words)


class MemoryStore:
    def __init__(self, conn: sqlite3.Connection, vault: vaultmod.Vault | None = None) -> None:
        self.conn = conn
        # no key configured = None = exactly the old behaviour; a configured but unusable key raises here (fail closed)
        self.vault = vault if vault is not None else vaultmod.from_env()
        self._verified: bytes | None = None  # key id already checked against the database's key-check canary

    def _guard_write(self) -> None:
        """A sealed write is refused unless the key is the one this database was sealed with (D-B1)."""
        if self.vault is not None and self._verified != self.vault.key_id:
            vaultmod.verify_key(self.conn, self.vault)
            self._verified = self.vault.key_id

    @contextmanager
    def _write(self) -> Iterator[None]:
        """One write, all or nothing. It takes the write lock first (waiting for another process) unless a caller's
        transaction is already open."""
        start, undo, end = (
            ("SAVEPOINT mem_write", "ROLLBACK TO mem_write", "RELEASE mem_write")
            if self.conn.in_transaction
            else ("BEGIN IMMEDIATE", "ROLLBACK", "COMMIT")
        )
        nested = self.conn.in_transaction
        self.conn.execute(start)
        try:
            yield
            self.conn.execute(end)
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute(undo)
                if nested:
                    self.conn.execute(end)
            raise

    def _recheck_key(self) -> None:
        """Inside the write's own transaction: `pa vault rotate` may have changed the key since the check above."""
        if self.vault is not None:
            vaultmod.verify_key(self.conn, self.vault, adopt=False)

    def _it(self, r: sqlite3.Row) -> MemoryItem:
        return _item(r, self.vault)

    def categories(self, ids: list[int]) -> dict[int, str]:
        if not ids:
            return {}
        q = ",".join("?" * len(ids))
        return {
            r["id"]: r["category"] if r["classified"] else UNCLASSIFIED
            for r in self.conn.execute(f"SELECT id,category,classified FROM memories WHERE id IN ({q})", ids)
        }

    REVIEWED_KEY = "memory.reviewed_imports"

    def _import_runs(self, ids: list[int]) -> dict[int, str]:
        """memory id -> the import that created it (rows the import only matched to an existing memory do not count)."""
        if (
            not ids
            or not self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pa_import_ledger'"
            ).fetchone()
        ):
            return {}
        q = ",".join("?" * len(ids))
        return {
            int(r[0]): str(r[1])
            for r in self.conn.execute(
                "SELECT dst_rowid, run_id FROM pa_import_ledger WHERE app='personal-assistant' AND tbl='memories' "  # noqa: S608
                f"AND adopted=0 AND dst_rowid IN ({q})",
                ids,
            )
        }

    def _reviewed(self) -> dict[str, str]:
        row = self.conn.execute(
            "SELECT value_json FROM settings WHERE key=?", (self.REVIEWED_KEY,)
        ).fetchone()
        try:
            data = json.loads(row[0]) if row else {}
        except (ValueError, TypeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _mark_reviewed(self, memory_id: int) -> None:
        run = self._import_runs([memory_id]).get(memory_id)
        if run is None:
            return
        self.conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            (self.REVIEWED_KEY, json.dumps({**self._reviewed(), str(memory_id): run}), now()),
        )

    def untrusted(self, items: Iterable[MemoryItem]) -> bool:
        """Is any of these not the user's own word? Written by the assistant, or imported and not edited or shared by the
        owner since: imports made before they were marked 'assistant' still say origin 'user' (injection audit F5)."""
        items = list(items)
        if any(m.origin != "user" for m in items):
            return True
        runs = self._import_runs([m.id for m in items])
        if not runs:
            return False
        reviewed = self._reviewed()
        return any(reviewed.get(str(i)) != run for i, run in runs.items())

    def set_category(self, memory_id: int, category: str) -> None:
        from personal_assistant.security.consent import CATEGORIES

        if category not in CATEGORIES:
            raise ValueError(f"unknown category {category!r}; use one of: {', '.join(CATEGORIES)}")
        cur = self.conn.execute(  # a human tag is what releases a model-written memory from "unclassified"
            "UPDATE memories SET category=?, classified=1 WHERE id=? AND deleted_utc IS NULL",
            (category, memory_id),
        )
        if cur.rowcount == 0:
            raise KeyError(memory_id)
        audit(self.conn, "user", "memory.categorize", outcome="ok", detail={"category": category})

    async def list_items_safe(self) -> list[MemoryItem]:
        """The user's list: a row this key cannot open shows a neutral placeholder instead of failing the whole page."""
        out: list[MemoryItem] = []
        for r in self.conn.execute(
            "SELECT * FROM memories WHERE deleted_utc IS NULL ORDER BY pinned DESC, id DESC"
        ):
            try:
                out.append(self._it(r))
            except (vaultmod.WrongKeyError, vaultmod.CorruptCiphertextError, vaultmod.VaultLockedError):
                out.append(_item(r, None, unavailable=True))
        return out

    async def list_items(self, *, include_deleted: bool = False) -> list[MemoryItem]:
        sql = (
            "SELECT * FROM memories"
            + ("" if include_deleted else " WHERE deleted_utc IS NULL")
            + " ORDER BY pinned DESC, id DESC"
        )
        return [self._it(r) for r in self.conn.execute(sql)]

    async def create(
        self,
        text: str,
        *,
        kind: Literal["fact", "preference"] = "fact",
        origin: Literal["user", "assistant"] = "user",
    ) -> MemoryItem:
        text = text.strip()
        if not text or len(text) > 500:
            raise ValueError("memory text must be 1..500 characters")
        self._guard_write()
        t = now()
        # the model (or a conversation) wrote it: withheld from models until a human tags it, unless its text is ordinary
        # : health, relationship and instruction-like text still wait for the user's tag
        classified = 1 if origin != "assistant" or memory_category(text) == "general" else 0
        if self.vault is None:
            cur = self.conn.execute(
                "INSERT INTO memories(text,kind,origin,created_utc,updated_utc,classified) VALUES(?,?,?,?,?,?)",
                (text, kind, origin, t, t, classified),
            )
        else:  # the plaintext never reaches the table; the row id (bound into the ciphertext) exists after the insert
            with self._write():
                self._recheck_key()
                cur = self.conn.execute(
                    "INSERT INTO memories(text,kind,origin,created_utc,updated_utc,classified) VALUES(?,?,?,?,?,?)",
                    (vaultmod.SEALED_PLACEHOLDER, kind, origin, t, t, classified),
                )
                self.conn.execute(
                    "UPDATE memories SET text_enc=? WHERE id=?",
                    (self.vault.seal(text, vaultmod.memory_aad(int(cur.lastrowid or 0))), cur.lastrowid),
                )
        audit(self.conn, "assistant" if origin == "assistant" else "user", "memory.create", outcome="ok")
        self._file_by_content(int(cur.lastrowid or 0), text)
        return self._it(self.conn.execute("SELECT * FROM memories WHERE id=?", (cur.lastrowid,)).fetchone())

    def _file_by_content(self, memory_id: int, text: str) -> None:
        """Health or relationship text is filed under that category whatever the origin; a private
        category is never downgraded here (only the user's own set_category or "it is not health" does that)."""
        from personal_assistant.memory import private_notes
        from personal_assistant.security.content_category import upgrade

        row = self.conn.execute("SELECT category FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            return
        new = upgrade(str(row[0]), text)
        if new != row[0]:
            self.conn.execute("UPDATE memories SET category=? WHERE id=?", (new, memory_id))
            private_notes.record_private(self.conn, "memory", memory_id, new)

    async def update(
        self,
        memory_id: int,
        *,
        text: str | None = None,
        pinned: bool | None = None,
        share_with_llm: bool | None = None,
    ) -> MemoryItem:
        if text is not None:
            self._guard_write()
        with self._write():  # read and written under one lock, so a key rotation in between is never undone
            row = self.conn.execute(
                "SELECT * FROM memories WHERE id=? AND deleted_utc IS NULL", (memory_id,)
            ).fetchone()
            if row is None:
                raise KeyError(memory_id)
            if text is not None and not 0 < len(text.strip()) <= 500:
                raise ValueError("memory text must be 1..500 characters")
            new_text, new_enc = row["text"], row["text_enc"]
            if text is not None:
                if row["text_enc"] is not None and self.vault is None:
                    raise vaultmod.VaultLockedError(
                        f"stored memories are encrypted; set {vaultmod.ENV_KEY_FILE} to edit them"
                    )
                if self.vault is not None:
                    self._recheck_key()
                    new_enc = self.vault.seal(text.strip(), vaultmod.memory_aad(memory_id))
                    new_text = vaultmod.SEALED_PLACEHOLDER
                else:
                    new_text, new_enc = text.strip(), None
            self.conn.execute(
                "UPDATE memories SET text=?, text_enc=?, pinned=?, share_with_llm=?, updated_utc=?, origin=? WHERE id=?",
                (
                    new_text,
                    new_enc,
                    int(pinned) if pinned is not None else row["pinned"],
                    int(share_with_llm) if share_with_llm is not None else row["share_with_llm"],
                    now(),
                    # reviewing, editing or sharing an item on the /memory page is the user's approval of it
                    "user" if (text is not None or share_with_llm) else row["origin"],
                    memory_id,
                ),
            )
            if text is not None or share_with_llm:
                self._mark_reviewed(memory_id)
        if text is not None:
            self._file_by_content(memory_id, text)
        return self._it(self.conn.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone())

    async def delete(self, memory_id: int) -> None:
        cur = self.conn.execute(
            "UPDATE memories SET deleted_utc=? WHERE id=? AND deleted_utc IS NULL", (now(), memory_id)
        )
        if cur.rowcount == 0:
            raise KeyError(memory_id)
        self._forget_in_chats()
        audit(self.conn, "user", "memory.delete", outcome="ok")

    async def restore(self, memory_id: int) -> None:
        """Take a delete back: the row was only marked (`purge_deleted` empties it later). KeyError when it is not deleted,
        or when its text is already gone. Chats said before the delete stay out of what a model is sent."""
        cur = self.conn.execute(
            "UPDATE memories SET deleted_utc=NULL WHERE id=? AND deleted_utc IS NOT NULL "
            "AND (text_enc IS NOT NULL OR text<>?)",
            (memory_id, PURGED_TEXT),
        )
        if cur.rowcount == 0:
            raise KeyError(memory_id)
        audit(self.conn, "user", "memory.restore", outcome="ok")

    def _forget_in_chats(self) -> None:
        """What was said before a memory was deleted is not sent to a model again (agent/crisis_history.py)."""
        from personal_assistant.agent.crisis_history import FORGET_FLOOR_KEY

        top = int(self.conn.execute("SELECT COALESCE(MAX(id),0) FROM messages").fetchone()[0])
        self.conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            (FORGET_FLOOR_KEY, json.dumps(top), now()),
        )
        self.conn.execute(
            "UPDATE conversations SET summary=NULL, summary_cats=NULL WHERE summary IS NOT NULL"
        )

    PURGE_KEY = "memory_purge_days"
    DEFAULT_PURGE_DAYS = 30

    def purge_days(self) -> int:
        row = self.conn.execute("SELECT value_json FROM settings WHERE key=?", (self.PURGE_KEY,)).fetchone()
        try:
            n = int(json.loads(row["value_json"])) if row else self.DEFAULT_PURGE_DAYS
        except (ValueError, TypeError):
            return self.DEFAULT_PURGE_DAYS
        return max(n, 0)

    def set_purge_days(self, days: int) -> None:
        if days < 0:
            raise ValueError("days must be 0 or more (0 turns the automatic purge off)")
        self.conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            (self.PURGE_KEY, json.dumps(days), now()),
        )
        audit(self.conn, "user", "memory.purge_days", outcome="ok", detail={"count": days})

    def purge_deleted(self, days: int | None = None) -> int:
        """Really remove the text of memories deleted more than `days` ago (default: the setting, 30): the plain and the
        sealed column, the full-text entry, free pages and the WAL. The row stays as an empty tombstone (ids are in the
        audit log). `days=0` purges every deleted memory now. Returns how many were purged."""
        days = self.purge_days() if days is None else days
        cutoff = now() - days * 86400
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                "UPDATE memories SET text=?, text_enc=NULL WHERE deleted_utc IS NOT NULL AND deleted_utc<=? "
                "AND (text_enc IS NOT NULL OR text<>?)",
                (PURGED_TEXT, cutoff, PURGED_TEXT),
            )  # the memories_au trigger removes the old text from the FTS index in the same statement
            n = cur.rowcount
            # suggestions decided before they were redacted on accept and dismiss
            copies = suggest.redact(self.conn, "status IN ('accepted','dismissed')")
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        if n or copies:
            self.conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
            self.conn.execute("VACUUM")
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            audit(self.conn, "system", "memory.purge_deleted", outcome="ok", detail={"count": n})
        return n

    async def search(self, query: str, *, limit: int = 5, shared_only: bool = False) -> list[MemoryItem]:
        q = fts_query(query)
        if not q:
            return []
        if self.vault is not None:  # sealed text is not in the FTS index: match on decrypted text in Python
            return self._search_sealed(query, limit, shared_only)
        extra = " AND m.share_with_llm=1" if shared_only else ""
        rows = self.conn.execute(
            "SELECT m.* FROM memories_fts f JOIN memories m ON m.id=f.rowid "
            f"WHERE memories_fts MATCH ? AND m.deleted_utc IS NULL{extra} ORDER BY rank LIMIT ?",
            (q, limit),
        ).fetchall()
        return [self._it(r) for r in rows]

    def _search_sealed(self, query: str, limit: int, shared_only: bool) -> list[MemoryItem]:
        words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{2,}", query)[:12]}
        sql = "SELECT * FROM memories WHERE deleted_utc IS NULL" + (
            " AND share_with_llm=1" if shared_only else ""
        )
        scored: list[tuple[int, MemoryItem]] = []
        for r in self.conn.execute(sql):
            it = self._it(r)
            hits = len(words & {w.lower() for w in re.findall(r"[A-Za-z0-9]{2,}", it.text)})
            if hits:
                scored.append((hits, it))
        scored.sort(key=lambda p: (-p[0], -p[1].id))
        return [it for _, it in scored[:limit]]

    def pinned_shared(self) -> list[MemoryItem]:
        return [
            self._it(r)
            for r in self.conn.execute(
                "SELECT * FROM memories WHERE pinned=1 AND share_with_llm=1 AND deleted_utc IS NULL LIMIT 20"
            )
        ]

    def shared_in(self, categories: Iterable[str], limit: int = 8) -> list[MemoryItem]:
        """The newest shared, reviewed memories of these categories: for a question that names none of their words."""
        cats = sorted(set(categories))
        marks = ",".join("?" * len(cats))
        rows = self.conn.execute(
            f"SELECT * FROM memories WHERE category IN ({marks}) AND classified=1 AND share_with_llm=1 "  # noqa: S608 - marks
            "AND deleted_utc IS NULL ORDER BY updated_utc DESC, id DESC LIMIT ?",
            (*cats, limit),
        )
        return [self._it(r) for r in rows]


class SettingsStore:
    """AppSettings: non-source fields live in settings('app'), source policies in source_policies."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def get_sync(self) -> AppSettings:
        row = self.conn.execute("SELECT value_json FROM settings WHERE key='app'").fetchone()
        base = AppSettings.model_validate_json(row["value_json"]) if row else AppSettings()
        pol = {
            r["source"]: SourcePolicy(enabled=bool(r["enabled"]), share_with_llm=bool(r["share_with_llm"]))
            for r in self.conn.execute("SELECT * FROM source_policies")
        }
        return base.model_copy(update={"sources": {**base.sources, **pol}})

    async def get(self) -> AppSettings:
        return self.get_sync()

    async def put(self, s: AppSettings) -> AppSettings:
        t = now()
        self.conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES('app',?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            (s.model_dump_json(exclude={"sources"}), t),
        )
        for name, p in s.sources.items():
            self.conn.execute(
                "INSERT INTO source_policies VALUES(?,?,?) ON CONFLICT(source) DO UPDATE SET "
                "enabled=excluded.enabled, share_with_llm=excluded.share_with_llm",
                (name, int(p.enabled), int(p.share_with_llm)),
            )
        audit(self.conn, "user", "settings.put", outcome="ok")
        return self.get_sync()

    def set_kill_switch(self, on: bool, actor: str = "user") -> None:
        s = self.get_sync()
        s.kill_switch = on
        t = now()
        self.conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES('app',?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            (s.model_dump_json(exclude={"sources"}), t),
        )
        audit(self.conn, actor, "kill_switch", outcome="on" if on else "off")
