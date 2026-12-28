# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`forget_person` deletes everything that names the person: rows linked to them, AND text in other
people's entries (date labels, preferences, appreciations, moments, if-then reminders), quick relationship notes in
`memories` (and the full-text index), their `message_context` refs; spelling variants (case, NFKC, accents) match."""

from __future__ import annotations

import asyncio

import pytest

from personal_assistant.memory.store import MemoryStore

from .conftest import CANARY


def _dump(conn, *tables):
    return " ".join(str(tuple(r)) for t in tables for r in conn.execute(f"SELECT * FROM {t}"))


def test_text_in_other_peoples_entries_is_deleted(svc):
    s = svc.rel
    s.add_appreciation("Asha helped me move", name="Bob")
    s.add_pref("Bob", "likes", "dinner with Asha on Fridays")
    s.add_date("Bob", "other", 3, 4, label="Asha and Bob's wedding")
    s.log_moment("walked with asha", name="Bob")
    s.add_ifthen("when I see Asha", "say thanks", name="Bob")
    s.add_ifthen("when home", "text ASHA", name="Bob")
    s.add_pref("Bob", "likes", "Ashan's band")  # a different word: stays
    counts = s.forget_person("Asha")
    assert counts["appreciations"] == 1 and counts["prefs"] == 1 and counts["dates"] == 1
    assert counts["moments"] == 1 and counts["ifthen"] == 2
    dump = _dump(
        svc.conn, "rel_people", "rel_dates", "rel_prefs", "rel_appreciations", "rel_moments", "rel_ifthen"
    )
    assert "asha" not in dump.lower().replace("ashan", "")
    assert "Ashan's band" in dump and "Bob" in dump


@pytest.mark.parametrize("stored", ["Ásha called", "ＡＳＨＡ called", "asha called", "Āshā called"])
def test_spelling_variants_match(svc, stored):
    svc.rel.add_appreciation(stored)
    assert svc.rel.forget_person("Asha")["appreciations"] == 1


def test_a_person_named_with_accents_is_found_by_the_plain_name(svc):
    svc.rel.add_pref("José", "likes", "tea")
    counts = svc.rel.forget_person("Jose")
    assert counts["people"] == 1 and counts["prefs"] == 1


def test_quick_relationship_notes_in_memories_and_fts_are_deleted(svc):
    mem = MemoryStore(svc.conn, vault=None)
    keep = asyncio.run(mem.create("Quarterly board pack due", kind="fact"))
    gone = asyncio.run(mem.create(f"Asha prefers calls after 6 {CANARY}", kind="fact"))
    mem.set_category(gone.id, "relationship")
    old = asyncio.run(mem.create(f"asha's birthday gift idea {CANARY}", kind="fact"))
    asyncio.run(mem.delete(old.id))  # soft-deleted: its text is still in the table until purge
    svc.conn.execute("INSERT INTO conversations(id,created_utc,updated_utc) VALUES('c',0,0)")
    mid = svc.conn.execute(
        "INSERT INTO messages(conversation_id,role,content,created_utc) VALUES('c','assistant','ok',0)"
    ).lastrowid
    svc.conn.execute(
        "INSERT INTO message_context(message_id,cid,source,ref,category,included) VALUES(?,?,?,?,?,1)",
        (mid, "c1", "memory", f"m{gone.id}", "relationship"),
    )
    counts = svc.rel.forget_person("Asha")
    assert counts["memories"] == 2 and counts["message_context"] == 1
    assert CANARY not in _dump(svc.conn, "memories")
    assert (
        svc.conn.execute("SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'asha'").fetchone()[0]
        == 0
    )
    assert (
        svc.conn.execute("SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'board'").fetchone()[0]
        == 1
    )
    assert [r["id"] for r in svc.conn.execute("SELECT id FROM memories")] == [keep.id]


def test_audit_rows_never_quote_the_name_or_the_notes(svc):
    mem = MemoryStore(svc.conn, vault=None)
    n = asyncio.run(mem.create(f"Asha likes tea {CANARY}"))
    mem.set_category(n.id, "relationship")
    svc.rel.add_pref("Asha", "likes", f"tea {CANARY}")
    svc.rel.forget_person("Asha")
    dump = _dump(svc.conn, "audit_log")
    assert "Asha" not in dump and CANARY not in dump and "tea" not in dump


def test_the_result_says_what_was_not_covered(svc):
    out = svc.rel.forget_report("Asha")
    assert "backup" in out["not_covered"] and "chat history" in out["not_covered"]
    assert set(out["deleted"]) >= {"people", "dates", "prefs", "appreciations", "moments", "ifthen", "memories",
                                   "message_context"}  # fmt: skip
