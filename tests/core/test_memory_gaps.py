"""Memory review gaps: suggestions that got lost, repeated or left in plain text, and history replay that failed open."""

import os
import sqlite3

import pytest

from personal_assistant.agent.summary import Summarizer
from personal_assistant.data import db as dbmod
from personal_assistant.data import retention
from personal_assistant.memory import message_context
from personal_assistant.memory.store import MemoryStore
from personal_assistant.memory.suggest import REDACTED, SuggestionStore
from personal_assistant.security import history_scrub
from personal_assistant.security import vault as v

from .helpers import FakeModel, collect, make_runtime, text_chunks
from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio
SAID = "I prefer ZEBRAQUARTZ tea before noon"


def mkvault():
    return v.Vault(os.urandom(32), DoubleBackend())


def stores(tmp_path, vault=None):
    conn = dbmod.connect(tmp_path / "a.db")
    mem = MemoryStore(conn, vault)
    return conn, mem, SuggestionStore(conn, mem)


def row(conn):
    return conn.execute("SELECT * FROM memory_suggestions").fetchone()


async def test_a_failed_accept_leaves_the_suggestion_to_accept_again(tmp_path):
    conn, mem, sugg = stores(tmp_path, mkvault())
    await mem.create("something else")  # binds the database to this key
    sid = sugg.propose_from(SAID)[0]["id"]
    with pytest.raises(v.WrongKeyError):
        await sugg.accept(sid, MemoryStore(conn, mkvault()))
    assert [p["text"] for p in sugg.pending()] == [SAID] and row(conn)["decided_utc"] is None
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    assert (await sugg.accept(sid, mem)).text == SAID


async def test_a_sealed_memory_is_not_suggested_again(tmp_path):
    conn, mem, sugg = stores(tmp_path, mkvault())
    await mem.create(SAID)
    assert sugg.propose_from(SAID) == [] and sugg.propose_from(SAID + ", really") == []
    assert (
        len(sugg.propose_from("I prefer sealed envelopes for letters")) == 1
    )  # the placeholder is not a memory
    other = SuggestionStore(conn, MemoryStore(conn, None))
    other.memory.vault = mkvault()  # a key that opens nothing must not break the turn
    assert len(other.propose_from("I never eat lunch at my desk")) == 1


async def test_accepting_with_the_vault_on_leaves_no_plain_copy(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("Noted.")))
    rt.assistant.memory.vault = mkvault()
    await collect(rt, "by the way my timezone is ZEBRAQUARTZ standard")
    sugg = rt.assistant.suggestions
    item = await sugg.accept(sugg.pending()[0]["id"], rt.assistant.memory)
    assert "ZEBRAQUARTZ" in item.text
    raw = b"".join(p.read_bytes() for p in tmp_path.glob("a.db*"))
    assert b"ZEBRAQUARTZ" not in raw and b"zebraquartz" not in raw


async def test_an_accepted_suggestion_keeps_no_second_copy_and_is_not_made_again(tmp_path):
    conn, mem, sugg = stores(tmp_path)
    item = await sugg.accept(sugg.propose_from(SAID)[0]["id"], mem)
    assert row(conn)["text"] == REDACTED and "zebraquartz" not in row(conn)["norm"]
    await mem.delete(item.id)
    assert sugg.propose_from(SAID) == []


async def test_seal_and_purge_clean_accepted_rows_from_earlier_releases(tmp_path):
    for i, clean in enumerate(("seal", "purge")):
        (tmp_path / str(i)).mkdir()
        conn, mem, sugg = stores(tmp_path / str(i))
        sugg.propose_from(SAID)
        conn.execute("UPDATE memory_suggestions SET status='accepted'")
        sugg.propose_from("I never take calls on Fridays")
        if clean == "seal":
            history_scrub.scrub_history(conn, mkvault())
        else:
            assert mem.purge_deleted(0) == 0
        assert row(conn)["text"] == REDACTED
        assert [p["text"] for p in sugg.pending()] == [
            "I never take calls on Fridays"
        ]  # undecided: untouched


def test_voice_retention_removes_the_sentence_of_a_dismissed_suggestion(tmp_path):
    conn, _, sugg = stores(tmp_path)
    conn.execute("INSERT INTO conversations(id,title,created_utc,updated_utc) VALUES('a','a',1,1)")
    conn.execute(
        "INSERT INTO messages(id,conversation_id,role,content,source,created_utc) VALUES(7,'a','user',?,'voice',1)",
        (SAID,),
    )
    sugg.dismiss(sugg.propose_from(SAID, 7)[0]["id"])
    assert row(conn)["text"] == REDACTED  # gone at once, not only with voice retention
    retention.purge_voice(conn, 30)
    assert row(conn)["text"] == REDACTED and row(conn)["status"] == "dismissed"
    assert sugg.propose_from(SAID) == []


class Broken:
    """The real connection, except that the message_context lookup fails."""

    def __init__(self, conn):
        self._c = conn

    def execute(self, sql, *a):
        if "FROM message_context" in sql:
            raise sqlite3.OperationalError("database is locked")
        return self._c.execute(sql, *a)

    def __getattr__(self, k):
        return getattr(self._c, k)


async def test_history_and_summary_withhold_answers_when_the_lookup_fails(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("The word is ZEBRAQUARTZ.")))
    await collect(rt, "hello there")
    a = rt.assistant
    cid = rt.conn.execute("SELECT conversation_id FROM messages").fetchone()[0]
    assert "ZEBRAQUARTZ" in str(a._history(cid))
    a.conn = Broken(rt.conn)
    said = a._history(cid)
    assert "ZEBRAQUARTZ" not in str(said) and "could not be checked" in str(said)
    assert "hello there" in str(said)  # the user's own words are not affected

    seen = []

    class LLM:
        async def stream(self, messages, tools):
            seen.append(str(messages))
            yield "text", "short"

    for i in range(30):
        rt.conn.execute(
            "INSERT INTO messages(conversation_id,role,content,source,created_utc) VALUES(?,?,?,'text',1)",
            (cid, "assistant", f"ZEBRAQUARTZ {i} " + "x" * 2000),
        )
    assert await Summarizer(Broken(rt.conn), LLM()).run(cid)
    assert "ZEBRAQUARTZ" not in seen[0]


def test_private_counts_marks_every_message_on_error(tmp_path):
    conn = Broken(dbmod.connect(tmp_path / "a.db"))
    assert message_context.private_counts(conn, [1, 2]) == {1: {}, 2: {}}
