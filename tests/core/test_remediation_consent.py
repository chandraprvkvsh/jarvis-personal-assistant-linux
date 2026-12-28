"""Review remediation, consent bypasses and memory purge (synthetic data only). Each test is an attack that failed before."""

import json
import sqlite3
import time
from uuid import uuid4

import pytest

from personal_assistant import paths
from personal_assistant.agent.summary import Summarizer
from personal_assistant.cli import main
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.data import db as dbmod
from personal_assistant.memory.store import MemoryStore
from personal_assistant.security import consent as c
from personal_assistant.security import vault as v
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, grant_bound, make_runtime, text_chunks
from .test_remediation_vault import raw_bytes
from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio

MOOD = (
    "QUILLFERN I feel hopeless most mornings"  # health in meaning, but no keyword the remember filter knows
)
SISTER = "MARBLEOAK my sister moved out and we are not speaking"
OWNER = "PEBBLEMINT synthetic owner-typed note"
DAY = 86400


def dump(model: FakeModel) -> str:
    return json.dumps(model.requests)


# ---- 2a: what the model (or the conversation) wrote starts withheld


async def test_model_created_memory_is_unclassified_and_withheld_until_tagged(tmp_path):
    model = FakeModel(text_chunks("ok"), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    store = rt.assistant.memory
    m = await store.create(MOOD, origin="assistant")
    o = await store.create(OWNER)  # the user's own CLI / web form entry
    assert store.categories([m.id, o.id]) == {m.id: "unclassified", o.id: "general"}
    await collect(rt, "what do you know about me quillfern pebblemint", cid="c1")
    d = dump(model)
    assert "QUILLFERN" not in d and "PEBBLEMINT" in d and c.PLACEHOLDER in d
    store.set_category(m.id, "general")  # a human tag releases it
    assert store.categories([m.id]) == {m.id: "general"}
    await collect(rt, "what do you know about me quillfern again", cid="c2")
    assert "QUILLFERN" in json.dumps(model.requests[1])


async def test_editing_or_sharing_does_not_launder_an_unclassified_memory(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    m = await rt.assistant.memory.create(MOOD, origin="assistant")
    await rt.assistant.memory.update(
        m.id, pinned=True, share_with_llm=True
    )  # origin flips to user on this page
    await collect(rt, "hello there friend")
    assert "QUILLFERN" not in dump(model)


async def test_memory_search_tool_withholds_a_model_written_memory(tmp_path):
    model = FakeModel(call_chunks("memory.search", ['{"query": "hopeless mornings"}']), text_chunks("done"))
    rt = make_runtime(tmp_path, model, env=ToolEnv())
    await rt.assistant.memory.create(MOOD, origin="assistant")
    await collect(rt, "find the note about my mornings")
    assert "QUILLFERN" not in dump(model)


async def test_remember_tool_creates_unclassified(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    tool = rt.assistant.registry.get("memory.remember")
    args = tool.spec.args_model(text=SISTER, kind="fact")
    await rt.assistant.store.run_now(uuid4(), "c", "memory.remember", args, tainted=False)
    row = rt.conn.execute("SELECT id FROM memories").fetchone()
    assert rt.assistant.memory.categories([row["id"]]) == {row["id"]: "unclassified"}


def test_unclassified_cannot_be_allowed_or_used_as_a_tag(tmp_path):
    rt = make_runtime(tmp_path, None)
    store = c.ConsentStore(rt.conn)
    assert "unclassified" not in store.get_all() and not store.allowed("unclassified")
    with pytest.raises(ValueError):
        store.set("unclassified", True)
    with pytest.raises(ValueError):
        rt.assistant.memory.set_category(1, "unclassified")
    rt.conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES('consent','{\"unclassified\": true}',1)"
    )
    assert not c.ConsentStore(rt.conn).allowed("unclassified")  # a tampered setting does not release it


async def test_cli_tag_and_show(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    conn = dbmod.connect(paths.db_path())
    m = await MemoryStore(conn).create(MOOD, origin="assistant")
    conn.close()
    with pytest.raises(SystemExit):  # argparse rejects "unclassified" as a tag
        main(["consent", "tag", str(m.id), "unclassified"])
    assert main(["consent", "tag", str(m.id), "health"]) == 0
    conn = dbmod.connect(paths.db_path())
    assert MemoryStore(conn).categories([m.id]) == {m.id: "health"}


def test_migration_marks_existing_assistant_written_general_memories_unclassified(tmp_path):
    p = tmp_path / "old.db"
    conn = sqlite3.connect(p, isolation_level=None)
    conn.row_factory = sqlite3.Row
    for mig in dbmod.MIGRATIONS[:8]:
        for stmt in dbmod._split(mig.sql):
            conn.execute(stmt)
    conn.execute("PRAGMA user_version=8")
    now = int(time.time())
    for origin, cat in (("assistant", "general"), ("user", "general"), ("assistant", "startup")):
        conn.execute(
            # migration 16 releases ordinary text, so the row carries text that stays withheld (feelings)
            "INSERT INTO memories(text,kind,origin,category,created_utc,updated_utc) VALUES('I feel low','fact',?,?,?,?)",
            (origin, cat, now, now),
        )
    dbmod.migrate(conn)
    got = [r[0] for r in conn.execute("SELECT classified FROM memories ORDER BY id")]
    assert got == [0, 1, 1]


# ---- 2b: the paths that never asked consent


class Mom:
    async def context_sections(self):
        return [
            {"section": "identity", "body": "TEAKWOOD engineer in Springfield"},
            {"section": "energy", "body": "QUILLFERN low energy and low mood lately"},
        ]


async def test_profile_energy_section_follows_health_consent_and_cache_does_not_leak(tmp_path):
    model = FakeModel(text_chunks("ok"), text_chunks("ok"), text_chunks("ok"))
    rt = make_runtime(tmp_path, model, env=ToolEnv(momentum=Mom()))
    await collect(rt, "good morning how are you", cid="a")
    d0 = json.dumps(model.requests[0])
    assert "TEAKWOOD" in d0 and "QUILLFERN" not in d0  # health denied by default
    consent = c.ConsentStore(rt.conn)
    grant_bound(consent.conn, "health")
    await collect(rt, "good morning again", cid="b")
    # allowed: released as a count line only (planner/advice parity, memory/model_view.py), never its text
    assert "QUILLFERN" not in json.dumps(model.requests[1])
    assert "energy: 1 saved health note on file" in json.dumps(model.requests[1])
    consent.set("health", False)
    await collect(rt, "good morning once more", cid="c")  # inside the profile cache window
    assert "QUILLFERN" not in json.dumps(model.requests[2])


async def test_profile_general_denied_withholds_the_whole_profile(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model, env=ToolEnv(momentum=Mom()))
    c.ConsentStore(rt.conn).set("general", False)
    await collect(rt, "good morning how are you")
    assert "TEAKWOOD" not in dump(model)


async def test_history_of_a_revoked_category_is_not_replayed(tmp_path):
    model = FakeModel(text_chunks("It mentions QUILLFERN synthetic"), text_chunks("ok"), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    m = await rt.assistant.memory.create("QUILLFERN synthetic health note")
    rt.assistant.memory.set_category(m.id, "health")
    await rt.assistant.memory.update(m.id, pinned=True, share_with_llm=True)
    grant_bound(rt.conn, "health")
    # (not a question about notes, since a claim about the notes with no lookup behind it is never shown, nor is "your note says <name>" when the model was given no such name, so the reply avoids that wording)
    await collect(rt, "what is on file here", cid="x")
    assert "QUILLFERN" not in json.dumps(model.requests[0])  # allowed, but health memories go as counts only
    assert "1 saved health note on file" in json.dumps(model.requests[0])
    await collect(rt, "and now something else", cid="x")
    assert "It mentions QUILLFERN" in json.dumps(model.requests[1])  # still allowed: history flows as before
    c.ConsentStore(rt.conn).set("health", False)  # revoke after the fact
    await collect(rt, "third question here", cid="x")
    d = json.dumps(model.requests[2])
    assert "QUILLFERN" not in d
    assert c.PLACEHOLDER in d
    # the user still sees their own transcript
    assert any("QUILLFERN" in r["content"] for r in rt.conn.execute("SELECT content FROM messages"))


async def _chat_with_summary(tmp_path, summary_text):
    model = FakeModel()
    rt = make_runtime(tmp_path, model)
    m = await rt.assistant.memory.create("seed")
    conn = rt.conn
    conn.execute("INSERT INTO conversations(id,title,created_utc,updated_utc) VALUES('s','t',1,1)")
    for i in range(6):
        role = "user" if i % 2 == 0 else "assistant"
        cats = json.dumps(["health"]) if i == 1 else None
        text = "QUILLFERN synthetic health reply" if i == 1 else f"plain filler message {i} " + "z" * 200
        conn.execute(
            "INSERT INTO messages(conversation_id,role,content,created_utc,categories) VALUES('s',?,?,?,?)",
            (role, text, 10 + i, cats),
        )
    return rt, model, m


async def test_summary_from_a_revoked_category_is_dropped_and_regenerated_without_it(tmp_path):
    rt, model, _ = await _chat_with_summary(tmp_path, "")
    rt.assistant.summarizer = Summarizer(rt.conn, rt.assistant.llm, threshold_tokens=1, keep=2)
    consent = c.ConsentStore(rt.conn)
    grant_bound(consent.conn, "health")
    model.script = [
        text_chunks("Notes: QUILLFERN was discussed"),
        text_chunks("answer one"),
        text_chunks("Notes: neutral"),
        text_chunks("answer two"),
    ]
    assert await rt.assistant.summarize_now("s")
    assert "QUILLFERN" in rt.conn.execute("SELECT summary FROM conversations WHERE id='s'").fetchone()[0]
    await collect(rt, "continue our chat please", cid="s")
    assert "Notes: QUILLFERN" in json.dumps(model.requests[1])  # allowed: the summary is used
    consent.set("health", False)
    await collect(rt, "continue again please", cid="s")
    d = json.dumps(model.requests[-1])
    assert "QUILLFERN" not in d
    import asyncio

    await asyncio.gather(*rt.assistant._bg)  # the idle summarizer may already have rebuilt it
    from personal_assistant.agent.summary import INSTRUCTION

    regen = [r for r in model.requests[2:] if r["messages"][0]["content"] == INSTRUCTION]
    assert regen, "the summary was rebuilt from the remaining turns"
    rebuilt = json.dumps(regen[-1])
    assert "QUILLFERN" not in rebuilt and "plain filler" in rebuilt and c.PLACEHOLDER in rebuilt
    row = rt.conn.execute("SELECT summary,summary_cats FROM conversations WHERE id='s'").fetchone()
    assert "QUILLFERN" not in (row["summary"] or "") and "health" not in (row["summary_cats"] or "")


async def test_pending_approval_args_follow_consent(tmp_path):
    model = FakeModel(text_chunks("ok"), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    rt.assistant.store.create(
        uuid4(),
        "c",
        "momentum.add_reminder",
        {"title": "TEAKWOOD call", "when": "tomorrow"},
        "Remind",
        RiskTier.CONFIRM,
        "proposed",
    )
    await collect(rt, "what is waiting for me", cid="p1")
    assert "TEAKWOOD" in json.dumps(model.requests[0])  # general is allowed: unchanged behaviour
    c.ConsentStore(rt.conn).set("general", False)
    await collect(rt, "what is waiting for me now", cid="p2")
    d = json.dumps(model.requests[1])
    assert "TEAKWOOD" not in d and "momentum.add_reminder" in d


async def test_pending_memory_remember_args_are_never_replayed_to_the_model(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    rt.assistant.store.create(
        uuid4(),
        "c",
        "memory.remember",
        {"text": MOOD, "kind": "fact"},
        f"Remember: {MOOD}",
        RiskTier.CONFIRM,
        "proposed",
    )
    await collect(rt, "what is waiting for me", cid="p1")
    assert "QUILLFERN" not in dump(model)


# ---- 1c: deleted memories are purged for real


async def test_delete_then_purge_removes_text_enc_and_the_fts_entry(tmp_path):
    db = tmp_path / "a.db"
    conn = dbmod.connect(db)
    vault = v.Vault(b"\x09" * 32, DoubleBackend())
    for use_vault in (None, vault):
        store = MemoryStore(conn, use_vault)
        await store.create("OTTERMANTLE keep this one")
        gone = await store.create(f"ZEBRAQUARTZ forget me {use_vault is not None}")
        recent = await store.create("RECENTFERN deleted yesterday")
        await store.delete(gone.id)
        await store.delete(recent.id)
        old = int(time.time()) - 40 * DAY
        conn.execute("UPDATE memories SET deleted_utc=? WHERE id=?", (old, gone.id))
        assert store.purge_deleted(30) == 1  # only the one past retention
        r = conn.execute("SELECT text,text_enc,deleted_utc FROM memories WHERE id=?", (gone.id,)).fetchone()
        assert "ZEBRAQUARTZ" not in r["text"] and r["text_enc"] is None and r["deleted_utc"] is not None
        rr = conn.execute("SELECT text,text_enc FROM memories WHERE id=?", (recent.id,)).fetchone()
        assert (
            rr["text"] == "RECENTFERN deleted yesterday" or rr["text_enc"] is not None
        )  # within retention: kept
        assert {m.text for m in await store.list_items()} == {"OTTERMANTLE keep this one"}
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'zebraquartz'"
            ).fetchone()[0]
            == 0
        )
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert b"ZEBRAQUARTZ" not in raw_bytes(db), "purged text survives in the file or WAL"


async def test_purge_deleted_is_idempotent_and_leaves_live_rows_alone(tmp_path):
    conn = dbmod.connect(tmp_path / "a.db")
    store = MemoryStore(conn)
    live = await store.create("OTTERMANTLE live")
    assert store.purge_deleted(0) == 0
    assert [m.text for m in await store.list_items()] == ["OTTERMANTLE live"] and live.id
    d = await store.create("ZEBRAQUARTZ x")
    await store.delete(d.id)
    assert store.purge_deleted(0) == 1 and store.purge_deleted(0) == 0


async def test_retention_setting_default_30_and_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    conn = dbmod.connect(paths.db_path())
    store = MemoryStore(conn)
    assert store.purge_days() == 30
    a = await store.create("ZEBRAQUARTZ one")
    await store.delete(a.id)
    conn.execute("UPDATE memories SET deleted_utc=? WHERE id=?", (int(time.time()) - 31 * DAY, a.id))
    conn.close()
    assert main(["memory", "purge-deleted"]) == 0  # default retention applies
    assert "purged 1" in capsys.readouterr().out
    conn = dbmod.connect(paths.db_path())
    b = await MemoryStore(conn).create("ZEBRAQUARTZ two")
    await MemoryStore(conn).delete(b.id)
    conn.close()
    assert main(["memory", "purge-deleted"]) == 0 and "purged 0" in capsys.readouterr().out  # too recent
    assert main(["memory", "purge-deleted", "--now", "--yes"]) == 0 and "purged 1" in capsys.readouterr().out
    assert main(["memory", "purge-days", "7"]) == 0
    assert MemoryStore(dbmod.connect(paths.db_path())).purge_days() == 7


async def test_retention_loop_purges_expired_deleted_memories(tmp_path):
    import asyncio

    from personal_assistant.data import retention

    conn = dbmod.connect(tmp_path / "a.db")
    store = MemoryStore(conn)
    a = await store.create("ZEBRAQUARTZ one")
    await store.delete(a.id)
    conn.execute("UPDATE memories SET deleted_utc=? WHERE id=?", (int(time.time()) - 31 * DAY, a.id))
    stop = asyncio.Event()
    task = asyncio.create_task(retention.run(stop, conn, interval_s=0.05))
    await asyncio.sleep(0.2)
    stop.set()
    await task
    assert "ZEBRAQUARTZ" not in conn.execute("SELECT text FROM memories WHERE id=?", (a.id,)).fetchone()[0]
