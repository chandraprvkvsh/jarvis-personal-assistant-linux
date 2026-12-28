"""D-B2: with the vault on, memory.remember text is not left in plaintext in messages, conversations or actions
(neither before `pa vault seal`, nor afterwards). Raw-bytes scan of db + WAL. Synthetic data only."""

import json
import os
from pathlib import Path

import pytest

from personal_assistant import paths
from personal_assistant.cli import main
from personal_assistant.data import db as dbmod
from personal_assistant.security import history_scrub as hs
from personal_assistant.security import vault as v

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks
from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio

CANARY = "ZEBRAQUARTZ synthetic fixture sentence"


def mkvault() -> v.Vault:
    return v.Vault(os.urandom(32), DoubleBackend())


def raw(db: Path) -> bytes:
    out = b""
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = Path(str(db) + suffix)
        if p.exists():
            out += p.read_bytes()
    return out


def dump_text_tables(conn) -> str:
    out = []
    for t in ("messages", "conversations", "actions", "memories"):
        out += [
            json.dumps(dict(r), default=lambda b: bytes(b).hex()) for r in conn.execute(f"SELECT * FROM {t}")
        ]
    return "\n".join(out)


@pytest.mark.parametrize("say", [f"remember: {CANARY}", f"can you remember this for me: {CANARY}"])
async def test_vault_on_remember_turn_leaves_no_plaintext_anywhere(tmp_path, say):
    model = FakeModel(
        call_chunks("memory.remember", [json.dumps({"text": CANARY})]), text_chunks(f"Saved: {CANARY}")
    )
    rt = make_runtime(tmp_path, model)
    rt.assistant.memory.vault = mkvault()
    await collect(rt, say)
    assert rt.conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 1
    assert "ZEBRAQUARTZ" not in dump_text_tables(rt.conn)
    user = rt.conn.execute("SELECT content FROM messages WHERE role='user'").fetchone()[0]
    assert hs.REDACTION in user  # a redacted transcript line, not a missing one
    assert "ZEBRAQUARTZ" not in rt.conn.execute("SELECT title FROM conversations").fetchone()[0]
    assert b"ZEBRAQUARTZ" not in raw(tmp_path / "a.db")  # db + WAL, no manual checkpoint


async def test_vault_off_is_unchanged(tmp_path):
    model = FakeModel(call_chunks("memory.remember", [json.dumps({"text": CANARY})]), text_chunks("done"))
    rt = make_runtime(tmp_path, model)
    assert rt.assistant.memory.vault is None
    await collect(rt, f"can you remember this for me: {CANARY}")
    assert CANARY in rt.conn.execute("SELECT content FROM messages WHERE role='user'").fetchone()[0]


async def test_a_later_turn_may_say_the_same_words_again(tmp_path):
    model = FakeModel(
        call_chunks("memory.remember", [json.dumps({"text": CANARY})]), text_chunks("done"), text_chunks("ok")
    )
    rt = make_runtime(tmp_path, model)
    rt.assistant.memory.vault = mkvault()
    await collect(rt, f"can you remember this for me: {CANARY}")
    await collect(rt, "what's the weather", cid="c2")
    assert (
        rt.conn.execute("SELECT content FROM messages WHERE conversation_id='c2' AND role='user'").fetchone()[
            0
        ]
        == "what's the weather"
    )


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(v.ENV_BACKEND, "test-double-hmac")
    v.register_backend("test-double-hmac", DoubleBackend)
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    return tmp_path


async def test_seal_scrubs_old_remember_plaintext_from_messages_and_actions(cli_env, monkeypatch, capsys):
    """A-era database: the text was remembered with no vault. Seal, then purge: nothing readable remains."""
    import httpx

    from personal_assistant.agent.llm import LLMClient
    from personal_assistant.agent.services import build_runtime
    from personal_assistant.config import LLMConfig
    from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
    from personal_assistant.tools.base import ToolEnv

    db = paths.db_path()
    model = FakeModel(
        call_chunks("memory.remember", [json.dumps({"text": CANARY})]), text_chunks(f"Saved: {CANARY}")
    )
    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
    rt = build_runtime(
        db_path=db,
        env=ToolEnv(),
        llm=LLMClient(cfg, transport=httpx.MockTransport(model.handler)),
        ops=FakeOpsService(),
        ingest=FakeIngestService(),
    )
    await collect(rt, f"remember: {CANARY}")
    assert CANARY in dump_text_tables(rt.conn)  # before: plaintext in messages and actions

    key = cli_env / "k"
    assert main(["vault", "keygen", str(key)]) == 0
    monkeypatch.setenv(v.ENV_KEY_FILE, str(key))
    assert main(["vault", "seal"]) == 0
    assert main(["vault", "purge-backups", "--yes"]) == 0
    conn = dbmod.connect(db)
    mem = conn.execute("SELECT id FROM memories").fetchone()[0]
    assert main(["memory", "purge-deleted", "--now", "--yes"]) == 0
    assert "ZEBRAQUARTZ" not in dump_text_tables(conn)
    a = conn.execute("SELECT * FROM actions WHERE tool='memory.remember'").fetchone()
    assert a["args_enc"] is not None and "text withheld" in a["preview"] and "withheld" in a["args_json"]
    assert (
        mem and hs.REDACTION in conn.execute("SELECT content FROM messages WHERE role='user'").fetchone()[0]
    )
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert b"ZEBRAQUARTZ" not in raw(db)
    # the user can still read the arguments through the key
    from personal_assistant.agent.actions import _unseal

    real = _unseal(a, v.from_env())
    assert real is not None and real["args"]["text"] == CANARY
    conn.close()
