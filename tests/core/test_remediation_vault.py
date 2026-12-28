"""Review remediation, vault residue and races (synthetic data only). Each test is an attack that failed before the fix."""

import json
import os
import sqlite3
import stat
import threading
from pathlib import Path

import pytest

from personal_assistant import paths
from personal_assistant.agent.actions import ActionStore
from personal_assistant.cli import main
from personal_assistant.data import db as dbmod
from personal_assistant.memory.store import MemoryStore
from personal_assistant.security import vault as v

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks
from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio

SECRET = "ZEBRAQUARTZ synthetic fixture sentence"
SECRET2 = "OTTERMANTLE synthetic second sentence"


def mkvault(key: bytes | None = None) -> v.Vault:
    return v.Vault(key or os.urandom(32), DoubleBackend())


def raw_bytes(db: Path) -> bytes:
    out = b""
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = Path(str(db) + suffix)
        if p.exists():
            out += p.read_bytes()
    return out


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(v.ENV_BACKEND, "test-double-hmac")
    v.register_backend("test-double-hmac", DoubleBackend)
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    return tmp_path


# ---- 1a: the pre-seal plaintext backup


async def test_seal_backup_goes_to_a_private_subdirectory_and_the_message_says_plaintext(
    cli_env, monkeypatch, capsys
):
    conn = dbmod.connect(paths.db_path())
    await MemoryStore(conn).create(SECRET)
    conn.close()
    k = cli_env / "k"
    v.generate_key_file(k)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k))
    capsys.readouterr()
    assert main(["vault", "seal"]) == 0
    out = capsys.readouterr().out
    data = paths.db_path().parent
    assert not list(data.glob("assistant.db.vault-backup-*")), "no plaintext copy beside the live database"
    bdir = data / "vault-backups"
    files = list(bdir.glob("*"))
    assert len(files) == 1
    assert stat.S_IMODE(bdir.stat().st_mode) == 0o700
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    assert SECRET.encode() in files[0].read_bytes()  # it really is plaintext, so the user must be told
    assert "PLAINTEXT" in out and "purge-backups" in out and str(files[0]) in out
    assert SECRET not in out


async def test_backup_has_no_world_readable_journal_or_sidecar(cli_env, monkeypatch):
    conn = dbmod.connect(paths.db_path())
    await MemoryStore(conn).create(SECRET)
    conn.close()
    k = cli_env / "k"
    v.generate_key_file(k)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k))
    assert main(["vault", "seal"]) == 0
    for p in (paths.db_path().parent / "vault-backups").iterdir():
        assert stat.S_IMODE(p.stat().st_mode) & 0o077 == 0, p


async def test_purge_backups_needs_confirmation_then_overwrites_and_removes(cli_env, monkeypatch, capsys):
    conn = dbmod.connect(paths.db_path())
    await MemoryStore(conn).create(SECRET)
    conn.close()
    k = cli_env / "k"
    v.generate_key_file(k)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k))
    assert main(["vault", "seal"]) == 0
    data = paths.db_path().parent
    legacy = data / "assistant.db.vault-backup-123"  # an older release wrote them beside the database
    legacy.write_bytes(SECRET.encode() * 50)
    legacy.chmod(0o600)
    bdir = data / "vault-backups"
    bfile = next(bdir.iterdir())
    size = bfile.stat().st_size
    capsys.readouterr()

    assert main(["vault", "purge-backups"]) == 1  # not a tty and no --yes: refuses
    assert bfile.exists() and legacy.exists()

    seen: list[bytes] = []
    real_unlink = os.unlink

    def spy(path, *a, **kw):  # what is on disk at the moment of unlinking
        if Path(path) in (bfile, legacy):
            seen.append(Path(path).read_bytes())
        return real_unlink(path, *a, **kw)

    monkeypatch.setattr(os, "unlink", spy)
    assert main(["vault", "purge-backups", "--yes"]) == 0
    assert not bfile.exists() and not legacy.exists()
    assert len(seen) == 2 and all(SECRET.encode() not in blob for blob in seen), "overwritten before unlink"
    assert len(seen[0]) + len(seen[1]) >= size  # same length: overwritten in place, not truncated first
    assert "purged 2" in capsys.readouterr().out
    assert main(["vault", "purge-backups", "--yes"]) == 0  # nothing left: not an error


def test_purge_backups_never_follows_a_symlink(cli_env, monkeypatch):
    dbmod.connect(paths.db_path()).close()
    bdir = paths.db_path().parent / "vault-backups"
    bdir.mkdir(parents=True, mode=0o700)
    victim = cli_env / "precious.txt"
    victim.write_text("keep me")
    (bdir / "assistant.db.vault-backup-9").symlink_to(victim)
    assert main(["vault", "purge-backups", "--yes"]) == 1  # skipped, and reported as such
    assert victim.read_text() == "keep me"


# ---- 1d: rotation leaves no old-key ciphertext behind


async def test_rotate_leaves_no_old_ciphertext_in_the_db_or_the_wal(tmp_path):
    db = tmp_path / "a.db"
    conn = dbmod.connect(db)
    old, new = mkvault(b"\x01" * 32), mkvault(b"\x02" * 32)
    store = MemoryStore(conn, old)
    for i in range(6):
        await store.create(f"{SECRET} number {i}")
    olds = [bytes(r[0]) for r in conn.execute("SELECT text_enc FROM memories")]
    assert len(olds) == 6
    assert all(blob in raw_bytes(db) for blob in olds)  # sanity: the scan can see ciphertext at all
    v.rotate(conn, old, new)
    blob_all = raw_bytes(db)
    lingering = [i for i, blob in enumerate(olds) if blob in blob_all]
    assert lingering == [], f"old-key ciphertext of rows {lingering} survives rotation"
    assert Path(str(db) + "-wal").stat().st_size == 0 if Path(str(db) + "-wal").exists() else True
    # and everything still reads under the new key
    assert [m.text for m in await MemoryStore(conn, new).list_items()][0].startswith("ZEBRAQUARTZ")


# ---- 3a: key file TOCTOU


def test_key_file_swapped_for_a_symlink_after_the_check_is_refused(tmp_path, monkeypatch):
    good = tmp_path / "key"
    v.generate_key_file(good)
    loose = tmp_path / "loose"  # an attacker-chosen file with a mode the check would reject
    loose.write_text("ab" * 32 + "\n")
    loose.chmod(0o644)
    swapped = {"done": False}

    def swap() -> None:
        if not swapped["done"]:
            swapped["done"] = True
            good.unlink()
            good.symlink_to(loose)

    real_lstat, real_open = Path.lstat, os.open

    def lstat(self, *a, **kw):
        r = real_lstat(self, *a, **kw)
        if self == good:
            swap()
        return r

    def opener(path, *a, **kw):
        if Path(path) == good:
            swap()
        return real_open(path, *a, **kw)

    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(os, "open", opener)
    with pytest.raises(v.KeyFileError):
        v.load_key(good)


def test_key_file_fifo_does_not_hang_and_is_refused(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo, 0o600)
    with pytest.raises(v.KeyFileError, match="regular"):
        v.load_key(fifo)


def test_key_file_checks_still_hold(tmp_path):
    p = tmp_path / "k"
    v.generate_key_file(p)
    assert len(v.load_key(p)) == 32
    p.chmod(0o640)
    with pytest.raises(v.KeyFileError, match="0600"):
        v.load_key(p)
    with pytest.raises(v.KeyFileError, match="does not exist"):
        v.load_key(tmp_path / "nope")
    link = tmp_path / "link"
    p.chmod(0o600)
    link.symlink_to(p)
    with pytest.raises(v.KeyFileError, match="symlink"):
        v.load_key(link)


# ---- 3b: seal_existing must not lose a concurrent edit


class Hooked:
    """Connection proxy: runs `hook` right after the plaintext rows were selected."""

    def __init__(self, conn: sqlite3.Connection, hook) -> None:
        self._c, self._hook, self._fired = conn, hook, False

    def execute(self, sql, *a):
        cur = self._c.execute(sql, *a)
        if not self._fired and "text_enc IS NULL" in sql and sql.lstrip().upper().startswith("SELECT"):
            self._fired = True
            self._hook()
        return cur

    def __getattr__(self, name):
        return getattr(self._c, name)


async def test_seal_existing_does_not_overwrite_a_concurrent_edit(tmp_path):
    db = tmp_path / "a.db"
    conn = dbmod.connect(db)
    vault = mkvault(b"\x03" * 32)
    plain = await MemoryStore(conn, None).create(SECRET)
    other = dbmod.connect(db)
    writer = MemoryStore(other, vault)  # a second process (vault key present) edits the same row

    errors: list[BaseException] = []

    def edit() -> None:
        import asyncio

        try:
            asyncio.run(writer.update(plain.id, text=SECRET2))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def hook() -> None:
        t = threading.Thread(target=edit)
        t.start()
        t.join(1.0)  # before the fix the writer finishes here; after it, it waits for our transaction
        hook.thread = t  # type: ignore[attr-defined]

    n = v.seal_existing(Hooked(conn, hook), vault)  # type: ignore[arg-type]
    t = getattr(hook, "thread", None)
    assert t is not None
    t.join(10)
    assert not errors, errors
    assert n in (0, 1)
    assert [m.text for m in await MemoryStore(conn, vault).list_items()] == [SECRET2], (
        "the concurrent edit was lost"
    )
    assert conn.execute("SELECT COUNT(*) FROM memories WHERE text_enc IS NULL").fetchone()[0] == 0


# ---- 1b: memory.remember arguments in the actions table


def _actions_dump(conn) -> str:
    return json.dumps(
        [dict(r) | {"undo_json": None} for r in conn.execute("SELECT * FROM actions")], default=str
    )


VIA_ROUTER = f"remember: {SECRET}"  # the fast path
VIA_MODEL = f"can you remember this for me: {SECRET}"  # not the fast path: the model chooses the tool


@pytest.mark.parametrize("say", [VIA_ROUTER, VIA_MODEL])
async def test_remember_text_is_not_in_actions_when_the_vault_is_on(tmp_path, say):
    model = FakeModel(call_chunks("memory.remember", [json.dumps({"text": SECRET})]), text_chunks("done"))
    rt = make_runtime(tmp_path, model)
    rt.assistant.memory.vault = mkvault(b"\x04" * 32)
    await collect(rt, say)
    assert rt.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    rows = rt.conn.execute("SELECT * FROM actions WHERE tool='memory.remember'").fetchall()
    assert len(rows) == 1
    r = rows[0]
    dump = json.dumps(dict(r), default=str)
    assert "ZEBRAQUARTZ" not in dump, "plaintext in actions row"
    assert "text withheld" in r["preview"] and "chars" in r["preview"]
    assert "ZEBRAQUARTZ" not in r["result_json"]
    assert r["args_enc"] is not None and SECRET.encode() not in bytes(r["args_enc"])
    # the user still sees what was saved, through the decrypt-on-read path (local display only)
    rec = rt.assistant.store.get(r["id"])
    assert SECRET in rec.preview and SECRET in rec.args["text"]
    assert any(SECRET in a.preview for a in rt.assistant.store.recent())
    # and not in the raw database file or its WAL: rows, actions, FTS (the model's own message is a known out-of-scope table)
    rt.conn.execute("DELETE FROM messages")  # the chat transcript is a known plaintext table (documented)
    rt.conn.execute("DELETE FROM conversations")
    rt.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    rt.conn.execute("VACUUM")
    rt.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert b"ZEBRAQUARTZ" not in raw_bytes(tmp_path / "a.db")


@pytest.mark.parametrize("say", [VIA_ROUTER, VIA_MODEL])
async def test_remember_without_a_vault_is_unchanged(tmp_path, say):
    model = FakeModel(call_chunks("memory.remember", [json.dumps({"text": SECRET})]), text_chunks("done"))
    rt = make_runtime(tmp_path, model)
    assert rt.assistant.memory.vault is None
    await collect(rt, say)
    r = rt.conn.execute("SELECT * FROM actions WHERE tool='memory.remember'").fetchone()
    assert SECRET in r["preview"] and r["args_enc"] is None


async def test_locked_vault_shows_the_redacted_preview_instead_of_failing(tmp_path):
    model = FakeModel(call_chunks("memory.remember", [json.dumps({"text": SECRET})]), text_chunks("done"))
    rt = make_runtime(tmp_path, model)
    rt.assistant.memory.vault = mkvault(b"\x05" * 32)
    await collect(rt, VIA_MODEL)
    aid = rt.conn.execute("SELECT id FROM actions WHERE tool='memory.remember'").fetchone()["id"]
    store: ActionStore = rt.assistant.store
    rt.assistant.memory.vault = None  # key gone
    rec = store.get(aid)
    assert "ZEBRAQUARTZ" not in rec.preview and "text withheld" in rec.preview


async def test_run_now_path_seals_args_too(tmp_path):
    """The model's own tool call goes through ActionStore.run_now (the router path is covered above)."""
    from uuid import uuid4

    rt = make_runtime(tmp_path, None)
    rt.assistant.memory.vault = mkvault(b"\x06" * 32)
    tool = rt.assistant.registry.get("memory.remember")
    args = tool.spec.args_model(text=SECRET, kind="fact")
    rec, res = await rt.assistant.store.run_now(uuid4(), "c", "memory.remember", args, tainted=False)
    assert res.ok and SECRET in res.summary  # the model still hears what it saved
    r = rt.conn.execute("SELECT * FROM actions").fetchone()
    assert "ZEBRAQUARTZ" not in json.dumps(dict(r), default=str).replace(r["args_enc"].hex(), "")
    assert SECRET in rec.preview and rec.args["text"] == SECRET
