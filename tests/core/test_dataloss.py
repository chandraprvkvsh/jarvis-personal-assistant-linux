"""Data loss audit: copy before a schema upgrade, and no write with a key that `pa vault rotate` has replaced."""

import os
import sqlite3

import pytest

from personal_assistant.agent import doctor_system
from personal_assistant.data import db as dbmod
from personal_assistant.memory.store import MemoryStore
from personal_assistant.security import vault as v

from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio


def _vault() -> v.Vault:
    return v.Vault(os.urandom(32), DoubleBackend())


def _old_db(path, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(dbmod, "MIGRATIONS", dbmod.MIGRATIONS[:-1])
        m.setattr(dbmod, "LATEST", dbmod.LATEST - 1)
        dbmod.connect(path).close()


async def test_an_existing_database_is_copied_before_it_is_upgraded(tmp_path, monkeypatch):
    db = tmp_path / "a.db"
    _old_db(db, monkeypatch)
    assert v.find_backups(db) == []  # a new database needs no copy
    dbmod.connect(db).close()
    copies = v.find_backups(db)  # `pa vault purge-backups` covers it
    assert len(copies) == 1 and copies[0].stat().st_mode & 0o777 == 0o600
    c = sqlite3.connect(copies[0])
    assert c.execute("PRAGMA user_version").fetchone()[0] == dbmod.LATEST - 1
    c.close()
    dbmod.connect(db).close()
    assert v.find_backups(db) == copies  # nothing pending: no new copy


async def test_no_upgrade_without_a_copy(tmp_path, monkeypatch):
    db = tmp_path / "a.db"
    _old_db(db, monkeypatch)

    def full(conn, dest):
        raise OSError("no space left")

    monkeypatch.setattr(v, "_backup", full)
    with pytest.raises(OSError):
        dbmod.connect(db)
    c = sqlite3.connect(db)
    assert c.execute("PRAGMA user_version").fetchone()[0] == dbmod.LATEST - 1
    c.close()


async def test_a_running_server_cannot_write_with_the_replaced_key(tmp_path):
    db = tmp_path / "a.db"
    server, cli = dbmod.connect(db), dbmod.connect(db)
    old, new = _vault(), _vault()
    store = MemoryStore(server, old)
    m = await store.create("synthetic one")
    v.rotate(cli, old, new)
    with pytest.raises(v.WrongKeyError):
        await store.create("synthetic two")
    with pytest.raises(v.WrongKeyError):
        await store.update(m.id, text="synthetic three")
    assert not server.in_transaction
    assert [i.text for i in await MemoryStore(cli, new).list_items()] == ["synthetic one"]


async def test_a_rotation_cannot_slip_into_an_edit(tmp_path, monkeypatch):
    db = tmp_path / "a.db"
    server, cli = dbmod.connect(db), dbmod.connect(db)
    cli.execute("PRAGMA busy_timeout=0")
    old, new = _vault(), _vault()
    store = MemoryStore(server, old)
    m = await store.create("synthetic one")
    from personal_assistant.memory import store as mod

    real, blocked = mod.now, []

    def rotate_now():  # between reading the row and writing it: without the lock the old text would be put back
        try:
            v.rotate(cli, old, new)
        except sqlite3.OperationalError:
            blocked.append(True)
        return real()

    monkeypatch.setattr(mod, "now", rotate_now)
    await store.update(m.id, pinned=True)
    monkeypatch.setattr(mod, "now", real)
    assert blocked == [True]
    v.rotate(cli, old, new)
    items = await MemoryStore(cli, new).list_items()
    assert [(i.text, i.pinned) for i in items] == [("synthetic one", True)]


def test_the_backup_plan_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor_system, "backup_dirs", lambda: [str(tmp_path)])
    text = "\n".join(doctor_system.backup_plan())
    assert "PA_VAULT_KEY_FILE" in text and "another device" in text
