"""Vault backups: modes are audited and tightened, a purge overwrites everything and never deletes the only usable copy.
Synthetic data only."""

import json
import logging
import logging.config
import os
import stat
from pathlib import Path
from uuid import uuid4

import pytest

from personal_assistant import paths
from personal_assistant.cli import main
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.data import db as dbmod
from personal_assistant.memory.store import MemoryStore
from personal_assistant.security import fsperms, logredact
from personal_assistant.security import vault as v

from .helpers import make_runtime
from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio

SECRET = "ZEBRAQUARTZ synthetic fixture sentence"


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    for var, sub in (("DATA", "data"), ("CONFIG", "cfg"), ("STATE", "state"), ("CACHE", "cache")):
        monkeypatch.setenv(f"XDG_{var}_HOME", str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(v.ENV_BACKEND, "test-double-hmac")
    v.register_backend("test-double-hmac", DoubleBackend)
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    return tmp_path


async def sealed(root: Path, monkeypatch) -> Path:
    """A database with one memory, sealed under root/k. Returns the pre-seal backup."""
    conn = dbmod.connect(paths.db_path())
    await MemoryStore(conn).create(SECRET)
    conn.close()
    v.generate_key_file(root / "k")
    monkeypatch.setenv(v.ENV_KEY_FILE, str(root / "k"))
    assert main(["vault", "seal"]) == 0
    return next(v.backup_dir(paths.db_path()).iterdir())


def mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


async def test_loose_backups_are_audited_and_tightened(cli_env, monkeypatch):
    backup = await sealed(cli_env, monkeypatch)
    legacy = paths.db_path().with_name(paths.db_path().name + ".vault-backup-1")
    legacy.write_bytes(b"x")
    backup.parent.chmod(0o755)
    backup.chmod(0o644)
    legacy.chmod(0o644)
    problems = "\n".join(fsperms.audit())
    for p in (backup.parent, backup, legacy):
        assert f"{p} is 0" in problems
    fsperms.tighten_all()
    assert (mode(backup.parent), mode(backup), mode(legacy)) == (0o700, 0o600, 0o600)


async def test_a_backup_tightens_a_loose_existing_folder(cli_env, monkeypatch):
    folder = v.backup_dir(paths.db_path())
    folder.mkdir(parents=True)
    folder.chmod(0o755)
    await sealed(cli_env, monkeypatch)
    assert mode(folder) == 0o700


def test_a_backup_elsewhere_leaves_that_folder_alone(tmp_path):
    folder = tmp_path / "mine"
    folder.mkdir()
    folder.chmod(0o755)
    v._backup(dbmod.connect(tmp_path / "a.db"), folder / "copy")
    assert mode(folder) == 0o755 and mode(folder / "copy") == 0o600


def test_secure_remove_overwrites_every_byte_when_writes_are_short(tmp_path, monkeypatch):
    f = tmp_path / "f"
    f.write_bytes(b"A" * 5000)
    real_write, real_unlink, seen = os.write, os.unlink, []
    monkeypatch.setattr(v.os, "urandom", lambda n: b"z" * n)
    monkeypatch.setattr(v.os, "write", lambda fd, data: real_write(fd, data[:700]))

    def spy(path, *a, **k):
        if Path(path) == f:
            seen.append(f.read_bytes())
        real_unlink(path, *a, **k)

    monkeypatch.setattr(v.os, "unlink", spy)
    assert v.secure_remove(f) is True
    assert seen == [b"z" * 5000] and not f.exists()


async def test_purge_after_rotation_waits_for_the_new_key(cli_env, monkeypatch, capsys):
    backup = await sealed(cli_env, monkeypatch)
    v.generate_key_file(cli_env / "k2")
    assert main(["vault", "rotate", "--new-key-file", str(cli_env / "k2")]) == 0
    assert main(["vault", "purge-backups", "--yes"]) == 1  # the environment still names the old key
    assert backup.exists() and "--force" in capsys.readouterr().err
    monkeypatch.setenv(v.ENV_KEY_FILE, str(cli_env / "k2"))
    assert main(["vault", "purge-backups", "--yes"]) == 0
    assert not v.find_backups(paths.db_path())


@pytest.mark.parametrize("broken", ["no key", "no database", "damaged row"])
async def test_purge_keeps_what_may_be_the_only_copy_unless_forced(cli_env, monkeypatch, capsys, broken):
    backup = await sealed(cli_env, monkeypatch)
    db = paths.db_path()
    if broken == "no key":
        monkeypatch.delenv(v.ENV_KEY_FILE)
    elif broken == "no database":
        db.rename(db.with_name("moved"))
    else:
        conn = dbmod.connect(db)
        conn.execute("UPDATE memories SET text_enc=substr(text_enc,1,length(text_enc)-1)")
        conn.close()
    assert main(["vault", "purge-backups", "--yes"]) == 1
    assert backup.exists() and SECRET not in capsys.readouterr().err
    assert main(["vault", "purge-backups", "--yes", "--force"]) == 0
    assert not backup.exists()


def test_purge_without_a_vault_still_works(cli_env):
    dbmod.connect(paths.db_path()).close()
    old = paths.db_path().with_name(paths.db_path().name + ".vault-backup-1")
    old.write_bytes(b"x")
    assert main(["vault", "purge-backups", "--yes"]) == 0
    assert not old.exists()


def test_websocket_handshake_lines_are_redacted_too(capsys):
    names = ("uvicorn", "uvicorn.error", "uvicorn.access")
    saved = {n: (lg.handlers[:], lg.level, lg.propagate) for n in names for lg in [logging.getLogger(n)]}
    try:
        logging.config.dictConfig(logredact.uvicorn_log_config())
        logging.getLogger("uvicorn.error").info(
            '%s - "WebSocket %s" [accepted]', "127.0.0.1:5", "/ws/chat?t=SECRETTOKEN123"
        )
        got = capsys.readouterr()
        assert "t=REDACTED" in got.out + got.err and "SECRETTOKEN123" not in got.out + got.err
    finally:
        for n, (h, level, prop) in saved.items():
            lg = logging.getLogger(n)
            lg.handlers[:], lg.level, lg.propagate = h, level, prop


# ---- sealed action arguments and an emptied database (review of #158)


def add_action(conn, vault, aid="a1", text=SECRET):
    enc = vault.seal(
        json.dumps({"args": {"text": text}, "preview": "p"}), f"pa-vault:actions.args:{aid}".encode()
    )
    conn.execute(
        "INSERT INTO actions(id,turn_id,conversation_id,tool,args_json,preview,tier,status,idempotency_key,created_utc,"
        "args_enc) VALUES(?,?,NULL,'memory.remember','{}','p','low','proposed',?,1,?)",
        (aid, str(uuid4()), aid, enc),
    )


def stored_args(conn, vault, aid="a1"):
    blob = conn.execute("SELECT args_enc FROM actions WHERE id=?", (aid,)).fetchone()[0]
    return json.loads(vault.open(blob, f"pa-vault:actions.args:{aid}".encode()))["args"]


async def test_a_waiting_remember_card_is_readable_with_the_new_key(tmp_path):
    rt = make_runtime(tmp_path, None)
    old, new = (v.Vault(os.urandom(32), DoubleBackend()) for _ in range(2))
    rt.assistant.memory.vault = old
    args = {"text": SECRET}
    rec = rt.store.create(uuid4(), None, "memory.remember", args, "p", RiskTier.LOW, "proposed")
    v.rotate(rt.conn, old, new)
    assert rt.store.get(rec.id).args == {
        "withheld": True,
        "chars": len(SECRET),
    }  # the old key no longer opens it
    rt.assistant.memory.vault = new
    assert rt.store.get(rec.id).args == args


def test_an_interrupted_rotation_keeps_the_arguments_under_the_old_key(tmp_path):
    conn = dbmod.connect(tmp_path / "a.db")
    old = v.Vault(os.urandom(32), DoubleBackend())
    for i in range(3):
        add_action(conn, old, f"a{i}")
    with pytest.raises(RuntimeError, match="simulated crash"):
        v.rotate(conn, old, v.Vault(os.urandom(32), DoubleBackend(fail_after=2)))
    assert all(stored_args(conn, old, f"a{i}") == {"text": SECRET} for i in range(3))


def test_arguments_from_an_earlier_rotation_are_kept_and_counted(tmp_path):
    conn = dbmod.connect(tmp_path / "a.db")
    older, old, new = (v.Vault(os.urandom(32), DoubleBackend()) for _ in range(3))
    v.verify_key(conn, old)
    add_action(conn, older, "stale")
    add_action(conn, old, "fresh")
    v.rotate(conn, old, new)
    assert v.foreign_args(conn, new) == 1
    assert stored_args(conn, older, "stale") == stored_args(conn, new, "fresh") == {"text": SECRET}


@pytest.mark.parametrize("broken", ["another key", "damaged"])
async def test_purge_checks_the_sealed_arguments(cli_env, monkeypatch, capsys, broken):
    backup = await sealed(cli_env, monkeypatch)
    conn = dbmod.connect(paths.db_path())
    current = v.from_env()
    add_action(conn, v.Vault(os.urandom(32), DoubleBackend()) if broken == "another key" else current)
    if broken == "damaged":
        conn.execute("UPDATE actions SET args_enc=substr(args_enc,1,length(args_enc)-1)")
    conn.close()
    assert main(["vault", "purge-backups", "--yes"]) == 1
    assert backup.exists() and SECRET not in capsys.readouterr().err
    conn = dbmod.connect(paths.db_path())
    conn.execute("DELETE FROM actions")
    add_action(conn, current)
    conn.close()
    assert main(["vault", "purge-backups", "--yes"]) == 0


async def test_purge_refuses_when_the_live_database_was_recreated_empty(cli_env, monkeypatch, capsys):
    backup = await sealed(cli_env, monkeypatch)
    db = paths.db_path()
    for f in db.parent.glob(db.name + "*"):
        if f.is_file():
            f.unlink()
    dbmod.connect(db).close()
    assert main(["vault", "purge-backups", "--yes"]) == 1
    assert backup.exists() and "no memories" in capsys.readouterr().err
    assert main(["vault", "purge-backups", "--yes", "--force"]) == 0
    assert not backup.exists()
