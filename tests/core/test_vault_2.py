"""D-B1: a key-check canary in the database. A wrong or missing key must be caught at start-up, by `pa vault
status` and before any sealed write. Synthetic data only."""

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from personal_assistant import paths
from personal_assistant.cli import main
from personal_assistant.data import db as dbmod
from personal_assistant.memory.store import MemoryStore
from personal_assistant.security import vault as v

from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio

SECRET = "ZEBRAQUARTZ synthetic fixture sentence"


def mkvault(key: bytes | None = None) -> v.Vault:
    return v.Vault(key or os.urandom(32), DoubleBackend())


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(v.ENV_BACKEND, "test-double-hmac")
    v.register_backend("test-double-hmac", DoubleBackend)
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    return tmp_path


def _seal_with(cli_env, monkeypatch, keyname="k1"):
    """A database sealed under key `keyname` (one memory), returns the key path."""
    import asyncio

    conn = dbmod.connect(paths.db_path())
    asyncio.run(MemoryStore(conn).create(SECRET))
    conn.close()
    k = cli_env / keyname
    assert main(["vault", "keygen", str(k)]) == 0
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k))
    assert main(["vault", "seal"]) == 0
    return k


# ---- the canary itself


async def test_seal_writes_a_canary_and_a_store_write_with_the_wrong_key_is_refused(tmp_path):
    conn = dbmod.connect(tmp_path / "a.db")
    good, bad = mkvault(), mkvault()
    await MemoryStore(conn, good).create(SECRET)
    assert conn.execute("SELECT count(*) FROM vault_canary").fetchone()[0] == 1
    before = conn.execute("SELECT count(*) FROM memories").fetchone()[0]
    with pytest.raises(v.WrongKeyError):
        await MemoryStore(conn, bad).create("written with the wrong key")
    with pytest.raises(v.WrongKeyError):
        await MemoryStore(conn, bad).update(1, text="edit with the wrong key")
    assert conn.execute("SELECT count(*) FROM memories").fetchone()[0] == before  # nothing was written
    assert [i.text for i in await MemoryStore(conn, good).list_items()] == [
        SECRET
    ]  # still readable with the right key


def test_seal_existing_and_rotate_refuse_a_wrong_key(tmp_path):
    conn = dbmod.connect(tmp_path / "a.db")
    good, bad = mkvault(), mkvault()
    v.seal_existing(conn, good)  # nothing to seal, but it binds the database to the key
    with pytest.raises(v.WrongKeyError):
        v.seal_existing(conn, bad)
    with pytest.raises(v.WrongKeyError):
        v.rotate(conn, bad, mkvault())


def test_startup_check_refuses_a_wrong_missing_or_absent_key(tmp_path, monkeypatch):
    monkeypatch.setenv(v.ENV_BACKEND, "test-double-hmac")
    v.register_backend("test-double-hmac", DoubleBackend)
    conn = dbmod.connect(tmp_path / "a.db")
    k1, k2 = tmp_path / "k1", tmp_path / "k2"
    v.generate_key_file(k1)
    v.generate_key_file(k2)
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    assert v.startup_check(conn) is None  # vault never used: unchanged behaviour
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k1))
    assert v.startup_check(conn) is not None  # first start binds the database to this key
    assert v.startup_check(conn) is not None
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k2))
    with pytest.raises(v.WrongKeyError, match="does not match"):
        v.startup_check(conn)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(tmp_path / "gone"))
    with pytest.raises(v.KeyFileError, match="does not exist"):
        v.startup_check(conn)
    monkeypatch.delenv(v.ENV_KEY_FILE)
    with pytest.raises(v.VaultLockedError, match=v.ENV_KEY_FILE):
        v.startup_check(conn)  # the database was sealed under a key; no key configured


def test_startup_check_adopts_a_database_sealed_before_the_canary_existed(tmp_path, monkeypatch):
    monkeypatch.setenv(v.ENV_BACKEND, "test-double-hmac")
    v.register_backend("test-double-hmac", DoubleBackend)
    conn = dbmod.connect(tmp_path / "a.db")
    key = tmp_path / "k"
    v.generate_key_file(key)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(key))
    vault = v.from_env()
    assert vault is not None
    conn.execute(
        "INSERT INTO memories(id,text,text_enc,kind,origin,created_utc,updated_utc) VALUES(1,'[sealed]',?,'fact','user',1,1)",
        (vault.seal("legacy", v.memory_aad(1)),),
    )
    assert conn.execute("SELECT count(*) FROM vault_canary").fetchone()[0] == 0
    assert v.startup_check(conn) is not None
    assert conn.execute("SELECT count(*) FROM vault_canary").fetchone()[0] == 1
    # and the same legacy database under a different key is refused, with no canary written
    conn.execute("DELETE FROM vault_canary")
    other = tmp_path / "k2"
    v.generate_key_file(other)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(other))
    with pytest.raises(v.WrongKeyError):
        v.startup_check(conn)
    assert conn.execute("SELECT count(*) FROM vault_canary").fetchone()[0] == 0


# ---- serve and pa: one clear line, no traceback


@pytest.fixture(autouse=True)
def _no_cuda_reexec(monkeypatch):
    """`serve` re-executes the process when NVIDIA wheel libs are installed; never let a test replace pytest itself."""
    monkeypatch.setattr("personal_assistant.cli.maybe_reexec_for_cuda", lambda *a, **k: False)


def test_serve_with_the_wrong_key_exits_with_one_line(cli_env, monkeypatch, capsys):
    _seal_with(cli_env, monkeypatch)
    wrong = cli_env / "wrong"
    v.generate_key_file(wrong)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(wrong))
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("the server must not start"))
    capsys.readouterr()
    rc = main(["serve"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "Traceback" not in err and len([ln for ln in err.splitlines() if ln.strip()]) == 1
    assert "does not match" in err


def test_serve_with_a_missing_key_file_exits_with_one_line(cli_env, monkeypatch, capsys):
    monkeypatch.setenv(v.ENV_KEY_FILE, str(cli_env / "no-such-key"))
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("the server must not start"))
    rc = main(["serve"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "Traceback" not in err and len([ln for ln in err.splitlines() if ln.strip()]) == 1
    assert "does not exist" in err


def test_serve_with_no_key_but_a_sealed_database_exits_with_one_line(cli_env, monkeypatch, capsys):
    _seal_with(cli_env, monkeypatch)
    monkeypatch.delenv(v.ENV_KEY_FILE)
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("the server must not start"))
    capsys.readouterr()
    rc = main(["serve"])
    err = capsys.readouterr().err
    assert rc != 0 and "Traceback" not in err and v.ENV_KEY_FILE in err


def test_pa_commands_that_write_sealed_data_refuse_a_wrong_key(cli_env, monkeypatch, capsys):
    _seal_with(cli_env, monkeypatch)
    wrong = cli_env / "wrong"
    v.generate_key_file(wrong)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(wrong))
    capsys.readouterr()
    assert main(["vault", "seal"]) == 1
    assert "does not match" in capsys.readouterr().err
    third = cli_env / "third"
    v.generate_key_file(third)
    assert main(["vault", "rotate", "--new-key-file", str(third)]) == 1
    assert "does not match" in capsys.readouterr().err


def test_status_reports_the_true_state(cli_env, monkeypatch, capsys):
    k1 = _seal_with(cli_env, monkeypatch)
    capsys.readouterr()
    assert main(["vault", "status"]) == 0
    assert "key check: ok" in capsys.readouterr().out
    wrong = cli_env / "wrong"
    v.generate_key_file(wrong)
    monkeypatch.setenv(v.ENV_KEY_FILE, str(wrong))
    assert main(["vault", "status"]) == 1
    out = capsys.readouterr().out
    assert "key check: FAILED" in out and "does not match" in out
    # a row sealed under another key inside a database whose canary matches: reported, not "ok"
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k1))
    conn = dbmod.connect(paths.db_path())
    stranger = mkvault()
    conn.execute(
        "INSERT INTO memories(id,text,text_enc,kind,origin,created_utc,updated_utc) VALUES(99,'[sealed]',?,'fact','user',1,1)",
        (stranger.seal("x", v.memory_aad(99)),),
    )
    conn.close()
    assert main(["vault", "status"]) == 1
    out = capsys.readouterr().out
    assert "key check: FAILED" in out and "different key" in out and "1" in out


async def test_list_memories_never_500s_on_a_row_it_cannot_decrypt(tmp_path):
    from fastapi.testclient import TestClient

    from personal_assistant.app import create_app

    from .helpers import make_runtime

    rt = make_runtime(tmp_path, None)
    good = mkvault()
    rt.assistant.memory.vault = good
    await rt.assistant.memory.create(SECRET)
    stranger = mkvault()
    rt.conn.execute(
        "INSERT INTO memories(id,text,text_enc,kind,origin,created_utc,updated_utc) VALUES(77,'[sealed]',?,'fact','user',1,1)",
        (stranger.seal("secret from another key", v.memory_aad(77)),),
    )
    app = create_app(runtime=rt, auth=False)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        r = c.get("/api/v1/memories")
        assert r.status_code == 200, r.text
        texts = {m["id"]: m["text"] for m in r.json()}
        assert texts[77] == v.UNAVAILABLE_TEXT == "sealed (key unavailable)"
        assert SECRET in texts.values()
        assert "another key" not in r.text


# ---- interruption: kill -9 during rotation never corrupts the canary

_CHILD = textwrap.dedent(
    """
    import os, signal, sys
    sys.path.insert(0, sys.argv[4])
    from personal_assistant.data import db as dbmod
    from personal_assistant.security import vault as v
    from tests.core.vault_double import DoubleBackend

    class Killer(DoubleBackend):
        def encrypt(self, key, plaintext, aad):
            if self.encrypted >= int(sys.argv[3]):
                os.kill(os.getpid(), signal.SIGKILL)
            return super().encrypt(key, plaintext, aad)

    conn = dbmod.connect(sys.argv[1])
    old = v.Vault(bytes.fromhex(sys.argv[2][:64]), DoubleBackend())
    new = v.Vault(bytes.fromhex(sys.argv[2][64:]), Killer())
    v.rotate(conn, old, new, backup_to=None)
    """
)


@pytest.mark.parametrize(
    "kill_at", [0, 1, 3, 5, 6]
)  # 5 rows: kills inside the rows, at the canary, and just before commit
async def test_kill_9_mid_rotate_leaves_one_valid_key_and_a_valid_canary(tmp_path, kill_at):
    db = tmp_path / "a.db"
    conn = dbmod.connect(db)
    old_key, new_key = os.urandom(32), os.urandom(32)
    old = v.Vault(old_key, DoubleBackend())
    store = MemoryStore(conn, old)
    for i in range(5):
        await store.create(f"synthetic item {i}")
    conn.close()
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": f"{root}/src:{root}"}
    p = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "-c",
            _CHILD,
            str(db),
            (old_key + new_key).hex(),
            str(kill_at),
            root,
        ],
        env=env,
        capture_output=True,
        timeout=120,
    )
    assert p.returncode in (-signal.SIGKILL, 0), p.stderr.decode()[-400:]
    conn = dbmod.connect(db)
    new = v.Vault(new_key, DoubleBackend())
    ok_old, ok_new = (_canary_ok(conn, k) for k in (old, new))
    assert ok_old != ok_new, "exactly one key must open the canary"
    winner = old if ok_old else new
    assert sorted(i.text for i in await MemoryStore(conn, winner).list_items()) == [
        f"synthetic item {i}" for i in range(5)
    ]  # canary and rows agree
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    if kill_at < 6:
        assert ok_old  # an interrupted rotation rolled back completely


def _canary_ok(conn, vault) -> bool:
    try:
        v.verify_key(conn, vault, adopt=False)
        return True
    except v.VaultError:
        return False


def test_canary_never_holds_the_key_or_a_secret(tmp_path):
    conn = dbmod.connect(tmp_path / "a.db")
    key = os.urandom(32)
    v.seal_existing(conn, v.Vault(key, DoubleBackend()))
    blob = bytes(conn.execute("SELECT blob FROM vault_canary").fetchone()[0])
    assert key not in blob and key.hex().encode() not in blob
    assert json.dumps(v.status(conn, {})).find(key.hex()) == -1
