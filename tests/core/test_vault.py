import os
import sqlite3
import stat
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from personal_assistant.cli import main
from personal_assistant.data import db as dbmod
from personal_assistant.memory.store import MemoryStore
from personal_assistant.security import vault as v

from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio

SECRET = "ZEBRAQUARTZ synthetic fixture sentence"


def mkvault(key: bytes | None = None, backend: DoubleBackend | None = None) -> v.Vault:
    return v.Vault(key or os.urandom(32), backend or DoubleBackend())


def mkdb(tmp_path: Path) -> sqlite3.Connection:
    return dbmod.connect(tmp_path / "a.db")


def raw_text_enc(conn: sqlite3.Connection, i: int) -> bytes:
    return bytes(conn.execute("SELECT text_enc FROM memories WHERE id=?", (i,)).fetchone()[0])


# ---- default behaviour: no key configured


async def test_no_key_is_exactly_as_before(tmp_path, monkeypatch):
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    conn = mkdb(tmp_path)
    store = MemoryStore(conn)
    assert store.vault is None
    m = await store.create(SECRET)
    row = conn.execute("SELECT text,text_enc,category FROM memories WHERE id=?", (m.id,)).fetchone()
    assert (row["text"], row["text_enc"], row["category"]) == (SECRET, None, "general")
    assert [i.text for i in await store.search("zebraquartz")] == [SECRET]


# ---- round trips


async def test_round_trip_create_update_search(tmp_path):
    conn = mkdb(tmp_path)
    store = MemoryStore(conn, mkvault())
    m = await store.create(SECRET)
    assert m.text == SECRET
    row = conn.execute("SELECT text FROM memories WHERE id=?", (m.id,)).fetchone()
    assert row["text"] == v.SEALED_PLACEHOLDER
    assert SECRET.encode() not in raw_text_enc(conn, m.id)
    assert [i.text for i in await store.search("zebraquartz fixture")] == [SECRET]
    assert await store.search("nomatchwords") == []
    u = await store.update(m.id, text="Second synthetic sentence")
    assert u.text == "Second synthetic sentence"
    assert [i.text for i in await store.list_items()] == ["Second synthetic sentence"]
    # same update without a text change keeps the sealed text
    assert (await store.update(m.id, pinned=True)).text == "Second synthetic sentence"
    assert [i.text for i in store.pinned_shared()] == ["Second synthetic sentence"]


async def test_plaintext_is_not_on_disk_or_in_the_fts_index(tmp_path):
    conn = mkdb(tmp_path)
    store = MemoryStore(conn, mkvault())
    await store.create(SECRET)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert b"ZEBRAQUARTZ" not in (tmp_path / "a.db").read_bytes()
    assert (
        conn.execute("SELECT count(*) FROM memories_fts WHERE memories_fts MATCH 'zebraquartz'").fetchone()[0]
        == 0
    )


async def test_aad_binds_ciphertext_to_its_row(tmp_path):
    conn = mkdb(tmp_path)
    store = MemoryStore(conn, mkvault())
    a, b = await store.create("alpha synthetic"), await store.create("bravo synthetic")
    conn.execute("UPDATE memories SET text_enc=? WHERE id=?", (raw_text_enc(conn, a.id), b.id))
    with pytest.raises(v.CorruptCiphertextError):
        await store.list_items()


# ---- failure modes


async def test_wrong_key_fails_closed_with_a_plain_error(tmp_path):
    conn = mkdb(tmp_path)
    await MemoryStore(conn, mkvault()).create(SECRET)
    other = MemoryStore(conn, mkvault())
    with pytest.raises(v.WrongKeyError) as e:
        await other.list_items()
    assert "does not match" in str(e.value) and "ZEBRA" not in str(e.value)
    with pytest.raises(v.WrongKeyError):
        await other.search("quartz")


async def test_sealed_rows_without_any_key_fail_closed(tmp_path, monkeypatch):
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    conn = mkdb(tmp_path)
    m = await MemoryStore(conn, mkvault()).create(SECRET)
    plain = MemoryStore(conn)
    with pytest.raises(v.VaultLockedError):
        await plain.list_items()
    with pytest.raises(v.VaultLockedError):
        await plain.update(m.id, text="overwrite attempt")  # must not write plaintext over a sealed row


@pytest.mark.parametrize("how", ["flip_tag", "flip_body", "truncate", "bad_magic", "empty"])
async def test_corrupted_ciphertext_is_detected(tmp_path, how):
    conn = mkdb(tmp_path)
    vault = mkvault()
    store = MemoryStore(conn, vault)
    m = await store.create(SECRET)
    blob = bytearray(raw_text_enc(conn, m.id))
    if how == "flip_tag":
        blob[-1] ^= 1
    elif how == "flip_body":
        blob[8 + 12] ^= 1
    elif how == "truncate":
        blob = blob[:-5]
    elif how == "bad_magic":
        blob[0] ^= 1
    else:
        blob = bytearray()
    conn.execute("UPDATE memories SET text_enc=? WHERE id=?", (bytes(blob), m.id))
    with pytest.raises(v.CorruptCiphertextError):
        await store.list_items()


# ---- rotation


async def test_rotation_reencrypts_and_old_key_stops_working(tmp_path):
    conn = mkdb(tmp_path)
    old, new = mkvault(), mkvault()
    store = MemoryStore(conn, old)
    for i in range(5):
        await store.create(f"synthetic item {i}")
    n = v.rotate(conn, old, new, backup_to=tmp_path / "bak.db")
    assert n == 5
    assert sorted(i.text for i in await MemoryStore(conn, new).list_items()) == [
        f"synthetic item {i}" for i in range(5)
    ]
    with pytest.raises(v.WrongKeyError):
        await MemoryStore(conn, old).list_items()
    assert stat.S_IMODE((tmp_path / "bak.db").stat().st_mode) == 0o600


async def test_rotation_interrupted_midway_loses_nothing(tmp_path):
    conn = mkdb(tmp_path)
    old = mkvault()
    store = MemoryStore(conn, old)
    for i in range(6):
        await store.create(f"synthetic item {i}")
    before = {r["id"]: bytes(r["text_enc"]) for r in conn.execute("SELECT id,text_enc FROM memories")}
    crashing = mkvault(backend=DoubleBackend(fail_after=3))  # dies after re-encrypting 3 of 6
    with pytest.raises(RuntimeError, match="simulated crash"):
        v.rotate(conn, old, crashing, backup_to=tmp_path / "bak.db")
    after = {r["id"]: bytes(r["text_enc"]) for r in conn.execute("SELECT id,text_enc FROM memories")}
    assert after == before  # rolled back: not a single row changed
    assert sorted(i.text for i in await store.list_items()) == [f"synthetic item {i}" for i in range(6)]
    # the pre-rotation backup is itself a readable copy
    bak = sqlite3.connect(tmp_path / "bak.db")
    bak.row_factory = sqlite3.Row
    assert bak.execute("SELECT count(*) FROM memories WHERE text_enc IS NOT NULL").fetchone()[0] == 6
    assert not conn.in_transaction


async def test_seal_existing_converts_plaintext(tmp_path, monkeypatch):
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    conn = mkdb(tmp_path)
    plain = MemoryStore(conn)
    for i in range(3):
        await plain.create(f"{SECRET} {i}")
    vault = mkvault()
    assert v.seal_existing(conn, vault, backup_to=tmp_path / "bak.db") == 3
    assert v.seal_existing(conn, vault) == 0
    assert b"ZEBRAQUARTZ" not in (tmp_path / "a.db").read_bytes()
    assert len(await MemoryStore(conn, vault).list_items()) == 3


# ---- key file


def test_mode_acceptable_matches_spec():
    assert v.mode_acceptable(0o600) and v.mode_acceptable(0o400) and v.mode_acceptable(0o100600)
    for bad in (0o644, 0o640, 0o660, 0o604, 0o700, 0o000, 0o4600, 0o666, 0o777):
        assert not v.mode_acceptable(bad)


@given(st.integers(min_value=0, max_value=0o7777))
def test_mode_acceptable_property(mode):
    assert v.mode_acceptable(mode) == (mode in (0o600, 0o400))


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=0, max_value=0o7777))
def test_check_key_file_follows_the_mode_rule_on_real_files(mode):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "k"
        p.write_text("ab" * 32)
        os.chmod(p, mode)
        # chmod strips setuid/setgid/sticky from some filesystems; compare to what the file really got
        actual = stat.S_IMODE(p.lstat().st_mode)
        if v.mode_acceptable(actual):
            assert v.check_key_file(p) == p
        else:
            with pytest.raises(v.KeyFileError, match="mode"):
                v.check_key_file(p)


def test_key_file_rejects_symlink_missing_directory_and_bad_content(tmp_path):
    real = tmp_path / "real"
    real.write_text("ab" * 32)
    real.chmod(0o600)
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(v.KeyFileError, match="symlink"):
        v.load_key(link)
    with pytest.raises(v.KeyFileError, match="does not exist"):
        v.load_key(tmp_path / "nope")
    with pytest.raises(v.KeyFileError, match="not a regular file"):
        v.load_key(tmp_path)
    for body in ("", "zz" * 32, "ab" * 31, "ab" * 33):
        bad = tmp_path / "bad"
        bad.write_text(body)
        bad.chmod(0o600)
        with pytest.raises(v.KeyFileError, match="64 hex"):
            v.load_key(bad)
        bad.unlink()
    assert v.load_key(real) == bytes.fromhex("ab" * 32)


def test_errors_and_repr_never_contain_the_key(tmp_path):
    key = os.urandom(32)
    p = tmp_path / "k"
    p.write_text(key.hex())
    p.chmod(0o644)
    with pytest.raises(v.KeyFileError) as e:
        v.load_key(p)
    assert key.hex() not in str(e.value)
    assert key.hex() not in repr(v.Vault(key, DoubleBackend()))


def test_generate_key_file_is_0600_and_never_overwrites(tmp_path):
    p = v.generate_key_file(tmp_path / "sub" / "k")
    assert stat.S_IMODE(p.stat().st_mode) == 0o600 and len(v.load_key(p)) == 32
    with pytest.raises(FileExistsError):
        v.generate_key_file(p)


def test_from_env(tmp_path):
    assert v.from_env({}) is None
    key = v.generate_key_file(tmp_path / "k")
    v.register_backend("test-double-hmac", DoubleBackend)
    vault = v.from_env({v.ENV_KEY_FILE: str(key), v.ENV_BACKEND: "test-double-hmac"})
    assert vault is not None and vault.backend.name == "test-double-hmac"
    with pytest.raises(v.VaultError, match="unknown vault backend"):
        v.from_env({v.ENV_KEY_FILE: str(key), v.ENV_BACKEND: "rot13"})
    key.chmod(0o644)
    with pytest.raises(v.KeyFileError):
        v.from_env({v.ENV_KEY_FILE: str(key), v.ENV_BACKEND: "test-double-hmac"})


def test_default_backend_reports_missing_library_plainly():
    try:
        import cryptography  # type: ignore[import-not-found,unused-ignore]  # noqa: F401
    except ImportError:
        with pytest.raises(v.VaultError, match="cryptography"):
            v.AesGcmBackend()
    else:
        pytest.skip("cryptography is installed; the AES-GCM path is exercised elsewhere")


# ---- CLI (temp HOME; synthetic data)


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(v.ENV_BACKEND, "test-double-hmac")
    v.register_backend("test-double-hmac", DoubleBackend)
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)
    return tmp_path


async def test_cli_status_seal_rotate_flow(cli_env, monkeypatch, capsys):
    from personal_assistant import paths

    assert main(["vault", "status"]) == 0
    out = capsys.readouterr().out
    assert "vault: disabled" in out and "sealed items: 0" in out

    conn = dbmod.connect(paths.db_path())
    await MemoryStore(conn).create(SECRET)
    conn.close()
    k1, k2 = cli_env / "k1", cli_env / "k2"
    assert main(["vault", "keygen", str(k1)]) == 0
    assert main(["vault", "keygen", str(k1)]) == 1  # no overwrite
    assert main(["vault", "keygen", str(k2)]) == 0
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k1))
    capsys.readouterr()
    assert main(["vault", "seal"]) == 0
    assert main(["vault", "status"]) == 0
    out = capsys.readouterr().out
    assert (
        "vault: enabled" in out
        and "sealed items: 1" in out
        and "plaintext items: 0" in out
        and "key check: ok" in out
    )
    assert "ZEBRA" not in out and k1.read_text().strip() not in out
    assert main(["vault", "rotate", "--new-key-file", str(k2)]) == 0
    assert list((paths.db_path().parent / "vault-backups").glob("assistant.db.vault-backup-*"))
    assert main(["vault", "status"]) == 1  # still pointing at the old key: fails closed
    assert "FAILED" in capsys.readouterr().out
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k2))
    assert main(["vault", "status"]) == 0
    assert main(["vault", "rotate", "--new-key-file", str(k2)]) == 1  # same file as current


def test_cli_rotate_needs_the_current_key_and_a_private_new_key(cli_env, monkeypatch, capsys):
    k = cli_env / "k"
    v.generate_key_file(k)
    assert main(["vault", "rotate", "--new-key-file", str(k)]) == 1
    assert "CURRENT key" in capsys.readouterr().err
    monkeypatch.setenv(v.ENV_KEY_FILE, str(k))
    loose = cli_env / "loose"
    loose.write_text("cd" * 32)
    loose.chmod(0o644)
    assert main(["vault", "rotate", "--new-key-file", str(loose)]) == 1
    assert "0600" in capsys.readouterr().err
