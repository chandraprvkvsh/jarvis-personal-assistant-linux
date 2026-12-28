"""The vault with the REAL AES-256-GCM backend (the other vault tests use a stdlib double).

Skipped where the optional `cryptography` package is not installed.
"""

import os
import sqlite3
from pathlib import Path

import pytest

pytest.importorskip("cryptography")

from personal_assistant.data import db as dbmod  # noqa: E402
from personal_assistant.memory.store import MemoryStore  # noqa: E402
from personal_assistant.security import vault as v  # noqa: E402

pytestmark = pytest.mark.anyio

SECRET = "ZEBRAQUARTZ synthetic fixture sentence"


def real_vault(key: bytes | None = None) -> v.Vault:
    return v.Vault(key or os.urandom(32), v.AesGcmBackend())


def raw_enc(conn: sqlite3.Connection, i: int) -> bytes:
    return bytes(conn.execute("SELECT text_enc FROM memories WHERE id=?", (i,)).fetchone()[0])


def test_backend_round_trip_wrong_key_and_every_flipped_byte() -> None:
    b = v.AesGcmBackend()
    key, aad = os.urandom(32), b"memories:1"
    blob = b.encrypt(key, b"hello", aad)
    assert b"hello" not in blob and b.decrypt(key, blob, aad) == b"hello"
    assert b.encrypt(key, b"hello", aad) != blob  # fresh nonce each time
    with pytest.raises(ValueError):
        b.decrypt(os.urandom(32), blob, aad)
    with pytest.raises(ValueError):
        b.decrypt(key, blob, b"memories:2")  # bound to its row: cannot be moved to another
    for i in range(len(blob)):
        bad = bytearray(blob)
        bad[i] ^= 1
        with pytest.raises(ValueError):
            b.decrypt(key, bytes(bad), aad)
    for short in (b"", b"x" * 10, blob[:27]):
        with pytest.raises(ValueError):
            b.decrypt(key, short, aad)


async def test_memory_rows_are_really_ciphertext_and_search_still_works(tmp_path: Path) -> None:
    conn = dbmod.connect(tmp_path / "a.db")
    store = MemoryStore(conn, real_vault())
    m = await store.create(SECRET)
    assert SECRET.encode() not in raw_enc(conn, m.id)
    assert (
        conn.execute("SELECT text FROM memories WHERE id=?", (m.id,)).fetchone()["text"]
        == v.SEALED_PLACEHOLDER
    )
    assert [i.text for i in await store.search("zebraquartz fixture")] == [SECRET]
    on_disk = (tmp_path / "a.db").read_bytes()
    assert SECRET.encode() not in on_disk


async def test_wrong_key_cannot_read_and_does_not_corrupt(tmp_path: Path) -> None:
    conn = dbmod.connect(tmp_path / "a.db")
    m = await MemoryStore(conn, real_vault(b"\x01" * 32)).create(SECRET)
    other = MemoryStore(conn, real_vault(b"\x02" * 32))
    try:
        got = [i.text for i in await other.search("zebraquartz")]
    except Exception:  # failing closed with an error is acceptable
        got = []
    assert SECRET not in got
    assert [i.text for i in await MemoryStore(conn, real_vault(b"\x01" * 32)).search("zebraquartz")] == [
        SECRET
    ]
    assert raw_enc(conn, m.id)


async def test_tampered_ciphertext_is_not_returned_as_text(tmp_path: Path) -> None:
    conn = dbmod.connect(tmp_path / "a.db")
    key = os.urandom(32)
    m = await MemoryStore(conn, real_vault(key)).create(SECRET)
    blob = bytearray(raw_enc(conn, m.id))
    blob[-1] ^= 0xFF
    conn.execute("UPDATE memories SET text_enc=? WHERE id=?", (bytes(blob), m.id))
    conn.commit()
    try:
        got = [i.text for i in await MemoryStore(conn, real_vault(key)).search("zebraquartz")]
    except Exception:
        got = []
    assert SECRET not in got
