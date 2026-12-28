"""`llm_host._hash_key` reads a key file beside the database: a FIFO, a link, a directory or someone else's readable file
in its place must fail closed at once, never hang the console and never be used as the key."""

from __future__ import annotations

import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest

from personal_assistant import llm_host, paths


@pytest.fixture
def keydir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "db"
    d.mkdir(mode=0o700)
    monkeypatch.setattr(paths, "db_path", lambda: d / "assistant.db")
    return d


def _bounded(fn: Any, limit: float = 3.0) -> tuple[bool, Any]:
    """Run fn in a daemon thread: (finished in time, result or exception)."""
    box: list[Any] = []

    def go() -> None:
        try:
            box.append(fn())
        except BaseException as e:  # noqa: BLE001
            box.append(e)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(limit)
    return (not t.is_alive(), box[0] if box else None)


def test_fifo_at_key_path_fails_closed_without_hanging(keydir: Path) -> None:
    os.mkfifo(keydir / llm_host.HASH_KEY_NAME, 0o600)
    done, got = _bounded(llm_host._hash_key)
    assert done, "a FIFO at the key path hung the reader"
    assert isinstance(got, RuntimeError) and "regular file" in str(got)


def test_link_at_key_path_is_refused(keydir: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.write_bytes(b"k" * 32)
    os.chmod(target, 0o600)
    os.symlink(target, keydir / llm_host.HASH_KEY_NAME)
    with pytest.raises(RuntimeError, match="link"):
        llm_host._hash_key()


def test_directory_at_key_path_is_refused(keydir: Path) -> None:
    (keydir / llm_host.HASH_KEY_NAME).mkdir()
    with pytest.raises(RuntimeError, match="regular file"):
        llm_host._hash_key()


def test_readable_by_others_is_refused(keydir: Path) -> None:
    p = keydir / llm_host.HASH_KEY_NAME
    p.write_bytes(b"k" * 32)
    os.chmod(p, 0o644)
    with pytest.raises(RuntimeError, match="private"):
        llm_host._hash_key()


def test_normal_key_is_made_private_and_reused(keydir: Path) -> None:
    k1 = llm_host._hash_key()
    p = keydir / llm_host.HASH_KEY_NAME
    assert len(k1) == 32 and stat.S_IMODE(p.stat().st_mode) == 0o600
    assert llm_host._hash_key() == k1


def test_short_key_is_damaged(keydir: Path) -> None:
    p = keydir / llm_host.HASH_KEY_NAME
    p.write_bytes(b"short")
    os.chmod(p, 0o600)
    k = llm_host._hash_key()  # review L4: repaired under a lock, never "damaged" for good
    assert len(k) == 32 and p.read_bytes() == k and stat.S_IMODE(p.stat().st_mode) == 0o600
    assert llm_host._hash_key() == k


def test_crash_left_an_empty_file_is_repaired(keydir: Path) -> None:
    p = keydir / llm_host.HASH_KEY_NAME
    fd = os.open(
        p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )  # what a crash right after O_CREAT left behind
    os.close(fd)
    k = llm_host._hash_key()
    assert len(k) == 32 and p.read_bytes() == k
    assert llm_host._hash_key() == k


def _race(n: int = 8) -> list[Any]:
    barrier = threading.Barrier(n)
    out: list[Any] = [None] * n

    def go(i: int) -> None:
        barrier.wait()
        try:
            out[i] = llm_host._hash_key()
        except BaseException as e:  # noqa: BLE001
            out[i] = e

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    return out


@pytest.mark.parametrize("round_", range(5))
def test_eight_threads_racing_to_create_agree(keydir: Path, round_: int) -> None:
    got = _race()
    assert all(isinstance(k, bytes) and len(k) == 32 for k in got), got
    assert len(set(got)) == 1
    p = keydir / llm_host.HASH_KEY_NAME
    assert p.read_bytes() == got[0] and stat.S_IMODE(p.stat().st_mode) == 0o600
    assert not [x for x in keydir.iterdir() if x.name.endswith(".tmp")]  # no temp file left behind


@pytest.mark.parametrize("round_", range(3))
def test_eight_threads_racing_to_repair_an_empty_file_agree(keydir: Path, round_: int) -> None:
    p = keydir / llm_host.HASH_KEY_NAME
    p.write_bytes(b"")
    os.chmod(p, 0o600)
    got = _race()
    assert all(isinstance(k, bytes) and len(k) == 32 for k in got), got
    assert len(set(got)) == 1 and p.read_bytes() == got[0]


def test_no_hard_links_falls_back_to_replace(keydir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_link(*_a: Any, **_k: Any) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_link)
    k = llm_host._hash_key()
    assert len(k) == 32 and (keydir / llm_host.HASH_KEY_NAME).read_bytes() == k
