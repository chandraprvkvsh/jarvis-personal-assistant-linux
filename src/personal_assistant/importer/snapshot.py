"""Copy a live app's SQLite database without SQLite ever touching the live file.

1. The main file and its -wal are read byte for byte (O_RDONLY | O_NOFOLLOW, no locks) into a private folder. The -shm
   is not needed: SQLite rebuilds the WAL index from the WAL itself. The source's size, mtime and inode are compared
   before and after; if a checkpoint ran during the copy it is retried, then refused ("stop the app and retry").
   A WAL tail that was being appended is harmless: SQLite only replays frames up to the last valid commit (checksums
   and salts), so uncommitted or half-written frames are ignored.
2. The raw copy is opened (it is ours) and copied with the online backup API into the snapshot, which is made a plain
   rollback-journal file and integrity-checked. The raw copy is deleted.
   Damaged pages refuse the whole database; one row that breaks a CHECK/NOT NULL rule does not.
3. The snapshot is read with `file:...?mode=ro&immutable=1`.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import stat
import time
from pathlib import Path
from urllib.parse import quote

_CHUNK = 1 << 20
_TRIES = 4
_ROW_LEVEL = ("CHECK constraint failed in ", "NULL value in ")


class SnapshotError(Exception):
    """The source could not be copied safely; nothing was imported from it. The message holds no content."""


def _sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def _copy_raw(src: Path, dst: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NOATIME", 0)
    try:
        fd = os.open(src, flags)
    except PermissionError:  # O_NOATIME needs ownership; retry without it
        fd = os.open(src, flags & ~getattr(os, "O_NOATIME", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SnapshotError(f"{src.name} is not a regular file")
        out = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            while chunk := os.read(fd, _CHUNK):
                os.write(out, chunk)
        finally:
            os.close(out)
    finally:
        os.close(fd)


def take(src_db: Path, workdir: Path) -> Path:
    """A verified, self-contained snapshot of `src_db` inside `workdir` (created 0700). Never writes near `src_db`."""
    try:
        st = os.lstat(src_db)
    except FileNotFoundError:
        raise SnapshotError(f"{src_db.name} not found") from None
    if stat.S_ISLNK(st.st_mode):
        raise SnapshotError(f"{src_db.name} is a symlink; not followed")
    if not stat.S_ISREG(st.st_mode):
        raise SnapshotError(f"{src_db.name} is not a regular file")
    wal_src = src_db.with_name(src_db.name + "-wal")
    journal = src_db.with_name(src_db.name + "-journal")
    try:
        hot = os.lstat(journal).st_size > 0
    except FileNotFoundError:
        hot = False
    if hot:  # a rollback-journal app in the middle of a write: the main file may hold half a transaction
        raise SnapshotError(
            f"{src_db.name} is in the middle of a write (rollback journal present); run again shortly"
        )
    if os.path.islink(wal_src):
        raise SnapshotError(f"{wal_src.name} is a symlink; not followed")
    workdir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(workdir, 0o700)
    raw = workdir / "raw.db"
    for attempt in range(_TRIES):
        for leftover in (raw, raw.with_name("raw.db-wal"), raw.with_name("raw.db-shm")):
            leftover.unlink(missing_ok=True)
        before = (_sig(src_db), _sig(wal_src))
        _copy_raw(src_db, raw)
        if before[1] is not None:
            try:
                _copy_raw(wal_src, raw.with_name("raw.db-wal"))
            except FileNotFoundError:  # checkpointed and removed meanwhile: the comparison below retries
                pass
        if (_sig(src_db), _sig(wal_src)) == before:
            break
        time.sleep(0.2 * (attempt + 1))
    else:
        raise SnapshotError(f"{src_db.name} kept changing while it was copied; stop that app and run again")
    snap = workdir / "snapshot.db"
    snap.unlink(missing_ok=True)
    try:
        with contextlib.closing(sqlite3.connect(raw)) as r, contextlib.closing(sqlite3.connect(snap)) as d:
            r.backup(d)
            d.execute("PRAGMA journal_mode=DELETE").fetchall()
            check = d.execute("PRAGMA integrity_check").fetchall()
    except sqlite3.DatabaseError as exc:
        raise SnapshotError(
            f"{src_db.name} is not a readable SQLite database ({type(exc).__name__})"
        ) from None
    finally:
        for leftover in (raw, raw.with_name("raw.db-wal"), raw.with_name("raw.db-shm")):
            leftover.unlink(missing_ok=True)
    # Row-level findings (a CHECK or NOT NULL rule broken by one row) are left to the row copier, which skips that row
    # with the suite's rule as the reason. Anything else means damaged pages: the whole database is refused.
    damage = [r for r in check if r != ("ok",) and not str(r[0]).startswith(_ROW_LEVEL)]
    if damage:
        snap.unlink(missing_ok=True)
        raise SnapshotError(f"{src_db.name} failed its integrity check; nothing is imported from it")
    os.chmod(snap, 0o600)
    return snap


def open_ro(snap: Path) -> sqlite3.Connection:
    """The snapshot, read-only and immutable (no locks, no journal, no writes possible)."""
    return sqlite3.connect(f"file:{quote(str(snap))}?mode=ro&immutable=1", uri=True)
