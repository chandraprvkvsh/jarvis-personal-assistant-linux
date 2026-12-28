"""Encrypted-at-rest context vault: key handling, a pluggable AEAD backend, seal/open, rotation.

What is sealed: the text of stored memories (`memories.text_enc`). The key comes from a file named by PA_VAULT_KEY_FILE
(Docker-secret friendly), is never stored beside the data and never logged or put in an error message. With no key
configured nothing here is active and the database behaves exactly as before.

The cipher is a pluggable backend. The shipped one (AES-256-GCM) needs the `cryptography` package, imported lazily; when it
is missing the vault reports that plainly instead of falling back to anything homemade. Tests use a stdlib double.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import sqlite3
import stat
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from personal_assistant.security import fsperms

__all__ = [
    "ENV_KEY_FILE",
    "ENV_BACKEND",
    "VaultError",
    "KeyFileError",
    "WrongKeyError",
    "CorruptCiphertextError",
    "VaultLockedError",
    "AeadBackend",
    "Vault",
    "mode_acceptable",
    "check_key_file",
    "load_key",
    "generate_key_file",
    "register_backend",
    "get_backend",
    "from_env",
    "seal_existing",
    "rotate",
    "status",
    "SEALED_PLACEHOLDER",
    "UNAVAILABLE_TEXT",
    "verify_key",
    "startup_check",
]

ENV_KEY_FILE = "PA_VAULT_KEY_FILE"
ENV_BACKEND = "PA_VAULT_BACKEND"
DEFAULT_BACKEND = "aes-256-gcm"
MAGIC = b"PAV1"
SEALED_PLACEHOLDER = "[sealed]"  # what the plaintext column holds for a sealed row
UNAVAILABLE_TEXT = "sealed (key unavailable)"  # what the user's list shows for a row this key cannot open
CANARY_VALUE = "pa-vault-canary-v1"
CANARY_AAD = b"pa-vault:canary:1"
KEY_BYTES = 32
_HEX_KEY = re.compile(r"^[0-9a-fA-F]{64}$")


class VaultError(RuntimeError):
    """Base class: messages are plain English and never contain key material or item contents."""


class KeyFileError(VaultError):
    pass


class WrongKeyError(VaultError):
    pass


class CorruptCiphertextError(VaultError):
    pass


class VaultLockedError(VaultError):
    """Sealed data exists but no key is configured."""


class AeadBackend(Protocol):
    name: str

    def encrypt(self, key: bytes, plaintext: bytes, aad: bytes) -> bytes: ...

    def decrypt(self, key: bytes, blob: bytes, aad: bytes) -> bytes:
        """Raise ValueError when authentication fails."""
        ...


class AesGcmBackend:
    """AES-256-GCM through the `cryptography` package (imported lazily). Layout: 12-byte nonce || ciphertext+tag."""

    name = DEFAULT_BACKEND

    def __init__(self) -> None:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore[import-not-found,unused-ignore]
        except ImportError as exc:
            raise VaultError(
                "the vault cipher needs the 'cryptography' package, which is not installed; "
                "install it (pip install cryptography) to turn the vault on"
            ) from exc
        self._aesgcm = AESGCM

    def encrypt(self, key: bytes, plaintext: bytes, aad: bytes) -> bytes:
        nonce = os.urandom(12)
        return nonce + bytes(self._aesgcm(key).encrypt(nonce, plaintext, aad))

    def decrypt(self, key: bytes, blob: bytes, aad: bytes) -> bytes:
        if len(blob) < 12 + 16:
            raise ValueError("too short")
        try:
            return bytes(self._aesgcm(key).decrypt(blob[:12], blob[12:], aad))
        except Exception as exc:  # cryptography.exceptions.InvalidTag
            raise ValueError("authentication failed") from exc


_BACKENDS: dict[str, Callable[[], AeadBackend]] = {DEFAULT_BACKEND: AesGcmBackend}


def register_backend(name: str, factory: Callable[[], AeadBackend]) -> None:
    _BACKENDS[name] = factory


def get_backend(name: str | None = None) -> AeadBackend:
    name = name or os.environ.get(ENV_BACKEND) or DEFAULT_BACKEND
    try:
        factory = _BACKENDS[name]
    except KeyError:
        raise VaultError(f"unknown vault backend {name!r}; known: {', '.join(sorted(_BACKENDS))}") from None
    return factory()


# ---- key file


def mode_acceptable(mode: int) -> bool:
    """Only owner-read/write (0600) or owner-read (0400) is acceptable: no group/other bits, no exec/setuid bits."""
    return (mode & 0o7777) in (0o600, 0o400)


def _open_key_fd(path: str | os.PathLike[str]) -> tuple[int, Path]:
    """Open once (no symlink, no blocking on a FIFO) and judge the descriptor, so the file checked is the file read."""
    p = Path(path)
    try:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        raise KeyFileError(f"vault key file {p} does not exist") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise KeyFileError(
                f"vault key file {p} is a symlink; point {ENV_KEY_FILE} at the real file"
            ) from None
        if (
            exc.errno == errno.EACCES
        ):  # report why in the usual terms (describe only; nothing is read from this path)
            try:
                m = stat.S_IMODE(os.lstat(p).st_mode)
            except OSError:
                m = None
            if m is not None and not mode_acceptable(m):
                raise KeyFileError(
                    f"vault key file {p} has mode {m:04o}; it must be 0600 or 0400 (chmod 600 {p})"
                ) from None
        raise KeyFileError(f"vault key file {p} cannot be read ({exc.strerror})") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise KeyFileError(f"vault key file {p} is not a regular file")
        if st.st_uid != os.geteuid():
            raise KeyFileError(f"vault key file {p} is not owned by the current user")
        if not mode_acceptable(st.st_mode):
            raise KeyFileError(
                f"vault key file {p} has mode {stat.S_IMODE(st.st_mode):04o}; it must be 0600 or 0400 (chmod 600 {p})"
            )
    except BaseException:
        os.close(fd)
        raise
    return fd, p


def check_key_file(path: str | os.PathLike[str]) -> Path:
    fd, p = _open_key_fd(path)
    os.close(fd)
    return p


def load_key(path: str | os.PathLike[str]) -> bytes:
    fd, p = _open_key_fd(path)
    with os.fdopen(fd, "rb") as f:  # the same descriptor that was checked
        raw = f.read(4096).decode("ascii", errors="replace").strip()
    if not _HEX_KEY.match(raw):
        raise KeyFileError(f"vault key file {p} must hold exactly 64 hex characters (a 32-byte key)")
    return bytes.fromhex(raw)


def generate_key_file(path: str | os.PathLike[str]) -> Path:
    """Create a new random key file (0600). Refuses to overwrite."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(os.urandom(KEY_BYTES).hex() + "\n")
    return p


# ---- seal / open


def _key_id(key: bytes) -> bytes:
    return hashlib.sha256(b"pa-vault-key-id" + key).digest()[:4]


class Vault:
    def __init__(self, key: bytes, backend: AeadBackend) -> None:
        if len(key) != KEY_BYTES:
            raise VaultError("the vault key must be 32 bytes")
        self._key = key
        self.backend = backend
        self.key_id = _key_id(key)

    def __repr__(self) -> str:  # never print the key
        return f"Vault(backend={self.backend.name!r}, key_id={self.key_id.hex()})"

    def seal(self, text: str, aad: bytes) -> bytes:
        return MAGIC + self.key_id + self.backend.encrypt(self._key, text.encode("utf-8"), aad)

    def open(self, blob: bytes, aad: bytes) -> str:
        blob = bytes(blob)
        if len(blob) < 8 or blob[:4] != MAGIC:
            raise CorruptCiphertextError(
                "a sealed item is damaged (unrecognised format); restore from backup"
            )
        if blob[4:8] != self.key_id:
            raise WrongKeyError(
                "the vault key does not match the key that sealed this data; nothing was decrypted"
            )
        try:
            return self.backend.decrypt(self._key, blob[8:], aad).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            raise CorruptCiphertextError(
                "a sealed item failed its integrity check (damaged or tampered); restore from backup"
            ) from None


def from_env(environ: dict[str, str] | None = None) -> Vault | None:
    """None when PA_VAULT_KEY_FILE is unset (vault disabled, behaviour unchanged). Raises VaultError when set but unusable."""
    env = os.environ if environ is None else environ
    path = env.get(ENV_KEY_FILE)
    if not path:
        return None
    backend = get_backend(env.get(ENV_BACKEND))
    return Vault(load_key(path), backend)


# ---- database operations (sealed columns: memories.text_enc and actions.args_enc)


def memory_aad(memory_id: int) -> bytes:
    return f"pa-vault:memories.text:{memory_id}".encode()


def backup_database(conn: sqlite3.Connection, dest: Path) -> Path:
    """`_backup` under a temporary name, renamed when complete: a killed copy never looks like a good one."""
    partial = _backup(conn, dest.with_name(dest.name + ".partial"))
    os.replace(partial, dest)
    return dest


def args_aad(action_id: str) -> bytes:
    return f"pa-vault:actions.args:{action_id}".encode()  # the same binding agent/actions.py uses


def _sealed_args(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT id,args_enc FROM actions WHERE args_enc IS NOT NULL").fetchall()


def foreign_args(conn: sqlite3.Connection, vault: Vault) -> int:
    """Actions whose sealed arguments carry another key's id (left behind by a rotation in an earlier release)."""
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM actions WHERE args_enc IS NOT NULL AND substr(args_enc,5,4)<>?",
            (vault.key_id,),
        ).fetchone()[0]
    )


def _backup(conn: sqlite3.Connection, dest: Path) -> Path:
    if dest.parent.name == BACKUP_DIR:  # our own folder: tighten it when it already exists with looser modes
        fsperms.ensure_private_dir(dest.parent)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    target = sqlite3.connect(str(dest))
    try:
        target.execute("PRAGMA journal_mode=OFF")  # no plaintext side file next to the copy
        conn.backup(target)
    finally:
        target.close()
    os.chmod(dest, 0o600)
    return dest


def _db_file(conn: sqlite3.Connection) -> Path | None:
    for row in conn.execute("PRAGMA database_list"):
        if row[1] == "main" and row[2]:
            return Path(row[2])
    return None


BACKUP_DIR = "vault-backups"


def backup_dir(db: Path) -> Path:
    return db.parent / BACKUP_DIR


def default_backup_path(conn: sqlite3.Connection, tag: str = "") -> Path | None:
    """Pre-seal / pre-rotation copies live in their own 0700 subdirectory, never loose beside the database."""
    db = _db_file(conn)
    return backup_dir(db) / f"{db.name}.vault-backup-{tag}{time.time_ns()}" if db else None


def find_backups(db: Path) -> list[Path]:
    """Every pre-seal/rotation copy: the subdirectory, and the old location beside the database (earlier releases).
    Symlinks and non-regular files are reported by lstat and left alone by the purge."""
    found: list[Path] = []
    for folder, pattern in (
        (backup_dir(db), f"{db.name}.vault-backup-*"),
        (db.parent, f"{db.name}.vault-backup-*"),
    ):
        if folder.is_dir():
            found += sorted(folder.glob(pattern))
    return found


def secure_remove(path: Path) -> bool:
    """Overwrite a regular file in place (random bytes, fsync) and unlink it. Never follows a symlink. Returns True if
    removed. On copy-on-write or flash storage an overwrite cannot be guaranteed to reach the old blocks."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid():
            return False
        left = st.st_size
        while left > 0:
            left -= os.write(
                fd, os.urandom(min(left, 1 << 20))
            )  # a write may be short: count what was written
        os.fsync(fd)
    finally:
        os.close(fd)
    os.unlink(path)
    return True


def purge_blocker(db: Path, environ: dict[str, str] | None = None) -> str | None:
    """Why deleting the backups now could lose data (None = safe): the live database is missing or unreadable, or the
    configured key does not open every sealed memory and action argument in it, or it has no memories while a backup has
    some. Opens the databases read-only; never returns contents."""
    if not db.is_file():
        return f"the live database {db} does not exist, so a backup may be the only copy"
    try:
        conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error as exc:
        return f"the live database cannot be opened ({exc})"
    try:
        conn.row_factory = sqlite3.Row
        vault = _checked_vault(conn, environ, adopt=False)
        if vault is not None:
            for r in conn.execute("SELECT id,text_enc FROM memories WHERE text_enc IS NOT NULL"):
                vault.open(r["text_enc"], memory_aad(r["id"]))
        sealed_args = _sealed_args(conn)
        if sealed_args and vault is None:
            return f"saved action details are sealed, but {ENV_KEY_FILE} is not set"
        if vault is not None:
            n = foreign_args(conn, vault)
            if n:
                return f"{n} saved action(s) are sealed under an older key, so that key is still needed"
            for r in sealed_args:
                vault.open(r["args_enc"], args_aad(r["id"]))
        if conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone() is None:
            full = next((b for b in find_backups(db) if _has_memories(b)), None)
            if full is not None:
                return f"the live database has no memories but the backup {full.name} has some"
    except VaultError as exc:
        return str(exc)
    except sqlite3.Error as exc:
        return f"the live database cannot be checked ({exc})"
    finally:
        conn.close()
    return None


def _has_memories(backup: Path) -> bool:
    """Whether a backup copy holds any memory. False for a symlink or a file that is not such a database."""
    try:
        if not stat.S_ISREG(os.lstat(backup).st_mode):
            return False
        # immutable: a finished copy, so no lock or side file is made next to it
        conn = sqlite3.connect(f"{backup.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    except (OSError, sqlite3.Error):
        return False
    try:
        return conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone() is not None
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _canary_blob(vault: Vault) -> bytes:
    return vault.seal(CANARY_VALUE, CANARY_AAD)


def _write_canary(conn: sqlite3.Connection, vault: Vault) -> None:
    """INSERT OR REPLACE: inside rotate() this happens in the same transaction as the re-encryption."""
    conn.execute(
        "INSERT OR REPLACE INTO vault_canary(id,blob,created_utc) VALUES(1,?,?)",
        (_canary_blob(vault), int(time.time())),
    )


def foreign_key_items(conn: sqlite3.Connection, vault: Vault) -> int:
    """Sealed rows whose key id is not this key's (sealed under another key, or damaged)."""
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM memories WHERE text_enc IS NOT NULL AND substr(text_enc,5,4)<>?",
            (vault.key_id,),
        ).fetchone()[0]
    )


_WRONG = "the vault key does not match the key that sealed this database; nothing was written or decrypted"


def verify_key(conn: sqlite3.Connection, vault: Vault, *, adopt: bool = True) -> str:
    """Check `vault` against the key-check canary stored in the database. Returns 'ok', 'adopted' (no canary yet, and
    every sealed row carries this key: the canary is now written) or 'missing' (adopt=False). Raises WrongKeyError when the
    key is not the one the database was sealed with, VaultError when the canary is damaged. 'unavailable' when the table
    does not exist (an old database that was never migrated)."""
    try:
        row = conn.execute("SELECT blob FROM vault_canary WHERE id=1").fetchone()
    except sqlite3.OperationalError:
        return "unavailable"
    if row is not None:
        try:
            ok = vault.open(row["blob"], CANARY_AAD) == CANARY_VALUE
        except WrongKeyError:
            raise WrongKeyError(_WRONG) from None
        except CorruptCiphertextError:
            raise VaultError(
                "the vault key-check value in the database is damaged; restore from backup"
            ) from None
        if not ok:
            raise WrongKeyError(_WRONG)
        return "ok"
    n = foreign_key_items(conn, vault)
    if n:
        raise WrongKeyError(f"{_WRONG} ({n} stored item(s) were sealed under a different key)")
    if not adopt:
        return "missing"
    conn.execute("BEGIN IMMEDIATE")
    try:
        if conn.execute("SELECT 1 FROM vault_canary WHERE id=1").fetchone() is None:
            _write_canary(conn, vault)
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return verify_key(conn, vault, adopt=False) and "adopted"


def startup_check(conn: sqlite3.Connection, environ: dict[str, str] | None = None) -> Vault | None:
    """Run before the app serves anything. No key and no sealed data: None (vault unused). A key that is missing, unusable
    or not the database's key raises a VaultError with a one-line message; a database that was sealed but has no key
    configured also raises (VaultLockedError). A first start with a key binds the database to it."""
    return _checked_vault(conn, environ, adopt=True)


def _checked_vault(conn: sqlite3.Connection, environ: dict[str, str] | None, *, adopt: bool) -> Vault | None:
    vault = from_env(environ)
    if vault is None:
        try:
            has = conn.execute("SELECT 1 FROM vault_canary").fetchone() is not None
        except sqlite3.OperationalError:
            has = False
        has = (
            has
            or conn.execute("SELECT 1 FROM memories WHERE text_enc IS NOT NULL LIMIT 1").fetchone()
            is not None
        )
        if has:
            raise VaultLockedError(
                f"this database is sealed with the vault, but {ENV_KEY_FILE} is not set; point it at the key file"
            )
        return None
    verify_key(conn, vault, adopt=adopt)
    return vault


def seal_existing(conn: sqlite3.Connection, vault: Vault, *, backup_to: Path | None = None) -> int:
    """Encrypt every plaintext memory in one transaction (backup first). Returns how many were sealed. Refuses (before the
    backup) when the key is not the one the database's canary was written with."""
    verify_key(conn, vault)
    if backup_to is not None:
        _backup(conn, backup_to)
    conn.execute(
        "BEGIN IMMEDIATE"
    )  # take the write lock first: a concurrent edit cannot slip in after the read
    try:
        rows = conn.execute("SELECT id,text FROM memories WHERE text_enc IS NULL").fetchall()
        for r in rows:
            conn.execute(
                "UPDATE memories SET text_enc=?, text=? WHERE id=? AND text_enc IS NULL",
                (vault.seal(r["text"], memory_aad(r["id"])), SEALED_PLACEHOLDER, r["id"]),
            )
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    from personal_assistant.security import history_scrub

    scrubbed = history_scrub.scrub_history(conn, vault)  # memory.remember text in messages and actions (D-B2)
    if rows or scrubbed:  # scrub the old plaintext: its terms in the FTS index, free pages, and the WAL
        conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
        conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return len(rows)


def rotate(conn: sqlite3.Connection, old: Vault, new: Vault, *, backup_to: Path | None = None) -> int:
    """Re-encrypt every sealed memory and action argument under `new`, all-or-nothing; returns the number of memories.
    Arguments an earlier rotation left under a still older key cannot be opened here and stay as they are
    (`foreign_args` counts them, and the purge refuses while there are any). A backup is taken first; any failure rolls back and
    leaves every item readable with the old key. The key-check canary is re-sealed in the same transaction, so an
    interruption (even kill -9) leaves exactly one key valid for both the canary and the rows."""
    verify_key(conn, old)
    if backup_to is not None:
        _backup(conn, backup_to)
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute("SELECT id,text_enc FROM memories WHERE text_enc IS NOT NULL").fetchall()
        for r in rows:
            aad = memory_aad(r["id"])
            blob = new.seal(old.open(r["text_enc"], aad), aad)
            conn.execute("UPDATE memories SET text_enc=? WHERE id=?", (blob, r["id"]))
        moved: list[str] = []
        for r in _sealed_args(conn):
            aad = args_aad(r["id"])
            try:
                text = old.open(r["args_enc"], aad)
            except WrongKeyError:
                continue
            conn.execute("UPDATE actions SET args_enc=? WHERE id=?", (new.seal(text, aad), r["id"]))
            moved.append(r["id"])
        _write_canary(conn, new)
        for r in conn.execute("SELECT id,text_enc FROM memories WHERE text_enc IS NOT NULL").fetchall():
            new.open(r["text_enc"], memory_aad(r["id"]))  # verify before commit
        for aid in moved:
            new.open(
                conn.execute("SELECT args_enc FROM actions WHERE id=?", (aid,)).fetchone()[0], args_aad(aid)
            )
        if (
            new.open(conn.execute("SELECT blob FROM vault_canary WHERE id=1").fetchone()["blob"], CANARY_AAD)
            != CANARY_VALUE
        ):
            raise VaultError("the new key failed its own key check")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    if rows or moved:  # old-key ciphertext must not linger in free pages or the write-ahead log
        conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return len(rows)


def status(conn: sqlite3.Connection, environ: dict[str, str] | None = None) -> dict[str, object]:
    """Counts and state only, never contents. `key_ok` is True only when the key opens the database's key-check canary (or
    there is nothing sealed yet) and no sealed row carries another key."""
    env = os.environ if environ is None else environ
    sealed = conn.execute("SELECT COUNT(*) FROM memories WHERE text_enc IS NOT NULL").fetchone()[0]
    plain = conn.execute("SELECT COUNT(*) FROM memories WHERE text_enc IS NULL").fetchone()[0]
    out: dict[str, object] = {
        "enabled": bool(env.get(ENV_KEY_FILE)),
        "sealed_items": sealed,
        "plaintext_items": plain,
        "key_ok": None,
        "problem": None,
        "canary": None,
        "foreign_items": 0,
    }
    if not out["enabled"]:
        return out
    try:
        vault = from_env(dict(env))
        assert vault is not None
        out["backend"] = vault.backend.name
        out["key_id"] = vault.key_id.hex()
        out["canary"] = verify_key(conn, vault, adopt=False)  # reading state must not write
        foreign = foreign_key_items(conn, vault)
        out["foreign_items"] = foreign
        if foreign:
            out["key_ok"] = False
            out["problem"] = (
                f"{foreign} stored item(s) were sealed under a different key and cannot be read with this one"
            )
        else:
            row = conn.execute(
                "SELECT id,text_enc FROM memories WHERE text_enc IS NOT NULL LIMIT 1"
            ).fetchone()
            if row is not None:
                vault.open(row["text_enc"], memory_aad(row["id"]))
            out["key_ok"] = True
    except VaultError as exc:
        out["key_ok"] = False
        out["problem"] = str(exc)
    return out
