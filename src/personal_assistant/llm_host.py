"""The model host that stored context may be sent to, as one process-level value.

`current()` is the canonical host id (scheme, canonical host, port) of the configured model URL, or None when no model is
configured or the URL breaks the `llm_url` policy. It is set once where the model client is chosen (`build_runtime`), and
by the CLI commands that run outside the server (`load_from_config`). `pa doctor` only reads it: it never moves the host
that consent is bound to. Consent for health and relationship context is bound to this id (security/consent.py), so a
model that moved to another machine never inherits an earlier grant.

The id is derived from the URL text only: no name is resolved and no connection is opened.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import stat
import time
from pathlib import Path
from urllib.parse import urlsplit

from personal_assistant.llm_url import LLMURLRefused, check_llm_endpoint

__all__ = [
    "HASH_KEY_NAME",
    "HOST_CLASS_LABEL",
    "confirm_word",
    "current",
    "current_class",
    "host_class",
    "host_id_for",
    "load_from_config",
    "set_current",
    "set_from_url",
    "sha8",
]

# class -> words for the badge and the banner (never the address)
HOST_CLASS_LABEL = {
    "loopback": "this computer",
    "lan": "private LAN host",
    "https": "remote HTTPS host",
}

_current: str | None = None
_current_class: str | None = None


def host_id_for(url: str) -> tuple[str, str] | None:
    """(host_id, host_class) for a model URL that passes the llm_url policy, else None."""
    try:
        cls = check_llm_endpoint(url)
    except LLMURLRefused:
        return None
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return f"{parts.scheme}://{host}:{port}", cls


def set_current(host_id: str | None, cls: str | None = None) -> None:
    global _current, _current_class  # noqa: PLW0603 - the one process-level value
    _current, _current_class = host_id, (cls if host_id else None)


def set_from_url(url: str | None) -> str | None:
    """Set (or clear, for None or a refused URL) the current host from a model URL; returns the new value."""
    got = host_id_for(url) if url else None
    set_current(*(got if got else (None, None)))
    return _current


def load_from_config() -> str | None:
    """Set the current host from the model configuration (env or llm.env, the app's own loader) and return it. For the
    CLI commands that run outside the server. Never raises: a missing or bad configuration means no model."""
    try:
        from personal_assistant.config import load_llm_config

        cfg = load_llm_config()
    except Exception:  # noqa: BLE001 - a broken config is "no model", not a crash
        cfg = None
    return set_from_url(cfg.base_url if cfg else None)


def current() -> str | None:
    return _current


def current_class() -> str | None:
    return _current_class


def host_class(host_id: str | None) -> str:
    """'loopback' | 'lan' | 'https' for a stored host id, or 'none'. Derived again from the id, so it needs no storage."""
    if not host_id:
        return "none"
    got = host_id_for(host_id)
    return got[1] if got else "none"


HASH_KEY_NAME = "host_hash.key"
"""32 random bytes beside the database (0600), made on first use. Keys `sha8` so a copied audit log cannot be matched
against a list of guessed addresses (an unkeyed hash of a LAN address is a lookup away)."""


_KEY_READ_MAX = 4096


def _read_key(path: Path) -> bytes | None:
    """The key file's bytes, or None when there is no file. Fails closed (RuntimeError) for anything but a private
    regular file of ours: lstat first and O_NONBLOCK|O_NOFOLLOW, so a FIFO, a link or a device put at the path can never
    hang the console or supply the key."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"{HASH_KEY_NAME} is a link; delete it to make a new one")
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"{HASH_KEY_NAME} is not a regular file; delete it to make a new one")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    except OSError as e:
        raise RuntimeError(f"{HASH_KEY_NAME} cannot be read ({e.strerror})") from None
    try:
        fst = os.fstat(fd)  # the file opened, not the name: it may have been swapped since lstat
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"{HASH_KEY_NAME} is not a regular file; delete it to make a new one")
        if fst.st_uid != os.getuid() or fst.st_mode & 0o077:
            raise RuntimeError(f"{HASH_KEY_NAME} is not private (owner-only 0600); fix it or delete it")
        chunks: list[bytes] = []
        size = 0
        while size <= _KEY_READ_MAX and (chunk := os.read(fd, _KEY_READ_MAX + 1 - size)):
            chunks.append(chunk)
            size += len(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _write_tmp(directory: Path, key: bytes) -> Path:
    """A new private temp file in `directory` holding `key`, flushed to disk."""
    tmp = directory / f".{HASH_KEY_NAME}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        view = memoryview(key)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    return tmp


def _fsync_dir(directory: Path) -> None:
    try:
        dfd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dfd)
    except OSError:
        pass
    finally:
        os.close(dfd)


def _publish(path: Path) -> bytes | None:
    """Make the key file atomically: a complete temp file is hard-linked to the name, so a reader never sees a partial
    key and a crash never leaves an empty one. None when another process published first (or links are unsupported)."""
    key = secrets.token_bytes(32)
    tmp = _write_tmp(path.parent, key)
    try:
        os.link(tmp, path)
    except FileExistsError:
        return None
    except OSError:  # no hard links on this file system: the locked path below uses os.replace instead
        return None
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)
    return key


def _repair(path: Path) -> bytes:
    """Under an exclusive lock: read again; if the file is still missing, empty or short (a crash of an older version
    while writing it), replace it with a new key. Never leaves the key "damaged" for good."""
    import fcntl

    lock = os.open(
        path.parent / (HASH_KEY_NAME + ".lock"), os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600
    )
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        got = _read_key(path)
        if got is not None and len(got) >= 32:
            return got
        key = secrets.token_bytes(32)
        tmp = _write_tmp(path.parent, key)
        try:
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        _fsync_dir(path.parent)
        return key
    finally:
        os.close(lock)  # releases the flock


def _hash_key() -> bytes:
    from personal_assistant import paths

    path = Path(paths.db_path()).parent / HASH_KEY_NAME
    for attempt in range(2):  # readers retry once (a writer of an older version may be mid-write)
        key = _read_key(path)
        if key is not None and len(key) >= 32:
            return key
        if key is None:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            made = _publish(path)
            if made is not None:
                return made
            continue  # another process won the race (or no hard links): read what it made
        if attempt == 0:
            time.sleep(0.05)
    return _repair(path)


def sha8(host_id: str) -> str:
    """Eight hex characters of HMAC-SHA256(local key, host id): enough to tell two hosts apart in the audit log, not to
    recover or confirm the address without the key file."""
    return hmac.new(_hash_key(), host_id.encode(), hashlib.sha256).hexdigest()[:8]


def confirm_word(host_id: str) -> str:
    """What the user types to confirm health or relationship sharing: the FULL host name or address (lower case, no
    port, no brackets). The same rule for `pa advice setup`, the settings page and the `pa setup` wizard."""
    return (urlsplit(host_id).hostname or "").lower()
