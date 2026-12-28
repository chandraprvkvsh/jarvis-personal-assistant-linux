"""Owner-only permissions for the assistant's own directories and files (dirs 0700, files 0600).

Only paths the assistant owns are touched; symlinks are never followed or changed.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

__all__ = ["audit", "tighten_all", "ensure_private_dir", "ensure_private_file", "private_paths", "tighten_db"]


def _owned_regular(p: Path, want_dir: bool) -> bool:
    try:
        st = p.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or st.st_uid != os.getuid():
        return False
    return stat.S_ISDIR(st.st_mode) if want_dir else stat.S_ISREG(st.st_mode)


def ensure_private_dir(path: Path) -> None:
    """Create the directory if needed and make it 0700 (only if we own it and it is not a symlink)."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if _owned_regular(path, True) and stat.S_IMODE(path.lstat().st_mode) != 0o700:
        os.chmod(path, 0o700)


def ensure_private_file(path: Path) -> None:
    if _owned_regular(path, False) and stat.S_IMODE(path.lstat().st_mode) != 0o600:
        os.chmod(path, 0o600)


def tighten_db(path: Path) -> None:
    """The database and its WAL/SHM side files become 0600; the directory 0700."""
    ensure_private_dir(path.parent)
    for suffix in ("", "-wal", "-shm"):
        ensure_private_file(path.with_name(path.name + suffix))


def private_paths() -> list[tuple[Path, bool]]:
    """(path, is_dir) the assistant owns: its config/data/state/cache/log dirs, the database files, and the vault's
    pre-seal/rotation backups (a pre-seal backup is plaintext)."""
    from personal_assistant import paths
    from personal_assistant.security import vault  # here, not at the top: vault imports this module

    dirs = [
        paths.config_dir(),
        paths.data_dir(),
        paths.state_dir(),
        paths.cache_dir(),
        paths.log_dir(),
        paths.sibling_config_dir(),
    ]
    out: list[tuple[Path, bool]] = [(d, True) for d in dict.fromkeys(dirs)]
    db = paths.db_path()
    out += [(db.with_name(db.name + s), False) for s in ("", "-wal", "-shm")]
    out.append((vault.backup_dir(db), True))
    out += [(f, False) for f in vault.find_backups(db)]
    return out


def audit() -> list[str]:
    """Problems found (empty list = fine): group/other access on an owned path, or a symlink where a dir is expected."""
    problems: list[str] = []
    for p, is_dir in private_paths():
        try:
            st = p.lstat()
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode):
            problems.append(f"{p} is a symlink")
        elif st.st_mode & 0o077:
            want = "0700" if is_dir else "0600"
            problems.append(f"{p} is {stat.S_IMODE(st.st_mode):04o}, should be {want}")
    return problems


def tighten_all() -> None:
    """Fix modes on every existing owned path (never creates anything)."""
    for p, is_dir in private_paths():
        if is_dir:
            if _owned_regular(p, True) and stat.S_IMODE(p.lstat().st_mode) != 0o700:
                os.chmod(p, 0o700)
        else:
            ensure_private_file(p)
