"""Inventory of the old apps' data folders: names and sizes only (lstat). No file is opened here, and a file whose name
looks like a secret is marked as such so no later step reads or copies it."""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from personal_assistant.importer.apps import APPS, NOT_IMPORTED

# Linear: one alternation of literal words, no nested quantifiers.
_SECRET = re.compile(r"token|secret|key|passw|credential|cookie|vault|\.env$|\.pem$|session", re.I)
_MAX_ENTRIES = 2000
# The Jarvis console keeps its sandbox (the import TARGET) inside the assistant's folder: never part of the source.
_SKIP_DIRS = {"personal-assistant": ("console",)}


@dataclass(frozen=True)
class FileInfo:
    name: str  # relative to the app folder
    size: int
    secret: bool


@dataclass
class Found:
    app: str
    label: str
    folder: Path
    db: Path | None = None
    db_bytes: int = 0
    wal_bytes: int = 0
    files: list[FileInfo] = field(default_factory=list)
    note: str = ""
    importable: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "app": self.app,
            "label": self.label,
            "folder": str(self.folder),
            "database": str(self.db) if self.db else None,
            "database_bytes": self.db_bytes,
            "wal_bytes": self.wal_bytes,
            "files": [
                {"name": f.name, "bytes": f.size, **({"secret": "never read or copied"} if f.secret else {})}
                for f in self.files
            ],
            "note": self.note,
            "importable": self.importable,
        }


def is_secret(name: str) -> bool:
    return bool(_SECRET.search(name))


def _walk(folder: Path, skip: tuple[str, ...]) -> list[FileInfo]:
    out: list[FileInfo] = []
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        rel_dir = Path(dirpath).relative_to(folder)
        if rel_dir == Path("."):
            dirnames[:] = [d for d in dirnames if d not in skip]
        for name in sorted(filenames):
            p = Path(dirpath) / name
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = str(rel_dir / name) if rel_dir != Path(".") else name
            out.append(FileInfo(rel, st.st_size, is_secret(name)))
            if len(out) >= _MAX_ENTRIES:
                return out
    return out


def inventory(source_root: Path) -> list[Found]:
    """Every known app folder under `source_root` (e.g. ~/.local/share), present or not."""
    found: list[Found] = []
    for spec in APPS:
        folder = source_root / spec.name
        f = Found(spec.name, spec.label, folder)
        found.append(f)
        if os.path.islink(folder):
            f.note, f.importable = "the folder is a symlink; not followed", False
            continue
        if not folder.is_dir():
            f.note, f.importable = "not found", False
            continue
        f.files = _walk(folder, _SKIP_DIRS.get(spec.name, ()))
        db = folder / spec.db_name
        if os.path.islink(db):
            f.note, f.importable = f"{spec.db_name} is a symlink; not followed", False
            continue
        try:
            st = os.lstat(db)
        except FileNotFoundError:
            f.note, f.importable = f"no {spec.db_name}", False
            continue
        if not stat.S_ISREG(st.st_mode):
            f.note, f.importable = f"{spec.db_name} is not a regular file", False
            continue
        f.db, f.db_bytes = db, st.st_size
        wal = db.with_name(db.name + "-wal")
        if wal.is_file() and not wal.is_symlink():
            f.wal_bytes = wal.stat().st_size
    for name, why in NOT_IMPORTED.items():
        folder = source_root / name
        if folder.is_dir() and not folder.is_symlink():
            found.append(Found(name, name, folder, note=why, importable=False))
    return found
