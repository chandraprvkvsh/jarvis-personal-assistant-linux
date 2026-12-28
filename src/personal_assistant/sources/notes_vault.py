"""Read-only Markdown notes vault (Obsidian-style folder) as a context source. Never writes, never follows a link.

Search: the same keyword scoring as memory search (`MemoryStore._search_sealed`): the words of the query (letters and
digits, 2+ characters, first 12) that also occur in a note, ranked by how many match. The best paragraph of each note
becomes one item.

Categories come from the note's front-matter `tags` (the most restrictive wins): `private` -> `private` (not a consent
category, so ALWAYS denied to the model), `health`, `relationship`, `finance`, `startup`, `general`. A note without one
of these tags is `unclassified`: denied to the model by default, still shown to the user.

Skipped (counted in `status`): dot-folders and dot-files (`.obsidian/`, `.trash/`, ...), every symlink (file or folder,
inside or outside the vault), files over 1 MB, non-`.md` files, and folders that look synced by a cloud or sync client
(Dropbox/OneDrive/Google Drive/iCloud/Syncthing/Nextcloud markers), with a warning. If the vault itself sits in such a
folder, it is still read and `status` warns.
"""

from __future__ import annotations

import asyncio
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from personal_assistant.security.consent import UNCLASSIFIED

__all__ = ["MAX_NOTE_BYTES", "PRIVATE_CATEGORY", "NotesVault", "VaultHit"]

MAX_NOTE_BYTES = 1024 * 1024
MAX_FILES = 5000
MAX_DEPTH = 12
PASSAGE_CHARS = 600
PRIVATE_CATEGORY = "private"
ENV_VAULT = "PA_NOTES_VAULT"
# most restrictive first
_TAG_ORDER = (PRIVATE_CATEGORY, "health", "relationship", "finance", "startup", "general")
_CLOUD_NAMES = re.compile(
    r"(?i)^(dropbox|onedrive.*|google ?drive|googledrive|icloud ?drive|mobile documents|pcloud ?drive|mega|nextcloud|owncloud|box sync|sync)$"
)
_CLOUD_MARKERS = (
    ".stfolder",
    ".dropbox",
    ".dropbox.cache",
    ".sync",
    ".owncloudsync.log",
    ".nextcloudsync.log",
    ".icloud",
)
_WORD = re.compile(r"[A-Za-z0-9]{2,}")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class VaultHit:
    relpath: str
    category: str
    hits: int
    passage: str
    mtime: int


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text)}


def _front_matter(text: str) -> tuple[list[str], str]:
    """(tags, body). Accepts `tags: x`, `tags: [a, b]`, `tags: a, b` and a YAML list block. Anything else: no tags."""
    if not text.startswith("---"):
        return [], text
    end = text.find("\n---", 3)
    if end == -1:
        return [], text
    head, body = text[3:end], text[end + 4 :]
    tags: list[str] = []
    lines = head.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^\s*tags?\s*:\s*(.*)$", line, re.IGNORECASE)
        if not m:
            continue
        rest = m.group(1).strip()
        if rest:
            tags += [t.strip().strip("'\"#").lower() for t in rest.strip("[]").split(",")]
        else:
            for nxt in lines[i + 1 :]:
                mm = re.match(r"^\s*-\s*(.+)$", nxt)
                if not mm:
                    break
                tags.append(mm.group(1).strip().strip("'\"#").lower())
    return [t for t in tags if t], body


def category_for_tags(tags: list[str]) -> str:
    for cat in _TAG_ORDER:
        if cat in tags:
            return cat
    return UNCLASSIFIED


def _passage(body: str, q: set[str]) -> str:
    paras = [p for p in re.split(r"\n\s*\n", body) if p.strip()] or [body]
    best = max(paras, key=lambda p: len(q & _words(p)))
    return " ".join(_CTRL.sub(" ", best).split())[:PASSAGE_CHARS]


class NotesVault:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self._skipped: dict[str, int] = {}
        self._warnings: list[str] = []
        self._errors: list[str] = []
        self._cats: dict[str, int] = {}
        self._files = 0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NotesVault | None:
        raw = (os.environ if env is None else env).get(ENV_VAULT, "").strip()
        return cls(raw) if raw else None

    # ---- walk
    def _skip(self, why: str) -> None:
        self._skipped[why] = self._skipped.get(why, 0) + 1

    def _root_ok(self) -> bool:
        try:
            st = os.lstat(self.root)
        except OSError:
            self._errors.append("the notes folder was not found")
            return False
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            self._errors.append("the notes folder is a link or not a folder (links are never followed)")
            return False
        if any(_CLOUD_NAMES.match(part) for part in self.root.resolve().parts):
            self._warnings.append(
                "the notes folder looks like a cloud-synced folder; its files may be incomplete"
            )
        return True

    def _notes(self) -> list[tuple[str, Path]]:
        self._skipped, self._warnings, self._errors, self._files, self._cats = {}, [], [], 0, {}
        if not self._root_ok():
            return []
        out: list[tuple[str, Path]] = []
        stack: list[tuple[Path, int]] = [(self.root, 0)]
        while stack:
            d, depth = stack.pop()
            try:
                entries = sorted(os.scandir(d), key=lambda e: e.name)
            except OSError:
                self._skip("unreadable")
                continue
            if d != self.root and any(e.name in _CLOUD_MARKERS for e in entries):
                self._warnings.append(f"skipped a synced folder ({os.path.relpath(d, self.root)[:60]})")
                self._skip("synced")
                continue
            for e in entries:
                if e.is_symlink():
                    self._skip("symlink")
                    continue
                if e.name.startswith("."):
                    self._skip("hidden")
                    continue
                if e.is_dir(follow_symlinks=False):
                    if _CLOUD_NAMES.match(e.name):
                        self._warnings.append(f"skipped a cloud-synced folder ({e.name[:40]})")
                        self._skip("synced")
                    elif depth < MAX_DEPTH:
                        stack.append((Path(e.path), depth + 1))
                    continue
                if not e.is_file(follow_symlinks=False) or not e.name.lower().endswith(".md"):
                    continue
                if len(out) >= MAX_FILES:
                    self._skip("too_many")
                    continue
                out.append((os.path.relpath(e.path, self.root), Path(e.path)))
        return sorted(out)

    def _read(self, p: Path) -> tuple[str, int] | None:
        try:
            fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)  # a FIFO must not hang
        except OSError:
            self._skip("unreadable")
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                self._skip("unreadable")
                return None
            if st.st_size > MAX_NOTE_BYTES:
                self._skip("too_big")
                return None
            with os.fdopen(os.dup(fd), "rb") as f:
                raw = f.read(MAX_NOTE_BYTES + 1)
        finally:
            os.close(fd)
        if len(raw) > MAX_NOTE_BYTES:
            self._skip("too_big")
            return None
        return raw.decode("utf-8", errors="replace"), int(st.st_mtime)

    # ---- search
    def search(self, query: str, limit: int = 6) -> list[VaultHit]:
        q = {w.lower() for w in _WORD.findall(query)[:12]}
        notes = self._notes()
        hits: list[VaultHit] = []
        for rel, p in notes:
            got = self._read(p)
            if got is None:
                continue
            text, mtime = got
            self._files += 1
            tags, body = _front_matter(text)
            cat = category_for_tags(tags)
            self._cats[cat] = self._cats.get(cat, 0) + 1
            n = len(q & _words(body)) if q else 0
            if n:
                hits.append(VaultHit(rel, cat, n, _passage(body, q), mtime))
        hits.sort(key=lambda h: (-h.hits, h.relpath))
        return hits[:limit]

    async def __call__(self, query: str) -> list[dict[str, Any]]:
        hits = await asyncio.to_thread(self.search, query, 6)
        return [
            {
                "id": f"{h.relpath}#1",
                "text": f"{h.relpath}: {h.passage}",
                "category": h.category,
                "ts": h.mtime,
            }
            for h in hits
        ]

    def status(self) -> dict[str, Any]:
        self.search("")
        return {
            "configured": True,
            "files": self._files,
            "categories": dict(sorted(self._cats.items())),
            "skipped": dict(sorted(self._skipped.items())),
            "warnings": list(dict.fromkeys(self._warnings)),
            "errors": list(self._errors),
        }
