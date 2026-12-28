"""User decisions about plug-ins: enabled or not, the pinned surface hash, and the categories granted.

Also the user's optional `category_override` (protocol 1.1, `pa plugins category`): it is NOT part of the pinned
surface (changing it needs no re-trust) and can only make a plug-in's answers stricter (see catalog.effective_category).

One JSON file, owner-only (0600), written atomically. A file that is a link, not owned by the user, readable or writable
by anyone else, or not valid JSON reads as EMPTY: every plug-in is then disabled and untrusted (fail closed).

The state-changing methods are named `owner_*` and are called only by `plugins/cli.py`; a structural test checks
that no other module calls them (no model tool, HTTP route or WebSocket can enable or trust a plug-in).
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["PluginRecord", "PluginState"]


@dataclass(frozen=True)
class PluginRecord:
    enabled: bool = False
    pinned_hash: str | None = None
    granted: tuple[str, ...] = ()
    pinned_utc: str | None = None
    category_override: str | None = None  # as stored; the catalog maps anything unknown to `unclassified`


class PluginState:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.error: str | None = None

    # ---- read
    def _load(self) -> dict[str, Any]:
        self.error = None
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)  # a FIFO must not hang
        except FileNotFoundError:
            return {}
        except OSError:
            self.error = "plug-in state file cannot be read (a link?)"
            return {}
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
                self.error = "plug-in state file is not private (0600); every plug-in is treated as disabled"
                return {}
            with os.fdopen(os.dup(fd), "rb") as f:
                raw = f.read(1024 * 1024)
        finally:
            os.close(fd)
        try:
            data = json.loads(raw)
        except ValueError:
            self.error = "plug-in state file is not valid JSON; every plug-in is treated as disabled"
            return {}
        if not isinstance(data, dict) or not isinstance(data.get("plugins"), dict):
            self.error = "plug-in state file has an unexpected shape"
            return {}
        return dict(data["plugins"])

    def get(self, pid: str) -> PluginRecord:
        rec = self._load().get(pid)
        if not isinstance(rec, dict):
            return PluginRecord()
        granted = rec.get("granted")
        h = rec.get("pinned_hash")
        return PluginRecord(
            enabled=rec.get("enabled") is True,
            pinned_hash=h if isinstance(h, str) and len(h) == 64 else None,
            granted=tuple(sorted(g for g in granted if isinstance(g, str)))
            if isinstance(granted, list)
            else (),
            pinned_utc=rec.get("pinned_utc") if isinstance(rec.get("pinned_utc"), str) else None,
            category_override=_override(rec.get("category_override")),
        )

    # ---- write (owner only: plugins/cli.py)
    def _save(self, plugins: dict[str, Any]) -> None:
        d = self.path.parent
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(d, 0o700)
        fd, tmp = tempfile.mkstemp(prefix=".plugins-", dir=d)  # created 0600
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "plugins": plugins}, f, sort_keys=True, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            with_suppress_unlink(tmp)
            raise

    def owner_set_enabled(self, pid: str, enabled: bool) -> None:
        plugins = self._load()
        rec = dict(plugins.get(pid) or {})
        rec["enabled"] = bool(enabled)
        plugins[pid] = rec
        self._save(plugins)

    def owner_set_category(self, pid: str, category: str | None) -> None:
        """The user's category override (None clears it). Validated by the CLI; the catalog fails closed on junk."""
        plugins = self._load()
        rec = dict(plugins.get(pid) or {})
        if category is None:
            rec.pop("category_override", None)
        else:
            rec["category_override"] = category
        plugins[pid] = rec
        self._save(plugins)

    def owner_pin(self, pid: str, surface_hash: str, granted: list[str]) -> None:
        """Pin what the user has just read. Re-pinning keeps the enabled flag (a changed plug-in was refused until now)."""
        plugins = self._load()
        rec = dict(plugins.get(pid) or {})
        rec.update(
            pinned_hash=surface_hash,
            granted=sorted(set(granted)),
            pinned_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        rec.setdefault("enabled", False)
        plugins[pid] = rec
        self._save(plugins)


def _override(v: object) -> str | None:
    if v is None:
        return None
    # a present but malformed value must not read as "no override" (that would loosen a stricter choice): keep a marker
    # the catalog does not know, which it treats as `unclassified`
    return v[:30] if isinstance(v, str) and v else "invalid"


def with_suppress_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass
