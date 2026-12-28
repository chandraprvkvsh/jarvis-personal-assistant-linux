"""Which plug-ins exist, what state each is in, and the effective consent category of what they declare. Read-only.

Status of one plug-in:
- invalid:   its manifest was refused (one-line reason in `error`)
- untrusted: never pinned by the user (the default)
- changed:   the manifest or code differs from what the user pinned (rug pull defence): refused until re-trusted
- disabled:  pinned, not enabled
- ready:     pinned, unchanged and enabled
"""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from personal_assistant import paths
from personal_assistant.plugins.manifest import (
    ID_RE,
    NAME_RE,
    Manifest,
    ManifestError,
    load_manifest,
    surface_hash,
)
from personal_assistant.plugins.state import PluginState
from personal_assistant.security.consent import CATEGORIES, UNCLASSIFIED

__all__ = [
    "MAX_OWNER_ERROR_BYTES",
    "MAX_OWNER_TEXT_BYTES",
    "PLUGINS_DIR_ENV",
    "PluginCatalog",
    "PluginError",
    "PluginInfo",
    "STRICTNESS",
    "clean_owner_text",
    "default_catalog",
    "stricter",
]

PLUGINS_DIR_ENV = "PA_PLUGINS_DIR"
MAX_PLUGINS = 64
MAX_OWNER_TEXT_BYTES = 8 * 1024  # owner_text per tool result (protocol 1.1), after cleaning
MAX_OWNER_ERROR_BYTES = 1024  # a plug-in's own error message as the user sees it
MAX_LAST_RESULT_BYTES = 512 * 1024  # the whole last-result file (at most 32 tools x 9 KB)
_RECORD_LOCK = threading.Lock()  # read-modify-write of last-result files (calls finish in worker threads)

# How protected a category is: an answer may only move to a STRICTER category than the one it would otherwise have
# (per-call `category` in a 1.1 result, and the user's `category_override`). Equal rank but a different word (health vs
# relationship) is not stricter: those are separate consents. Anything unknown is `unclassified`: always denied.
STRICTNESS = {"general": 0, "startup": 1, "finance": 2, "relationship": 3, "health": 3}


def stricter(base: str, wanted: str | None) -> str:
    """`wanted` if it is a known category stricter than `base`, `unclassified` if it is not a known category, else
    `base`. Never returns anything less protected than `base`."""
    if wanted is None or wanted == base or base == UNCLASSIFIED:
        return base
    if wanted not in CATEGORIES or base not in STRICTNESS:
        return UNCLASSIFIED
    return wanted if STRICTNESS[wanted] > STRICTNESS[base] else base


# ANSI/VT escapes (CSI, OSC up to BEL or ST, and any other ESC pair), then every C0/C1 control except newline and tab,
# and invisible or direction-changing characters. All patterns are linear (no nested quantifiers).
_CSI = re.compile(r"\x1b\[[0-?]{0,64}[ -/]{0,16}[@-~]?")
_OSC = re.compile(r"\x1b\][^\x07\x1b]{0,4096}(?:\x07|\x1b\\)?")
_ESC = re.compile(r"\x1b[@-_]?")
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")


def clean_owner_text(value: Any, limit: int = MAX_OWNER_TEXT_BYTES) -> str:
    """Text for the user's eyes only (console page, terminal): terminal escapes and control characters removed, line
    ends normalised, capped in UTF-8 bytes. Markup is kept as TEXT: the console renders it with textContent and the CLI
    prints it to a terminal that no longer receives escapes, so `<script>` shows as those characters."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = text[: limit * 4]  # bound the work before the regexes run
    text = _OSC.sub("", text)
    text = _CSI.sub("", text)
    text = _ESC.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
    text = _CTRL.sub("", text)
    raw = text.encode("utf-8")
    if len(raw) > limit:
        text = raw[:limit].decode("utf-8", errors="ignore") + " [truncated]"
    return text


class PluginError(RuntimeError):
    """A plug-in call or lookup that did not work. The message is one short line, safe to show the user."""

    def __init__(
        self,
        message: str,
        kind: str = "error",
        *,
        model_detail: str | None = None,
        owner_detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind  # an enum-like word for the audit row (never plug-in text)
        # protocol 1.1 error pass-through: the plug-in's own message, cleaned. `model_detail` (<= 300 chars, one line)
        # may reach the model as fenced, tainting DATA; `owner_detail` (<= 1 KB) is for the user view only.
        self.model_detail = model_detail
        self.owner_detail = owner_detail


@dataclass(frozen=True)
class PluginInfo:
    id: str
    status: str
    manifest: Manifest | None
    error: str | None
    enabled: bool
    pinned: bool
    granted: tuple[str, ...]
    hash: str | None


class PluginCatalog:
    def __init__(self, root: Path, state: PluginState, data_root: Path) -> None:
        self.root = Path(root)
        self.state = state
        self.data_root = Path(data_root)

    # ---- discovery
    def root_error(self) -> str | None:
        try:
            st = os.lstat(self.root)
        except FileNotFoundError:
            return None  # no plug-ins installed
        except OSError:
            return "plug-in folder cannot be read"
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return "plug-in folder is a link or not a folder"
        if st.st_uid != os.getuid() or st.st_mode & 0o022:
            return "plug-in folder is writable by others or not yours"
        return None

    def ids(self) -> list[str]:
        if self.root_error() is not None or not self.root.is_dir():
            return []
        out = []
        for e in sorted(os.scandir(self.root), key=lambda e: e.name):
            if ID_RE.match(e.name) and e.is_dir(follow_symlinks=False):
                out.append(e.name)
        return out[:MAX_PLUGINS]

    def info(self, pid: str) -> PluginInfo:
        rec = self.state.get(pid)
        if self.state.error:  # unreadable/tampered state: everything is off
            rec = type(rec)()
        if not ID_RE.match(pid) or pid not in self.ids():
            return PluginInfo(pid, "invalid", None, "no such plug-in", False, False, (), None)
        try:
            m = load_manifest(self.root / pid)
        except ManifestError as e:
            return PluginInfo(
                pid, "invalid", None, str(e), rec.enabled, rec.pinned_hash is not None, rec.granted, None
            )
        h = surface_hash(m)
        if rec.pinned_hash is None:
            status = "untrusted"
        elif rec.pinned_hash != h:
            status = "changed"
        elif not rec.enabled:
            status = "disabled"
        else:
            status = "ready"
        return PluginInfo(pid, status, m, None, rec.enabled, rec.pinned_hash is not None, rec.granted, h)

    def infos(self) -> list[PluginInfo]:
        return [self.info(pid) for pid in self.ids()]

    def ready_ids(self) -> list[str]:
        return [i.id for i in self.infos() if i.status == "ready"]

    def ready(self, pid: str) -> Manifest:
        """The manifest, re-read and re-hashed now, or PluginError. Called before every start and every call."""
        info = self.info(pid)
        if info.status == "ready" and info.manifest is not None:
            return info.manifest
        if info.status == "changed":
            raise PluginError(
                f"plug-in {pid} changed since you approved it; read it with `pa plugins show {pid}` and re-trust it",
                "changed",
            )
        if info.status == "invalid":
            raise PluginError(f"plug-in {pid} is not valid: {info.error}", "invalid")
        raise PluginError(f"plug-in {pid} is not enabled", "disabled")

    # ---- consent
    def effective_category(self, pid: str, declared: str) -> str:
        """A plug-in can only use a category the user granted it when trusting; anything else (unknown words too)
        becomes `unclassified`, which is always denied to the model.

        The user's `category_override` (pa plugins category) then applies, but only in the stricter direction, and it
        never rescues an ungranted category."""
        if self.state.error:
            return UNCLASSIFIED
        rec = self.state.get(pid)
        base = declared if declared in CATEGORIES and declared in rec.granted else UNCLASSIFIED
        return stricter(base, rec.category_override)

    def call_category(self, pid: str, declared: str, claimed: str | None) -> str:
        """The category of ONE tool answer: the effective category, made stricter (never looser) by the `category` a
        protocol 1.1 result may carry."""
        return stricter(self.effective_category(pid, declared), claimed)

    # ---- per-plug-in files (owned by the console, outside the plug-in folder)
    def home(self, pid: str) -> Path:
        return self.data_root / pid

    def data_dir(self, pid: str) -> Path:
        return self.home(pid) / "data"

    def token_path(self, pid: str) -> Path:
        return self.home(pid) / "token"

    def log_path(self, pid: str) -> Path:
        return self.home(pid) / "plugin.log"

    def last_result_path(self, pid: str) -> Path:
        return self.home(pid) / "last-result.json"

    # ---- the user-only display channel (protocol 1.1): last result per tool, never given to the model
    def last_result(self, pid: str) -> dict[str, Any]:
        """`{"tools": {tool: {"utc", "ok", "code", "owner_text", "error"}}}`, re-cleaned on every read. Anything odd at
        the path (a link, a FIFO, someone else's file, bad JSON) reads as empty; it never blocks."""
        empty: dict[str, Any] = {"tools": {}}
        if not ID_RE.match(pid):
            return empty
        raw = _read_private(self.last_result_path(pid), MAX_LAST_RESULT_BYTES)
        if raw is None:
            return empty
        try:
            data = json.loads(raw)
        except ValueError:
            return empty
        tools = data.get("tools") if isinstance(data, dict) else None
        if not isinstance(tools, dict):
            return empty
        out: dict[str, Any] = {}
        for name, rec in list(tools.items())[:64]:
            if not isinstance(name, str) or not NAME_RE.match(name) or not isinstance(rec, dict):
                continue
            utc = rec.get("utc")
            code = rec.get("code")
            ot, er = rec.get("owner_text"), rec.get("error")
            out[name] = {
                "utc": utc if isinstance(utc, str) and re.fullmatch(r"[0-9T:Z-]{1,25}", utc) else None,
                "ok": rec.get("ok") is True,
                "code": code if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,30}", code) else None,
                "owner_text": clean_owner_text(ot) if isinstance(ot, str) else None,
                "error": clean_owner_text(er, MAX_OWNER_ERROR_BYTES) if isinstance(er, str) else None,
            }
        return {"tools": out}

    def record_result(
        self,
        pid: str,
        tool: str,
        *,
        ok: bool,
        code: str | None = None,
        owner_text: str | None = None,
        error: str | None = None,
    ) -> None:
        """Replace this tool's entry in the last-result file (0600, written atomically in the console-owned home)."""
        if not ID_RE.match(pid) or not NAME_RE.match(tool):
            return
        with _RECORD_LOCK:
            self._record(pid, tool, ok, code, owner_text, error)

    def _record(
        self, pid: str, tool: str, ok: bool, code: str | None, owner_text: str | None, error: str | None
    ) -> None:
        tools = dict(self.last_result(pid)["tools"])
        tools[tool] = {
            "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ok": bool(ok),
            "code": code,
            "owner_text": clean_owner_text(owner_text) if owner_text is not None else None,
            "error": clean_owner_text(error, MAX_OWNER_ERROR_BYTES) if error is not None else None,
        }
        home = self.home(pid)
        home.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(prefix=".last-result-", dir=home)  # created 0600
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "tools": tools}, f, ensure_ascii=False, sort_keys=True)
            os.replace(tmp, self.last_result_path(pid))
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def _read_private(path: Path, limit: int) -> bytes | None:
    """A private regular file of ours, read without following links or blocking on a FIFO; None for anything else."""
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return None
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & 0o077
            or st.st_size > limit
        ):
            return None
        with os.fdopen(os.dup(fd), "rb") as f:
            return f.read(limit + 1)
    finally:
        os.close(fd)


def default_catalog() -> PluginCatalog:
    """Plug-ins live in $PA_PLUGINS_DIR or <config dir>/plugins/<id>/; state and per-plug-in data under
    <data dir>/plugins/."""
    root = Path(os.environ.get(PLUGINS_DIR_ENV) or paths.config_dir() / "plugins")
    data_root = paths.data_dir() / "plugins"
    return PluginCatalog(root, PluginState(data_root / "state.json"), data_root)
