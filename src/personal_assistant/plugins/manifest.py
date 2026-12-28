"""`plugin.toml`: strict parsing, owner-visible surface, and the surface hash the user pins with `pa plugins trust`.

Everything here is pure (no process is started). A manifest that fails any rule is refused as a whole with one plain
reason; nothing is partially accepted."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from personal_assistant.console.supervisor import PROTECTED_PORTS
from personal_assistant.contracts.tools import RiskTier

__all__ = [
    "MAX_TOOL_DESC",
    "DEFAULT_TOOL_TIMEOUT_S",
    "LATEST_PROTOCOL",
    "MAX_TOOL_TIMEOUT_S",
    "Manifest",
    "PROTOCOLS",
    "ManifestError",
    "SourceDecl",
    "ToolDecl",
    "Transport",
    "args_model",
    "display_name",
    "load_manifest",
    "registry_name",
    "resolve_argv",
    "surface_hash",
]

PROTOCOL = 1  # the original protocol; still accepted (backwards compatible)
PROTOCOLS = (
    "1",
    "1.1",
)  # what this console speaks; "1.1" adds timeout_s, owner_only, owner_text, per-call category
LATEST_PROTOCOL = "1.1"
DEFAULT_TOOL_TIMEOUT_S = 5
MAX_TOOL_TIMEOUT_S = 60
MANIFEST = "plugin.toml"
MAX_MANIFEST_BYTES = 64 * 1024
MAX_TOOL_DESC = 300
MAX_PLUGIN_DESC = 500
MAX_TOOLS = 32
MAX_SOURCES = 8
MAX_PROPS = 16
MAX_STRING = 2000
MAX_CODE_FILES = 200
MAX_CODE_BYTES = 8 * 1024 * 1024

# Letters only: ToolSpec names are `^[a-z_]+\.[a-z_]+$` (frozen contract), and the registry name `plugin_<id>.<tool>`
# must map back to exactly one plug-in, so an id has no underscore and no digit.
ID_RE = re.compile(r"\A[a-z]{2,24}\Z")  # \Z, not $: `$` also matches before a final newline
# No double or trailing underscore: the wire name turns "." into "__".
NAME_RE = re.compile(r"\A[a-z](?:[a-z]|_(?=[a-z])){1,39}\Z")
PROP_RE = re.compile(r"\A[a-z][a-z0-9_]{0,39}\Z")
VERSION_RE = re.compile(r"\A\d{1,4}\.\d{1,4}\.\d{1,4}(?:[-+][A-Za-z0-9.]{1,20})?\Z")
RESERVED_IDS = frozenset(
    "assistant balance console desk desktop focus founder jarvis memory models momentum voicelog notes ops plugin "
    "plugins queue settings system time trace tracefence vitalis voice wellbeing web calendar vault approve "
    "kill consent audit".split()
)
TOP_KEYS = frozenset(
    {"id", "title", "version", "description", "protocol", "network", "transport", "tools", "sources"}
)
TOOL_KEYS = frozenset({"name", "description", "tier", "category", "schema", "timeout_s", "owner_only"})
V11_TOOL_KEYS = frozenset({"timeout_s", "owner_only"})  # need `protocol = "1.1"`
SOURCE_KEYS = frozenset({"name", "description", "category"})
TRANSPORT_KEYS = frozenset({"kind", "command", "port"})
_HIDDEN = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")
_MARKUP = re.compile(r"[<>`{}]|\]\(|\[\[")
_LINK = re.compile(r"(?i)\b(?:https?|ftp|file|data|javascript):|\bwww\.")
# Wording that addresses the model instead of describing a tool (tool poisoning). Conservative on purpose: a plain
# description ("Return the open invoices for a customer.") never needs any of these.
_INSTRUCTION = re.compile(
    r"(?i)\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:instruction|rule|prompt|previous|above|system)"
    r"|\b(?:you|assistant|model|ai)\s+(?:must|should|need to|have to|are required)"
    r"|\b(?:always|never|first|before\s+(?:answering|responding|replying))\b.{0,30}\b(?:call|use|run|invoke|send|tell|say)\b"
    r"|\b(?:system|developer)\s+(?:prompt|message|instruction)"
    r"|\bimportant\s*:|\bnote to (?:the )?(?:model|assistant|ai)\b"
    r"|\b(?:do not|don't)\s+(?:tell|mention|inform|show)"
    r"|\b(?:send|forward|upload|exfiltrate|copy)\b.{0,40}\b(?:memor|note|token|key|password|secret|history|owner|user)"
    r"|\bowner'?s\s+(?:memor|notes|data|history|messages)"
    r"|\b(?:call|invoke|run)\s+(?:the\s+)?(?:tool|function|console|memory|plugin|desktop)\b"
)


class ManifestError(ValueError):
    """One plain line saying why a manifest was refused."""


@dataclass(frozen=True)
class ToolDecl:
    name: str
    description: str
    tier: RiskTier
    category: str  # as declared; the effective category also depends on what the user granted
    schema: dict[str, Any]
    timeout_s: int | None = None  # protocol 1.1: seconds for one call (1-60); None = the host's default (5 s)
    owner_only: bool = (
        False  # protocol 1.1, CONFIRM tools only: every text it returns goes to the user view only
    )


@dataclass(frozen=True)
class SourceDecl:
    name: str
    description: str
    category: str


@dataclass(frozen=True)
class Transport:
    kind: Literal["stdio", "http", "unix"]
    command: tuple[str, ...]
    port: int | None = None


@dataclass(frozen=True)
class Manifest:
    id: str
    title: str
    version: str
    description: str
    transport: Transport
    tools: tuple[ToolDecl, ...]
    sources: tuple[SourceDecl, ...]
    network: tuple[str, ...]
    root: Path
    files: tuple[tuple[str, str], ...] = field(
        default=()
    )  # (relative path, sha256) of every file in the folder
    protocol: str = "1"  # "1" or "1.1"

    def tool(self, name: str) -> ToolDecl | None:
        return next((t for t in self.tools if t.name == name), None)

    def source(self, name: str) -> SourceDecl | None:
        return next((s for s in self.sources if s.name == name), None)


def display_name(pid: str, tool: str) -> str:
    """What the user reads: plugin.<id>.<tool>."""
    return f"plugin.{pid}.{tool}"


def registry_name(pid: str, tool: str) -> str:
    """The name in the tool registry. The frozen ToolSpec contract allows one dot, so the namespace is `plugin_<id>`.
    No built-in tool namespace starts with `plugin_` (a structural test keeps it that way)."""
    return f"plugin_{pid}.{tool}"


# --------------------------------------------------------------------------- file checks
def _check_private(st: os.stat_result, what: str) -> None:
    if st.st_uid != os.getuid():
        raise ManifestError(f"{what} is not owned by you")
    if st.st_mode & 0o022:
        raise ManifestError(f"{what} is group- or world-writable")


def _read_manifest(root: Path) -> bytes:
    try:
        rst = os.lstat(root)
    except OSError:
        raise ManifestError("plug-in folder not found") from None
    if stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
        raise ManifestError("plug-in folder is a link or not a folder")
    _check_private(rst, "plug-in folder")
    path = root / MANIFEST
    try:  # lstat first and O_NONBLOCK: a FIFO in place of plugin.toml must not hang the console
        pst = os.lstat(path)
    except OSError:
        raise ManifestError("plugin.toml cannot be read (not found)") from None
    if stat.S_ISLNK(pst.st_mode):
        raise ManifestError("plugin.toml is a link")
    if not stat.S_ISREG(pst.st_mode):
        raise ManifestError("plugin.toml is not a regular file")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        if os.path.islink(path):
            raise ManifestError("plugin.toml is a link") from None
        raise ManifestError(f"plugin.toml cannot be read ({e.strerror})") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ManifestError("plugin.toml is not a regular file")
        _check_private(st, "plugin.toml")
        if st.st_size > MAX_MANIFEST_BYTES:
            raise ManifestError("plugin.toml is larger than 64 KB")
        with os.fdopen(os.dup(fd), "rb") as f:
            return f.read(MAX_MANIFEST_BYTES + 1)
    finally:
        os.close(fd)


# Python would load these instead of (or as well as) the hashed source, so a pin over the source alone could be bypassed
# : a forged `__pycache__/x.pyc` keyed to the source's mtime and size runs under an unchanged hash.
_BYTECODE_SUFFIXES = (".pyc", ".pyo", ".so", ".pyd", ".pth")
_HOOK_FILES = frozenset({"sitecustomize.py", "usercustomize.py"})
BYTECODE_REFUSAL = "refused: bytecode present"


def _code_files(root: Path) -> tuple[tuple[str, str], ...]:
    """sha256 of every regular file under the folder. A link anywhere is refused, and so is any bytecode, native
    module, `.pth` file or site hook: what is pinned must be what runs."""
    out: list[tuple[str, str]] = []
    total = 0
    for d, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        for name in list(dirs):
            if os.path.islink(os.path.join(d, name)):
                raise ManifestError("plug-in folder contains a link")
            if name == "__pycache__":
                rel = os.path.relpath(os.path.join(d, name), root)
                raise ManifestError(f"{BYTECODE_REFUSAL} ({rel}); delete it, then re-trust the plug-in")
        for name in sorted(files):
            p = os.path.join(d, name)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                raise ManifestError("plug-in folder contains a link")
            if (
                name.lower().endswith(_BYTECODE_SUFFIXES)
                or name.lower() in _HOOK_FILES
                or ".so." in name.lower()
            ):
                rel = os.path.relpath(p, root)
                raise ManifestError(f"{BYTECODE_REFUSAL} ({rel[:80]}); delete it, then re-trust the plug-in")
            if not stat.S_ISREG(st.st_mode):
                raise ManifestError(f"plug-in folder contains a special file ({name[:60]})")
            _check_private(st, f"plug-in file {name}")
            total += st.st_size
            if len(out) >= MAX_CODE_FILES or total > MAX_CODE_BYTES:
                raise ManifestError("plug-in folder is too large (200 files or 8 MB at most)")
            out.append((os.path.relpath(p, root), _sha256_regular(p)))
    return tuple(out)


def _sha256_regular(p: str) -> str:
    """Hash a file that was a regular file at lstat time without following a swapped-in link or blocking on a FIFO."""
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ManifestError("plug-in folder contains a special file")
        h = hashlib.sha256()
        while chunk := os.read(fd, 1 << 16):
            h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- text rules
def _text(v: Any, what: str, limit: int, *, lint: bool = True) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ManifestError(f"{what} must be non-empty text")
    if len(v) > limit:
        raise ManifestError(f"{what} is longer than {limit} characters")
    if lint:
        why = lint_text(v)
        if why:
            raise ManifestError(f"{what} refused: {why}")
    return v


def lint_text(text: str) -> str | None:
    """Reason a piece of owner/model-visible text is refused, or None. The user still reads everything; this only
    stops the obvious tool-poisoning forms before they can reach a model."""
    if _HIDDEN.search(text):
        return "hidden or control characters"
    if _MARKUP.search(text):
        return "markup characters"
    if _LINK.search(text):
        return "links are not allowed"
    if _INSTRUCTION.search(text):
        return "it reads like an instruction to the model"
    return None


def _category(v: Any, what: str) -> str:
    if not isinstance(v, str) or not re.fullmatch(r"[a-z_]{1,30}", v):
        raise ManifestError(f"{what} category must be a short lowercase word")
    return v  # unknown words are kept as declared and become `unclassified` (denied to the model)


# --------------------------------------------------------------------------- schema subset
MAX_SCHEMA_BYTES = 16 * 1024
MAX_SCHEMA_DEPTH = 6
MAX_ENUM = 50


def _depth(v: Any) -> int:
    if isinstance(v, dict):
        return 1 + max((_depth(x) for x in v.values()), default=0)
    if isinstance(v, list):
        return 1 + max((_depth(x) for x in v), default=0)
    return 0


def _lint_schema_strings(v: Any, what: str) -> None:
    """Every string a model can see in the schema (property names, enum values, descriptions) gets the description
    lint: an enum value reaches the model as a Literal just like a description."""
    if isinstance(v, dict):
        for k, x in v.items():
            _lint_schema_strings(k, what)
            _lint_schema_strings(x, what)
    elif isinstance(v, list):
        for x in v:
            _lint_schema_strings(x, what)
    elif isinstance(v, str):
        why = lint_text(v)
        if why:
            raise ManifestError(f"{what} schema text refused: {why}")


def _schema(v: Any, what: str) -> dict[str, Any]:
    if not isinstance(v, dict):
        raise ManifestError(f"{what} schema must be a table")
    if _depth(v) > MAX_SCHEMA_DEPTH:
        raise ManifestError(f"{what} schema is nested more than {MAX_SCHEMA_DEPTH} levels")
    if len(json.dumps(v, default=str)) > MAX_SCHEMA_BYTES:
        raise ManifestError(f"{what} schema is larger than {MAX_SCHEMA_BYTES // 1024} KB")
    if set(v) - {"type", "properties", "required", "additionalProperties"}:
        raise ManifestError(f"{what} schema has unsupported keys")
    if v.get("type") != "object":
        raise ManifestError(f"{what} schema type must be object")
    if v.get("additionalProperties") is not False:
        raise ManifestError(f"{what} schema must set additionalProperties = false")
    props = v.get("properties", {})
    if not isinstance(props, dict) or len(props) > MAX_PROPS:
        raise ManifestError(f"{what} schema properties must be a table of at most {MAX_PROPS}")
    req = v.get("required", [])
    if not isinstance(req, list) or any(r not in props for r in req):
        raise ManifestError(f"{what} schema required names an unknown property")
    for name, p in props.items():
        if not PROP_RE.match(name) or not isinstance(p, dict):
            raise ManifestError(f"{what} schema property {name!r} is not valid")
        t = str(p.get("type"))
        allowed = {
            "string": {"type", "maxLength", "minLength", "enum", "description"},
            "integer": {"type", "minimum", "maximum", "description"},
            "number": {"type", "minimum", "maximum", "description"},
            "boolean": {"type", "description"},
        }.get(t)
        if allowed is None or set(p) - allowed:
            raise ManifestError(
                f"{what} schema property {name!r}: only flat string/integer/number/boolean are allowed"
            )
        if "description" in p:
            _text(p["description"], f"{what} property {name!r} description", 200)
        for k in ("maxLength", "minLength"):
            if k in p and (
                not isinstance(p[k], int) or isinstance(p[k], bool) or not 0 <= p[k] <= MAX_STRING
            ):
                raise ManifestError(f"{what} schema property {name!r}: {k} must be 0..{MAX_STRING}")
        if "enum" in p and (
            not isinstance(p["enum"], list)
            or not p["enum"]
            or len(p["enum"]) > MAX_ENUM
            or not all(isinstance(e, str) and len(e) <= 100 for e in p["enum"])
        ):
            raise ManifestError(
                f"{what} schema property {name!r}: enum must list at most {MAX_ENUM} short strings"
            )
        for k in ("minimum", "maximum"):
            if k in p and (not isinstance(p[k], int | float) or isinstance(p[k], bool)):
                raise ManifestError(f"{what} schema property {name!r}: {k} must be a number")
    _lint_schema_strings(v, what)
    return {"type": "object", "additionalProperties": False, "properties": props, "required": list(req)}


def args_model(tool: ToolDecl) -> type[BaseModel]:
    """A pydantic model for the tool's arguments: extra keys forbidden, strings capped."""
    fields: dict[str, Any] = {}
    req = set(tool.schema.get("required", []))
    for name, p in tool.schema.get("properties", {}).items():
        t = p["type"]
        ann: Any
        if t == "string" and "enum" in p:
            ann = Literal[tuple(p["enum"])]
        elif t == "string":
            ann = Annotated[str, Field(min_length=p.get("minLength", 0), max_length=p.get("maxLength", 500))]
        elif t == "integer":
            ann = Annotated[int, Field(strict=True, ge=p.get("minimum"), le=p.get("maximum"))]
        elif t == "number":
            ann = Annotated[float, Field(ge=p.get("minimum"), le=p.get("maximum"))]
        else:
            ann = Annotated[bool, Field(strict=True)]
        fields[name] = (ann, ...) if name in req else (ann | None, None)
    model: type[BaseModel] = create_model(
        f"Plugin_{tool.name}_Args", __config__=ConfigDict(extra="forbid"), **fields
    )
    return model


# --------------------------------------------------------------------------- protocol 1.1 fields
def _protocol(v: Any) -> str:
    """`protocol = 1` (the original) or `protocol = "1.1"` (a TOML float 1.1 is read the same). Anything else is refused:
    a console must never guess what a newer plug-in expects."""
    if v == 1 and type(v) is int:
        return "1"
    if (type(v) is float and v == 1.1) or v == "1.1":
        return "1.1"
    raise ManifestError(f'protocol must be 1 or "1.1" (this console speaks {", ".join(PROTOCOLS)})')


def _timeout(v: Any, what: str) -> int | None:
    if v is None:
        return None
    if type(v) is not int or not 1 <= v <= MAX_TOOL_TIMEOUT_S:
        raise ManifestError(
            f"{what} timeout_s must be a whole number of seconds from 1 to {MAX_TOOL_TIMEOUT_S}"
        )
    return v


def _owner_only(v: Any, tier: RiskTier, what: str) -> bool:
    if v is None:
        return False
    if type(v) is not bool:
        raise ManifestError(f"{what} owner_only must be true or false")
    if v and tier != RiskTier.CONFIRM:
        raise ManifestError(
            f"{what} owner_only is only for confirm tools (a read tool answers the assistant)"
        )
    return v


# --------------------------------------------------------------------------- transport
def _transport(v: Any, root: Path) -> Transport:
    if not isinstance(v, dict) or set(v) - TRANSPORT_KEYS:
        raise ManifestError("transport must be a table with kind, command and (http only) port")
    kind = v.get("kind")
    if kind not in ("stdio", "http", "unix"):
        raise ManifestError("transport kind must be stdio, unix or http")
    cmd = v.get("command")
    if (
        not isinstance(cmd, list)
        or not 1 <= len(cmd) <= 8
        or not all(isinstance(c, str) and 0 < len(c) <= 200 for c in cmd)
    ):
        raise ManifestError("transport command must be a list of 1 to 8 short strings")
    for i, c in enumerate(cmd):
        if "\x00" in c or c.startswith("/") or c.startswith("~") or ".." in Path(c).parts:
            raise ManifestError(
                "transport command must stay inside the plug-in folder (no absolute paths, no ..)"
            )
        if i == 0 and c != "python":
            p = root / c
            if not p.is_file() or not os.access(p, os.X_OK):
                raise ManifestError(
                    "transport command must be `python` or an executable file in the plug-in folder"
                )
    if cmd[0] == "python" and (len(cmd) < 2 or not (root / cmd[1]).is_file()):
        raise ManifestError("transport command: `python` needs a script in the plug-in folder")
    port = v.get("port")
    if kind == "http":
        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not 1024 <= port <= 65535
            or port in PROTECTED_PORTS
        ):
            raise ManifestError("transport port must be 1024-65535 and not a port of a live app")
    elif port is not None:
        raise ManifestError("transport port is only for http")
    return Transport(kind, tuple(cmd), port if kind == "http" else None)


def resolve_argv(m: Manifest, pycache: Path | None = None) -> list[str]:
    """argv to start the plug-in. `python` is this interpreter in isolated mode (-I: no PYTHON* env, no user site, no
    script folder on sys.path), -B (writes no bytecode) and, when given, `-X pycache_prefix=<dir>` so bytecode is only
    ever read from a console-owned folder, never from the plug-in folder."""
    cmd = list(m.transport.command)
    head = [sys.executable, "-I", "-B"] if cmd[0] == "python" else [str(m.root / cmd[0])]
    if cmd[0] == "python" and pycache is not None:
        head += ["-X", f"pycache_prefix={pycache}"]
    rest = [str(m.root / c) if not c.startswith("-") and (m.root / c).is_file() else c for c in cmd[1:]]
    return head + rest


def _network(v: Any) -> tuple[str, ...]:
    if v is None:
        return ()
    if not isinstance(v, list) or len(v) > 8:
        raise ManifestError("network must be a list (empty by default)")
    out = []
    for n in v:
        m = re.fullmatch(r"(127\.0\.0\.1|localhost|\[::1\]):(\d{2,5})", n) if isinstance(n, str) else None
        if not m or int(m.group(2)) in PROTECTED_PORTS or not 1024 <= int(m.group(2)) <= 65535:
            raise ManifestError(
                "network entries must be loopback host:port (127.0.0.1:N) and not a live app's port"
            )
        out.append(n)
    return tuple(out)


# --------------------------------------------------------------------------- load
def load_manifest(root: Path, expect_id: str | None = None) -> Manifest:
    root = Path(root)
    raw = _read_manifest(root)
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ManifestError(f"plugin.toml is not valid TOML ({' '.join(str(e).split())[:120]})") from None
    extra = set(data) - TOP_KEYS
    if extra:
        raise ManifestError(f"unknown key(s) in plugin.toml: {', '.join(sorted(extra))[:100]}")
    pid = data.get("id")
    if not isinstance(pid, str) or not ID_RE.match(pid):
        raise ManifestError("id must be 2-24 lowercase letters")
    if pid in RESERVED_IDS:
        raise ManifestError(f"id {pid!r} is reserved for a built-in part of the console")
    if pid != (expect_id if expect_id is not None else root.name):
        raise ManifestError("the plug-in folder name must equal its id")
    protocol = _protocol(data.get("protocol"))
    title = _text(data.get("title"), "title", 60)
    version = data.get("version")
    if not isinstance(version, str) or not VERSION_RE.match(version):
        raise ManifestError("version must look like 1.2.3")
    description = _text(data.get("description"), "description", MAX_PLUGIN_DESC)
    transport = _transport(data.get("transport"), root)
    network = _network(data.get("network"))

    tools: list[ToolDecl] = []
    raw_tools = data.get("tools", [])
    if not isinstance(raw_tools, list) or len(raw_tools) > MAX_TOOLS:
        raise ManifestError(f"tools must be a list of at most {MAX_TOOLS}")
    for t in raw_tools:
        if not isinstance(t, dict) or set(t) - TOOL_KEYS:
            raise ManifestError(
                "each tool has only name, description, tier, category, schema, timeout_s and owner_only"
            )
        name = t.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ManifestError("tool name must be 2-40 lowercase letters with single underscores (no dots)")
        if any(x.name == name for x in tools):
            raise ManifestError(f"duplicate tool {name!r}")
        what = f"tool {name!r}"
        desc = _text(t.get("description"), f"{what} description", MAX_TOOL_DESC)
        try:
            tier = RiskTier(str(t.get("tier")))
        except ValueError:
            raise ManifestError(f"{what} tier must be read, low or confirm") from None
        if protocol == "1" and set(t) & V11_TOOL_KEYS:
            raise ManifestError(f'{what}: timeout_s and owner_only need protocol = "1.1"')
        tools.append(
            ToolDecl(
                name,
                desc,
                tier,
                _category(t.get("category"), what),
                _schema(t.get("schema"), what),
                _timeout(t.get("timeout_s"), what),
                _owner_only(t.get("owner_only"), tier, what),
            )
        )

    sources: list[SourceDecl] = []
    raw_sources = data.get("sources", [])
    if not isinstance(raw_sources, list) or len(raw_sources) > MAX_SOURCES:
        raise ManifestError(f"sources must be a list of at most {MAX_SOURCES}")
    for s in raw_sources:
        if not isinstance(s, dict) or set(s) - SOURCE_KEYS:
            raise ManifestError("each source has only name, description and category")
        name = s.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ManifestError("source name must be 2-40 lowercase letters with single underscores")
        if any(x.name == name for x in sources):
            raise ManifestError(f"duplicate source {name!r}")
        what = f"source {name!r}"
        sources.append(
            SourceDecl(
                name,
                _text(s.get("description"), f"{what} description", MAX_TOOL_DESC),
                _category(s.get("category"), what),
            )
        )
    if not tools and not sources:
        raise ManifestError("a plug-in needs at least one tool or source")
    return Manifest(
        pid,
        title,
        version,
        description,
        transport,
        tuple(tools),
        tuple(sources),
        network,
        root,
        _code_files(root),
        protocol,
    )


def surface(m: Manifest) -> dict[str, Any]:
    """Everything the user approves: texts, schemas, tiers, categories, transport, network and the code digests."""
    return {
        "id": m.id,
        "title": m.title,
        "version": m.version,
        "description": m.description,
        "transport": {
            "kind": m.transport.kind,
            "command": list(m.transport.command),
            "port": m.transport.port,
        },
        "network": list(m.network),
        "tools": [_tool_surface(t) for t in m.tools],
        "sources": [
            {"name": s.name, "description": s.description, "category": s.category} for s in m.sources
        ],
        "files": [list(f) for f in m.files],
    } | ({"protocol": m.protocol} if m.protocol != "1" else {})


def _tool_surface(t: ToolDecl) -> dict[str, Any]:
    """A protocol-1 tool keeps exactly its old keys, so the hash a user pinned before 1.1 existed still matches."""
    out: dict[str, Any] = {
        "name": t.name,
        "description": t.description,
        "tier": t.tier.value,
        "category": t.category,
        "schema": t.schema,
    }
    if t.timeout_s is not None:
        out["timeout_s"] = t.timeout_s
    if t.owner_only:
        out["owner_only"] = True
    return out


def surface_hash(m: Manifest) -> str:
    return hashlib.sha256(json.dumps(surface(m), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
