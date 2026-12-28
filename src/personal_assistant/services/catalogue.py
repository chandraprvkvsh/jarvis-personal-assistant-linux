"""Load and check services.toml: the one list of services Jarvis runs in the background.

Standard library only: the jarvis-console installer runs this module with a plain `python3` (no venv yet) to print
what it would set up. Raises CatalogueError with one line naming the service and key on any bad entry.

Rules the loader enforces (each has a test):
- kinds are process | docker-compose; commands are argv lists (never a shell string, never a shell as the program);
- ports are 1024-65535 and never one of the user's live ports, the offset test install (28765-28780) or the test
  sandbox (28450-28499) unless `sandbox = true` is set at the top of the file (tests only);
- docker-compose services name an allow-listed project: `jarvis-*`; never `homepage` or `project-wellbeing*`;
- dependencies exist and have no cycle; start order is a stable topological order.
"""

from __future__ import annotations

import os
import re
import sys
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

KINDS = ("process", "docker-compose")
RESTARTS = ("always", "on-failure", "no")
HOST = "127.0.0.1"
# the user's live apps and containers (never ours), plus Ollama
LIVE_PORTS = frozenset({8765, 8766, 8767, 8768, 8769, 8770, 8780, 8790, 3000, 5433, 8888, 11434})
OFFSET_INSTALL = range(28765, 28781)  # the user's offset test install
SANDBOX = range(28450, 28500)  # tests and `pa services smoke --sandbox`
PROTECTED_CONTAINERS = frozenset({"homepage", "project-wellbeing-searxng-1", "project-wellbeing-db-1"})
PROJECT_RE = re.compile(r"\Ajarvis-[a-z0-9][a-z0-9-]{0,40}\Z")
NAME_RE = re.compile(r"\A[a-z][a-z0-9-]{0,31}\Z")
ENV_RE = re.compile(r"\A[A-Z_][A-Z0-9_]{0,63}\Z")
UNIT_RE = re.compile(r"\A[A-Za-z0-9@._-]{1,80}\.service\Z")
_KEYS = frozenset(
    {
        "title", "kind", "command", "port", "port_env", "health", "sibling", "data_dir", "depends_on", "wants",
        "restart", "start_at_login", "secrets", "project", "compose", "provided_by", "session_env", "env",
        "conflicts_with_units", "enabled", "cwd", "env_files", "setup", "secret_files",
        "start_without_after",
    }
)  # fmt: skip


class CatalogueError(ValueError):
    """A bad services.toml (or override). One line, names the service and key."""


@dataclass(frozen=True)
class Defaults:
    restart: str = "always"
    backoff_initial: float = 1.0
    backoff_max: float = 60.0
    stable_after: float = 60.0
    health_timeout: float = 60.0
    dependency_timeout: float = 120.0
    # seconds a service that WAS healthy may stay silent before it is restarted (one missed 2 s probe used to
    # restart it at once, the assistant, busy for a few seconds, lost every window's sign-in)
    unhealthy_after: float = 20.0


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    title: str
    kind: str
    command: tuple[str, ...] = ()
    port: int | None = None
    port_env: str | None = None
    health: str | None = None
    sibling: str | None = None
    data_dir: str | None = None
    depends_on: tuple[str, ...] = ()
    wants: tuple[str, ...] = ()
    restart: str = "always"
    start_at_login: bool = True
    secrets: tuple[str, ...] = ()
    project: str | None = None
    compose: tuple[str, ...] = ()
    provided_by: str | None = None
    session_env: bool = False
    env: tuple[tuple[str, str], ...] = ()
    conflicts_with_units: tuple[str, ...] = ()
    enabled: bool = True
    cwd: str | None = None
    env_files: tuple[
        str, ...
    ] = ()  # extra 0600 env files written by the app's own setup (docker: --env-file)
    setup: str | None = None  # the one-time setup command, shown as the fix when its files are missing
    # NAME -> a raw 0600 file holding just that value, shared with another tool (SearXNG: the console's secret_key)
    secret_files: tuple[tuple[str, str], ...] = ()
    # seconds it waits for depends_on, then it starts without them (degraded). None: it waits until they run
    start_without_after: float | None = None

    @property
    def health_url(self) -> str | None:
        if self.port is None or self.health is None:
            return None
        return f"http://{HOST}:{self.port}{self.health}"

    @property
    def env_file_name(self) -> str:
        return f"{self.name}.env"


@dataclass(frozen=True)
class Catalogue:
    services: dict[str, ServiceSpec]
    defaults: Defaults = field(default_factory=Defaults)
    sandbox: bool = False
    source: str = ""

    def get(self, name: str) -> ServiceSpec:
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise CatalogueError("not a valid service name")
        try:
            return self.services[name]
        except KeyError:
            raise CatalogueError(f"unknown service {name!r} (see `pa services status`)") from None

    def names(self) -> list[str]:
        return list(self.services)

    def order(self, names: list[str] | None = None) -> list[str]:
        """Start order: dependencies (and wanted services that are in the set) first, catalogue order otherwise."""
        wanted = set(self.services if names is None else names)
        for n in list(wanted):  # pull in hard dependencies
            stack = [n]
            while stack:
                for d in self.services[stack.pop()].depends_on:
                    if d not in wanted:
                        wanted.add(d)
                        stack.append(d)
        out: list[str] = []
        seen: set[str] = set()

        def visit(n: str) -> None:
            if n in seen:
                return
            seen.add(n)
            s = self.services[n]
            for d in (*s.depends_on, *s.wants):
                if d in wanted:
                    visit(d)
            if s.provided_by and s.provided_by in wanted:
                visit(s.provided_by)
            out.append(n)

        for n in self.services:
            if n in wanted:
                visit(n)
        return out

    def dependents(self, name: str) -> list[str]:
        return [s.name for s in self.services.values() if name in s.depends_on or s.provided_by == name]

    def sibling_ports(self) -> dict[str, str]:
        """PA_PORT_<SIBLING> (environment strings) for every service with a sibling name: how Jarvis's adapters find
        each app."""
        out: dict[str, str] = {}
        for s in self.services.values():
            if s.sibling and s.port is not None:
                out[f"PA_PORT_{s.sibling.upper()}"] = str(s.port)
        return out


def _bad(name: str, key: str, why: str) -> CatalogueError:
    return CatalogueError(f"[service.{name}] {key}: {why}")


def port_refusal(port: int, *, sandbox: bool) -> str | None:
    if port in LIVE_PORTS:
        return f"port {port} belongs to one of the owner's live apps"
    if port in OFFSET_INSTALL:
        return f"port {port} is in the offset test install's range 28765-28780"
    if port in SANDBOX and not sandbox:
        return f"port {port} is in the test sandbox range 28450-28499"
    if not sandbox and port not in SANDBOX and not 28000 <= port <= 28999:
        return f"port {port} is outside Jarvis's production range 28000-28999"
    if sandbox and port not in SANDBOX:
        return f"a sandbox catalogue may only use ports 28450-28499 (got {port})"
    return None


def project_refusal(project: str, *, sandbox: bool) -> str | None:
    if project.startswith(("project-wellbeing", "homepage")) or project in PROTECTED_CONTAINERS:
        return f"{project} is one of the owner's own compose projects; never touched"
    if not PROJECT_RE.match(project):
        return "must look like jarvis-<name> (lowercase letters, digits, dashes)"
    if sandbox != project.startswith("jarvis-bg-test"):
        return "sandbox catalogues use jarvis-bg-test* projects only, production never does"
    return None


def _strs(name: str, key: str, v: Any, *, allow_empty: bool = True) -> tuple[str, ...]:
    if not isinstance(v, list) or not all(isinstance(x, str) and x and "\x00" not in x for x in v):
        raise _bad(name, key, "must be a list of non-empty strings")
    if not allow_empty and not v:
        raise _bad(name, key, "must not be empty")
    return tuple(v)


def _parse_service(name: str, tbl: dict[str, Any], d: Defaults, *, sandbox: bool) -> ServiceSpec:
    if not NAME_RE.match(name):
        raise CatalogueError(f"[service.{name[:40]}]: not a valid service name")
    unknown = sorted(set(tbl) - _KEYS)
    if unknown:
        raise _bad(name, unknown[0], "unknown key")
    kw: dict[str, Any] = {"name": name, "restart": d.restart}
    for key, v in tbl.items():
        if key in (
            "title",
            "health",
            "sibling",
            "data_dir",
            "port_env",
            "project",
            "provided_by",
            "cwd",
            "setup",
        ):
            if not isinstance(v, str) or not v or len(v) > 300 or "\n" in v or "\x00" in v:
                raise _bad(name, key, "must be a short one-line string")
            kw[key] = v
        elif key == "kind":
            if v not in KINDS:
                raise _bad(name, key, f"must be one of {', '.join(KINDS)}")
            kw[key] = v
        elif key == "restart":
            if v not in RESTARTS:
                raise _bad(name, key, f"must be one of {', '.join(RESTARTS)}")
            kw[key] = v
        elif key in ("start_at_login", "session_env", "enabled"):
            if not isinstance(v, bool):
                raise _bad(name, key, "must be true or false")
            kw[key] = v
        elif key == "port":
            if isinstance(v, bool) or not isinstance(v, int) or not 1024 <= v <= 65535:
                raise _bad(name, key, "must be an integer from 1024 to 65535")
            kw[key] = v
        elif key == "start_without_after":
            if isinstance(v, bool) or not isinstance(v, int | float) or not 0 <= v <= 600:
                raise _bad(name, key, "must be a number of seconds from 0 to 600")
            kw[key] = float(v)
        elif key == "command":
            if isinstance(v, str):
                raise _bad(name, key, "must be a list of strings, not a shell string")
            cmd = _strs(name, key, v, allow_empty=False)
            if Path(cmd[0]).name in {"sh", "bash", "zsh", "dash", "fish", "ksh", "csh", "tcsh"}:
                raise _bad(name, key, "a shell is not allowed as the program")
            kw[key] = cmd
        elif key in ("depends_on", "wants", "compose", "conflicts_with_units", "env_files"):
            kw[key] = _strs(name, key, v)
        elif key == "secrets":
            vals = _strs(name, key, v)
            if not all(ENV_RE.match(x) for x in vals):
                raise _bad(name, key, "must be environment variable names like MY_SECRET")
            kw[key] = vals
        elif key == "secret_files":
            if not isinstance(v, dict) or not all(
                isinstance(k, str)
                and ENV_RE.match(k)
                and isinstance(x, str)
                and x.startswith("{")
                and "\x00" not in x
                for k, x in v.items()
            ):
                raise _bad(name, key, 'must be a table of NAME = "{data}/..." (a placeholder path)')
            kw[key] = tuple(sorted(v.items()))
        elif key == "env":
            if not isinstance(v, dict) or not all(
                isinstance(k, str) and ENV_RE.match(k) and isinstance(x, str) and "\x00" not in x
                for k, x in v.items()
            ):
                raise _bad(name, key, 'must be a table of NAME = "value"')
            kw[key] = tuple(sorted(v.items()))
    for req in ("title", "kind"):
        if req not in kw:
            raise _bad(name, req, "is required")
    s = ServiceSpec(**kw)
    if any(k not in s.secrets for k, _ in s.secret_files):
        raise _bad(name, "secret_files", "every name must also be listed in secrets")
    if s.port_env and not ENV_RE.match(s.port_env):
        raise _bad(name, "port_env", "must look like MY_PORT")
    if s.health is not None and (not s.health.startswith("/") or re.search(r"[\s\x00-\x1f]", s.health)):
        raise _bad(name, "health", "must be a URL path starting with /")
    if s.health and s.port is None:
        raise _bad(name, "health", "needs a port")
    if s.port is not None and (why := port_refusal(s.port, sandbox=sandbox)):
        raise _bad(name, "port", why)
    if s.data_dir is not None and ("/" in s.data_dir or s.data_dir in (".", "..")):
        raise _bad(name, "data_dir", "must be a folder name under the data home, not a path")
    if any(not UNIT_RE.match(u) for u in s.conflicts_with_units):
        raise _bad(name, "conflicts_with_units", "must be unit names like other.service")
    if s.kind == "process":
        if s.provided_by:
            if s.command:
                raise _bad(name, "command", "a service provided_by another has no command of its own")
        elif not s.command:
            raise _bad(name, "command", "a process service needs a command")
        if s.project or s.compose:
            raise _bad(name, "project", "only docker-compose services have a project")
        if (
            s.port is not None
            and not s.provided_by
            and not (any("{port}" in a for a in s.command) or s.port_env)
        ):
            raise _bad(name, "command", "has a port but does not pass it: use {port} in command, or port_env")
    else:
        if not s.project:
            raise _bad(name, "project", "a docker-compose service needs a project")
        if why := project_refusal(s.project, sandbox=sandbox):
            raise _bad(name, "project", why)
        if not s.compose:
            raise _bad(name, "compose", "a docker-compose service needs at least one compose file")
        if s.command:
            raise _bad(
                name, "command", "a docker-compose service is started with docker compose, not a command"
            )
    return s


def _defaults(tbl: Any) -> Defaults:
    if tbl is None:
        return Defaults()
    if not isinstance(tbl, dict):
        raise CatalogueError("[defaults] must be a table")
    d = Defaults()
    kw: dict[str, Any] = {}
    for k, v in tbl.items():
        if k == "restart":
            if v not in RESTARTS:
                raise CatalogueError(f"[defaults] restart: must be one of {', '.join(RESTARTS)}")
            kw[k] = v
        elif k in ("backoff_initial", "backoff_max", "stable_after", "health_timeout", "dependency_timeout",
                   "unhealthy_after"):  # fmt: skip
            if isinstance(v, bool) or not isinstance(v, int | float) or not 0 < v <= 3600:
                raise CatalogueError(f"[defaults] {k}: must be a number of seconds from 0 to 3600")
            kw[k] = float(v)
        else:
            raise CatalogueError(f"[defaults] {k}: unknown key")
    return replace(d, **kw)


def parse(text: str, *, source: str = "services.toml", override: str | None = None) -> Catalogue:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise CatalogueError(f"{source} is not valid TOML: {e}") from None
    if data.get("version") != 1:
        raise CatalogueError(f"{source}: version must be 1")
    sandbox = data.get("sandbox", False)
    if not isinstance(sandbox, bool):
        raise CatalogueError(f"{source}: sandbox must be true or false")
    raw = data.get("service")
    if not isinstance(raw, dict) or not raw:
        raise CatalogueError(f"{source}: no [service.<name>] tables")
    tables: dict[str, dict[str, Any]] = {k: dict(v) for k, v in raw.items() if isinstance(v, dict)}
    if len(tables) != len(raw):
        raise CatalogueError(f"{source}: every [service.<name>] must be a table")
    if override:
        try:
            odata = tomllib.loads(override)
        except tomllib.TOMLDecodeError as e:
            raise CatalogueError(f"override services.toml is not valid TOML: {e}") from None
        if set(odata) - {"service"}:
            raise CatalogueError("override services.toml: only [service.<name>] tables may be overridden")
        for name, tbl in (odata.get("service") or {}).items():
            if name not in tables:
                raise CatalogueError(
                    f"override: unknown service {name!r} (overrides change existing services only)"
                )
            if not isinstance(tbl, dict):
                raise CatalogueError(f"override [service.{name}] must be a table")
            tables[name].update(tbl)
    d = _defaults(data.get("defaults"))
    services = {n: _parse_service(n, t, d, sandbox=sandbox) for n, t in tables.items()}
    for s in services.values():
        for key, refs in (("depends_on", s.depends_on), ("wants", s.wants)):
            for r in refs:
                if r not in services:
                    raise _bad(s.name, key, f"unknown service {r!r}")
                if r == s.name:
                    raise _bad(s.name, key, "a service cannot depend on itself")
        if s.provided_by:
            host = services.get(s.provided_by)
            if host is None or host.kind != "process" or host.provided_by:
                raise _bad(s.name, "provided_by", "must name a process service with its own command")
            if host.port != s.port:
                raise _bad(s.name, "port", f"must equal the port of {s.provided_by} ({host.port})")
    ports: dict[int, str] = {}
    for s in services.values():
        if s.port is not None and not s.provided_by:
            if s.port in ports:
                raise _bad(s.name, "port", f"{s.port} is already used by {ports[s.port]}")
            ports[s.port] = s.name
    _check_cycles(services)
    return Catalogue(services, d, sandbox, source)


def _check_cycles(services: dict[str, ServiceSpec]) -> None:
    state: dict[str, int] = {}

    def walk(n: str, path: list[str]) -> None:
        if state.get(n) == 2:
            return
        if state.get(n) == 1:
            raise CatalogueError("dependency cycle: " + " -> ".join([*path[path.index(n) :], n]))
        state[n] = 1
        s = services[n]
        for d in (*s.depends_on, *s.wants, *((s.provided_by,) if s.provided_by else ())):
            walk(d, [*path, n])
        state[n] = 2

    for n in services:
        walk(n, [])


def builtin_path() -> Path:
    return Path(__file__).with_name("services.toml")


def config_home() -> Path:
    return config_base() / "jarvis"


def load(path: Path | None = None) -> Catalogue:
    """JARVIS_SERVICES_FILE (a whole catalogue, tests and the sandbox smoke) or the built-in one, plus the user's
    ~/.config/jarvis/services.toml overrides (not applied to a JARVIS_SERVICES_FILE catalogue)."""
    env = os.environ.get("JARVIS_SERVICES_FILE", "").strip()
    src = path or (Path(env) if env else builtin_path())
    try:
        text = src.read_text()
    except OSError as e:
        raise CatalogueError(f"cannot read {src}: {e.strerror or type(e).__name__}") from None
    override = None
    if path is None and not env:
        op = config_home() / "services.toml"
        try:
            override = op.read_text()
        except FileNotFoundError:
            override = None
        except OSError as e:
            raise CatalogueError(f"cannot read {op}: {e.strerror or type(e).__name__}") from None
    return parse(text, source=str(src), override=override)


# ---- placeholders --------------------------------------------------------------------------------------------------
def suite_dir() -> Path:
    env = os.environ.get("JARVIS_SUITE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return (
        Path(__file__).resolve().parents[3]
    )  # this repository (src/personal_assistant/services/catalogue.py)


def repos_dir() -> Path:
    env = os.environ.get("JARVIS_REPOS_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    raw = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(raw) if raw and os.path.isabs(raw) else Path.home() / ".local" / "share"
    return base / "jarvis" / "repos"


def wellbeing_dir() -> Path:
    """Project Wellbeing's checkout: JARVIS_WELLBEING_DIR, else a clone next to this repository, else {repos}."""
    env = os.environ.get("JARVIS_WELLBEING_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    for root in (suite_dir().parent, suite_dir().parent.parent):
        cand = root / "project-wellbeing"
        if (cand / "docker-compose.yml").is_file():
            return cand
    return repos_dir() / "project-wellbeing"


def bin_dir() -> Path:
    env = os.environ.get("JARVIS_BIN_DIR", "").strip()
    return Path(env).expanduser() if env else Path(sys.executable).parent


def data_base() -> Path:
    raw = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(raw) if raw and os.path.isabs(raw) else Path.home() / ".local" / "share"


def config_base() -> Path:
    """$XDG_CONFIG_HOME when it is an absolute path, else ~/.config: the same rule as paths.user_config_home
    , written out here because this module must stay standard library only (importing
     personal_assistant.paths pulls in platformdirs, which a fresh machine does not have before the venv exists, so
     an installer could not read the catalogue). A test keeps the two in step."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    return Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".config"


def expand(value: str, spec: ServiceSpec) -> str:
    out = value.replace("{bin}", str(bin_dir())).replace("{suite}", str(suite_dir()))
    out = out.replace("{config}", str(config_base())).replace("{data}", str(data_base()))
    if "{wellbeing}" in out:
        out = out.replace("{wellbeing}", str(wellbeing_dir()))
    out = out.replace("{repos}", str(repos_dir())).replace("{host}", HOST)
    return out.replace("{port}", str(spec.port) if spec.port is not None else "")


def argv(spec: ServiceSpec) -> list[str]:
    return [expand(a, spec) for a in spec.command]


def compose_files(spec: ServiceSpec) -> list[Path]:
    return [Path(expand(c, spec)) for c in spec.compose]


def extra_env_files(spec: ServiceSpec) -> list[Path]:
    return [Path(expand(c, spec)) for c in spec.env_files]
