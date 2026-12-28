"""The service manifest: what the Jarvis Console can start, stop, check and open.

Built-in defaults, plus an optional `[console.services.<id>]` table in config.toml:

    [console]
    allow_live_ports = false          # true: may use the live-app ports (8765-8768 ...); see supervisor.py

    [console.services.planner]
    enabled = true
    port = 8765
    argv = ["momentum", "serve", "--port", "{port}"]   # a list, never a shell string
    cwd = "/some/dir"
    health = "/api/health"

    [console.services.wellbeing]       # started only by a command you supply
    argv = ["/path/to/start-wellbeing"]
    port_fixed = true                  # the command picks its own port; it can then never run on a shifted port
    daemonizes = true                  # its launcher detaches (setsid) and exits: the console may adopt the daemon
                                       # that then listens on its port (off: only our own descendants count)

    [console]
    autostart = ["voicelog"]             # `pa console up all` starts the core apps plus these (default: core only)

`{port}` and `{host}` in argv are filled in by the supervisor. A service that has a port must carry it: `{port}` in
argv, or `port_env = "NAME"` (the supervisor sets that environment variable to the port), or `port_fixed = true`
(the command chooses the port itself; the console then refuses to start it on a shifted port). A bad table raises
ConsoleConfigError with one line.

Trust: `[console.services]` is owner-trusted input. It names commands that run as you. This module lints it but does not
sandbox it; keep config.toml owner-only (mode 0600) and the console warns when it is group- or world-writable.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from personal_assistant import paths, ports
from personal_assistant.security.consent import CATEGORIES

ID_RE = re.compile(r"\A[a-z][a-z0-9_-]{0,31}\Z")  # \Z, not $: `$` also matches before a final newline
KINDS = ("core", "optional", "tool", "desk")
RISKS = ("low",)  # starting a local service is a low action (it is still logged); nothing here is higher
SHELLS = frozenset({"sh", "bash", "zsh", "dash", "fish", "ksh", "csh", "tcsh"})


def _lint_command(exe: str) -> bool:
    """True when `exe` names a shell. This is a lint, not a defence: config is owner-trusted input and this does not
    sandbox it (a user-written script, `env`, or `python -c` can still run anything). It only catches the common
    mistake of putting a shell string where a program belongs."""
    return Path(exe).name in SHELLS


_ALLOWED_KEYS = frozenset(
    {
        "enabled",
        "title",
        "kind",
        "argv",
        "cwd",
        "port",
        "health",
        "open_path",
        "data_env",
        "data_dir",
        "env_allow",
        "install_hint",
        "port_env",
        "port_fixed",
        "needs_model",
        "consent_category",
        "managed",
        "daemonizes",
        "compose_file",
    }
)
MANAGED = ("console", "external")
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")


class ConsoleConfigError(ValueError):
    """A bad `[console]` table. The message is one line and names the key."""


class ConsoleError(Exception):
    """A user-facing, one-line refusal (unknown id, bad port offset ...)."""


@dataclass(frozen=True)
class Service:
    id: str
    title: str
    kind: str
    argv: tuple[str, ...]  # empty: the console never starts it (you run it yourself, or supply a command)
    cwd: Path | None
    port: int | None  # the manifest port, before any PA_CONSOLE_PORT_OFFSET
    health: str = "/"
    open_path: str = "/"
    data_env: str | None = None  # env var naming the service's data directory, set only with data_dir
    data_dir: Path | None = None
    env_allow: tuple[str, ...] = ()  # extra environment variable NAMES passed through to this service only
    risk: str = "low"
    needs_model: bool = False
    consent_category: str = (
        "general"  # for any content the app returns; the console itself returns only state
    )
    enabled: bool = True
    port_env: str | None = (
        None  # env var the supervisor sets to the effective port (for commands that read it)
    )
    port_fixed: bool = False  # the command picks its own port: never started on a shifted port
    install_hint: str = ""
    requires_dir: bool = False  # cwd must exist for the service to count as installed (static apps)
    managed: str = "console"  # "external": runs elsewhere (another container); state from its health URL only
    sibling: str | None = (
        None  # name in the sibling table (momentum, vitalis, business_hub): its PA_SIBLING_URL_<NAME>
    )
    daemonizes: bool = False  # opt-in: its launcher detaches (setsid) and exits; adopt the daemon on our port
    follows: str | None = None  # a companion of that service (same program folder, data and managed mode);
    # `up all` starts it after its leader, `down <leader>` stops it too, `ensure_running` restarts it (limited)
    # a Docker Compose project the console runs with `docker compose -p <project>` (see docker_service.py).
    # The project is fixed in code (never from config); only the compose file's location may be configured.
    compose_project: str | None = None
    compose_file: Path | None = None

    @property
    def docker(self) -> bool:
        return self.compose_project is not None

    @property
    def externally_managed(self) -> bool:
        return self.managed == "external"

    @property
    def external(self) -> bool:
        """No start command: the console can check and open it, never start or stop it."""
        return not self.argv and not self.docker

    def installed(self) -> bool:
        if self.docker:
            return (
                shutil.which("docker") is not None
                and self.compose_file is not None
                and self.compose_file.is_file()
            )
        if not self.argv:
            return True
        if self.cwd is not None and not self.cwd.is_dir():
            return False
        if self.requires_dir and self.cwd is None:
            return False
        exe = self.argv[0]
        if "/" in exe:
            p = Path(exe).expanduser()
            return p.is_file() and p.stat().st_mode & 0o111 != 0
        return shutil.which(exe) is not None

    def not_installed_message(self) -> str:
        hint = (
            self.install_hint
            or "install it, or set argv in [console.services." + self.id + "] in config.toml"
        )
        if self.docker:
            if shutil.which("docker") is None:
                return f"docker was not found. {hint}"
            return f"its compose file {self.compose_file} was not found. {hint}"
        # voicelog runs the console's own python; only its folder can be missing, never "python"
        if self.cwd is not None and not self.cwd.is_dir():
            return f"its folder {self.cwd} was not found. {hint}"
        if self.requires_dir and self.cwd is None:
            return f"its folder was not found (no projects folder is known). {hint}"
        return f"{self.argv[0] if self.argv else 'no command'} was not found. {hint}"


def projects_root() -> Path | None:
    """The folder holding the user's project checkouts: PA_CONSOLE_PROJECTS_ROOT, `[console] projects_root`,
    else inferred from where this package lives (.../projects/<this repository>/src/...)."""
    env = os.environ.get("PA_CONSOLE_PROJECTS_ROOT")
    if env:
        return Path(env).expanduser()
    cfg = _read_config().get("console")
    if isinstance(cfg, dict) and isinstance(cfg.get("projects_root"), str):
        return Path(cfg["projects_root"]).expanduser()
    cand = Path(__file__).resolve().parents[4]  # the folder this repository was cloned into
    if any((cand / name).is_dir() for name in ("momentum", "vitalis", "project-wellbeing", "voicelog")):
        return cand
    return None


def _read_config() -> dict[str, Any]:
    try:
        return tomllib.loads((paths.config_dir() / "config.toml").read_text())
    except OSError:
        return {}
    except tomllib.TOMLDecodeError as e:
        raise ConsoleConfigError(f"config.toml is not valid TOML: {e}") from None


def allow_live_ports_configured() -> bool:
    cfg = _read_config().get("console")
    return bool(isinstance(cfg, dict) and cfg.get("allow_live_ports") is True)


def _searxng_compose_file() -> Path | None:
    """deploy/searxng/docker-compose.yml of this checkout (editable install), else None."""
    cand = Path(__file__).resolve().parents[3] / "deploy" / "searxng" / "docker-compose.yml"
    return cand if cand.is_file() else None


def _builtin() -> dict[str, Service]:
    from personal_assistant.adapters.voicelog import voicelog_port

    root = projects_root()
    voicelog_dir = root / "voicelog" if root else None
    py = sys.executable
    hint_suite = "Install it into the environment that runs Jarvis: pip install -e ../momentum (or ../vitalis); see the README"
    hint_own = "This add-on app has no public release; see the README, Connect your apps"
    s: list[Service] = [
        Service(
            "planner",
            "Planner (momentum)",
            "core",
            ("momentum", "serve", "--port", "{port}"),
            None,
            ports.DEFAULT_PORTS["momentum"],
            health="/",
            install_hint=hint_suite,
        ),
        Service(
            "vitalis",
            "Vitalis (health)",
            "core",
            ("vitalis", "serve", "--port", "{port}"),
            None,
            ports.DEFAULT_PORTS["vitalis"],
            consent_category="health",
            install_hint=hint_suite,
        ),
        Service(
            "work",
            "Work (focus-shield + business-hub)",
            "core",
            ("work", "serve", "--port", "{port}"),
            None,
            8767,
            consent_category="startup",
            install_hint=hint_own,
        ),
        # Legacy standalone apps. Same ports the old suite used; off by default because `work` owns 8767.
        Service(
            "business_hub",
            "Business Hub (legacy)",
            "core",
            ("business-hub", "serve", "--port", "{port}"),
            None,
            ports.DEFAULT_PORTS["business_hub"],
            consent_category="startup",
            enabled=False,
            install_hint=hint_own,
        ),
        Service(
            "focus_shield",
            "Focus Shield (legacy)",
            "core",
            ("focus-shield", "serve", "--port", "{port}"),
            None,
            ports.DEFAULT_PORTS["focus_shield"],
            enabled=False,
            install_hint=hint_own,
        ),
        # The Planner's reminder clock. Without it nothing fires (no instance, no notification). No port; it shares the planner's database through the same data folder and environment.
        Service(
            "reminders",
            "Planner reminder clock (momentum daemon)",
            "core",
            ("momentum", "daemon"),
            None,
            None,
            install_hint=hint_suite,
            env_allow=REMINDER_ENV,
            follows="planner",
        ),
        # Optional: no default command. Postgres/Docker backed, started only by a command the user supplies.
        Service(  # the life logger, its own repo; offered once its `daybook` command is installed
            "daybook",
            "Daybook (life logger)",
            "core",
            ("daybook", "serve", "--port", "{port}"),
            None,
            ports.DEFAULT_PORTS["daybook"],
            health="/api/health",
            consent_category="health",  # raw entries: the cautious default (the query tool filters per entry)
            enabled=shutil.which("daybook") is not None,
            install_hint=hint_own,
        ),
        Service(
            "wellbeing",
            "Wellbeing (Postgres-backed)",
            "optional",
            (),
            None,
            ports.DEFAULT_PORTS["wellbeing"],
            consent_category="health",
            install_hint="set argv = [...] under [console.services.wellbeing] to the command that starts it",
        ),
        # Jarvis's own SearXNG: a Docker Compose project, loopback 28888. Never Project Wellbeing's (8888).
        Service(
            "searxng",
            "SearXNG search (Jarvis's own)",
            "optional",
            (),
            None,
            ports.DEFAULT_PORTS["searxng"],
            health="/healthz",
            install_hint="install Docker Engine with the compose plugin; the compose file is deploy/searxng/"
            "docker-compose.yml (or set compose_file under [console.services.searxng])",
            compose_project="jarvis-searxng",
            compose_file=_searxng_compose_file(),
        ),
        # Tools: command-line programs. start runs the command in the background (default: a harmless self-check).
        Service(
            "model-harness",
            "Model harness (mh)",
            "tool",
            ("mh", "doctor"),
            None,
            None,
            needs_model=True,
            install_hint="set argv under [console.services.model-harness] to your own endpoint check",
        ),
        Service(
            "tracefence",
            "TraceFence",
            "tool",
            ("tracefence", "--help"),
            None,
            None,
            install_hint="From github.com/chandraprvkvsh/tracefence: pip install -e .",
        ),
        Service(
            "jarvis-computer-use-agent",
            "Jarvis computer use",
            "tool",
            ("jarvis", "--help"),
            None,
            None,
            needs_model=True,
            install_hint="From github.com/chandraprvkvsh/jarvis-computer-use-agent: pip install -e .",
        ),
        # voicelog is a static browser app (index.html + JS): the console serves its folder on loopback.
        Service(
            "voicelog",
            "Voicelog (journal PWA)",
            "tool",
            (py, "-m", "http.server", "{port}", "--bind", "{host}"),
            voicelog_dir,
            voicelog_port(),  # PA_VOICELOG_PORT (default 8790), the same value the voicelog adapter uses
            needs_model=False,
            consent_category="general",
            requires_dir=True,
            install_hint="Optional add-on, not included and with no public release. Have it? Set cwd under [console.services.voicelog]",
        ),
        # The assistant's own desk.
        Service(
            "assistant",
            "Assistant desk",
            "desk",
            ("pa", "serve"),
            None,
            ports.ASSISTANT_DEFAULT_PORT,
            port_env="PA_PORT",  # `pa serve` reads its port from PA_PORT: the supervisor sets it, offset included
            health="/api/v1/health",
            needs_model=True,
            install_hint="From this repository: ./install.sh (or pip install -e .)",
        ),
    ]
    siblings = {"planner": "momentum", "vitalis": "vitalis", "work": "business_hub"}
    # External (read-only) mode is chosen explicitly: PA_CONSOLE_MODE=container (all three) or PA_CONSOLE_EXTERNAL=
    # planner,vitalis (service ids or sibling names). A PA_SIBLING_URL_<NAME> alone only points the adapters.
    container = os.environ.get("PA_CONSOLE_MODE", "").strip().lower() == "container"
    named = {n.strip().lower() for n in os.environ.get("PA_CONSOLE_EXTERNAL", "").split(",") if n.strip()}
    s = [
        replace(
            x,
            sibling=siblings[x.id],
            managed="external" if container or x.id in named or siblings[x.id] in named else "console",
        )
        if x.id in siblings
        else x
        for x in s
    ]
    for x in s:
        _check_port_carried(x.id, x)
    return _sync_followers({x.id: x for x in s}, {})


# the desktop session a notifier needs (D-Bus first, then notify-send); passed to the reminder clock ONLY
REMINDER_ENV = ("DBUS_SESSION_BUS_ADDRESS", "DISPLAY", "WAYLAND_DISPLAY")


def _follower_argv(leader: Service) -> tuple[str, ...] | None:
    """The leader's command with its `serve ...` tail replaced by `daemon` (same program, wherever it lives)."""
    if "serve" not in leader.argv:
        return None
    return (*leader.argv[: leader.argv.index("serve")], "daemon")


def _sync_followers(services: dict[str, Service], explicit: dict[str, set[str]]) -> dict[str, Service]:
    """A follower takes its leader's program folder, cwd, data folder and managed mode, unless config.toml set that key
    for the follower itself. Environment names the leader passes through are passed through too."""
    for sid, svc in list(services.items()):
        lead = services.get(svc.follows or "")
        if lead is None:
            continue
        own = explicit.get(sid, set())
        kw: dict[str, Any] = {}
        if "argv" not in own and (argv := _follower_argv(lead)) is not None:
            kw["argv"] = argv
        for key in ("cwd", "data_env", "data_dir", "managed"):
            if key not in own:
                kw[key] = getattr(lead, key)
        kw["env_allow"] = tuple(dict.fromkeys((*svc.env_allow, *lead.env_allow)))
        if "enabled" not in own:
            kw["enabled"] = lead.enabled and svc.enabled
        services[sid] = replace(svc, **kw)
    return services


def _check_port_carried(sid: str, svc: Service) -> None:
    """Structural guard: a startable service with a port must hand that port to its command, otherwise a shifted
    (test) run would start it on the manifest port while the console health-checks the shifted one."""
    if svc.argv and svc.port is not None and not svc.port_fixed:
        if not (any("{port}" in a for a in svc.argv) or svc.port_env):
            raise _bad(
                sid,
                "argv",
                "the service has a port but its command does not receive it: use {port} in argv, "
                'or port_env = "NAME", or port_fixed = true (the command picks its own port)',
            )


def _bad(sid: str, key: str, why: str) -> ConsoleConfigError:
    return ConsoleConfigError(f"[console.services.{sid}] {key}: {why}")


def _apply(base: Service | None, sid: str, tbl: dict[str, Any]) -> Service:
    unknown = sorted(set(tbl) - _ALLOWED_KEYS)
    if unknown:
        raise _bad(sid, unknown[0], f"unknown key (allowed: {', '.join(sorted(_ALLOWED_KEYS))})")
    if base is None:
        if "title" not in tbl or "argv" not in tbl:
            raise _bad(sid, "title/argv", "a new service needs both title and argv")
        base = Service(sid, str(tbl["title"]), "tool", (), None, None)
    kw: dict[str, Any] = {}
    for key, value in tbl.items():
        if base.docker and key in (
            "argv",
            "cwd",
            "port_env",
            "port_fixed",
            "daemonizes",
            "managed",
            "data_env",
            "data_dir",
        ):
            raise _bad(
                sid, key, "not allowed for a Docker service (the console runs `docker compose` itself)"
            )
        if key in ("enabled", "needs_model", "port_fixed", "daemonizes"):
            if not isinstance(value, bool):
                raise _bad(sid, key, "must be true or false")
            kw[key] = value
        elif key in ("title", "install_hint", "data_env", "port_env"):
            if not isinstance(value, str) or not value or len(value) > 200 or "\n" in value:
                raise _bad(sid, key, "must be a short one-line string")
            kw[key] = value
            if key in ("data_env", "port_env") and not _ENV_NAME.match(value):
                raise _bad(sid, key, "must look like MY_DATA_DIR")
        elif key == "managed":
            if value not in MANAGED:
                raise _bad(sid, key, f"must be one of {', '.join(MANAGED)}")
            kw[key] = value
        elif key == "kind":
            if value not in KINDS:
                raise _bad(sid, key, f"must be one of {', '.join(KINDS)}")
            kw[key] = value
        elif key == "consent_category":
            if value not in CATEGORIES:
                raise _bad(sid, key, f"must be one of {', '.join(CATEGORIES)}")
            kw[key] = value
        elif key == "argv":
            if isinstance(value, str):
                raise _bad(sid, key, "must be a list of strings, not a shell string")
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(a, str) and a and "\x00" not in a and len(a) <= 1000 for a in value)
            ):
                raise _bad(sid, key, "must be a non-empty list of non-empty strings")
            if _lint_command(value[0]):
                raise _bad(sid, key, "a shell is not allowed as the command; name the program itself")
            kw[key] = tuple(value)
        elif key == "compose_file":
            if base.compose_project is None:
                raise _bad(sid, key, "only a built-in Docker service (searxng) takes a compose file")
            if not isinstance(value, str) or not value or "\x00" in value:
                raise _bad(sid, key, "must be a path string")
            kw[key] = Path(value).expanduser()
        elif key in ("cwd", "data_dir"):
            if not isinstance(value, str) or not value or "\x00" in value:
                raise _bad(sid, key, "must be a path string")
            kw[key] = Path(value).expanduser()
        elif key == "port":
            if isinstance(value, bool) or not isinstance(value, int) or not 1024 <= value <= 65535:
                raise _bad(sid, key, "must be an integer from 1024 to 65535")
            kw[key] = value
        elif key in ("health", "open_path"):
            if (
                not isinstance(value, str)
                or not value.startswith("/")
                or len(value) > 200
                or re.search(r"[\s\x00-\x1f]", value)
            ):
                raise _bad(sid, key, "must be a URL path starting with /")
            kw[key] = value
        elif key == "env_allow":
            if not isinstance(value, list) or not all(
                isinstance(v, str) and _ENV_NAME.match(v) for v in value
            ):
                raise _bad(sid, key, "must be a list of environment variable names")
            kw[key] = tuple(value)
    out = replace(base, **kw)
    if out.data_env and out.data_dir is None:
        raise _bad(sid, "data_env", "needs data_dir as well")
    if out.argv and any("{port}" in a for a in out.argv) and out.port is None:
        raise _bad(sid, "argv", "uses {port} but the service has no port")
    _check_port_carried(sid, out)
    return out


class Registry:
    def __init__(
        self,
        services: dict[str, Service],
        autostart: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
    ) -> None:
        self._s = services
        self.autostart = autostart  # ids `up all` starts besides the core apps (`[console] autostart`)
        self.warnings = warnings

    def ids(self) -> list[str]:
        return list(self._s)

    def all(self) -> list[Service]:
        return list(self._s.values())

    def get(self, sid: str) -> Service:
        if not isinstance(sid, str) or not ID_RE.match(sid):
            raise ConsoleError("not a valid service id")
        try:
            return self._s[sid]
        except KeyError:
            raise ConsoleError(f"unknown service {sid!r} (see `pa console list`)") from None


def _config_warnings() -> tuple[str, ...]:
    try:
        mode = (paths.config_dir() / "config.toml").stat().st_mode
    except OSError:
        return ()
    if mode & 0o022:
        return (
            "config.toml is writable by group or others; [console.services] commands run as you, "
            "so anyone who can edit it can run code as you. Run: chmod 600 config.toml",
        )
    return ()


def load_registry() -> Registry:
    services = _builtin()
    cfg = _read_config().get("console")
    if cfg is None:
        return Registry(services)
    if not isinstance(cfg, dict):
        raise ConsoleConfigError("[console] must be a table")
    auto = cfg.get("autostart", [])
    if not isinstance(auto, list) or not all(isinstance(a, str) for a in auto):
        raise ConsoleConfigError("[console] autostart: must be a list of service ids")
    table = cfg.get("services", {})
    if not isinstance(table, dict):
        raise ConsoleConfigError("[console.services] must be a table")
    explicit: dict[str, set[str]] = {}
    for sid, tbl in table.items():
        if not isinstance(sid, str) or not ID_RE.match(sid):
            raise ConsoleConfigError(f"[console.services.{sid[:40]!r}]: not a valid service id")
        if not isinstance(tbl, dict):
            raise ConsoleConfigError(f"[console.services.{sid}] must be a table")
        services[sid] = _apply(services.get(sid), sid, tbl)
        explicit[sid] = set(tbl)
    services = _sync_followers(services, explicit)
    for a in auto:
        if a not in services:
            raise ConsoleConfigError(f"[console] autostart: unknown service {a[:40]!r}")
    return Registry(services, tuple(auto), _config_warnings())
