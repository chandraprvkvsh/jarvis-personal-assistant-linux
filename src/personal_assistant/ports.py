"""One table for the loopback ports of the sibling apps (and the local search service).

Defaults are the ports the apps ship with. Override one with the environment variable PA_PORT_<NAME>
(PA_PORT_MOMENTUM=9001) or a `[ports]` table in config.toml (`momentum = 9001`); the environment wins.
Out-of-range or non-integer values are ignored and the default is used. Everything is read at call time
so tests and a restarted service pick changes up. Hosts are always 127.0.0.1.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Set
from types import MappingProxyType

HOST = "127.0.0.1"
DEFAULT_PORTS: Mapping[str, int] = MappingProxyType(
    {
        "momentum": 8765,
        "vitalis": 8766,
        "business_hub": 8767,
        "focus_shield": 8768,
        "wellbeing": 28310,  # Project Wellbeing behind Jarvis's own compose file; its public default is 3000: set PA_PORT_WELLBEING
        "searxng": 28888,  # Jarvis's own SearXNG (deploy/searxng); never Project Wellbeing's 8888
        "daybook": 8769,  # the life logger (its own repo); joins PROTECTED_PORTS once it is a live app
    }
)
LEGACY_SEARXNG_PORT = 8888  # Project Wellbeing's SearXNG container: used only as a fallback, with a notice


def _valid(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | str):
        return None
    try:
        n = int(str(value).strip())
    except ValueError:
        return None
    return n if 1 <= n <= 65535 else None


def _from_config(name: str) -> int | None:
    import tomllib

    from personal_assistant import paths

    try:
        data = tomllib.loads((paths.config_dir() / "config.toml").read_text())
    except (OSError, ValueError):
        return None
    table = data.get("ports")
    return _valid(table.get(name)) if isinstance(table, dict) else None


def _offset() -> int:
    """port_offset(); a malformed PA_CONSOLE_PORT_OFFSET raises (ValueError) instead of counting as 0: treating it as
    "no offset" would send an isolated install to the live apps' ports."""
    return port_offset()


# ---- jarvis.service installed: the catalogue's ports ------------------------------------------------------
# `pa services run` runs every app under jarvis.service on the ports of the services catalogue (28601-28610 by
# default, the user's ~/.config/jarvis/services.toml on top). The manager hands those to the processes it starts as
# PA_PORT / PA_PORT_<NAME>, but a command the user types (`pa doctor`, `pa open`, `pa app status`, `pa approve`) has
# no such environment: it looked on 8780 and 8765-8769, the OLD live apps. With the unit file present and nothing
# explicit set, the catalogue is the answer for every client.
_SERVICE_CACHE: dict[tuple[object, ...], dict[str, int]] = {}


def _service_ports() -> Mapping[str, int]:
    """{"assistant": port, "<sibling>": port, ...} from the services catalogue when jarvis.service is installed; {}
    when it is not, when a whole-catalogue test file is in force, or when the catalogue cannot be read (the defaults
    apply and `pa services doctor` names the problem). Cached on the files' mtimes."""
    if os.environ.get("JARVIS_SERVICES_FILE", "").strip():
        return {}
    try:
        from personal_assistant.appshell import service_mode
        from personal_assistant.services import catalogue

        if not service_mode.installed():
            return {}
        override = catalogue.config_home() / "services.toml"
        key: tuple[object, ...] = (str(override), _mtime(override), _mtime(catalogue.builtin_path()))
        hit = _SERVICE_CACHE.get(key)
        if hit is None:
            cat = catalogue.load()
            hit = {k[len("PA_PORT_") :].lower(): int(v) for k, v in cat.sibling_ports().items()}
            a = cat.services.get("assistant")
            if a is not None and a.port:
                hit["assistant"] = a.port
            _SERVICE_CACHE.clear()
            _SERVICE_CACHE[key] = hit
        return hit
    except Exception:  # noqa: BLE001 - a broken catalogue must not break every command that asks for a port
        return _last_known_service_ports()


def _last_known_service_ports() -> dict[str, int]:
    """jarvis.service is installed but its catalogue cannot be read (a damaged ~/.config/jarvis/services.toml): the
    ports the manager last ran (its status.json), else the built-in catalogue's. Never the unshifted defaults: those
    are the OLD live apps, and `pa app status` said "running at 127.0.0.1:8780" for a Jarvis that ran elsewhere."""
    try:
        import json

        from personal_assistant.services import catalogue, daemon

        cat = catalogue.load(catalogue.builtin_path())  # the shipped file alone: no owner override
        ran: dict[str, int] = {}
        try:
            rows = json.loads(daemon.status_path().read_text()).get("services", [])
        except (OSError, ValueError, AttributeError):
            rows = []
        for r in rows if isinstance(rows, list) else []:
            p = _valid(r.get("port")) if isinstance(r, dict) else None
            if p is not None and isinstance(r.get("name"), str) and 28000 <= p <= 28999:
                ran[r["name"]] = p
        out: dict[str, int] = {}
        for s in cat.services.values():
            p = ran.get(s.name, s.port)
            if p is None:
                continue
            if s.sibling:
                out[s.sibling.lower()] = p
            if s.name == "assistant":
                out["assistant"] = p
        return out
    except Exception:  # noqa: BLE001
        return {}


def _mtime(path: object) -> int | None:
    try:
        return os.stat(str(path)).st_mtime_ns
    except OSError:
        return None


def configured_port(name: str) -> int:
    """PA_PORT_<NAME> / [ports], else the shipped default, WITHOUT the console port offset (the console adds it)."""
    default = DEFAULT_PORTS[name]  # KeyError for an unknown app: a typo must not silently pick a port
    explicit = _valid(os.environ.get(f"PA_PORT_{name.upper()}")) or _from_config(name)
    if explicit:
        return explicit
    if name == "focus_shield":
        # never probe the unshifted (live) ports for an install that runs under an offset
        return focus_shield_port(offset=False, probe=(lambda _p: False) if _offset() else None)[0]
    return default


def port(name: str) -> int:
    """Where to reach a sibling. An explicit PA_PORT_<NAME> / [ports] wins. Otherwise, under PA_CONSOLE_PORT_OFFSET
       the default is shifted like the console shifts the siblings it starts (a `pa serve` started with an
    offset but no PA_PORT_* reached the LIVE apps on the default ports)."""
    explicit = _valid(os.environ.get(f"PA_PORT_{name.upper()}")) or _from_config(name)
    if explicit and name != "focus_shield":
        return explicit
    if name == "focus_shield":
        return focus_shield_port()[0]
    off = _offset()
    svc = _service_ports().get(name) if not off else None
    if svc:
        return svc  # jarvis.service runs it there
    if name == "searxng":
        return DEFAULT_PORTS[
            name
        ]  # an outside service the user runs (or points to), not a sibling the console shifts
    p = DEFAULT_PORTS[name] + off
    if p > 65535:  # never fall back to the live default port
        raise ValueError(f"PA_CONSOLE_PORT_OFFSET puts {name} outside 1-65535")
    return p


# ---- where Focus Shield runs -----------------------------------------------------------------------
# The combined Work app (focus-shield + business-hub in one process) serves Focus Shield on 8767; the legacy standalone
# focus-shield app used 8768. DEFAULT_PORTS keeps 8768 (the legacy service, the protected-port list).
WORK_APP_PORT = 8767
# The user's live public Project Wellbeing (no longer the assistant's default; still never reused or probed in tests)
OWNER_WELLBEING_PORT = 3000
FOCUS_SHIELD_CANDIDATES = (WORK_APP_PORT, DEFAULT_PORTS["focus_shield"])
_PROBED: dict[str, int] = {}


def _probing_allowed() -> bool:
    """Never under tests, a doctor sandbox or a sandboxed run: there the default ports may be the user's live apps."""
    if "PYTEST_CURRENT_TEST" in os.environ or os.environ.get("PA_DOCTOR_SANDBOX", "").strip().lower() in (
        "1", "true", "yes",
    ):  # fmt: skip
        return False
    from personal_assistant import paths

    # a sandboxed run (temp HOME / XDG) never probes the user's live Work app either
    return not paths.sibling_sandboxed("focus-shield")


def _http_probe(p: int) -> bool:
    """GET /api/status on loopback answers with focus-shield's shape (schema_version + targets)."""
    import http.client
    import json

    try:
        c = http.client.HTTPConnection(HOST, p, timeout=0.4)
        c.request("GET", "/api/status")
        r = c.getresponse()
        body = r.read(65536)
        c.close()
        data = json.loads(body) if r.status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        return False
    return isinstance(data, dict) and "schema_version" in data and isinstance(data.get("targets"), list)


def _console_port() -> tuple[int, str] | None:
    """The port in the running console's record: a legacy focus_shield service first, then work. Read-only."""
    import json

    from personal_assistant import paths

    run = paths.console_root() / "run"
    for sid in ("focus_shield", "work"):
        try:
            rec = json.loads((run / f"{sid}.json").read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        pid, p = rec.get("pid"), _valid(rec.get("port"))
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or p is None:
            continue
        try:
            os.kill(pid, 0)  # alive? (signal 0 sends nothing)
        except ProcessLookupError:
            continue
        except PermissionError:
            pass
        return p, f"console ({sid})"
    return None


def focus_shield_port(*, probe: Callable[[int], bool] | None = None, offset: bool = True) -> tuple[int, str]:
    """(port, how it was found): PA_PORT_FOCUS_SHIELD / [ports]; the running console's record; a probe of 8767 then
    8768; else 8767, the Work app every install starts. Under PA_CONSOLE_PORT_OFFSET the probed and default ports are
    shifted by the offset (never the live apps' ports), and a setting that still names the LEGACY standalone port
    (8768 + offset) loses to the console's running Work app ("Focus shield unreachable" in every advice)."""
    off = _offset() if offset else 0
    if DEFAULT_PORTS["focus_shield"] + off > 65535:
        raise ValueError("PA_CONSOLE_PORT_OFFSET puts focus_shield outside 1-65535")
    explicit = _valid(os.environ.get("PA_PORT_FOCUS_SHIELD")) or _from_config("focus_shield")
    found = _console_port()
    if explicit:
        legacy = DEFAULT_PORTS["focus_shield"] + off
        if (
            off
            and explicit == legacy
            and found is not None
            and found[1] == "console (work)"
            and found[0] != explicit
        ):
            return found[0], f"console (work); the setting {explicit} is the old standalone app's port"
        return explicit, "setting"
    if found is not None:
        return found
    svc = _service_ports().get("focus_shield") if not off else None
    if svc:
        return svc, "jarvis.service (work)"
    if probe is None and _probing_allowed():
        if f"port:{off}" in _PROBED:
            return _PROBED[f"port:{off}"], "found answering"
        probe = _http_probe
    if probe is not None:
        for p in (c + off for c in FOCUS_SHIELD_CANDIDATES):
            if probe(p):
                if probe is _http_probe:
                    # keyed by offset: a live-port answer never serves an offset install
                    _PROBED[f"port:{off}"] = p
                return p, "found answering"
    return WORK_APP_PORT + off, "default (the Work app)"


def searxng_notice(how: str) -> str | None:
    """The visible line when web search is not on Jarvis's own instance (kind from searxng_endpoint), else None."""
    if how == "none":
        return (
            f"no SearXNG answers: Jarvis's own on {SEARXNG_OWN_PORT} is not running; "
            "start it with `pa console up searxng`"
        )
    if how != "legacy":
        return None
    return (
        f"web search is using the shared SearXNG on {LEGACY_SEARXNG_PORT} (Project Wellbeing's) because Jarvis's own "
        f"on {SEARXNG_OWN_PORT} is not answering; start it with `pa console up searxng`"
    )


def base_url(name: str) -> str:
    return f"http://{HOST}:{port(name)}"


# ---- which SearXNG web search uses -------------------------------------------------------------------
# One rule: a setting (PA_PORT_SEARXNG / [ports] searxng) always wins; else Jarvis's own console-managed instance
# (compose project jarvis-searxng, 127.0.0.1:28888) when GET /healthz answers; else the legacy shared one (Project
# Wellbeing's, LEGACY_SEARXNG_PORT) only if IT answers; else the own port (so the error names the instance to start).
# Never a search query to find out. Under tests / a doctor sandbox nothing is probed: the own port is used.
SEARXNG_OWN_PORT = DEFAULT_PORTS["searxng"]
SEARXNG_CANDIDATES = (SEARXNG_OWN_PORT, LEGACY_SEARXNG_PORT)
SEARXNG_RECHECK = (
    30.0  # seconds a probe result is reused before probing again (an instance may start or stop)
)
_SEARX_SEEN: dict[str, tuple[float, int, str]] = {}
SEARXNG_DEFAULT = "default (Jarvis's own SearXNG)"
SEARXNG_NONE = "nothing answering"


def _searx_probe(p: int) -> bool:
    """GET /healthz on loopback answers 200 (SearXNG's own health route)."""
    import http.client

    try:
        c = http.client.HTTPConnection(HOST, p, timeout=0.4)
        c.request("GET", "/healthz")
        r = c.getresponse()
        r.read(256)
        c.close()
    except (OSError, http.client.HTTPException):
        return False
    return r.status == 200


def searxng_port(*, probe: Callable[[int], bool] | None = None) -> tuple[int, str]:
    """(port, how): "setting"; "found answering" (28888, else the legacy port); SEARXNG_NONE (probed, nothing
    answered: the own port); SEARXNG_DEFAULT (not probed: tests, doctor sandbox)."""
    import time

    explicit = _valid(os.environ.get("PA_PORT_SEARXNG")) or _from_config("searxng")
    if explicit:
        return explicit, "setting"
    if probe is None:
        if not _probing_allowed():
            return SEARXNG_OWN_PORT, SEARXNG_DEFAULT
        hit = _SEARX_SEEN.get("v")
        if hit is not None and time.monotonic() - hit[0] < SEARXNG_RECHECK:
            return hit[1], hit[2]
        probe = _searx_probe
    found = next(
        ((p, "found answering") for p in SEARXNG_CANDIDATES if probe(p)), (SEARXNG_OWN_PORT, SEARXNG_NONE)
    )
    if probe is _searx_probe:
        _SEARX_SEEN["v"] = (time.monotonic(), *found)
    return found


def searxng_url() -> str:
    return f"http://{HOST}:{searxng_port()[0]}"


def searxng_endpoint(*, probe: Callable[[int], bool] | None = None) -> tuple[str, str]:
    """(base URL, kind) for the doctor and the notice: setting | own | legacy | none | default."""
    p, how = searxng_port(probe=probe)
    if how == "setting":
        kind = "setting"
    elif how == "found answering":
        kind = "own" if p == SEARXNG_OWN_PORT else "legacy"
    else:
        kind = "none" if how == SEARXNG_NONE else "default"
    return f"http://{HOST}:{p}", kind


def link(name: str, path: str = "") -> str:
    """The app's page URL for approval cards and links: `http://127.0.0.1:<port>/<path>`."""
    return f"{base_url(name)}/{path.lstrip('/')}"


# ---- the assistant's own port (the one `pa serve` binds). Not part of DEFAULT_PORTS: it is not a sibling.
ASSISTANT_DEFAULT_PORT = 8780
ASSISTANT_MIN_PORT = 1024  # unprivileged ports only
ASSISTANT_MAX_PORT = 65535


def _assistant_valid(value: object) -> int | None:
    n = _valid(value)
    return n if n is not None and ASSISTANT_MIN_PORT <= n <= ASSISTANT_MAX_PORT else None


def _assistant_raw() -> tuple[str, object] | None:
    """(where, value) of the configured port, or None when nothing is set. Environment wins over config.toml."""
    env = os.environ.get("PA_PORT")
    if env is not None and env.strip():
        return "PA_PORT", env
    import tomllib

    from personal_assistant import paths

    try:
        data = tomllib.loads((paths.config_dir() / "config.toml").read_text())
    except (OSError, ValueError):
        return None
    table = data.get("ports")
    if isinstance(table, dict) and "assistant" in table:
        return "config.toml [ports] assistant", table["assistant"]
    return None


def assistant_port() -> int:
    """The port the assistant listens on and every local client (status, doctor, open, voice daemon, approve) uses:
    PA_PORT, else `[ports] assistant = N` in config.toml, else 8780 + PA_CONSOLE_PORT_OFFSET when an offset is set,
    else the services catalogue's port when jarvis.service is installed, else 8780. Valid range 1024-65535; anything else is ignored
    (see `assistant_port_problem`). The host is always 127.0.0.1."""
    raw = _assistant_raw()
    explicit = _assistant_valid(raw[1]) if raw else None
    if explicit:
        return explicit
    return _assistant_fallback(service=raw is None)


def _assistant_fallback(*, service: bool) -> int:
    """The port when nothing usable is configured. Under an offset it is 8780 + offset, also when PA_PORT is set but
    unusable: a sandbox must never end up on the default port."""
    off = (
        _offset()
    )  # a malformed offset raises: read as "no offset" it would point a sandbox at the live 8780
    if off:
        # the console starts its assistant on 8780 + offset; `pa app`, `pa open`, doctor and the voice daemon run
        # with the same offset must look there, never at the default port (a sandbox probed live 8780)
        shifted = _assistant_valid(ASSISTANT_DEFAULT_PORT + off)
        if shifted is None:
            raise ValueError("PA_CONSOLE_PORT_OFFSET puts the assistant outside 1024-65535")
        return shifted
    if service:
        svc = _assistant_valid(_service_ports().get("assistant"))
        if svc:
            return svc  # jarvis.service is installed: its assistant, on the catalogue's port
    return ASSISTANT_DEFAULT_PORT


def assistant_port_problem() -> str | None:
    """A sentence for `pa doctor` when a configured port is unusable (and the default is used instead)."""
    raw = _assistant_raw()
    if raw is None or _assistant_valid(raw[1]) is not None:
        return None
    return (
        f"{raw[0]} is not a port from {ASSISTANT_MIN_PORT} to {ASSISTANT_MAX_PORT}; "
        f"using {_assistant_fallback(service=False)} instead"
    )


def assistant_url() -> str:
    return f"http://{HOST}:{assistant_port()}"


class _AssistantOrigins(Set[str]):
    """The browser origins the assistant accepts, read at call time so a changed port or a test override takes effect."""

    @staticmethod
    def _now() -> frozenset[str]:
        p = assistant_port()
        return frozenset({f"http://127.0.0.1:{p}", f"http://localhost:{p}"})

    def __contains__(self, item: object) -> bool:
        return item in self._now()

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._now()))

    def __len__(self) -> int:
        return 2


ASSISTANT_ORIGINS: Set[str] = _AssistantOrigins()


def port_offset() -> int:
    """PA_CONSOLE_PORT_OFFSET (0 when unset). Raises ValueError when it is not an integer from 0 to 60000."""
    raw = os.environ.get("PA_CONSOLE_PORT_OFFSET", "").strip()
    if not raw:
        return 0
    # ASCII digits only: int() would also take "2_0000", "+20000" and non-ASCII digits such as full-width ones
    if not (raw.isascii() and raw.isdigit()):
        raise ValueError("PA_CONSOLE_PORT_OFFSET must be an integer")
    n = int(raw)
    if not 0 <= n <= 60000:
        raise ValueError("PA_CONSOLE_PORT_OFFSET must be between 0 and 60000")
    return n
