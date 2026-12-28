"""Start, stop, check and open the services in the registry, in the background, on loopback only.

Safety rules (each has a test):
- argv lists only, never a shell; `start_new_session`, stdin from /dev/null.
- The child gets a minimal environment (PATH, HOME, XDG_*, LANG, VIRTUAL_ENV + names the service lists), so
  no key or token of the assistant leaks into an app.
- Logs (`console/log/<id>.log`) and pid files (`console/run/<id>.json`) are mode 0600 in 0700 folders.
- A pid file (private regular file, 0600, ours) records pid, start time and a hash of the command line. Identity is
  that pid file + the process group we created + the leader's start time: a recycled pid is never signalled. The
  command-line hash is informative only (a service may exec another program and stays ours; status notes it).
  Stop signals that process group only. Residual: killpg names a group id, and Linux has no group pidfd; the group
  is re-verified right before every signal and a group id cannot be reused while any member lives.
- With PA_CONSOLE_PORT_OFFSET, every sibling port handed to the child (PA_PORT_<NAME>, PA_VOICELOG_PORT; derived from
  each sibling's effective port) is checked: one that is protected or outside 1024-65535 refuses the start.
- A launcher that exits is followed only to processes provably related to it (its session, group or parent chain);
  a detaching daemon is adopted only with `daemonizes = true`. A listener on our port outside our group is reported
  as port busy (never as ours) whether or not our leader still lives.
- The log writer's pid is recorded; status says "log writer died" when it is gone (output then goes nowhere, and a
  program that does not ignore SIGPIPE dies on its next write). Nothing is restarted automatically, except a companion
  (`follows`, the Planner's reminder clock): `ensure_running` restarts it at most 3 times an hour. SIGPIPE is not
  ignored in the child: a program whose output pipe is gone would otherwise spin on EPIPE without telling anyone.
- A port held by something that is not ours is reported, never killed. Services never listen beyond loopback:
  a listener on a non-loopback address is stopped and reported.
- Protected ports (the user's live apps) are refused unless PA_CONSOLE_ALLOW_LIVE_PORTS=1 or
  `[console] allow_live_ports = true`. PA_CONSOLE_PORT_OFFSET=N shifts every port (tests use 20000).
- Nothing starts while the kill switch is on. Stopping is always allowed: it only reduces what runs.
- The port reaches the child explicitly (`{port}` in argv or the `port_env` variable), and the port actually handed to
  the child is checked against the protected list again right before the spawn.
- Start, stop and status of one service are serialized by an exclusive lock (in-process lock + `flock` on
  `run/<id>.lock`), so two clicks, two tabs or the CLI and the assistant cannot race. Start is idempotent.
- "Ours" means the process group WE created (`start_new_session`: pgid == pid). A launcher that forks or execs and
  exits leaves its children in that group, so they stay ours; stop signals that group only, after checking that the
  recorded leader really is its own group leader.
- If the listening sockets cannot be listed (no /proc, no lsof) loopback-only cannot be proven: the state is `unknown`
  and nothing starts unless the command line itself binds 127.0.0.1.
"""

from __future__ import annotations

import contextlib
import fcntl
import http.client
import json
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from personal_assistant import paths, ports
from personal_assistant.console import docker_service, logpump, procinfo
from personal_assistant.console.registry import (
    ConsoleError,
    Registry,
    Service,
    allow_live_ports_configured,
    load_registry,
)

PROTECTED_PORTS = frozenset({8765, 8766, 8767, 8768, 8770, 8780, 3000, 5433, 8888, 11434})
ENV_ALLOW = ("PATH", "HOME", "LANG", "VIRTUAL_ENV")
ENV_ALLOW_PREFIX = ("XDG_",)
HOST = ports.HOST

RUNNING, STARTING, STOPPED, UNHEALTHY = "running", "starting", "stopped", "unhealthy"
UNREACHABLE = "unreachable"
NOT_INSTALLED, PORT_BUSY, DISABLED, REFUSED = "not installed", "port busy (not ours)", "disabled", "refused"
UNKNOWN, ERROR = "unknown", "error"
UNTRUSTED = "pid file is not trustworthy"
LOG_DIED = (
    "log writer died: its output is no longer logged, and its next write may end it (SIGPIPE); "
    "restart it to restore logging (nothing is restarted automatically)"
)
LOG_CAP = 5 * 1024 * 1024  # bytes per service log; one rotated generation (<id>.log.1) is kept
MAX_PID = 4194304  # the largest pid_max Linux allows (2**22); anything above is not a pid
LOCK_WAIT = 90.0  # seconds a start/stop waits for another start/stop of the same service
# seconds a state READ waits for the lock: another read (the Console poll and the Today overview at once) is short, so
# a read never reports "starting" because of another read; a start/stop in another process shows as starting after this
READ_WAIT = 2.0


EXTERNAL_DNS_TIMEOUT = (
    3.0  # seconds a name lookup of an external service may take on top of the request timeout
)
_probe_lock = threading.Lock()
_probes_in_flight: set[str] = (
    set()
)  # one probe per external address at a time (a hung resolver never piles up)


class PortRefused(ConsoleError):
    """A port the child would receive is protected or out of range: the service is refused, nothing runs."""


@dataclass(frozen=True)
class Status:
    id: str
    state: str
    detail: str = ""
    pid: int | None = None
    url: str | None = None
    port: int | None = None

    def line(self) -> str:
        extra = f" - {self.detail}" if self.detail else ""
        return f"{self.id}: {self.state}{extra}"


@dataclass(frozen=True)
class Result:
    ok: bool
    status: Status
    message: str


def _file_stat(fd: int) -> os.stat_result:
    return os.fstat(fd)


def _valid_id(v: object, lo: int = 2) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= MAX_PID


def port_offset() -> int:
    try:
        return ports.port_offset()
    except ValueError as e:
        raise ConsoleError(str(e)) from None


def live_ports_allowed() -> bool:
    return os.environ.get("PA_CONSOLE_ALLOW_LIVE_PORTS") == "1" or allow_live_ports_configured()


def effective_port(svc: Service) -> int | None:
    if svc.port is None:
        return None
    p = svc.port + port_offset()
    if not 1 <= p <= 65535:
        raise ConsoleError(f"{svc.id}: port {p} is out of range after PA_CONSOLE_PORT_OFFSET")
    return p


def protected_reason(port: int | None) -> str | None:
    if port is not None and port in PROTECTED_PORTS and not live_ports_allowed():
        return (
            f"port {port} belongs to a live app; set PA_CONSOLE_ALLOW_LIVE_PORTS=1 "
            "(or [console] allow_live_ports = true) to use it, or PA_CONSOLE_PORT_OFFSET=N to move it"
        )
    return None


def sanitized_env(svc: Service, source: Mapping[str, str] | None = None) -> dict[str, str]:
    src = os.environ if source is None else source
    names = set(ENV_ALLOW) | set(svc.env_allow)
    env = {k: v for k, v in src.items() if k in names or k.startswith(ENV_ALLOW_PREFIX)}
    env["PYTHONUNBUFFERED"] = "1"
    # a fired reminder is filed under the assistant's name, not "Momentum" (plug-ins pass an object with no id)
    if getattr(svc, "id", None) == "reminders":
        from personal_assistant.config import assistant_name

        env["MOMENTUM_NOTIFY_APP_NAME"] = assistant_name()
    return env


def _kill_switch_default() -> bool:
    """True when the kill switch is on. Fails closed: an unreadable settings database counts as on."""
    try:
        from personal_assistant.data.db import connect
        from personal_assistant.memory.store import SettingsStore

        conn = connect(paths.db_path())
        try:
            return bool(SettingsStore(conn).get_sync().kill_switch)
        finally:
            conn.close()
    except Exception:
        return True


def _web_search_default() -> bool:
    """True when the user has turned web search on (the `web` source, or the settings checkbox). Fails closed: an
    unreadable settings database counts as off, so nothing extra starts."""
    try:
        from personal_assistant.data.db import connect
        from personal_assistant.memory.store import SettingsStore

        conn = connect(paths.db_path())
        try:
            st = SettingsStore(conn).get_sync()
        finally:
            conn.close()
        web = st.sources.get("web")
        return bool((web is not None and web.enabled) or st.web_search_enabled)
    except Exception:
        return False


class Supervisor:
    def __init__(
        self,
        registry: Registry | None = None,
        *,
        root: Path | None = None,
        kill_switch: Callable[[], bool] | None = None,
        audit: Callable[[str, str, str], None] | None = None,
        health_timeout: float = 20.0,
        stop_timeout: float = 8.0,
        log_cap: int = LOG_CAP,
        docker: str | None = None,
        docker_runner: docker_service.Runner | None = None,
        web_search_enabled: Callable[[], bool] | None = None,
    ) -> None:
        self.registry = registry or load_registry()
        self.root = root or paths.console_root()  # never inside the sandbox it hands out
        self._kill_switch = kill_switch or _kill_switch_default
        self._audit = audit
        self.health_timeout = health_timeout
        self.stop_timeout = stop_timeout
        self.log_cap = log_cap
        self._pumps: list[subprocess.Popen[bytes]] = []
        self._children: dict[str, subprocess.Popen[bytes]] = {}
        self._exit_codes: dict[str, int] = {}  # last exit code of a child this process spawned (and reaped)
        self._tlocks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._mutating: set[str] = set()  # services with a start/stop in progress in this process
        self._docker = docker  # None: `docker` on PATH (tests hand in a fake CLI)
        self._docker_runner = docker_runner
        self._web_search_enabled = web_search_enabled or _web_search_default

    # ---- files ------------------------------------------------------------------------------------------------
    @property
    def log_dir(self) -> Path:
        return self.root / "log"

    @property
    def run_dir(self) -> Path:
        return self.root / "run"

    def _ensure_dirs(self) -> None:
        for d in (self.root, self.log_dir, self.run_dir):
            d.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(d, 0o700)

    def pid_path(self, sid: str) -> Path:
        return self.run_dir / f"{sid}.json"

    def log_path(self, sid: str) -> Path:
        return self.log_dir / f"{sid}.log"

    def _load_rec(self, sid: str) -> tuple[dict[str, object] | None, str]:
        """(record, problem). problem is "" (fine), "missing", "unreadable" (bad content) or "untrusted" (the file itself
        cannot be trusted: a symlink, not a regular file, not ours, or not mode 0600)."""
        path = self.pid_path(sid)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None, "missing"
        except OSError:  # ELOOP: a symlink; or no permission
            return None, "untrusted"
        try:
            st = _file_stat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o600:
                return None, "untrusted"
            raw = os.read(fd, 65536)
        except OSError:
            return None, "unreadable"
        finally:
            os.close(fd)
        try:
            data = json.loads(raw)
        except ValueError:
            return None, "unreadable"
        if not isinstance(data, dict) or not _valid_id(data.get("pid")):
            return None, "unreadable"
        if "pgid" in data and not _valid_id(data["pgid"]):
            return None, "unreadable"
        if not isinstance(data.get("start_ticks"), str | None):
            return None, "unreadable"
        if not isinstance(data.get("started", 0), int | float) or isinstance(data.get("started"), bool):
            return None, "unreadable"
        return data, ""

    def _read_rec(self, sid: str) -> dict[str, object] | None:
        return self._load_rec(sid)[0]

    def _write_rec(self, sid: str, rec: dict[str, object]) -> None:
        """Atomic: a unique temp file (O_EXCL, 0600) then os.replace, so concurrent writers never share a temp name."""
        p = self.pid_path(sid)
        tmp = p.with_name(f".{sid}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(rec))
            os.replace(tmp, p)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise

    def _tlock(self, sid: str) -> threading.Lock:
        with self._guard:
            return self._tlocks.setdefault(sid, threading.Lock())

    @contextlib.contextmanager
    def _exclusive(self, sid: str, *, wait: float | None = LOCK_WAIT, read: bool = False) -> Iterator[bool]:
        """Exclusive section for one service: a thread lock (this process) and flock (other processes).
        Yields False when the lock could not be had in `wait` seconds (None would block; 0 never waits).
        Anything but a `read` marks the service as changing while it holds the lock, so reads say "starting" at once."""
        self._ensure_dirs()
        tlock = self._tlock(sid)
        deadline = time.monotonic() + (wait or 0)
        if not tlock.acquire(timeout=wait if wait is not None else -1):
            yield False
            return
        fd = os.open(self.run_dir / f"{sid}.lock", os.O_WRONLY | os.O_CREAT, 0o600)
        locked = False
        marked = False
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if wait is not None and time.monotonic() >= deadline:
                        break
                    time.sleep(0.02)
            if locked and not read:
                with self._guard:
                    self._mutating.add(sid)
                marked = True
            yield locked
        finally:
            if marked:
                with self._guard:
                    self._mutating.discard(sid)
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            tlock.release()

    def _drop_rec(self, sid: str) -> None:
        with contextlib.suppress(OSError):
            self.pid_path(sid).unlink()

    def _reap_all(self) -> None:
        """wait() on every child we spawned that has exited, so none stays <defunct>."""
        for sid, child in list(self._children.items()):
            if child.poll() is not None:
                self._exit_codes[sid] = child.returncode
                self._children.pop(sid, None)
        self._pumps = [p for p in self._pumps if p.poll() is None]

    # ---- identity of "our" process ------------------------------------------------------------------------------
    def _ours(self, sid: str) -> tuple[dict[str, object] | None, str]:
        """(record, note). Ours means the process group we created is alive: the recorded leader (same start time, and
        still the leader of its own group, so a recycled pid is never ours) or, when a launcher exited, any live member
        of that group. A leftover or recycled pid file is removed and explained in `note`."""
        self._reap_all()
        rec, problem = self._load_rec(sid)
        if rec is None:
            if problem == "untrusted":
                with contextlib.suppress(
                    OSError
                ):  # a symlink is only a link: removing it never touches its target
                    if self.pid_path(sid).is_symlink():
                        self.pid_path(sid).unlink()
                return None, UNTRUSTED + " (not a private regular file of ours); nothing was signalled"
            if problem == "unreadable":
                self._drop_rec(sid)
                return None, "removed an unreadable pid file"
            return None, ""
        pid = int(rec["pid"])  # type: ignore[call-overload]
        pgid = rec.get("pgid", pid)
        if not isinstance(pgid, int) or pgid != pid:  # we always create the session: pgid == pid
            self._drop_rec(sid)
            return None, "removed an inconsistent pid file (not touched)"
        if procinfo.pid_alive(pid):
            try:
                leads = os.getpgid(pid) == pid
            except OSError:
                leads = False
            if not leads or rec.get("start_ticks") != procinfo.start_ticks(pid):
                self._drop_rec(sid)
                return (
                    None,
                    f"removed a stale pid file (pid {pid} now belongs to another process; not touched)",
                )
            # Identity is the private pid file + the group we created + the leader's start time: a recycled pid
            # cannot match the start time. The command line is only informative: a service may exec another
            # program after it started (a wrapper, a re-exec on reload), which keeps pid, group and start time.
            notes = []
            cmd = procinfo.cmdline(pid)
            if rec.get("argv_hash") and (cmd is None or procinfo.hash_bytes(cmd) != rec.get("argv_hash")):
                notes.append("its command line changed since it started (it re-executed); still ours")
            if self._log_writer_dead(sid, rec):
                notes.append(LOG_DIED)
            return rec, "; ".join(notes)
        # the leader is gone (a launcher that exited): the group is ours while any member lives. A group id stays
        # reserved while a member lives, so a new unrelated process cannot hold it.
        if procinfo.group_pids(pgid):
            return rec, LOG_DIED if self._log_writer_dead(sid, rec) else ""
        self._drop_rec(sid)
        code = self._exit_codes.get(sid)
        if rec.get("log_died") or code == -signal.SIGPIPE:
            return None, (
                "removed a stale pid file (the process had exited; its log writer died first, so its output had "
                "nowhere to go: a write to a closed pipe (SIGPIPE) ends most programs). Nothing was restarted"
            )
        return None, "removed a stale pid file (the process had exited)"

    def _log_writer_dead(self, sid: str, rec: dict[str, object]) -> bool:
        """The log writer (pump) recorded at spawn is gone while the service still runs. Remembered in the record, so
        a later "it exited" can name the likely cause."""
        lp, lt = rec.get("log_pid"), rec.get("log_ticks")
        if not isinstance(lp, int) or not _valid_id(lp) or not isinstance(lt, str):
            return bool(rec.get("log_died"))
        if procinfo.pid_alive(lp) and procinfo.start_ticks(lp) == lt:
            return bool(rec.get("log_died"))
        if not rec.get("log_died"):
            rec["log_died"] = True
            with contextlib.suppress(OSError):
                self._write_rec(sid, rec)
        return True

    # ---- network ------------------------------------------------------------------------------------------------
    def _healthy(self, port: int, path: str) -> bool:
        conn = http.client.HTTPConnection(HOST, port, timeout=1.5)
        try:
            conn.request("GET", path, headers={"Host": f"{HOST}:{port}", "Connection": "close"})
            return conn.getresponse().status < 500
        except (OSError, http.client.HTTPException):
            return False
        finally:
            conn.close()

    def _exposed(self, port: int) -> list[str] | None:
        """Addresses the port listens on beyond loopback; None when the sockets cannot be listed (unknown)."""
        found = procinfo.listeners(port)
        if found is None:
            return None
        return [addr for addr, loop in found if not loop]

    @staticmethod
    def _binds_loopback(argv: list[str]) -> bool:
        """The command line itself pins the server to 127.0.0.1 (the only fallback when sockets cannot be listed)."""
        return any(a == HOST or a.endswith("=" + HOST) or a.endswith(":" + HOST) for a in argv)

    def _busy(self, port: int) -> bool:
        found = procinfo.listeners(port)
        if found is None:  # cannot list sockets: fall back to a connect test
            import socket

            with contextlib.closing(socket.socket()) as s:
                s.settimeout(0.5)
                return s.connect_ex((HOST, port)) == 0
        return bool(found)

    # ---- externally managed services (another container): health URL only -----------------------------------
    @staticmethod
    def _label(svc: Service) -> str:
        return svc.title.split(" (")[0].strip() or svc.id

    def _external_message(self, svc: Service) -> str:
        return f"{self._label(svc)} runs in its own container: manage it with docker compose"

    def _external_url(self, svc: Service) -> str | None:
        """The sibling URL from PA_SIBLING_URL_<NAME>, only when it passes the sibling policy (loopback, or an exact
        host on PA_ALLOWED_SIBLING_HOSTS)."""
        from personal_assistant.adapters.base import sibling_url_from_env

        return sibling_url_from_env(svc.sibling) if svc.sibling else None

    def _external_up(self, base: str, path: str) -> bool:
        """Probe in a helper thread so a name lookup that hangs (the resolver has no timeout of its own here) costs at
        most EXTERNAL_DNS_TIMEOUT on top of the 1.5 s request timeout. A probe that overruns is abandoned (it ends when
        the resolver gives up) and, while it runs, the same address is reported unreachable without a second probe."""
        with _probe_lock:
            if base in _probes_in_flight:
                return False
            _probes_in_flight.add(base)
        box: list[bool] = []

        def probe() -> None:
            from personal_assistant.adapters.base import sibling_sync_client

            try:
                with sibling_sync_client(base, timeout=1.5) as c:
                    box.append(c.get(path).status_code < 500)
            except Exception:  # noqa: BLE001 - policy refusal, DNS, connect, timeout: all mean "cannot reach it"
                box.append(False)
            finally:
                with _probe_lock:
                    _probes_in_flight.discard(base)

        t = threading.Thread(target=probe, name="console-external-probe", daemon=True)
        t.start()
        t.join(EXTERNAL_DNS_TIMEOUT + 1.5)
        return bool(box and box[0])

    def _status_external(self, svc: Service) -> Status:
        if svc.follows and not svc.sibling:  # the reminder clock runs wherever its planner runs
            return Status(svc.id, UNKNOWN, f"managed elsewhere with {svc.follows}; check it there")
        base = self._external_url(svc)
        if base is None:
            env = f"PA_SIBLING_URL_{(svc.sibling or svc.id).upper()}"
            return Status(
                svc.id,
                UNREACHABLE,
                f"no usable address: set {env} (host must be on PA_ALLOWED_SIBLING_HOSTS)",
            )
        if self._external_up(base, svc.health):
            return Status(svc.id, RUNNING, "managed elsewhere; answering on its health address")
        return Status(svc.id, UNREACHABLE, "managed elsewhere; not answering on its health address")

    # ---- public API ---------------------------------------------------------------------------------------------
    def status(self, sid: str = "all") -> list[Status]:
        """Never raises for one bad service when asked for `all` (a bad offset shows as an `error` row per service).
        While a start or stop of the same service is running, it reports `starting` instead of waiting."""
        if sid == "all":
            return [self._status_safe(s, quiet=True) for s in self.registry.all()]
        return [self._status_safe(self.registry.get(sid), quiet=False)]

    def _status_safe(self, svc: Service, *, quiet: bool) -> Status:
        bridged = service_bridge.status_for(svc.id)
        if bridged is not None:  # jarvis.service runs it: its manager's answer, not our own records
            return bridged
        if svc.externally_managed:
            return self._status_external(svc)
        if (
            not self.run_dir.exists()
        ):  # nothing has ever been started here: no lock needed (and no folders made)
            try:
                return self._status(svc)
            except ConsoleError as e:
                if not quiet:
                    raise
                return Status(svc.id, ERROR, str(e))
        with self._guard:
            changing = svc.id in self._mutating
        if changing:  # a start/stop in this process: say so now, without waiting for it
            return Status(svc.id, STARTING, "a start or stop is in progress")
        try:
            # another READ holds the lock only briefly: wait for it rather than report a running service as starting
            with self._exclusive(svc.id, wait=READ_WAIT, read=True) as got:
                if not got:
                    return Status(svc.id, STARTING, "a start or stop is in progress")
                return self._status(svc)
        except ConsoleError as e:
            if not quiet:
                raise
            return Status(svc.id, ERROR, str(e))

    def _status(self, svc: Service) -> Status:
        if svc.externally_managed:
            return self._status_external(svc)
        if svc.docker:
            return self._status_docker(svc)
        if not svc.enabled:
            return Status(
                svc.id, DISABLED, "off by default; set enabled = true under [console.services." + svc.id + "]"
            )
        port = effective_port(svc)
        refusal = protected_reason(port)
        if refusal:
            return Status(svc.id, REFUSED, refusal, port=port)
        url = f"http://{HOST}:{port}{svc.open_path}" if port else None
        rec, note = self._ours(svc.id)
        if rec is not None:
            st = self._status_ours(svc, rec, port, url)
            if note:
                st = replace(st, detail="; ".join(x for x in (st.detail, note) if x))
            return st
        if port is not None and self._busy(port):
            if svc.external and self._healthy(port, svc.health):
                return Status(svc.id, RUNNING, "answering; not started by the console", None, url, port)
            return Status(
                svc.id, PORT_BUSY, f"port {port} is in use by another process; left alone", None, url, port
            )
        if (other := self._clock_elsewhere(svc)) is not None:
            return other
        if svc.argv and not svc.installed():
            return Status(svc.id, NOT_INSTALLED, svc.not_installed_message(), None, url, port)
        if svc.external:
            return Status(
                svc.id,
                STOPPED,
                "start it yourself, or set argv under [console.services." + svc.id + "]",
                None,
                url,
                port,
            )
        return Status(svc.id, STOPPED, note, None, url, port)

    def _status_ours(self, svc: Service, rec: dict[str, object], port: int | None, url: str | None) -> Status:
        pid = int(rec["pid"])  # type: ignore[call-overload]
        if port is None:
            return Status(svc.id, RUNNING, "background process", pid, None, None)
        exposed = self._exposed(port)
        if exposed:
            return Status(svc.id, UNHEALTHY, "listening beyond 127.0.0.1; stop it", pid, url, port)
        if exposed is None and not rec.get("loopback_argv"):
            return Status(
                svc.id,
                UNKNOWN,
                "cannot verify that it listens on 127.0.0.1 only (no /proc or lsof); stop it if unsure",
                pid,
                url,
                port,
            )
        # whether or not our leader lives, never trust an answer from a stranger: checked before the health probe and
        # again after an answer (a stranger may bind between the two)
        foreign = self._foreign_listener(pid, port)
        healthy = not foreign and self._healthy(port, svc.health)
        if foreign or (healthy and self._foreign_listener(pid, port)):
            return Status(
                svc.id,
                PORT_BUSY,
                f"port {port} is held by a process outside our group (left alone); ours is not answering there, "
                "stop it with stop",
                pid,
                url,
                port,
            )
        if healthy:
            return Status(svc.id, RUNNING, "", pid, url, port)
        started = float(rec.get("started", 0))  # type: ignore[arg-type]
        if time.time() - started < self.health_timeout:
            return Status(svc.id, STARTING, "waiting for it to answer", pid, url, port)
        return Status(
            svc.id, UNHEALTHY, f"no answer on {svc.health}; see {self.log_path(svc.id)}", pid, url, port
        )

    def _foreign_listener(self, lead: int, port: int) -> bool:
        """Something listens on `port`, and it is neither in our group nor a descendant of our live leader. Checked
        busy-first, so our own server binding between the two checks is never taken for a stranger."""
        if not self._busy(port):
            return False
        if procinfo.group_listening(lead, port) is not False:  # ours, or cannot be told (no /proc)
            return False
        ticks = procinfo.start_ticks(lead) if procinfo.pid_alive(lead) else None
        holders = procinfo.listener_pids(port) or set()
        if holders and all(procinfo.descends_from(h, lead, ticks) for h in holders):
            return False
        return bool(procinfo.listeners(port))  # re-check: still held (not a listener that just went away)

    def open_url(self, sid: str) -> str:
        svc = self.registry.get(sid)
        if (
            bridged := service_bridge.open_url(sid, svc.open_path) if service_bridge.covers(sid) else None
        ) is not None:
            return bridged
        if svc.externally_managed:
            raise ConsoleError(f"{sid}: {self._external_message(svc)}")
        port = effective_port(svc)
        if port is None:
            raise ConsoleError(f"{sid} has no web page (it is a command-line tool)")
        if (r := protected_reason(port)) is not None:
            raise ConsoleError(f"{sid}: {r}")
        return f"http://{HOST}:{port}{svc.open_path}"

    def _log(self, sid: str, event: str, outcome: str) -> None:
        if self._audit is not None:
            with contextlib.suppress(Exception):
                self._audit(sid, event, outcome)

    def start(self, sid: str, *, kill_switch: bool | None = None) -> Result:
        """`kill_switch` lets a caller that already knows the switch state (API, tool) pass it in. It is read again
        inside the lock when not given, so a start that waited behind another one sees the switch as it is now."""
        svc = self.registry.get(sid)
        if service_bridge.covers(sid):
            res = service_bridge.act(
                sid, "up", kill=self._kill_switch() if kill_switch is None else kill_switch
            )
            self._log(
                sid, "console.start", "ok (jarvis.service)" if res.ok else f"refused: {res.status.state}"
            )
            return res
        if svc.externally_managed:
            res = self._refuse_external(svc)
            self._log(sid, "console.start", "refused: external")
            return res
        with self._exclusive(svc.id) as got:
            if not got:
                res = self._fail(svc, STARTING, "another start or stop of it is still running; try again")
            else:
                try:
                    res = self._start(svc, self._kill_switch() if kill_switch is None else kill_switch)
                except ConsoleError as e:
                    res = self._fail(svc, ERROR, str(e))
        self._log(sid, "console.start", "ok" if res.ok else f"refused: {res.status.state}")
        if res.ok and svc.follows:
            self._want(sid, True)
        return res

    # ---- exactly one reminder clock. jarvis.service ([service.reminders] in services/services.toml) and the
    # user's old momentum.service can run `momentum daemon` on the same Planner database as the console's companion.
    def _clock_db(self, svc: Service) -> Path | None:
        """The database the companion `momentum daemon` would open, as the Planner resolves it; None when unknown."""
        if not svc.follows or svc.sibling or "daemon" not in svc.argv or Path(svc.argv[0]).name != "momentum":
            return None
        for i, a in enumerate(svc.argv):
            if a == "--db" and i + 1 < len(svc.argv):
                return Path(svc.argv[i + 1])
            if a.startswith("--db="):
                return Path(a[5:])
        if svc.data_env:
            return None  # a custom data variable: where the database is, is the user's program's business
        try:
            env = self._env(svc)
        except ConsoleError:
            return None
        xdg = env.get("XDG_DATA_HOME", "")
        if xdg and Path(xdg).is_absolute():
            return Path(xdg) / "momentum" / "app.db"
        return Path(env["HOME"]) / ".local" / "share" / "momentum" / "app.db" if env.get("HOME") else None

    def _clock_elsewhere(self, svc: Service) -> Status | None:
        """RUNNING when another launcher's `momentum daemon` already is the clock of this database: the console then
        starts no second one (and never stops that one). Only asked when the console has no clock of its own."""
        db = self._clock_db(svc)
        if db is None:
            return None
        try:
            pids = self._clock_procs(db)
        except Exception:  # noqa: BLE001 - /proc trouble must not break status or start
            return None
        if not pids:
            return None
        return Status(
            svc.id,
            RUNNING,
            f"already running outside the console (pid {pids[0]}: jarvis.service or momentum.service); "
            "not started a second time",
        )  # no pid in the status: it is not ours to signal

    @staticmethod
    def _clock_procs(db: Path) -> list[int]:
        from personal_assistant.console.clock_procs import other_reminder_daemons

        return other_reminder_daemons(db, None)

    # ---- a follower (the reminder clock) is restarted when it dies, a few times an hour at most
    RESTARTS_PER_HOUR = 3

    def _want_path(self, sid: str) -> Path:
        return self.run_dir / f"{sid}.want"

    def _want(self, sid: str, on: bool) -> None:
        p = self._want_path(sid)
        if on:
            self._ensure_dirs()
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        else:
            with contextlib.suppress(FileNotFoundError):
                p.unlink()

    def _restart_times(self, sid: str, now: float) -> list[float]:
        try:
            raw = json.loads((self.run_dir / f"{sid}.restarts.json").read_text())
            times = [float(t) for t in raw.get("times", []) if isinstance(t, (int, float))]
        except (OSError, ValueError, AttributeError):
            times = []
        return [t for t in times if now - t < 3600]

    def restart_budget(self, sid: str) -> tuple[int, int]:
        """(restarts used in the last hour, the hourly limit)."""
        return len(self._restart_times(sid, time.time())), self.RESTARTS_PER_HOUR

    def ensure_running(self, sid: str, *, now: float | None = None) -> str:
        """Restart a follower that the console started and that died, while its leader runs. At most RESTARTS_PER_HOUR
        restarts in any hour; then it stays down and says so (doctor and `pa reminders list` show it). Returns one line:
        running | not wanted | planner not running | restarted ... | restart limit ... | start failed ..."""
        svc = self.registry.get(sid)
        if not svc.follows or svc.externally_managed:
            return "not a managed companion"
        st = self.status(sid)[0]
        if st.state in (RUNNING, STARTING):
            return "running"
        if not self._want_path(sid).exists():
            return "not wanted (stopped on purpose, or never started by the console)"
        lead = self.status(svc.follows)[0]
        if lead.state != RUNNING:
            return f"{svc.follows} not running; nothing to do"
        t = time.time() if now is None else now
        times = self._restart_times(sid, t)
        if len(times) >= self.RESTARTS_PER_HOUR:
            self._log(sid, "console.restart", "refused: limit")
            return f"restart limit reached ({self.RESTARTS_PER_HOUR} in the last hour); start it with `pa console up {sid}`"
        times.append(t)
        self._ensure_dirs()
        p = self.run_dir / f"{sid}.restarts.json"
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump({"times": times}, fh)
        res = self.start(sid)
        self._log(sid, "console.restart", "ok" if res.ok else f"refused: {res.status.state}")
        if res.ok:
            return f"restarted ({len(times)} of {self.RESTARTS_PER_HOUR} this hour)"
        return f"start failed: {res.message}"

    def _refuse_external(self, svc: Service) -> Result:
        msg = self._external_message(svc)
        return Result(False, self._status_external(svc), f"{svc.id}: {msg}")

    def _fail(self, svc: Service, state: str, message: str, port: int | None = None) -> Result:
        return Result(False, Status(svc.id, state, message, port=port), f"{svc.id}: {message}")

    def _start(self, svc: Service, kill: bool) -> Result:
        if kill:
            return self._fail(svc, REFUSED, "the kill switch is on; nothing starts until it is turned off")
        if not svc.enabled:
            return self._fail(
                svc, DISABLED, f"disabled; set enabled = true under [console.services.{svc.id}]"
            )
        port = effective_port(svc)
        if (reason := protected_reason(port)) is not None:
            return self._fail(svc, REFUSED, reason, port)
        if svc.docker:
            return self._start_docker(svc, port)
        if svc.external:
            return self._fail(
                svc,
                STOPPED,
                f"no start command is configured; set argv = [...] under [console.services.{svc.id}] in config.toml",
                port,
            )
        if svc.port_fixed and port_offset():
            return self._fail(
                svc,
                REFUSED,
                "its start command picks its own port, which cannot be moved by PA_CONSOLE_PORT_OFFSET; "
                "start it yourself",
                port,
            )
        rec, _ = self._ours(svc.id)
        if rec is not None:
            st = self._status(svc)
            if st.state == PORT_BUSY:
                return Result(False, st, f"{svc.id}: {st.detail}")
            return Result(True, st, f"{svc.id}: already {st.state}")
        if (other := self._clock_elsewhere(svc)) is not None:  # one reminder clock per Planner database
            return Result(True, other, f"{svc.id}: {other.detail}")
        if not svc.installed():
            return self._fail(svc, NOT_INSTALLED, svc.not_installed_message(), port)
        if port is not None:
            found = procinfo.listeners(port)
            if found is None and not self._binds_loopback(self._argv(svc, port)):
                return self._fail(
                    svc,
                    UNKNOWN,
                    "cannot verify that it would listen on 127.0.0.1 only (no /proc or lsof); "
                    "not started. Put --bind/--host 127.0.0.1 in its argv to allow it",
                    port,
                )
            if self._busy(port):
                return self._fail(
                    svc, PORT_BUSY, f"port {port} is already in use by another process; left alone", port
                )
        return self._spawn(svc, port)

    def _argv(self, svc: Service, port: int | None) -> list[str]:
        return [a.replace("{port}", str(port or "")).replace("{host}", HOST) for a in svc.argv]

    def _env(self, svc: Service, port: int | None = None) -> dict[str, str]:
        env = sanitized_env(svc)
        if port_offset() and not live_ports_allowed():
            # dev/test run on shifted ports: keep it away from the user's real data and config
            # ONE sandbox for every child: the assistant reads the Planner's database from its data
            # folder, and a `pa` command with the same offset resolves the same place (paths.console_sandbox).
            for name, sub in (("XDG_DATA_HOME", "data"), ("XDG_CONFIG_HOME", "config")):
                d = self.root / "sandbox" / sub
                d.mkdir(parents=True, exist_ok=True, mode=0o700)
                env[name] = str(d)
            # the assistant's own sibling polling must follow the shift too, or a console-started assistant would
            # talk to the live apps: PA_PORT_<NAME> for every known sibling, PA_VOICELOG_PORT for voicelog. Each is
            # derived from the sibling's EFFECTIVE port (PA_PORT_<NAME> / [ports] override) and must itself be
            # neither a protected (live) port nor outside 1024-65535: an offset can land one sibling on another's
            # live port (offset 1: momentum -> 8766, vitalis), so every derived value is checked.
            off = port_offset()
            from personal_assistant.adapters.voicelog import voicelog_port

            derived = {
                f"PA_PORT_{sib.upper()}": (sib, self._sibling_port(sib, ports.configured_port(sib), off))
                for sib in ports.DEFAULT_PORTS
            }
            derived["PA_VOICELOG_PORT"] = ("voicelog", self._sibling_port("voicelog", voicelog_port(), off))
            for name, (sib, sp) in derived.items():
                if not 1024 <= sp <= 65535:
                    raise PortRefused(
                        f"PA_CONSOLE_PORT_OFFSET={off} would point it at {sib} on port {sp} (outside 1024-65535); "
                        "not started"
                    )
                if protected_reason(sp) is not None:
                    raise PortRefused(
                        f"PA_CONSOLE_PORT_OFFSET={off} would point it at {sib} on port {sp}, a live app's port; "
                        "not started (pick another offset, or set PA_CONSOLE_ALLOW_LIVE_PORTS=1)"
                    )
                env[name] = str(sp)
            if svc.id == "assistant":
                # its own Console panel and `pa` code must work out the same shifted ports (without the
                # offset the panel computed 8765.. and showed every app as "Refused, protected port"). It adds the
                # offset to voicelog's base port itself, so it gets the base, not the shifted value checked above.
                env["PA_CONSOLE_PORT_OFFSET"] = str(off)
                env["PA_VOICELOG_PORT"] = str(voicelog_port())
        if svc.data_env and svc.data_dir:
            env[svc.data_env] = str(svc.data_dir)
        if svc.port_env:
            p = effective_port(svc) if port is None else port
            if p is not None:
                env[svc.port_env] = str(p)  # explicit, so an inherited value can never move the child's port
        return env

    # the console service that hosts each sibling the assistant polls (focus-shield and business-hub live in `work`)
    SIBLING_SERVICE = MappingProxyType({
        "momentum": "planner", "vitalis": "vitalis", "business_hub": "work", "focus_shield": "work",
        "wellbeing": "wellbeing", "searxng": "searxng", "voicelog": "voicelog",
    })  # fmt: skip

    def _sibling_port(self, sib: str, configured: int, off: int) -> int:
        """The port the console really runs `sib` on (its service's effective port: offset applied once).
        PA_PORT_<NAME> is the assistant's own setting and may already hold a shifted port, so adding the offset to it
        polled 29500 + 20735 = 50235. Only a sibling the console does not run keeps `configured + offset`."""
        sid = self.SIBLING_SERVICE.get(sib)
        try:
            svc = self.registry.get(sid) if sid else None
        except ConsoleError:
            svc = None
        if svc is not None and svc.port is not None and not svc.external and not svc.externally_managed:
            p = effective_port(svc)
            if p is not None:
                return p
        if (
            sib != "voicelog"
            and paths.in_console_sandbox() is not None
            and os.environ.get(f"PA_PORT_{sib.upper()}")
        ):
            # this process is the assistant a console started: the console already put the final port in its
            # PA_PORT_<NAME>; adding the offset again pointed its own children at 28310 + 19905
            return configured
        return configured + off

    def _spawn_guard(
        self, svc: Service, port: int | None, argv: list[str], env: dict[str, str]
    ) -> str | None:
        """Check the ports the child will really receive, not only the one we computed: the one in argv where
        `{port}` stood, and the one in `port_env`. Every one must equal the effective port and none may be protected."""
        passed: list[int] = []
        for tmpl, real in zip(svc.argv, argv, strict=True):
            if "{port}" in tmpl:
                pattern = re.escape(tmpl).replace(re.escape("{host}"), re.escape(HOST))
                m = re.fullmatch(pattern.replace(re.escape("{port}"), r"(\d+)"), real)
                if m is None:
                    return "the port in its command line could not be read back"
                passed.extend(int(g) for g in m.groups())
        if svc.port_env:
            raw = env.get(svc.port_env, "")
            if not raw.isdigit():
                return f"{svc.port_env} is not set to a port"
            passed.append(int(raw))
        for p in passed:
            if p != port:
                return f"the port handed to the command ({p}) is not the console's port ({port})"
            if (r := protected_reason(p)) is not None:
                return r
        return None

    def _prepare_log(self, sid: str) -> str | None:
        """Refuse a symlink or special file at the log path; make the log private; rotate a non-empty one to `.1`.
        Returns a one-line reason on refusal."""
        logp = str(self.log_path(sid))
        if (bad := logpump.check_log_path(logp)) is not None:
            return bad
        try:
            try:
                fd = os.open(logp, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                fd = -1
            if fd >= 0:
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        return f"log path {logp} is not a regular file; refused (remove it to continue)"
                    os.fchmod(fd, 0o600)
                finally:
                    os.close(fd)
                if st.st_size > 0:
                    try:
                        os.replace(logp, logp + ".1")  # never follows a symlink at either name
                    except (
                        OSError
                    ) as e:  # `.1` cannot be replaced (a directory?): drop the old log, keep the cap
                        lfd = logpump.open_log(logp)
                        try:
                            os.ftruncate(lfd, 0)
                            os.write(lfd, logpump.rotate_failed_marker(logp, e))
                        finally:
                            os.close(lfd)
            os.close(logpump.open_log(logp))  # a fresh private file now, so the pump never creates it loosely
        except OSError as e:
            return f"the log file cannot be prepared: {e.strerror or type(e).__name__}"
        return None

    def _kill_group(self, proc: subprocess.Popen[bytes]) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)

    def _adopt_daemon(self, svc: Service, port: int, launcher: int, spawn_ticks: str | None) -> int | None:
        """The launcher exited 0 and left no process in our group. Wait for a listener on our port that is ours to
        adopt: same user, started after the launcher, and provably related to it: still in the launcher's session or
        process group (ids that stay reserved while a member lives), or with the launcher on its parent chain. A
        classic daemon (fork, setsid, fork, parent exits) loses all of that, so it is adopted only when the service opts
        in with `daemonizes = true` (then: the leader of a session of its own, started after the launcher). Anything
        else (nothing listens, a stranger that bound the port after the launcher exited) is not adopted: None.
        Limit: a daemon that never listens on the port cannot be found."""
        try:
            t0 = int(spawn_ticks or "")
        except ValueError:
            return None
        if procinfo.pid_alive(launcher) and procinfo.start_ticks(launcher) != spawn_ticks:
            return None  # the launcher's pid was recycled: its session/group id no longer names our launcher
        deadline = time.monotonic() + self.health_timeout
        while time.monotonic() < deadline:
            for h in sorted(procinfo.listener_pids(port) or ()):
                ids = procinfo.stat_ids(h)
                ticks = procinfo.start_ticks(h)
                if ids is None or ticks is None or not ticks.isdigit() or not procinfo.owned_by_me(h):
                    continue
                pgrp, sid = ids
                if pgrp <= 1 or pgrp == os.getpgrp() or int(ticks) <= t0:
                    continue
                related = (
                    sid == launcher or pgrp == launcher or procinfo.descends_from(h, launcher, spawn_ticks)
                )
                if related or (svc.daemonizes and pgrp == sid):
                    return pgrp
            time.sleep(0.2)
        return None

    def _refresh_hash(self, sid: str, proc: subprocess.Popen[bytes]) -> None:
        """A launcher may exec another program after it started. Once the service is settled (answering), re-record the
        command line of the leader we spawned, so later stop checks compare against the program that really runs."""
        if proc.poll() is not None:
            return
        rec = self._read_rec(sid)
        cmd = procinfo.cmdline(proc.pid)
        if rec is None or cmd is None or rec.get("pid") != proc.pid:
            return
        if rec.get("start_ticks") != procinfo.start_ticks(proc.pid):
            return
        rec["argv_hash"] = procinfo.hash_bytes(cmd)
        with contextlib.suppress(OSError):
            self._write_rec(sid, rec)

    def _share_model(self, svc: Service, env: Mapping[str, str]) -> str:
        """Keep a consented sibling's llm.env in step with the assistant's model settings (firstrun/share_model.py,
        D2), in the config folder the CHILD will read (a sandboxed one on shifted ports). Never blocks a start, never
        prints a key: the result is a fixed word."""
        from personal_assistant.firstrun import share_model

        raw = env.get("XDG_CONFIG_HOME") or ""
        root = Path(raw) if raw and os.path.isabs(raw) else Path(env.get("HOME") or Path.home()) / ".config"
        try:
            return share_model.sync_for_service(svc.id, root)
        except Exception:  # noqa: BLE001 - sharing is a convenience; the app still starts (and says it has no model)
            return "error"

    def _spawn(self, svc: Service, port: int | None) -> Result:
        self._ensure_dirs()
        argv = self._argv(svc, port)
        try:
            env = self._env(svc, port)
        except PortRefused as e:
            return self._fail(svc, REFUSED, str(e), port)
        self._share_model(svc, env)
        if (bad := self._spawn_guard(svc, port, argv, env)) is not None:
            return self._fail(svc, REFUSED, bad, port)
        logp = self.log_path(svc.id)
        if (bad := self._prepare_log(svc.id)) is not None:
            return self._fail(svc, STOPPED, bad, port)
        try:
            r, w = os.pipe()
        except OSError as e:
            return self._fail(svc, STOPPED, f"could not start: {e.strerror or type(e).__name__}", port)
        try:
            try:  # the bounded log writer: the service writes into this pipe, never into the file itself
                pump = subprocess.Popen(  # noqa: S603 - fixed argv
                    [sys.executable, "-I", logpump.__file__, str(logp), str(self.log_cap)],
                    stdin=r,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                    start_new_session=True,
                    close_fds=True,
                )
            except OSError as e:
                return self._fail(svc, STOPPED, f"could not start the log writer: {e.strerror}", port)
            finally:
                os.close(r)
            self._pumps.append(pump)
            try:
                proc = subprocess.Popen(  # noqa: S603 - argv list, no shell
                    argv,
                    cwd=svc.cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=w,
                    stderr=w,
                    start_new_session=True,
                    close_fds=True,
                )
            except OSError as e:
                return self._fail(svc, STOPPED, f"could not start: {e.strerror or type(e).__name__}", port)
        finally:
            os.close(w)
        spawn_ticks = procinfo.start_ticks(proc.pid)
        self._children[svc.id] = proc
        self._exit_codes.pop(svc.id, None)
        raw = None
        for _ in range(100):  # /proc/<pid>/cmdline is empty for a moment after the spawn: wait for the exec
            raw = procinfo.cmdline(proc.pid)
            if raw is not None or proc.poll() is not None:
                break
            time.sleep(0.02)
        lead = proc.pid  # the process group we manage
        adopted = False
        if raw is None and proc.poll() is not None and proc.returncode == 0 and port is not None:
            if procinfo.group_pids(proc.pid):
                raw = b""  # a launcher that already exited 0 but left its server in our group: that group is ours
            elif (got := self._adopt_daemon(svc, port, proc.pid, spawn_ticks)) is not None:
                lead, adopted = got, True  # it daemonised (setsid): adopted by its session
                raw = procinfo.cmdline(lead) or b""
        if (
            raw is None
        ):  # exited at once (or never showed a command line: do not manage what we cannot identify)
            if proc.poll() is None:
                self._kill_group(proc)
            return self._exited(svc, proc, port)

        def record(leader: int, cmd: bytes, adopt: bool) -> OSError | None:
            rec: dict[str, object] = {
                "pid": leader,
                "pgid": leader,
                "start_ticks": procinfo.start_ticks(leader),
                "argv_hash": procinfo.hash_bytes(cmd),
                "started": time.time(),
                "port": port,
                "loopback_argv": self._binds_loopback(argv),
                "log_pid": pump.pid,  # the log writer: status reports it when it dies before the service
                "log_ticks": procinfo.start_ticks(pump.pid),
            }
            if adopt:
                rec["adopted"] = True
            try:
                self._write_rec(svc.id, rec)
            except OSError as e:
                return e
            return None

        def abort(e: OSError, leader: int) -> Result:
            # the record is what makes it ours to stop: without it, do not leave it running
            self._kill_group(proc)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(leader, signal.SIGKILL)
            self._children.pop(svc.id, None)
            return self._fail(
                svc,
                ERROR,
                f"could not write its pid file ({e.strerror or type(e).__name__}); stopped it again",
                port,
            )

        if (err := record(lead, raw, adopted)) is not None:
            return abort(err, lead)
        deadline = time.monotonic() + (self.health_timeout if port is not None else 0.4)
        while time.monotonic() < deadline:
            if adopted:
                if not procinfo.group_pids(lead):
                    return self._exited(svc, proc, port)
            elif proc.poll() is not None and not (
                port is not None and proc.returncode == 0 and procinfo.group_pids(proc.pid)
            ):
                if (
                    port is not None
                    and proc.returncode == 0
                    and (got := self._adopt_daemon(svc, port, proc.pid, spawn_ticks))
                ):
                    lead, adopted = got, True
                    if (err := record(lead, procinfo.cmdline(lead) or b"", True)) is not None:
                        return abort(err, lead)
                    continue
                return self._exited(
                    svc, proc, port
                )  # a launcher that exited 0 but left its server running is fine
            foreign = port is not None and self._foreign_listener(lead, port)
            healthy = port is not None and not foreign and self._healthy(port, svc.health)
            if port is not None and (foreign or (healthy and self._foreign_listener(lead, port))):
                # a stranger took the port while ours started: its answer is not ours. Stop ours, leave it alone.
                self._terminate(svc.id)
                return self._fail(
                    svc,
                    PORT_BUSY,
                    f"port {port} was taken by a process outside our group while it started; stopped ours, "
                    "left that one alone",
                    port,
                )
            if port is not None and healthy:
                wide = self._exposed(port)
                if wide:
                    self._terminate(svc.id)
                    return self._fail(
                        svc, UNHEALTHY, f"it listened beyond 127.0.0.1 ({', '.join(wide)}); stopped it", port
                    )
                if wide is None and not self._binds_loopback(argv):
                    self._terminate(svc.id)
                    return self._fail(
                        svc, UNKNOWN, "cannot verify that it listens on 127.0.0.1 only; stopped it", port
                    )
                if not adopted:
                    self._refresh_hash(svc.id, proc)
                return Result(
                    True, self._status(svc), f"{svc.id}: running at http://{HOST}:{port}{svc.open_path}"
                )
            time.sleep(0.1)
        if not adopted and proc.poll() is not None and not procinfo.group_pids(proc.pid):
            return self._exited(svc, proc, port)
        if port is None:
            if not adopted:
                self._refresh_hash(svc.id, proc)
            return Result(True, self._status(svc), f"{svc.id}: started in the background (log: {logp})")
        st = self._status(svc)
        return Result(
            False,
            Status(
                svc.id,
                UNHEALTHY,
                f"no answer on {svc.health} within {self.health_timeout:g}s; see {logp}",
                lead,
                st.url,
                port,
            ),
            f"{svc.id}: unhealthy: no answer within {self.health_timeout:g}s (log: {logp})",
        )

    def _exited(self, svc: Service, proc: subprocess.Popen[bytes], port: int | None) -> Result:
        code = proc.poll()
        if procinfo.group_pids(proc.pid) and (port is not None or code not in (None, 0)):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(
                    proc.pid, signal.SIGKILL
                )  # a failed launcher's leftovers: our own group, pgid == pid
        self._drop_rec(svc.id)
        self._children.pop(svc.id, None)
        if port is None and code == 0:
            return Result(
                True,
                Status(svc.id, STOPPED, "finished (exit 0)"),
                f"{svc.id}: ran and finished (log: {self.log_path(svc.id)})",
            )
        if code == 0 and port is not None:
            return self._fail(
                svc,
                STOPPED,
                f"exited (daemonised?) not tracked: nothing of ours is listening on port {port} (if it detaches "
                f"on purpose, set daemonizes = true under [console.services.{svc.id}]); see {self.log_path(svc.id)}",
                port,
            )
        return self._fail(svc, STOPPED, f"exited with code {code}; see {self.log_path(svc.id)}", port)

    def stop(self, sid: str) -> Result:
        svc = self.registry.get(sid)
        if service_bridge.covers(sid):
            res = service_bridge.act(sid, "down")
            self._log(
                sid, "console.stop", "ok (jarvis.service)" if res.ok else f"refused: {res.status.state}"
            )
            return res
        if svc.externally_managed:
            res = self._refuse_external(svc)
            self._log(sid, "console.stop", "refused: external")
            return res
        with self._exclusive(svc.id) as got:
            if not got:
                res = self._fail(svc, STARTING, "another start or stop of it is still running; try again")
            else:
                res = self._stop(svc)
        self._log(sid, "console.stop", "ok" if res.ok else f"refused: {res.status.state}")
        if res.ok and svc.follows:
            self._want(sid, False)  # stopped on purpose: ensure_running leaves it down
        return res

    def _stop(self, svc: Service) -> Result:
        if svc.docker:
            return self._stop_docker(svc)
        rec, note = self._ours(svc.id)
        if rec is None:
            st = self._status(svc)
            if note.startswith(UNTRUSTED):
                return Result(False, st, f"{svc.id}: {note}")
            if st.state == PORT_BUSY:
                return Result(False, st, f"{svc.id}: not started by the console; left running")
            if st.state == RUNNING:  # the reminder clock another launcher runs (see _clock_elsewhere)
                return Result(True, st, f"{svc.id}: not started by the console; left running")
            return Result(True, st, f"{svc.id}: already stopped" + (f" ({note})" if note else ""))
        self._terminate(svc.id)
        return Result(True, self._status(svc), f"{svc.id}: stopped")

    def _terminate(self, sid: str) -> None:
        """SIGTERM then SIGKILL the process group we created. Re-verifies before every signal: the record must be
        consistent (pgid == pid) and the leader, while alive, must still be the leader of that very group."""
        rec, _ = self._ours(sid)
        if rec is None:
            return
        pid = int(rec["pid"])  # type: ignore[call-overload]
        pgid = int(rec.get("pgid", pid))  # type: ignore[call-overload]
        if pgid <= 1 or pgid != pid or pgid == os.getpgrp():
            self._drop_rec(sid)
            return
        for sig, wait in ((signal.SIGTERM, self.stop_timeout), (signal.SIGKILL, 3.0)):
            if self._ours(sid)[0] is None:
                break
            if procinfo.pid_alive(pid):
                try:
                    if os.getpgid(pid) != pgid:
                        break  # not its own group leader: never signal
                except OSError:
                    break
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, sig)
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                self._reap_all()
                if not procinfo.group_pids(pgid):
                    break
                time.sleep(0.05)
            if not procinfo.group_pids(pgid):
                break
        self._reap_all()
        if not procinfo.group_pids(pgid):
            self._children.pop(sid, None)
            self._drop_rec(sid)

    def up(self, sid: str, *, kill_switch: bool | None = None) -> list[Result]:
        """`all` starts the core apps (planner, vitalis, work) plus any id in `[console] autostart`. Optional services,
        tools and the assistant itself start only when named."""
        if sid != "all":
            first = self.start(sid, kill_switch=kill_switch)
            companions = [s for s in self.registry.all() if s.follows == sid and s.enabled and s.argv]
            if not first.ok or self.registry.get(sid).externally_managed:
                return [first]
            return [first, *(self.start(s.id, kill_switch=kill_switch) for s in companions)]
        if (
            service_bridge.active()
        ):  # jarvis.service is the one launch path: ask its manager, start nothing ourselves
            return service_bridge.act_all(
                "up", kill=self._kill_switch() if kill_switch is None else kill_switch
            )
        web_on: bool | None = None

        def wanted(s: Service) -> bool:
            nonlocal web_on
            if s.kind == "core" or s.id in self.registry.autostart:
                return True
            if (
                s.docker and s.id == "searxng"
            ):  # Jarvis's own search comes up with the stack once web search is on
                if web_on is None:
                    web_on = self._web_search_enabled()
                return web_on
            return False

        picked = [
            s
            for s in self.registry.all()
            if s.enabled
            and not s.externally_managed
            and (s.argv or s.docker)
            and (s.port is not None or s.follows)
            and wanted(s)
        ]
        out: dict[str, Result] = {}
        for s in [x for x in picked if not x.follows] + [x for x in picked if x.follows]:  # leaders first
            if s.follows and s.follows in out and not out[s.follows].ok:
                lead = out[s.follows]
                out[s.id] = self._fail(
                    s, STOPPED, f"not started: {s.follows} did not start ({lead.status.state})"
                )
                continue
            out[s.id] = self.start(s.id, kill_switch=kill_switch)
        return list(out.values())

    def down(self, sid: str) -> list[Result]:
        if sid != "all":
            svc = self.registry.get(sid)
            companions = [
                s for s in self.registry.all() if s.follows == svc.id and os.path.lexists(self.pid_path(s.id))
            ]
            return [*(self.stop(s.id) for s in companions), self.stop(sid)]
        out = service_bridge.act_all("down") if service_bridge.active() else []
        for s in self.registry.all():
            if service_bridge.covers(s.id):
                continue
            if s.docker:
                if self._docker_has_containers(s):
                    out.append(self.stop(s.id))
            elif not s.externally_managed and os.path.lexists(self.pid_path(s.id)):
                out.append(self.stop(s.id))
        return out

    # ---- Docker Compose services (Jarvis's own SearXNG) ----------------------------------------------------
    def _compose(self, svc: Service, port: int | None) -> docker_service.ComposeProject:
        """Only the service's own allowed project. A shifted (dev/test) run uses the `-test` project, never the real one."""
        project = svc.compose_project or ""
        if port_offset() and not live_ports_allowed() and not project.endswith("-test"):
            project += "-test"
        return docker_service.ComposeProject(
            project,
            docker_service.check_compose_file(svc.compose_file),
            docker_service.check_port(port),
            docker=self._docker,
            runner=self._docker_runner,
        )

    def _docker_installed(self, svc: Service) -> bool:
        if self._docker is None:
            # under tests the real docker CLI is never run (a test hands in a fake one): hermetic, never the user's
            return "PYTEST_CURRENT_TEST" not in os.environ and svc.installed()
        return (
            svc.compose_file is not None and svc.compose_file.is_file() and os.access(self._docker, os.X_OK)
        )

    def _docker_has_containers(self, svc: Service) -> bool:
        if not self._docker_installed(svc):
            return False
        try:
            return bool(self._compose(svc, effective_port(svc)).ps())
        except (docker_service.DockerRefused, ConsoleError):
            return False

    def _status_docker(self, svc: Service) -> Status:
        if not svc.enabled:
            return Status(svc.id, DISABLED, f"off; set enabled = true under [console.services.{svc.id}]")
        raw = effective_port(svc)
        try:
            port = docker_service.check_port(raw)
        except docker_service.DockerRefused as e:
            return Status(svc.id, REFUSED, str(e), port=raw)
        url = f"http://{HOST}:{port}{svc.open_path}"
        if not self._docker_installed(svc):
            return Status(svc.id, NOT_INSTALLED, svc.not_installed_message(), None, url, port)
        try:
            comp = self._compose(svc, port)
            found = comp.ps()
        except docker_service.DockerRefused as e:
            return Status(svc.id, UNKNOWN, str(e), None, url, port)
        if not found:
            if self._busy(port):
                return Status(
                    svc.id, PORT_BUSY, f"port {port} is in use by something else; left alone", None, url, port
                )
            return Status(svc.id, STOPPED, f"start it with `pa console up {svc.id}`", None, url, port)
        bad = docker_service.non_loopback(found)
        if bad:
            return Status(
                svc.id, UNHEALTHY, f"published beyond 127.0.0.1 ({', '.join(bad)}); stop it", None, url, port
            )
        running = [c for c in found if c.state == "running"]
        if not running:
            return Status(svc.id, STOPPED, f"container {found[0].state}; start it again", None, url, port)
        other = sorted({p for c in running for _a, p in c.published if p != port})
        if other:
            return Status(
                svc.id,
                UNHEALTHY,
                f"published on port {other[0]}, not {port}; restart it (down, then up)",
                None,
                url,
                port,
            )
        health = {c.health for c in running}
        label = f"docker compose project {comp.project}"
        if "unhealthy" in health:
            return Status(
                svc.id,
                UNHEALTHY,
                f"{label}: healthcheck failing; see `pa console logs {svc.id}`",
                None,
                url,
                port,
            )
        if self._healthy(port, svc.health):
            return Status(svc.id, RUNNING, label, None, url, port)
        if "starting" in health:
            return Status(svc.id, STARTING, f"{label}: waiting for its healthcheck", None, url, port)
        return Status(svc.id, UNHEALTHY, f"{label}: no answer on {svc.health}", None, url, port)

    def _start_docker(self, svc: Service, port: int | None) -> Result:
        try:
            comp = self._compose(svc, port)
        except docker_service.DockerRefused as e:
            return self._fail(svc, REFUSED, str(e), port)
        if not self._docker_installed(svc):
            return self._fail(svc, NOT_INSTALLED, svc.not_installed_message(), port)
        st = self._status_docker(svc)
        if st.state == RUNNING:
            return Result(True, st, f"{svc.id}: already running")
        if st.state in (PORT_BUSY, REFUSED, UNKNOWN):
            return Result(False, st, f"{svc.id}: {st.detail}")
        try:
            comp.up()
            bad = docker_service.non_loopback(comp.ps())
            if bad:
                comp.down()
                return self._fail(
                    svc, UNHEALTHY, f"was published beyond 127.0.0.1 ({', '.join(bad)}); stopped it", port
                )
        except docker_service.DockerRefused as e:
            return self._fail(svc, ERROR, str(e), port)
        st = self._status_docker(svc)
        ok = st.state in (RUNNING, STARTING)
        return Result(ok, st, f"{svc.id}: " + ("started" if ok else st.detail or st.state))

    def _stop_docker(self, svc: Service) -> Result:
        if not self._docker_installed(svc):
            return Result(True, self._status_docker(svc), f"{svc.id}: not installed; nothing to stop")
        try:
            comp = self._compose(svc, effective_port(svc))
            comp.down()
        except docker_service.DockerRefused as e:
            return self._fail(svc, ERROR, str(e))
        return Result(True, self._status_docker(svc), f"{svc.id}: stopped")

    def logs(self, sid: str, tail: int = 200) -> str:
        """The last lines of a service's output: `docker compose logs` for a Docker service, else its console log."""
        svc = self.registry.get(sid)
        tail = max(1, min(int(tail), 2000))
        if svc.docker:
            if not self._docker_installed(svc):
                raise ConsoleError(f"{sid}: {svc.not_installed_message()}")
            try:
                return self._compose(svc, effective_port(svc)).logs(tail)
            except docker_service.DockerRefused as e:
                raise ConsoleError(f"{sid}: {e}") from None
        if svc.externally_managed:
            raise ConsoleError(f"{sid}: {self._external_message(svc)}")
        try:
            lines = self.log_path(sid).read_text(errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-tail:])


# Imported last: service_bridge uses this module's Status and Result (and the names above must exist first).
from personal_assistant.console import service_bridge  # noqa: E402
