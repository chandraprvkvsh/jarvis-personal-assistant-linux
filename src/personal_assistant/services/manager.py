"""The Jarvis service manager: start in dependency order, watch health, restart with backoff, report status.

One Manager lives in the jarvis.service daemon (`pa services run`). `tick()` is the whole control loop and never
blocks for long: a process start is a Popen, a docker compose action runs in a worker thread.

States (green = running; yellow = starting/waiting/degraded; red = everything else):
  running     answering on its health URL (or, without one, its process is alive)
  starting    started, not answering yet (within health_timeout)
  waiting     a hard dependency is not running yet (within dependency_timeout)
  degraded    running, but a dependency or a wanted service is down (it keeps working; Jarvis says what is missing)
  restarting  it failed; the next start is scheduled with backoff (detail says when)
  blocked     a dependency stayed down past dependency_timeout (a service with start_without_after starts instead), or preflight found a reason it cannot start
  failed      restart = "no"/"on-failure" and it ended; or a port held by something that is not ours
  port busy   its port is held by a process Jarvis did not start (left alone, never killed)
  stopped     not wanted (pa services down) or start_at_login = false
  refused     the assistant's kill switch is on: nothing starts
Every non-green state carries `last_error` and a `hint` (the fix).
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from personal_assistant.services import envfiles
from personal_assistant.services.catalogue import HOST, Catalogue, ServiceSpec, argv, bin_dir

RUNNING, STARTING, WAITING, DEGRADED = "running", "starting", "waiting", "degraded"
RESTARTING, BLOCKED, FAILED, PORT_BUSY, STOPPED, REFUSED = (
    "restarting", "blocked", "failed", "port busy", "stopped", "refused",
)  # fmt: skip
GREEN = frozenset({RUNNING})
YELLOW = frozenset({STARTING, WAITING, DEGRADED})
LOG_CAP = 5 * 1024 * 1024
STOP_FAILED = "could not be stopped; its containers may still be running"
BASE_ENV = ("PATH", "HOME", "LANG", "LANGUAGE", "TZ", "VIRTUAL_ENV", "USER", "LOGNAME")
SESSION_ENV = ("DBUS_SESSION_BUS_ADDRESS", "DISPLAY", "WAYLAND_DISPLAY", "PULSE_SERVER", "PIPEWIRE_RUNTIME_DIR",
               "XAUTHORITY")  # fmt: skip


def color(state: str) -> str:
    return "green" if state in GREEN else "yellow" if state in YELLOW else "red"


def http_health(url: str, timeout: float = 2.0) -> bool:
    from urllib.parse import urlsplit

    u = urlsplit(url)
    if u.hostname != HOST or u.port is None:
        return False
    conn = http.client.HTTPConnection(HOST, u.port, timeout=timeout)
    try:
        conn.request("GET", u.path or "/", headers={"Host": f"{HOST}:{u.port}", "Connection": "close"})
        return conn.getresponse().status < 500
    except Exception:  # noqa: BLE001 - a probe answers down, never raises (a status page must not 500)
        return False
    finally:
        conn.close()


def port_in_use(port: int) -> bool:
    import socket

    try:
        with contextlib.closing(socket.socket()) as s:
            s.settimeout(0.3)
            return s.connect_ex((HOST, port)) == 0
    except Exception:  # noqa: BLE001 - unknown is "not ours to use": the start path re-checks
        return False


def _start_ticks(pid: int) -> str | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    fields = raw[raw.rfind(")") + 2 :].split()
    if len(fields) < 20 or fields[0] == "Z":
        return None
    return fields[19]


# ---- processes ----------------------------------------------------------------------------------------------------
class ProcessRunner:
    """Starts a process in its own session (pgid == pid), logs to a private file, remembers it in a 0600 pid file so a
    restarted daemon re-adopts it (same pid AND same start time; a recycled pid is never signalled)."""

    def __init__(self, state_dir: Path, *, log_cap: int = LOG_CAP) -> None:
        self.run_dir = state_dir / "run"
        self.log_dir = state_dir / "log"
        # the services' own temp folder: other programs had used up the user's quota in /tmp, so the speech
        # library could not unpack itself there and every spoken answer was silent
        self.tmp_dir = state_dir / "tmp"
        self.log_cap = log_cap
        self._children: dict[str, subprocess.Popen[bytes]] = {}
        self.exit_codes: dict[str, int] = {}

    def _dirs(self) -> None:
        for d in (self.run_dir, self.log_dir, self.tmp_dir):
            d.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(d, 0o700)

    def log_path(self, name: str) -> Path:
        return self.log_dir / f"{name}.log"

    def _pid_path(self, name: str) -> Path:
        return self.run_dir / f"{name}.json"

    def _read(self, name: str) -> dict[str, Any] | None:
        p = self._pid_path(name)
        try:
            st = p.lstat()
            if not p.is_file() or p.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
                return None
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("pid"), int) or data["pid"] < 2:
            return None
        return data

    def rotate(self, name: str) -> None:
        p = self.log_path(name)
        with contextlib.suppress(OSError):
            if p.stat().st_size > self.log_cap:
                with open(p, "rb") as src, open(str(p) + ".1", "wb") as dst:
                    src.seek(-min(self.log_cap, p.stat().st_size), os.SEEK_END)
                    dst.write(src.read())
                os.chmod(str(p) + ".1", 0o600)
                os.truncate(p, 0)  # the child writes with O_APPEND: it continues at the new end

    def start(self, name: str, cmd: list[str], env: dict[str, str], cwd: str | None = None) -> int:
        self._dirs()
        self.rotate(name)
        fd = os.open(self.log_path(name), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        try:
            with contextlib.suppress(OSError):
                os.write(
                    fd, f"\n---- jarvis: starting {name} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode()
                )
            proc = subprocess.Popen(  # noqa: S603 - argv list, no shell
                cmd, env={"TMPDIR": str(self.tmp_dir), **env}, cwd=cwd, stdin=subprocess.DEVNULL, stdout=fd, stderr=fd,
                start_new_session=True, close_fds=True,
            )  # fmt: skip
        finally:
            os.close(fd)
        self._children[name] = proc
        self.exit_codes.pop(name, None)
        ticks = None
        for _ in range(50):
            ticks = _start_ticks(proc.pid)
            if ticks or proc.poll() is not None:
                break
            time.sleep(0.01)
        rec = {"pid": proc.pid, "start_ticks": ticks, "started": time.time(), "argv0": cmd[0]}
        tmp = self._pid_path(name).with_suffix(".tmp")
        fdw = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fdw, "w") as f:
            f.write(json.dumps(rec))
        os.replace(tmp, self._pid_path(name))
        return proc.pid

    def alive(self, name: str) -> int | None:
        child = self._children.get(name)
        if child is not None and child.poll() is not None:
            self.exit_codes[name] = child.returncode
            self._children.pop(name, None)
        rec = self._read(name)
        if rec is None:
            return None
        pid = rec["pid"]
        if rec.get("start_ticks") and _start_ticks(pid) == rec["start_ticks"]:
            return int(pid)
        with contextlib.suppress(OSError):
            self._pid_path(name).unlink()
        return None

    def stop(self, name: str, timeout: float = 10.0) -> None:
        pid = self.alive(name)
        if pid is None:
            return
        try:
            if os.getpgid(pid) != pid:
                return  # not the leader of the group we made: never signal
        except OSError:
            return
        for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, 3.0)):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, sig)
            end = time.monotonic() + wait
            while time.monotonic() < end:
                child = self._children.get(name)
                if child is not None:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        child.wait(timeout=0.05)
                if self.alive(name) is None:
                    break
                time.sleep(0.05)
            if self.alive(name) is None:
                break
        with contextlib.suppress(OSError):
            self._pid_path(name).unlink()


# ---- runtime state ------------------------------------------------------------------------------------------------
@dataclass
class Runtime:
    want: bool = False
    state: str = STOPPED
    detail: str = ""
    last_error: str = ""
    hint: str = ""
    restarts: int = 0
    fails: int = 0
    next_start: float = 0.0
    started_at: float = 0.0
    healthy_since: float | None = None
    last_healthy: float | None = None  # the last time its health URL answered
    silent_since: float | None = None  # the first missed probe of the current silence
    waiting_since: float | None = None
    busy: bool = False  # a docker worker thread is running for it
    pid: int | None = None
    ever_started: bool = False
    history: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ServiceStatus:
    name: str
    title: str
    kind: str
    state: str
    color: str
    detail: str
    last_error: str
    hint: str
    port: int | None
    url: str | None
    pid: int | None
    restarts: int
    start_at_login: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Manager:
    def __init__(
        self,
        catalogue: Catalogue,
        *,
        state_dir: Path,
        runner: ProcessRunner | None = None,
        docker: Any = None,
        health: Callable[[str], bool] = http_health,
        port_busy: Callable[[int], bool] = port_in_use,
        clock: Callable[[], float] = time.monotonic,
        kill_switch: Callable[[], bool] | None = None,
        blockers: Callable[[list[str]], dict[str, list[Any]]] | None = None,
        stop_timeout: float = 10.0,
    ) -> None:
        self.cat = catalogue
        self.state_dir = state_dir
        self.runner = runner or ProcessRunner(state_dir)
        if docker is None:
            from personal_assistant.services.dockerctl import JarvisDocker

            docker = JarvisDocker(catalogue, state_dir=state_dir / "compose")
        self.docker = docker
        self.health = health
        self.port_busy = port_busy
        self.clock = clock
        self.kill_switch = kill_switch or (lambda: False)
        self.blockers = blockers
        self.stop_timeout = stop_timeout
        self.rt: dict[str, Runtime] = {n: Runtime() for n in catalogue.services}
        self.lock = threading.RLock()
        self._blocked: dict[str, list[Any]] = {}
        self._blocked_at = -1e9

    # ---- desired state ------------------------------------------------------------------------------------------
    def want(self, names: list[str] | None = None) -> list[str]:
        """Mark services (and their hard dependencies) as wanted. None: every start_at_login service."""
        with self.lock:
            if names is None:
                base = [n for n, s in self.cat.services.items() if s.start_at_login and s.enabled]
            else:
                base = [self.cat.get(n).name for n in names]
            order = self.cat.order(base)
            for n in order:
                r = self.rt[n]
                if not r.want:
                    r.want, r.fails, r.next_start, r.waiting_since = True, 0, 0.0, None
                    if r.state in (STOPPED, FAILED, BLOCKED, REFUSED, PORT_BUSY):
                        r.state, r.detail = WAITING, "queued"
            self._blocked_at = -1e9  # re-run preflight for the new set
            return order

    def down(self, names: list[str] | None = None) -> list[str]:
        """Stop in reverse dependency order. Stopping a service also stops what hard-depends on it."""
        with self.lock:
            targets = set(self.cat.services if names is None else [self.cat.get(n).name for n in names])
            grow = True
            while grow:
                grow = False
                for n, s in self.cat.services.items():
                    if n not in targets and (set(s.depends_on) & targets or (s.provided_by in targets)):
                        targets.add(n)
                        grow = True
            order = [n for n in reversed(self.cat.order(list(targets))) if n in targets]
            for n in order:
                self.rt[n].want = False
        for n in order:
            self._stop_one(n)
        return order

    def restart(self, name: str) -> None:
        spec = self.cat.get(name)
        target = spec.provided_by or spec.name
        self._stop_one(target)
        with self.lock:
            r = self.rt[target]
            r.want, r.fails, r.next_start = True, 0, 0.0
            r.history.append("restart requested")
        self.want([name])

    def _stop_one(self, n: str) -> None:
        spec = self.cat.services[n]
        r = self.rt[n]
        if spec.provided_by:
            pass
        elif spec.kind == "process":
            self.runner.stop(n, self.stop_timeout)
        else:
            try:
                res = self.docker.stop(n) if self._docker_ready(spec) else None
                error = "" if res is None or res.ok else res.output[-300:] or "docker compose stop failed"
            except Exception as e:  # noqa: BLE001 - a refusal from docker must not lose the reply or the other stops
                error = str(e)[:300] or type(e).__name__
            if error:
                with self.lock:
                    r.last_error = error
                    self._set(r, FAILED, STOP_FAILED, f"try again: pa services down {n}")
                return
        with self.lock:
            if r.detail == STOP_FAILED:  # an earlier stop failed and this one worked
                r.last_error = r.hint = ""
            r.state, r.detail, r.pid, r.healthy_since, r.started_at = (
                STOPPED,
                "stopped by request",
                None,
                None,
                0.0,
            )
            r.ever_started = False

    def _docker_ready(self, spec: ServiceSpec) -> bool:
        from personal_assistant.services.catalogue import compose_files

        return all(f.is_file() for f in compose_files(spec))

    # ---- the control loop -----------------------------------------------------------------------------------------
    def tick(self) -> None:
        now = self.clock()
        wanted = [n for n in self.cat.order() if self.rt[n].want]
        if self.blockers is not None and now - self._blocked_at > 60.0:
            try:
                self._blocked = self.blockers(wanted)
            except Exception as e:  # noqa: BLE001 - preflight trouble must never stop the loop
                self._blocked = {}
                for n in wanted:
                    self.rt[n].history.append(f"preflight error: {type(e).__name__}")
            self._blocked_at = now
        for n in wanted:
            with self.lock:
                try:
                    self._tick_one(self.cat.services[n], self.rt[n], now)
                except Exception as e:  # noqa: BLE001 - one service's trouble never stops the others
                    r = self.rt[n]
                    r.state, r.last_error = FAILED, f"internal error: {type(e).__name__}: {e}"[:300]
                    r.hint = "see the jarvis.service journal: journalctl --user -u jarvis.service"

    def _alive(self, spec: ServiceSpec, r: Runtime) -> bool:
        if spec.kind == "process":
            r.pid = self.runner.alive(spec.name)
            return r.pid is not None
        if spec.health_url and self.health(spec.health_url):
            return True
        try:
            running, _total = self.docker.running(spec.name)
        except Exception as e:  # noqa: BLE001
            r.last_error = str(e)[:300]
            return False
        return bool(running > 0)

    def _healthy(self, spec: ServiceSpec) -> bool:
        return self.health(spec.health_url) if spec.health_url else True

    def _backoff(self, fails: int) -> float:
        d = self.cat.defaults
        return min(d.backoff_max, d.backoff_initial * (2 ** max(0, fails - 1)))

    def _deps_state(self, spec: ServiceSpec) -> tuple[list[str], list[str]]:
        hard = [d for d in spec.depends_on if self.rt[d].state not in (RUNNING, DEGRADED)]
        soft = [d for d in spec.wants if self.rt[d].want and self.rt[d].state not in (RUNNING, DEGRADED)]
        return hard, [s for s in soft if s not in hard]

    def _start_without(self, spec: ServiceSpec, r: Runtime, hard: list[str], now: float) -> bool:
        """One broken app must not keep Jarvis itself down: after `start_without_after` seconds, or at once when every
        missing dependency has already failed, the service starts and shows "degraded" until they are back."""
        if spec.start_without_after is None:
            return False
        if all(self.rt[d].state in (BLOCKED, FAILED, PORT_BUSY) for d in hard):
            return True
        return r.waiting_since is not None and now - r.waiting_since >= spec.start_without_after

    def _set(self, r: Runtime, state: str, detail: str = "", hint: str = "") -> None:
        if state != r.state:
            r.history.append(f"{state}: {detail}"[:200])
            del r.history[:-20]
        r.state, r.detail, r.hint = state, detail, hint

    def _tick_one(self, spec: ServiceSpec, r: Runtime, now: float) -> None:
        d = self.cat.defaults
        if r.busy:
            return  # a docker action is in progress; its thread sets the state
        if spec.provided_by:
            host = self.rt[spec.provided_by]
            if host.state in (RUNNING, DEGRADED) and self._healthy(spec):
                self._set(r, RUNNING, f"served by {spec.provided_by}")
            elif host.state in (RUNNING, DEGRADED):
                self._set(r, DEGRADED, f"{spec.provided_by} runs but {spec.health} does not answer",
                          f"see pa services logs {spec.provided_by}")  # fmt: skip
            else:
                self._set(r, host.state if host.state != RUNNING else WAITING, f"served by {spec.provided_by}",
                          host.hint)  # fmt: skip
            return
        alive = self._alive(spec, r)
        if alive:
            r.waiting_since = None
            if not r.ever_started:  # adopted after a daemon restart, or a container docker brought back
                r.ever_started, r.started_at = True, r.started_at or now
            if self._healthy(spec):
                r.last_healthy, r.silent_since = now, None
                if r.healthy_since is None:
                    r.healthy_since = now
                if now - r.healthy_since >= d.stable_after:
                    r.fails = 0
                hard, soft = self._deps_state(spec)
                missing = hard + soft
                if missing:
                    self._set(r, DEGRADED, "running; not available: " + ", ".join(missing) +
                              " (Jarvis keeps working and says what is missing)",
                              "pa services status " + missing[0])  # fmt: skip
                else:
                    self._set(r, RUNNING, "")
                return
            r.healthy_since = None
            if now - r.started_at < d.health_timeout and r.ever_started:
                self._set(r, STARTING, f"waiting for {spec.health} to answer")
                return
            limit = d.health_timeout
            if r.last_healthy is not None and r.last_healthy >= r.started_at:
                # it answered earlier in this run: one missed probe (a busy moment, a slow disk) is not a failure.
                # Say so, keep it running, and restart only when the silence lasts.
                if r.silent_since is None:
                    r.silent_since = now
                limit = d.unhealthy_after
                if now - r.silent_since < limit:
                    self._set(
                        r,
                        DEGRADED,
                        f"running; not answering on {spec.health} for {now - r.silent_since:.0f}s "
                        f"(restarted if this lasts {limit:g}s)",
                        self._log_hint(spec),
                    )
                    return
            r.silent_since = None
            # alive but not answering past the timeout: count a failure and restart it
            r.last_error = f"no answer on {spec.health_url} for {limit:g}s"
            r.fails += 1
            r.restarts += 1
            if spec.kind == "process":
                self.runner.stop(spec.name, self.stop_timeout)
            r.ever_started = False
            r.next_start = now + self._backoff(r.fails)
            self._set(
                r, RESTARTING, f"unhealthy; restarting in {r.next_start - now:.0f}s", self._log_hint(spec)
            )
            if spec.kind == "docker-compose":
                self._docker_async(spec, r, "restart", now)
            return
        # not alive
        r.healthy_since = None
        if r.ever_started:  # it was running (or starting) and is gone: a failure
            code = self.runner.exit_codes.get(spec.name) if spec.kind == "process" else None
            r.last_error = (
                f"exited with code {code}" if code is not None else "stopped unexpectedly (exit code unknown)"
            )
            r.ever_started = False
            r.fails += 1
            if spec.restart == "no" or (spec.restart == "on-failure" and code == 0):
                self._set(
                    r,
                    FAILED,
                    r.last_error,
                    f"restart policy is {spec.restart!r}: pa services restart {spec.name}",
                )
                r.want = False
                return
            r.restarts += 1
            r.next_start = now + self._backoff(r.fails)
        if now < r.next_start:
            self._set(
                r, RESTARTING, f"{r.last_error}; next try in {r.next_start - now:.0f}s", self._log_hint(spec)
            )
            return
        if blocked := self._blocked.get(spec.name):
            first = blocked[0]
            r.last_error = getattr(first, "message", str(first))
            self._set(r, BLOCKED, "preflight: " + r.last_error, getattr(first, "hint", ""))
            return
        hard, _soft = self._deps_state(spec)
        if hard and not self._start_without(spec, r, hard, now):
            if r.waiting_since is None:
                r.waiting_since = now
            if now - r.waiting_since > d.dependency_timeout:
                self._set(r, BLOCKED, "waiting too long for " + ", ".join(hard),
                          f"fix {hard[0]} first: pa services status {hard[0]}")  # fmt: skip
            else:
                self._set(r, WAITING, "waiting for " + ", ".join(hard))
            return
        if self.kill_switch():
            self._set(r, REFUSED, "the kill switch is on; nothing starts", "turn it off: pa kill off")
            return
        if spec.kind == "process":
            if spec.port is not None and self.port_busy(spec.port):
                r.last_error = f"port {spec.port} is in use by a process Jarvis did not start"
                self._set(r, PORT_BUSY, r.last_error + " (left alone)",
                          f"find it: ss -ltnp 'sport = :{spec.port}'; stop it yourself, or change the port")  # fmt: skip
                r.next_start = now + self._backoff(max(1, r.fails))
                return
            try:
                r.pid = self.runner.start(spec.name, argv(spec), self.env_for(spec), spec.cwd)
            except (OSError, envfiles.EnvFileError) as e:
                r.last_error = f"could not start: {e}"[:300]
                r.fails += 1
                r.next_start = now + self._backoff(r.fails)
                self._set(r, RESTARTING, r.last_error, "pa services doctor")
                return
            r.started_at, r.ever_started = now, True
            self._set(r, STARTING, "started")
        else:
            r.started_at = now
            self._docker_async(spec, r, "up", now)

    def _docker_async(self, spec: ServiceSpec, r: Runtime, action: str, now: float) -> None:
        r.busy = True
        self._set(r, STARTING, f"docker compose {action} -p {spec.project}")

        def work() -> None:
            try:
                res = getattr(self.docker, action)(spec.name)
                ok, out = res.ok, res.output
            except Exception as e:  # noqa: BLE001
                ok, out = False, str(e)
            with self.lock:
                r.busy = False
                if ok:
                    r.ever_started = True
                    r.started_at = self.clock()
                else:
                    r.last_error = out[-300:] or f"docker compose {action} failed"
                    r.fails += 1
                    r.next_start = self.clock() + self._backoff(r.fails)
                    self._set(r, RESTARTING, r.last_error, f"pa services logs {spec.name}")

        threading.Thread(target=work, name=f"jarvis-docker-{spec.name}", daemon=True).start()

    def _log_hint(self, spec: ServiceSpec) -> str:
        return f"pa services logs {spec.name}"

    # ---- environment --------------------------------------------------------------------------------------------
    def env_for(self, spec: ServiceSpec) -> dict[str, str]:
        src = os.environ
        env = {k: v for k, v in src.items() if k in BASE_ENV or k.startswith(("XDG_", "LC_"))}
        if spec.session_env:
            env.update({k: v for k, v in src.items() if k in SESSION_ENV})
            rt = env.get("XDG_RUNTIME_DIR")
            if rt and "DBUS_SESSION_BUS_ADDRESS" not in env:
                env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={rt}/bus"
        b = str(bin_dir())
        env["PATH"] = b + os.pathsep + env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
        env["PYTHONUNBUFFERED"] = "1"
        env.update(self.cat.sibling_ports())
        env.update(dict(spec.env))
        env.update(envfiles.read_env(envfiles.env_path(spec)))
        if spec.port_env and spec.port is not None:
            env[spec.port_env] = str(spec.port)
        if spec.name == "reminders":  # a fired reminder is filed under the assistant's name, not "Momentum"
            from personal_assistant.config import assistant_name

            env.setdefault("MOMENTUM_NOTIFY_APP_NAME", assistant_name())
        return env

    # ---- reporting ----------------------------------------------------------------------------------------------
    def status(self) -> list[ServiceStatus]:
        out = []
        with self.lock:
            for n in self.cat.order():
                s, r = self.cat.services[n], self.rt[n]
                state = r.state
                hint = r.hint
                if state == STOPPED and not r.want and not s.start_at_login:
                    hint = hint or f"off at login; start it: pa services up {n}"
                out.append(
                    ServiceStatus(
                        n, s.title, s.kind, state, color(state), r.detail, r.last_error, hint, s.port,
                        s.health_url, r.pid, r.restarts, s.start_at_login,
                    )
                )  # fmt: skip
        return out

    def write_status(self, path: Path, *, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        body = {
            "updated": time.time(),
            "daemon_pid": os.getpid(),
            "services": [s.to_dict() for s in self.status()],
        }
        body.update(extra or {})
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(body, f)
        os.replace(tmp, path)

    def settled(self, names: list[str]) -> bool:
        with self.lock:
            return all(
                self.rt[n].state in (RUNNING, DEGRADED, FAILED, BLOCKED, PORT_BUSY, REFUSED) for n in names
            )

    def run_until_settled(self, names: list[str], timeout: float, interval: float = 0.2) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.tick()
            if self.settled(names):
                return
            time.sleep(interval)

    def stop_processes(self) -> None:
        """Daemon shutdown: stop OUR processes (reverse order). Docker projects keep running (unless-stopped)."""
        for n in reversed(self.cat.order()):
            s = self.cat.services[n]
            if s.kind == "process" and not s.provided_by:
                self.runner.stop(n, self.stop_timeout)
