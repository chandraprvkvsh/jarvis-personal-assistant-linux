"""A console service that runs as a Docker Compose project (Jarvis's own SearXNG).

Safety rules (each has a test):
- Every docker call is `docker compose -p <project> -f <compose file> ...` with an argv list (no shell). The project must
  be on ALLOWED_PROJECTS: no other project, container or network is ever named, so the user's containers (for example
  project-wellbeing-searxng-1) cannot be started, stopped or read through the console.
- The host port is the console's effective port. It must be 1024-65535 and never one of NEVER_PORTS (8888 is the
  user's live SearXNG): that holds even with PA_CONSOLE_ALLOW_LIVE_PORTS, because the container would collide with it.
- A shifted run (PA_CONSOLE_PORT_OFFSET > 0, the dev/test sandbox) uses the `-test` project, so a test can never stop
  or replace the real instance.
- The docker command gets a minimal environment: PATH, HOME, XDG_*, DOCKER_HOST/DOCKER_CONTEXT/DOCKER_CONFIG, plus the
  port and the instance secret. COMPOSE_* variables from the caller are dropped (they could name another project/file).
- The secret is created on first use in a 0600 file in a 0700 folder outside git (`secret_path`), and only ever
  reaches the docker command's environment.
- After a start, every published port must be bound to 127.0.0.1; anything else is stopped (`down`) and reported.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import stat
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from personal_assistant import paths

ALLOWED_PROJECTS = frozenset({"jarvis-searxng", "jarvis-searxng-test"})
NEVER_PORTS = frozenset({8888})  # Project Wellbeing's SearXNG: never, not even with live ports allowed
ENV_PASS = (
    "PATH",
    "HOME",
    "LANG",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_CERT_PATH",
    "DOCKER_TLS_VERIFY",
)
UP_TIMEOUT = 150.0  # seconds: an image pull on first run plus the healthcheck
CMD_TIMEOUT = 30.0

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class DockerRefused(Exception):
    """A one-line refusal (bad project, port, compose file, missing docker)."""


@dataclass(frozen=True)
class Container:
    name: str
    state: str  # running, exited, created, restarting, ...
    health: str  # healthy, starting, unhealthy, "" (no healthcheck)
    published: tuple[tuple[str, int], ...]  # (host address, host port)


def secret_path() -> Path:
    return paths.base_data_dir() / "searxng" / "secret_key"


def ensure_secret(path: Path | None = None) -> str:
    """The instance secret: read from its 0600 file, or created there on first use. A file that is a symlink, not
    ours, or readable by others is refused (never silently trusted or rewritten)."""
    p = path or secret_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(p.parent, 0o700)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(48) + "\n")
    try:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        raise DockerRefused(f"the search secret {p} is not a regular file") from None
    with os.fdopen(fd) as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise DockerRefused(f"the search secret {p} must be your own file with mode 0600")
        value = f.read().strip()
    if len(value) < 32 or any(c.isspace() for c in value):
        raise DockerRefused(
            f"the search secret in {p} is too short or malformed; delete it to make a new one"
        )
    return value


def check_port(port: int | None) -> int:
    if port is None or not 1024 <= port <= 65535:
        raise DockerRefused(f"port {port} is not usable (1024-65535)")
    if port in NEVER_PORTS:
        raise DockerRefused(
            f"port {port} is Project Wellbeing's live SearXNG; Jarvis's own search never uses it (default 28888)"
        )
    return port


def check_project(project: str | None) -> str:
    if project not in ALLOWED_PROJECTS:
        raise DockerRefused(
            f"compose project {project!r} is not allowed (only {', '.join(sorted(ALLOWED_PROJECTS))})"
        )
    return project


def check_compose_file(path: Path | None) -> Path:
    if path is None:
        raise DockerRefused("no compose file is configured")
    try:
        st = path.lstat()
    except OSError:
        raise DockerRefused(f"compose file {path} was not found") from None
    if not stat.S_ISREG(st.st_mode):
        raise DockerRefused(f"compose file {path} must be a regular file (not a link)")
    return path


def docker_env(port: int, secret: str | None, source: Mapping[str, str] | None = None) -> dict[str, str]:
    src = os.environ if source is None else source
    env = {k: v for k, v in src.items() if k in ENV_PASS or k.startswith("XDG_")}
    env["JARVIS_SEARXNG_PORT"] = str(port)
    if secret is not None:
        env["SEARXNG_SECRET"] = secret
    return env


def parse_ps(out: str) -> list[Container]:
    """`docker compose ps --format json`: one JSON object per line (compose >= 2.21) or one JSON array (older)."""
    text = out.strip()
    if not text:
        return []
    rows: list[object]
    if text.startswith("["):
        loaded = json.loads(text)
        rows = loaded if isinstance(loaded, list) else []
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    found: list[Container] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        pubs: list[tuple[str, int]] = []
        for p in r.get("Publishers") or []:
            if isinstance(p, dict) and isinstance(p.get("PublishedPort"), int) and p["PublishedPort"] > 0:
                pubs.append((str(p.get("URL", "")), int(p["PublishedPort"])))
        found.append(
            Container(str(r.get("Name", "")), str(r.get("State", "")), str(r.get("Health", "")), tuple(pubs))
        )
    return found


class ComposeProject:
    """One allowed compose project. All docker calls go through `_run`, which builds the fixed prefix."""

    def __init__(
        self,
        project: str,
        compose_file: Path,
        port: int,
        *,
        docker: str | None = None,
        runner: Runner | None = None,
        secret_file: Path | None = None,
    ) -> None:
        self.project = check_project(project)
        self.compose_file = compose_file
        self.port = check_port(port)
        self.docker = docker if docker is not None else shutil.which("docker")
        self._runner: Runner = runner or subprocess.run
        self._secret_file = secret_file

    def prefix(self) -> list[str]:
        if not self.docker:
            raise DockerRefused("docker was not found (install Docker Engine with the compose plugin)")
        return [self.docker, "compose", "-p", self.project, "-f", str(check_compose_file(self.compose_file))]

    def _run(self, *args: str, timeout: float = CMD_TIMEOUT) -> subprocess.CompletedProcess[str]:
        argv = self.prefix() + list(args)
        env = docker_env(self.port, ensure_secret(self._secret_file))
        try:
            return self._runner(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                cwd=str(self.compose_file.parent),
            )
        except subprocess.TimeoutExpired:
            raise DockerRefused(f"docker compose {args[0]} did not finish in {int(timeout)} s") from None
        except OSError as e:
            raise DockerRefused(f"docker could not be run: {e.strerror or e}") from None

    @staticmethod
    def _why(cp: subprocess.CompletedProcess[str]) -> str:
        lines = [x.strip() for x in (cp.stderr or cp.stdout or "").splitlines() if x.strip()]
        return (lines[-1] if lines else f"exit code {cp.returncode}")[:300]

    def ps(self) -> list[Container]:
        cp = self._run("ps", "--all", "--format", "json")
        if cp.returncode != 0:
            raise DockerRefused(f"docker compose ps failed: {self._why(cp)}")
        try:
            return parse_ps(cp.stdout)
        except ValueError:
            raise DockerRefused("docker compose ps printed something that is not JSON") from None

    def up(self) -> None:
        cp = self._run("up", "-d", "--wait", "--wait-timeout", str(int(UP_TIMEOUT - 30)), timeout=UP_TIMEOUT)
        if cp.returncode != 0:
            raise DockerRefused(f"docker compose up failed: {self._why(cp)}")

    def down(self, *, volumes: bool = False) -> None:
        cp = self._run(*(("down", "-v") if volumes else ("down",)), timeout=60.0)
        if cp.returncode != 0:
            raise DockerRefused(f"docker compose down failed: {self._why(cp)}")

    def logs(self, tail: int = 200) -> str:
        tail = max(1, min(int(tail), 2000))
        cp = self._run("logs", "--no-color", "--tail", str(tail))
        if cp.returncode != 0:
            raise DockerRefused(f"docker compose logs failed: {self._why(cp)}")
        return (cp.stdout or "") + (cp.stderr or "")


def non_loopback(containers: list[Container]) -> list[str]:
    """Published addresses that are not 127.0.0.1 (0.0.0.0, ::, a LAN address)."""
    return [f"{addr}:{p}" for c in containers for addr, p in c.published if addr != "127.0.0.1"]


__all__ = [
    "ALLOWED_PROJECTS",
    "NEVER_PORTS",
    "ComposeProject",
    "Container",
    "DockerRefused",
    "check_port",
    "check_project",
    "ensure_secret",
    "non_loopback",
    "parse_ps",
    "secret_path",
]
