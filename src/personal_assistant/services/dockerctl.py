"""jarvis-docker: `docker compose -p <project>` for the allow-listed Jarvis projects only.

- Every call names the project (`-p`) and its compose files (`-f`); nothing here lists, stops or inspects any other
  container. A project outside the catalogue, or one whose containers include a protected name (homepage,
  project-wellbeing-searxng-1, project-wellbeing-db-1), is refused before any action.
- Containers come back after a reboot: every `up` adds a generated override that sets `restart: unless-stopped` on
  each service of the project, and `restart_policies()` verifies it with `docker inspect`.
- `down` is `docker compose stop` (containers, volumes and data stay). Never `down -v`, never prune.
- Secrets reach only the docker CLI's environment (from the 0600 env file), never its argv.
- The docker program is $JARVIS_DOCKER (tests point it at a fake CLI); systemctl is $JARVIS_SYSTEMCTL, queried only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from personal_assistant.services.catalogue import (
    PROTECTED_CONTAINERS,
    Catalogue,
    ServiceSpec,
    compose_files,
    extra_env_files,
    project_refusal,
)

OK_POLICIES = ("unless-stopped", "always")


class DockerRefused(Exception):
    """A refusal or failure with one line for the user."""


@dataclass(frozen=True)
class DockerResult:
    ok: bool
    output: str


def docker_bin() -> str:
    return os.environ.get("JARVIS_DOCKER", "").strip() or "docker"


def systemctl_bin() -> str:
    return os.environ.get("JARVIS_SYSTEMCTL", "").strip() or "systemctl"


def daemon_enabled() -> tuple[str, str]:
    """(word, hint): `systemctl is-enabled docker` (read-only). The enable step needs sudo; it is only reported."""
    exe = systemctl_bin()
    if shutil.which(exe) is None and "/" not in exe:
        return "unknown", "systemctl not found; cannot tell whether Docker starts at boot"
    try:
        r = subprocess.run([exe, "is-enabled", "docker"], capture_output=True, text=True, timeout=10)  # noqa: S603
    except (OSError, subprocess.TimeoutExpired):
        return "unknown", "could not ask systemctl"
    word = (r.stdout.strip().splitlines() or ["unknown"])[0]
    if word == "enabled":
        return word, ""
    return word, "Docker does not start at boot: run once yourself: sudo systemctl enable --now docker"


class JarvisDocker:
    def __init__(self, catalogue: Catalogue, *, state_dir: Path, timeout: float = 300.0) -> None:
        self.catalogue = catalogue
        self.state_dir = state_dir
        self.timeout = timeout

    # ---- guards -----------------------------------------------------------------------------------------------------
    def _spec(self, name: str) -> ServiceSpec:
        spec = self.catalogue.get(name)
        if spec.kind != "docker-compose" or not spec.project:
            raise DockerRefused(f"{name} is not a docker compose service")
        if why := project_refusal(spec.project, sandbox=self.catalogue.sandbox):
            raise DockerRefused(f"{name}: project {spec.project}: {why}")
        allowed = {s.project for s in self.catalogue.services.values() if s.kind == "docker-compose"}
        if spec.project not in allowed:  # defence in depth: only projects the catalogue names
            raise DockerRefused(f"{spec.project} is not an allow-listed project")
        return spec

    def _files(self, spec: ServiceSpec) -> list[Path]:
        files = compose_files(spec)
        for f in files:
            if not f.is_file() or f.is_symlink():
                raise DockerRefused(f"{spec.name}: compose file {f} not found (or a symlink)")
        from personal_assistant.services.envfiles import check_file

        for e in extra_env_files(spec):
            if (bad := check_file(e)) is not None:
                fix = f"; run once: {spec.setup}" if spec.setup else ""
                raise DockerRefused(f"{spec.name}: env file {e}: {bad}{fix}")
        return files

    def _base(self, spec: ServiceSpec, files: list[Path], *, override: Path | None = None) -> list[str]:
        cmd = [docker_bin(), "compose", "-p", str(spec.project)]
        for f in files:
            cmd += ["-f", str(f)]
        for e in extra_env_files(spec):  # the path only: its values stay in the file (compose reads it)
            cmd += ["--env-file", str(e)]
        if override is not None:
            cmd += ["-f", str(override)]
        return cmd

    def _env(self, spec: ServiceSpec) -> dict[str, str]:
        from personal_assistant.services import envfiles

        keep = ("PATH", "HOME", "LANG", "XDG_RUNTIME_DIR", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT")
        env = {k: v for k, v in os.environ.items() if k in keep}
        env.update(dict(spec.env))
        env.update(envfiles.read_env(envfiles.env_path(spec)))
        env.update(envfiles.secret_values(spec))
        if spec.port_env and spec.port is not None:
            env[spec.port_env] = str(spec.port)
        return env

    def _run(self, spec: ServiceSpec, args: list[str], *, timeout: float | None = None) -> DockerResult:
        try:
            r = subprocess.run(  # noqa: S603 - argv list, no shell
                args,
                env=self._env(spec),
                capture_output=True,
                text=True,
                timeout=timeout or self.timeout,
                stdin=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return DockerResult(False, f"{args[0]} not found: install Docker Engine with the compose plugin")
        except subprocess.TimeoutExpired:
            return DockerResult(False, f"docker compose did not finish within {timeout or self.timeout:g}s")
        except OSError as e:
            return DockerResult(False, f"could not run docker: {e.strerror or type(e).__name__}")
        out = (r.stdout + r.stderr).strip()
        return DockerResult(
            r.returncode == 0, out[-1_000_000:]
        )  # parsed whole (ps lists); messages cut at 300

    def containers(self, name: str) -> list[dict[str, str]]:
        """This project's containers only: `docker compose -p X ps -a --format json`."""
        spec = self._spec(name)
        res = self._run(
            spec, [*self._base(spec, self._files(spec)), "ps", "-a", "--format", "json"], timeout=30
        )
        if not res.ok:
            raise DockerRefused(f"{name}: docker compose ps failed: {res.output[-300:]}")
        rows: list[dict[str, str]] = []
        text = res.output.strip()
        if not text:
            return rows
        try:  # compose v2 prints one JSON object per line (newer) or one JSON array (older)
            data = json.loads(text)
            items = data if isinstance(data, list) else [data]
        except ValueError:
            items = [json.loads(line) for line in text.splitlines() if line.strip().startswith("{")]
        for it in items:
            if isinstance(it, dict):
                rows.append(
                    {k: str(it.get(k, "")) for k in ("Name", "Service", "State", "Health", "ID", "Project")}
                )
        for row in rows:
            if row["Name"] in PROTECTED_CONTAINERS:
                raise DockerRefused(
                    f"{name}: project {spec.project} contains protected container {row['Name']}; refused"
                )
            if row["Project"] and row["Project"] != spec.project:
                raise DockerRefused(f"{name}: docker answered with another project's container; refused")
        return rows

    def _restart_override(self, spec: ServiceSpec, files: list[Path]) -> Path:
        """A compose override that gives every service of the project `restart: unless-stopped`."""
        res = self._run(spec, [*self._base(spec, files), "config", "--services"], timeout=60)
        if not res.ok:
            raise DockerRefused(f"{spec.name}: docker compose config failed: {res.output[-300:]}")
        names = [n.strip() for n in res.output.splitlines() if n.strip()]
        bad = [n for n in names if not all(c.isalnum() or c in "-_." for c in n)]
        if bad or not names:
            raise DockerRefused(f"{spec.name}: unexpected service names from docker compose config")
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        p = self.state_dir / f"{spec.project}.restart.yml"
        body = "# generated by Jarvis: containers come back after a reboot\nservices:\n"
        body += "".join(f"  {n}:\n    restart: unless-stopped\n" for n in names)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(body)
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
        return p

    # ---- actions ----------------------------------------------------------------------------------------------------
    def up(self, name: str) -> DockerResult:
        spec = self._spec(name)
        files = self._files(spec)
        self.containers(name)  # refuses a project that holds a protected container
        override = self._restart_override(spec, files)
        return self._run(spec, [*self._base(spec, files, override=override), "up", "-d", "--wait", "--wait-timeout",
                                str(int(self.timeout))])  # fmt: skip

    def stop(self, name: str) -> DockerResult:
        spec = self._spec(name)
        files = self._files(spec)
        self.containers(name)
        return self._run(spec, [*self._base(spec, files), "stop"])

    def restart(self, name: str) -> DockerResult:
        spec = self._spec(name)
        files = self._files(spec)
        self.containers(name)
        return self._run(spec, [*self._base(spec, files), "restart"])

    def logs(self, name: str, lines: int = 100) -> DockerResult:
        spec = self._spec(name)
        files = self._files(spec)
        n = max(1, min(int(lines), 2000))
        return self._run(spec, [*self._base(spec, files), "logs", "--no-color", "--tail", str(n)], timeout=30)

    def running(self, name: str) -> tuple[int, int]:
        """(running, total) containers of the project."""
        rows = self.containers(name)
        return sum(1 for r in rows if r["State"] == "running"), len(rows)

    def restart_policies(self, name: str) -> dict[str, str]:
        """container name -> restart policy, for this project's containers only (`docker inspect <their ids>`)."""
        spec = self._spec(name)
        rows = self.containers(name)
        ids = [r["ID"] for r in rows if r["ID"]]
        if not ids:
            return {}
        res = self._run(spec, [docker_bin(), "inspect", "--format",
                               "{{.Name}} {{.HostConfig.RestartPolicy.Name}}", *ids], timeout=30)  # fmt: skip
        if not res.ok:
            raise DockerRefused(f"{name}: docker inspect failed: {res.output[-300:]}")
        out: dict[str, str] = {}
        for line in res.output.splitlines():
            parts = line.strip().lstrip("/").split()
            if len(parts) == 2:
                out[parts[0]] = parts[1]
        return out
