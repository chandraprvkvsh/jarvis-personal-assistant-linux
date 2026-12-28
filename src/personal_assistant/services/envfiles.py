"""Generated secret env files: ~/.config/jarvis/<service>.env, mode 0600 in a 0700 folder. Standard library only.

A value is generated once (secrets.token_urlsafe) and then kept: re-running changes nothing. A value is never printed,
logged, returned to an API caller or put on a command line; callers get the variable NAMES and a state word only.
A file that is a symlink, not ours, or readable by others is refused (never followed, never loosened silently).
"""

from __future__ import annotations

import os
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path

from personal_assistant.services.catalogue import ENV_RE, Catalogue, ServiceSpec, config_home

MAX_BYTES = 64 * 1024


class EnvFileError(Exception):
    """One line; never contains a secret value."""


@dataclass(frozen=True)
class EnvState:
    service: str
    path: Path
    state: str  # ok | missing | incomplete | unsafe | none
    missing: tuple[str, ...] = ()
    detail: str = ""


def env_dir() -> Path:
    return config_home()


def env_path(spec: ServiceSpec) -> Path:
    return env_dir() / spec.env_file_name


def check_file(p: Path) -> str | None:
    """None when the file is safe to read: a regular file of ours, mode 0600, not a symlink."""
    try:
        st = p.lstat()
    except FileNotFoundError:
        return "missing"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return f"{p} is not a regular file (a symlink?); refused"
    if st.st_uid != os.getuid():
        return f"{p} is not owned by you; refused"
    if stat.S_IMODE(st.st_mode) & 0o077:
        return f"{p} is readable by others (mode {stat.S_IMODE(st.st_mode):o}); run: chmod 600 {p}"
    if st.st_size > MAX_BYTES:
        return f"{p} is too large"
    return None


def read_env(p: Path) -> dict[str, str]:
    """NAME=value lines; blank lines and # comments skipped. Raises EnvFileError (no value in the message)."""
    bad = check_file(p)
    if bad == "missing":
        return {}
    if bad:
        raise EnvFileError(bad)
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        raw = os.read(fd, MAX_BYTES + 1)
    finally:
        os.close(fd)
    out: dict[str, str] = {}
    for n, line in enumerate(raw.decode("utf-8", errors="strict").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, sep, v = line.partition("=")
        if not sep or not ENV_RE.match(k.strip()):
            raise EnvFileError(f"{p} line {n}: not NAME=value")
        out[k.strip()] = v.strip()
    return out


def secret_file_paths(spec: ServiceSpec) -> dict[str, Path]:
    from personal_assistant.services.catalogue import expand

    return {k: Path(expand(v, spec)) for k, v in spec.secret_files}


def _read_secret_file(p: Path) -> str:
    bad = check_file(p)
    if bad:
        raise EnvFileError(f"{p}: not created yet" if bad == "missing" else bad)
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        value = os.read(fd, MAX_BYTES + 1).decode("utf-8", errors="strict").strip()
    finally:
        os.close(fd)
    if not value or "\n" in value:
        raise EnvFileError(f"{p} must hold one value on one line")
    return value


def secret_values(spec: ServiceSpec) -> dict[str, str]:
    """Values from the shared secret files (never printed). Raises EnvFileError (no value in the message)."""
    return {k: _read_secret_file(p) for k, p in secret_file_paths(spec).items()}


def _env_names(spec: ServiceSpec) -> tuple[str, ...]:
    shared = {k for k, _ in spec.secret_files}
    return tuple(k for k in spec.secrets if k not in shared)


def _files_state(spec: ServiceSpec) -> EnvState | None:
    """The shared secret files' state, or None when they are all fine (or there are none)."""
    missing: list[str] = []
    for k, p in secret_file_paths(spec).items():
        bad = check_file(p)
        if bad == "missing":
            missing.append(k)
        elif bad:
            return EnvState(spec.name, p, "unsafe", (), bad)
        else:
            try:
                _read_secret_file(p)
            except (EnvFileError, UnicodeDecodeError) as e:
                return EnvState(
                    spec.name, p, "unsafe", (), str(e) if isinstance(e, EnvFileError) else f"{p} is not text"
                )
    if missing:
        p = secret_file_paths(spec)[missing[0]]
        return EnvState(spec.name, p, "missing", tuple(missing), "not created yet")
    return None


def state(spec: ServiceSpec) -> EnvState:
    p = env_path(spec)
    if not spec.secrets:
        return EnvState(spec.name, p, "none")
    files = _files_state(spec)
    if files is not None:
        return files
    if not _env_names(spec):
        paths = list(secret_file_paths(spec).values())
        return EnvState(spec.name, paths[0], "ok")
    bad = check_file(p)
    if bad == "missing":
        return EnvState(spec.name, p, "missing", spec.secrets, "not created yet")
    if bad:
        return EnvState(spec.name, p, "unsafe", (), bad)
    try:
        have = read_env(p)
    except (EnvFileError, UnicodeDecodeError) as e:
        return EnvState(
            spec.name, p, "unsafe", (), str(e) if isinstance(e, EnvFileError) else f"{p} is not text"
        )
    missing = tuple(k for k in _env_names(spec) if not have.get(k))
    if missing:
        return EnvState(spec.name, p, "incomplete", missing, "missing " + ", ".join(missing))
    return EnvState(spec.name, p, "ok")


def ensure(spec: ServiceSpec, *, dry_run: bool = False) -> EnvState:
    """Create or complete the env file. Existing values are kept; only missing names get a new random value."""
    st = state(spec)
    if st.state in ("ok", "none", "unsafe") or dry_run:
        return st
    for p in secret_file_paths(spec).values():
        _create_secret_file(p)
    st = state(spec)
    if st.state in ("ok", "none", "unsafe"):
        return st
    d = env_dir()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    dst = d.lstat()
    if stat.S_ISLNK(dst.st_mode) or dst.st_uid != os.getuid():
        raise EnvFileError(f"{d} is not a folder of yours; refused")
    os.chmod(d, 0o700)
    have = read_env(st.path)
    for k in _env_names(spec):
        if not have.get(k):
            have[k] = secrets.token_urlsafe(32)
    body = f"# generated by Jarvis for {spec.name}; keep private (mode 600), never commit\n"
    body += "".join(f"{k}={v}\n" for k, v in have.items())
    tmp = d / f".{spec.env_file_name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, body.encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, st.path)
    return state(spec)


def _create_secret_file(p: Path) -> None:
    """Create p (0600, in a 0700 folder) with a new random value, the way the console's ensure_secret does; an
    existing file is never rewritten."""
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    dst = p.parent.lstat()
    if stat.S_ISLNK(dst.st_mode) or dst.st_uid != os.getuid():
        raise EnvFileError(f"{p.parent} is not a folder of yours; refused")
    os.chmod(p.parent, 0o700)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        return
    try:
        os.write(fd, (secrets.token_urlsafe(48) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def ensure_all(cat: Catalogue, *, dry_run: bool = False) -> list[EnvState]:
    return [ensure(s, dry_run=dry_run) for s in cat.services.values() if s.secrets and s.enabled]


def main(argv: list[str] | None = None) -> int:
    """`python -m personal_assistant.services.envfiles [--dry-run]`: used by the installer (prints names only)."""
    import sys

    from personal_assistant.services.catalogue import CatalogueError, load

    args = sys.argv[1:] if argv is None else argv
    dry = "--dry-run" in args
    try:
        cat = load()
        rows = ensure_all(cat, dry_run=dry)
    except (CatalogueError, EnvFileError) as e:
        print(f"jarvis env files: {e}", file=sys.stderr)
        return 2
    for r in rows:
        if r.state in ("missing", "incomplete"):
            word = "would create" if dry else "INCOMPLETE"
            print(f"  {word}  {r.path} (mode 600; names: {', '.join(r.missing)}; values never printed)")
        elif r.state == "ok":
            print(f"  {'same' if dry else 'ok'}  {r.path}")
        else:
            print(f"  REFUSED  {r.detail}")
    return 0 if all(r.state != "unsafe" for r in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
