"""Configuration loading.

Model credentials: LLM_BASE_URL / LLM_API_KEY / LLM_MODEL in the environment win. Otherwise the first
existing file among paths.llm_env_candidates() is used. The file must be a regular file with mode 0600
(no group/other bits); symlinks are refused; values are read literally (no expansion).
No other llm.env is ever opened.
"""

from __future__ import annotations

import logging
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from personal_assistant import paths
from personal_assistant.llm_url import LLMURLRefused, check_llm_endpoint

LLM_KEYS = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
MAX_ENV_FILE_BYTES = 16 * 1024
log = logging.getLogger(__name__)


class ConfigError(Exception):
    """Raised for an unsafe or malformed configuration file."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    source: str  # "env" or the file path


def parse_env_text(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines. No expansion; a leading `export ` and surrounding quotes are dropped."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = re.sub(r"^export\s+", "", key.strip())
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key in LLM_KEYS:
            out[key] = value
    return out


def read_env_file(path: Path) -> dict[str, str]:
    """Read one env file safely, or raise ConfigError. Missing file -> FileNotFoundError."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if isinstance(exc, FileNotFoundError):
            raise
        raise ConfigError(f"cannot open {path.name}: {exc.strerror}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ConfigError(f"{path.name} is not a regular file")
        if st.st_mode & 0o077:
            raise ConfigError(f"{path.name} must be mode 0600 (found {stat.S_IMODE(st.st_mode):o})")
        if st.st_size > MAX_ENV_FILE_BYTES:
            raise ConfigError(f"{path.name} is too large")
        data = os.read(fd, MAX_ENV_FILE_BYTES + 1)
    finally:
        os.close(fd)
    return parse_env_text(data.decode("utf-8", errors="replace"))


def validate_base_url(url: str) -> str:
    """The shared model-endpoint policy (llm_url.py): http only to loopback or a canonical private LAN address,
    https for everything else. Plain http means prompts cross the LAN in clear text (see the README)."""
    try:
        check_llm_endpoint(url)
    except LLMURLRefused as exc:
        raise ConfigError(f"LLM_BASE_URL: {exc}") from None
    return url


def _same_server(a: str, b: str) -> bool:
    def origin(url: str) -> tuple[str, str | None, int | None]:
        u = urlsplit(url.strip())
        return u.scheme, u.hostname, u.port or {"http": 80, "https": 443}.get(u.scheme)

    try:
        return origin(a) == origin(b)
    except ValueError:  # malformed: not known to be the same
        return False


DEFAULT_MODEL = (
    "local-model-nothink"  # when nothing names a model; agent/think.py says when its thinking twin is asked
)


def load_llm_config(env: Mapping[str, str] | None = None) -> LLMConfig | None:
    """Return the LLM config, or None when nothing is configured."""
    env = os.environ if env is None else env
    merged: dict[str, str] = {}
    source = "env"
    if not all(env.get(k) for k in LLM_KEYS):
        for candidate in paths.llm_env_candidates():
            try:
                merged = read_env_file(candidate)
            except FileNotFoundError:
                continue
            source = str(candidate)
            break
    values = {k: env.get(k) or merged.get(k, "") for k in LLM_KEYS}  # env wins per key
    if not values["LLM_BASE_URL"]:
        return None
    if (
        merged.get("LLM_API_KEY")
        and not env.get("LLM_API_KEY")
        and not _same_server(values["LLM_BASE_URL"], merged.get("LLM_BASE_URL", ""))
    ):
        # the stored key belongs to the stored server: never send it to another one named in the environment
        log.warning("LLM_BASE_URL in the environment names another server: the key in llm.env is not used")
        values["LLM_API_KEY"] = ""
    return LLMConfig(
        base_url=validate_base_url(values["LLM_BASE_URL"]),
        api_key=values["LLM_API_KEY"],
        model=values["LLM_MODEL"] or DEFAULT_MODEL,
        source=source if merged else "env",
    )


_warned_tz: set[str] = set()  # rejected PA_TIMEZONE values already logged
_profile_tz = ""  # the user's About-you time zone; set by set_profile_tz


def set_profile_tz(name: str) -> None:
    """Use the user's stored time zone (settings About you) for the assistant's clock; "" or an unknown zone clears it."""
    global _profile_tz
    try:
        _profile_tz = name if name and ZoneInfo(name) else ""
    except (ZoneInfoNotFoundError, ValueError):
        _profile_tz = ""


def machine_tz() -> str:
    """This computer's IANA zone name: $TZ, else the zone /etc/localtime points at, else UTC."""
    name = os.environ.get("TZ", "").lstrip(":")
    if not name:
        real = os.path.realpath("/etc/localtime")
        name = real.partition("/zoneinfo/")[2]
    try:
        return name if name and ZoneInfo(name) else "UTC"
    except (ZoneInfoNotFoundError, ValueError):
        return "UTC"


def user_tz() -> ZoneInfo:
    """The user's timezone for "today", "tomorrow" and local times: the user's About-you zone, else PA_TIMEZONE, else
    this computer's zone. Module constants taken at import (ops cards, announcer) keep the zone they
    started with until the next restart."""
    name = _profile_tz or os.environ.get("PA_TIMEZONE") or machine_tz()
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        if name not in _warned_tz:
            _warned_tz.add(name)
            log.warning("PA_TIMEZONE is not a known time zone (%.40r): using this computer's zone", name)
        return ZoneInfo(machine_tz())


DEFAULT_ASSISTANT_NAME = "Jarvis"


def assistant_name() -> str:
    """What the assistant is called in its own voice: `assistant_name` in config.toml (or PA_ASSISTANT_NAME), else "Jarvis".
    Letters, digits, spaces, hyphens and apostrophes only, at most 24 characters; anything else falls back to the default."""
    import re
    import tomllib

    from personal_assistant import paths

    raw: object = os.environ.get("PA_ASSISTANT_NAME")
    if not raw:
        try:
            raw = tomllib.loads((paths.config_dir() / "config.toml").read_text(encoding="utf-8")).get(
                "assistant_name"
            )
        except (OSError, ValueError):
            raw = None
    name = " ".join(raw.split()) if isinstance(raw, str) else ""
    return name if name and re.fullmatch(r"[\w][\w '\-]{0,23}", name) else DEFAULT_ASSISTANT_NAME
