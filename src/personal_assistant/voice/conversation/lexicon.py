"""The user's pronunciation lexicon: $XDG_CONFIG_HOME/personal-assistant/lexicon.toml, owner-editable.

    [entries]
    "Asha" = "Ah-sha"
    "Qwen" = "Kwen"

Same rules as the packaged voice/speak/lexicon.toml (capitals match case-sensitively, the value must not contain its own
key). The user's file wins over the packaged one. A file that is a symlink, not ours, writable by others, too big or not
TOML is ignored (and logged by name only). `pa voice lexicon` style tooling can call `reload` after an edit.
"""

from __future__ import annotations

import logging
import os
import re
import stat
from pathlib import Path

log = logging.getLogger(__name__)
NAME = "lexicon.toml"
MAX_BYTES = 64 * 1024
MAX_ENTRIES = 500
_KEY = re.compile(r"^[\w][\w .'&+-]{0,39}$")
_VALUE = re.compile(r"^[\w][\w .,'-]{0,59}$")


def owner_path() -> Path:
    from personal_assistant import paths

    return paths.config_dir() / NAME


def owner_entries(path: Path | None = None) -> dict[str, str]:
    p = path or owner_path()
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return {}
    try:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & 0o022
            or st.st_size > MAX_BYTES
        ):
            log.warning("owner lexicon ignored: %s (owner, mode or size)", p.name)
            return {}
        raw = os.read(fd, MAX_BYTES + 1).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    finally:
        os.close(fd)
    return parse(raw)


def parse(raw: str) -> dict[str, str]:
    import tomllib

    try:
        data = tomllib.loads(raw)
    except ValueError:
        log.warning("owner lexicon ignored: not valid TOML")
        return {}
    table = data.get("entries", {})
    if not isinstance(table, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in list(table.items())[:MAX_ENTRIES]:
        if not (isinstance(k, str) and isinstance(v, str)):
            continue
        k, v = k.strip(), v.strip()
        if not (_KEY.match(k) and _VALUE.match(v)):
            continue
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(k)}(?![A-Za-z0-9])", v, re.IGNORECASE):
            continue  # must not contain its own key (the normaliser is idempotent)
        out[k] = v
    return out


def reload() -> None:
    """Forget the cached lexicon so the next sentence uses the edited file."""
    from personal_assistant.voice.speak import normalise

    normalise.load_lexicon.cache_clear()
    normalise._lexicon_regexes.cache_clear()
    normalise._spoken_regex.cache_clear()
