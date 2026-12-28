"""Share the user's model settings with the sibling apps, with consent (fresh-install E2E, D2).

Why: the wizard configured the model for the assistant only. The Planner (and Work, Vitalis) read their OWN
`$XDG_CONFIG_HOME/<app>/llm.env`, so on a fresh install they had no model: captures came back "saved, not structured"
and reminders could not be made. The user is asked once (`pa setup`, step "share"); Vitalis is asked separately
because its prompts carry health notes. `pa console up` (the Supervisor, right before it starts a service) then keeps
each consented app's file in step with the assistant's current settings.

Rules (each has a test in tests/firstrun/test_share_model.py):
- never without consent; consent is per app group and bound to the model HOST (a keyed hash, never the host or key):
  a different host needs a new yes (`host-changed`), a new key or model name on the same host just follows;
- files are written atomically, mode 0600, folders 0700, never through a symlink;
- a sibling file the user wrote by hand (no marker line) is never overwritten (`own`);
- nothing here prints, logs or returns a key or URL; results are fixed words.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

from personal_assistant import paths
from personal_assistant.config import ConfigError, LLMConfig, load_llm_config

__all__ = ["APPS", "MARKER", "consent_path", "load_consent", "save_consent", "sync_for_service", "write_for"]

# console service id -> the config folders its app(s) read llm.env from
APPS: dict[str, tuple[str, ...]] = {
    "planner": ("momentum",),
    "work": ("business-hub", "focus-shield"),
    "vitalis": ("vitalis",),
}
MARKER = "# written by `pa setup` (shared model settings); delete this file to stop sharing with this app"


def consent_path() -> Path:
    return paths.config_dir() / "model_share.json"


def _host_tag(base_url: str) -> str:
    from personal_assistant import llm_host

    host = (urlsplit(base_url).hostname or "").lower()
    return hmac.new(llm_host._hash_key(), f"model-share:{host}".encode(), hashlib.sha256).hexdigest()[:32]


def _cfg(env: dict[str, str] | None = None) -> LLMConfig | None:
    try:
        return load_llm_config(env)  # None: the process environment, as the assistant itself reads it
    except ConfigError:
        return None


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_consent(cfg: LLMConfig | None = None) -> set[str]:
    """The app groups the user agreed to share with, for the CURRENT model host. Empty when none or unreadable."""
    try:
        raw = json.loads(consent_path().read_text())
    except (OSError, ValueError):
        return set()
    apps = raw.get("apps") if isinstance(raw, dict) else None
    if not isinstance(apps, list):
        return set()
    cfg = cfg if cfg is not None else _cfg()
    if cfg is not None and raw.get("host") != _host_tag(cfg.base_url):
        return set()
    return {a for a in apps if a in APPS}


def _raw_consent() -> dict[str, object]:
    try:
        raw = json.loads(consent_path().read_text())
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def save_consent(apps: Iterable[str], cfg: LLMConfig | None = None) -> Path:
    cfg = cfg if cfg is not None else _cfg()
    doc = {
        "version": 1,
        "apps": sorted(a for a in set(apps) if a in APPS),
        "host": _host_tag(cfg.base_url) if cfg is not None else "",
    }
    p = consent_path()
    _write_private(p, json.dumps(doc, indent=1) + "\n")
    return p


def _text(cfg: LLMConfig) -> str:
    for v in (cfg.base_url, cfg.api_key, cfg.model):
        if any(c in (v or "") for c in "\r\n\x00"):
            raise ValueError("a setting contains a line break")
    return f"{MARKER}\nLLM_BASE_URL={cfg.base_url}\nLLM_API_KEY={cfg.api_key}\nLLM_MODEL={cfg.model}\n"


def write_for(sid: str, config_root: Path, cfg: LLMConfig | None = None) -> str:
    """Write the app's llm.env under `config_root`. shared | same | own | refused | no-model."""
    cfg = cfg if cfg is not None else _cfg()
    if cfg is None:
        return "no-model"
    try:
        text = _text(cfg)
    except ValueError:
        return "refused"
    result = "same"
    for folder in APPS.get(sid, ()):
        target = config_root / folder / "llm.env"
        try:
            st = target.lstat()
        except FileNotFoundError:
            st = None
        except OSError:
            return "refused"
        if st is not None:
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                return "refused"
            try:
                old = target.read_text()
            except OSError:
                return "refused"
            if not old.startswith(MARKER):
                result = "own" if result == "same" else result
                continue  # the user's own file: never touched
            if old == text and stat.S_IMODE(st.st_mode) == 0o600:
                continue
        try:
            _write_private(target, text)
        except OSError:
            return "refused"
        result = "shared"
    return result


def sync_for_service(sid: str, config_root: Path) -> str:
    """Called by the Supervisor right before it starts `sid`: shared | same | own | refused | no-model | no-consent |
    host-changed | not-applicable."""
    if sid not in APPS:
        return "not-applicable"
    cfg = _cfg()
    if cfg is None:
        return "no-model"
    raw = _raw_consent()
    got = raw.get("apps")
    apps: list[object] = got if isinstance(got, list) else []
    if sid not in apps:
        return "no-consent"
    if raw.get("host") != _host_tag(cfg.base_url):
        return "host-changed"
    return write_for(sid, config_root, cfg)
