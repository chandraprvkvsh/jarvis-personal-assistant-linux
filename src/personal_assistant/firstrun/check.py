"""`pa setup --check`: the same readiness as a checklist, JSON, and `pa doctor` rows. Read-only: no network, no microphone,
no database creation, no writes."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

from personal_assistant import llm_host, paths
from personal_assistant.config import ConfigError, load_llm_config
from personal_assistant.firstrun import files
from personal_assistant.firstrun.deps import Deps, default_deps
from personal_assistant.llm_url import check_llm_endpoint

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Item:
    id: str
    title: str
    status: str  # ok | warn | todo | fail
    required: bool
    detail: str
    fix: str = ""

    @property
    def blocking(self) -> bool:
        return self.required and self.status in {"todo", "fail"}


def _python(_d: Deps) -> Item:
    ok = sys.version_info >= (3, 11)
    return Item(
        "python",
        "Python",
        "ok" if ok else "fail",
        True,
        f"{sys.version_info.major}.{sys.version_info.minor}",
        "" if ok else "install Python 3.11 or newer",
    )


def _database(_d: Deps) -> Item:
    if paths.db_path().exists():
        return Item("database", "Database", "ok", True, "present")
    return Item("database", "Database", "todo", True, "not created yet", "pa setup")


def _vault(d: Deps) -> Item:
    from personal_assistant.security import vault

    on = bool(d.env.get(vault.ENV_KEY_FILE))
    return Item("vault", "Vault", "ok", False, "enabled" if on else "off (optional)")


def _cfg(d: Deps) -> tuple[Any, str | None]:
    try:
        return load_llm_config(d.env), None
    except ConfigError as exc:
        return None, str(exc)


def _model(d: Deps) -> Item:
    cfg, err = _cfg(d)
    if err:
        return Item("model", "Model endpoint", "fail", True, err, "pa setup --step model")
    if cfg is None:
        return Item("model", "Model endpoint", "todo", True, "no model configured", "pa setup --step model")
    host = urlsplit(cfg.base_url).hostname or "?"
    cls = check_llm_endpoint(cfg.base_url)
    detail = f"{host} ({llm_host.HOST_CLASS_LABEL.get(cls, cls)}), model {cfg.model or '(default)'}"
    if cls == "lan":
        return Item(
            "model",
            "Model endpoint",
            "warn",
            True,
            detail + "; plain http: clear text on the LAN",
            "use https if the LAN is shared",
        )
    return Item("model", "Model endpoint", "ok", True, detail)


def _region(d: Deps) -> Item:
    from personal_assistant.agent import crisis

    env = (d.env.get("PA_SAFETY_REGION") or "").strip().upper()
    code = files.read_region() or (env if env in crisis.REGIONS else None)
    if code:
        return Item("region", "Helpline region", "ok", True, code)
    return Item(
        "region",
        "Helpline region",
        "todo",
        True,
        "not chosen (never defaulted silently)",
        "pa setup --step region",
    )


def _login(_d: Deps) -> Item:
    return Item(
        "login",
        "Console sign-in",
        "ok",
        False,
        "run `pa console window` (one-time link, no token on the command line)",
    )


def _advice(d: Deps) -> Item:
    from personal_assistant.security import advice_setup

    if not paths.db_path().exists():
        return Item("advice", "Advice context", "ok", False, "off (default; database not created yet)")
    cfg, _e = _cfg(d)
    prev = (llm_host.current(), llm_host.current_class())
    try:
        llm_host.set_from_url(cfg.base_url if cfg else None)
        st = advice_setup.status(d.ro_db_factory())
    finally:
        llm_host.set_current(*prev)
    cats = [c for c in ("health", "relationship") if st["effective"].get(c)]
    if cats:
        return Item("advice", "Advice context", "ok", False, "on: " + ", ".join(cats))
    if st["needs_setup"]:
        return Item(
            "advice",
            "Advice context",
            "warn",
            False,
            "was granted but is off now (" + str(st["reason"]) + ")",
            "pa setup --step advice",
        )
    return Item("advice", "Advice context", "ok", False, "off (default)")


def _services(_d: Deps) -> Item:
    from personal_assistant.console.registry import load_registry

    core = [s for s in load_registry().all() if s.kind == "core"]
    missing = [s.id for s in core if not s.installed()]
    if missing:
        return Item(
            "services",
            "Core services",
            "warn",
            False,
            "not installed: " + ", ".join(missing),
            "pa console list",
        )
    return Item(
        "services",
        "Core services",
        "ok",
        False,
        ", ".join(s.id for s in core) + " installed; start with `pa console up all`",
    )


def _voice(d: Deps) -> Item:
    if not d.voice_installed():
        return Item(
            "voice",
            "Voice",
            "todo",
            False,
            "voice stack not installed",
            "./install.sh --native-audio, then pa setup --step voice",
        )
    detail = "installed"
    try:
        from personal_assistant.memory.store import SettingsStore

        v = SettingsStore(d.ro_db_factory()).get_sync().voice if paths.db_path().exists() else None
    except Exception:  # noqa: BLE001 - unreadable settings are "not set"
        v = None
    if v is not None and v.mode == "handsfree" and v.wake_phrase:
        return Item(
            "voice", "Voice", "ok", False, f"hands-free, wake phrase '{v.wake_phrase}', voice {v.voice}"
        )
    if v is not None and v.wake_phrase:
        return Item(
            "voice", "Voice", "ok", False,
            f"hold-to-talk (hotkey or console mic), voice {v.voice}; wake phrase '{v.wake_phrase}' saved for when "
            "hands-free is on (needs a wake model you train)",
        )  # fmt: skip
    return Item(
        "voice",
        "Voice",
        "todo",
        False,
        detail + "; voice step not run (hold-to-talk works; wake phrase not set)",
        "pa setup --step voice",
    )


def _autostart(_d: Deps) -> Item:
    from personal_assistant.agent import doctor_system
    from personal_assistant.firstrun.steps import unit_dir

    _ = unit_dir
    present = [u for u in doctor_system.assistant_units() if u.present]  # jarvis-console too
    if not present:
        return Item(
            "autostart", "Start at login", "todo", False, "no unit file yet", "pa setup --step autostart"
        )
    desc = "; ".join(
        f"{u.name}.service: {u.enabled or 'enablement unknown'}, {u.active or 'state unknown'}"
        for u in present
    )
    if any(u.enabled == "enabled" for u in present):
        return Item("autostart", "Start at login", "ok", False, desc)
    u = present[0]
    return Item(
        "autostart", "Start at login", "todo", False, desc, f"systemctl --user enable --now {u.name}.service"
    )


CHECKS: list[Callable[[Deps], Item]] = [
    _python,
    _database,
    _vault,
    _model,
    _region,
    _login,
    _advice,
    _services,
    _voice,
    _autostart,
]


def collect(deps: Deps | None = None) -> list[Item]:
    d = deps or default_deps()
    out: list[Item] = []
    for fn in CHECKS:
        try:
            out.append(fn(d))
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others; type only
            name = fn.__name__.lstrip("_")
            out.append(Item(name, name, "fail", False, f"could not check ({type(exc).__name__})"))
    return out


def exit_code(items: list[Item]) -> int:
    return 1 if any(i.blocking for i in items) else 0


def to_json(items: list[Item]) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "ready": exit_code(items) == 0,
        "required_missing": [i.id for i in items if i.blocking],
        "items": [asdict(i) for i in items],
    }


def render(items: list[Item]) -> str:
    missing = [i.id for i in items if i.blocking]
    lines = ["READY" if not missing else "NOT READY (missing: " + ", ".join(missing) + ")", ""]
    for i in items:
        tag = {"ok": "[ok]  ", "warn": "[warn]", "todo": "[todo]", "fail": "[FAIL]"}[i.status]
        lines.append(f"{tag} {i.title}{'' if i.required else ' (optional)'}: {i.detail}")
        if i.fix and i.status != "ok":
            lines.append(f"         fix: {i.fix}")
    return "\n".join(lines)


def doctor_results(deps: Deps | None = None) -> list[dict[str, str]]:
    """Rows in `pa doctor`'s format: {name, status: ok|warn|fail, detail}."""
    rows = []
    for i in collect(deps):
        status = i.status if i.status in {"ok", "warn", "fail"} else ("fail" if i.required else "warn")
        rows.append(
            {
                "name": f"First run: {i.title}",
                "status": status,
                "detail": i.detail + (f" (fix: {i.fix})" if i.fix and i.status != "ok" else ""),
            }
        )
    return rows
