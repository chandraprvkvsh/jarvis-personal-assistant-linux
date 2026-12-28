"""`pa status`: one screen that says in plain words what is running, whether Jarvis can hear, which speech recogniser
and language model are used, and what to do if something is broken.

`gather()` probes (each probe is cheap, has a short timeout and never raises); `build()` turns the probe data into
rows; `render()` prints them. Tests feed `build()` plain dicts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

HOT_C = 88.0
WARM_C = 80.0
RESTART_WEB = "systemctl --user restart personal-assistant"
START_VOICE = "systemctl --user start jarvis-console-voice"


@dataclass(frozen=True)
class Row:
    label: str
    level: str  # ok | warn | fail
    text: str
    fix: str = ""


def _commands() -> tuple[str, str]:
    """(restart the web app, start voice). With jarvis.service installed both are its services."""
    try:
        from personal_assistant.appshell import service_mode

        if service_mode.installed():
            return "pa services restart assistant", "pa services up voice"
    except Exception:  # noqa: BLE001 - cannot tell: the stand-alone units' commands
        pass
    return RESTART_WEB, START_VOICE


def _hearing(
    web_up: bool, v: dict[str, Any] | None, start_voice: str, restart_web: str, failed: bool = False
) -> Row:
    """One answer to "can Jarvis hear me?", from the web app and the voice daemon."""

    def no(why: str, fix: str) -> Row:
        return Row("hearing", "warn", f"NO: {why}", fix)

    if not web_up:
        return no("the web app, which does the recognising, is down", restart_web)
    if failed:
        return no("the speech recogniser failed to load", "pa doctor --voice")
    if not v:
        return no("the background microphone is off (the browser mic may still work)", start_voice)
    if not v.get("connected", True):
        return no("the microphone program has lost the web app", restart_web)
    if v.get("muted"):
        return no("you muted it", "unmute it, then run `pa status` again")
    if not v.get("mic_ok", True):
        return no("the microphone is not working", "plug the microphone in (or pick another one)")
    state = v.get("state")
    if state == "heat_paused":
        return no("paused because the computer is hot", "wait for it to cool")
    if state == "wake_paused":
        # the daemon pauses for two reasons; phase_reason names which one while the phase is the pause itself
        many = v.get("phase_reason") == "too many segments"
        why = "too many sounds to transcribe" if many else "too much noise"
        return no(f"paused for a moment: {why}", "wait, or move somewhere quieter")
    if state == "yielded":
        return no("another program is using the microphone", "close that program")
    if state == "speaking":
        return Row("hearing", "ok", "yes, again as soon as it stops talking")
    if v.get("mode") == "ptt" and not v.get("ptt_active"):
        return Row("hearing", "ok", "only while you hold the push-to-talk key")
    if v.get("listening") is False:
        again = (
            "systemctl --user restart jarvis-console-voice"
            if start_voice == START_VOICE
            else "pa services restart voice"
        )
        return no("the microphone program is not listening", again)
    return Row("hearing", "ok", "yes, listening")


def _recogniser(note: dict[str, str] | None) -> Row:
    if not note:
        return Row("recogniser", "ok", "not loaded yet (it loads the first time you use voice)")
    if note.get("failed"):
        return Row("recogniser", "warn", "failed to load", "pa doctor --voice")
    parts = note.get("stt", "").split(":")
    name = parts[1] if len(parts) > 1 and parts[1] else parts[0]
    where = "GPU" if "cuda" in parts else "CPU (slower than the GPU)"
    if parts[0] == "parakeet":  # labelled "cpu" by default, but it runs through parakeet-mlx
        return Row("recogniser", "ok", f"{name} on Apple Silicon (MLX)")
    return Row("recogniser", "ok", f"{name} on the {where}")


def build(d: dict[str, Any]) -> list[Row]:
    rows: list[Row] = []
    restart_web, start_voice = _commands()
    web = d.get("web") or {}
    rows.append(
        Row("web", "ok", f"up, {web.get('detail', '')}".rstrip(", "))
        if web.get("up")
        else Row(
            "web", "fail", f"DOWN ({web.get('detail', 'no answer')})", d.get("restart_web") or restart_web
        )
    )
    v = d.get("voice")
    if not v:
        rows.append(Row("voice", "warn", "daemon not running", start_voice))
    else:
        bits = [str(v.get("state", "?")), f"mode {v.get('mode', '?')}"]
        level, fix = "ok", ""
        if not v.get("connected", True):
            level, fix = "warn", d.get("restart_web") or restart_web
            bits.append("web link lost, reconnecting by itself")
        if not v.get("mic_ok", True):
            level = "warn"
            bits.append(f"microphone '{v.get('input') or 'default'}' not working (unplugged?)")
        else:
            bits.append(f"mic {v.get('input') or 'default'} ok")
        if v.get("output_ok") is False:
            level = "warn"
            bits.append("speaker down")
            fix = fix or "check the speaker or headphones (plug in, or pick another output)"
        if v.get("muted"):
            bits.append("MUTED")
        rows.append(Row("voice", level, ", ".join(bits), fix))
    failed = bool((d.get("engine") or {}).get("failed"))
    hear = _hearing(bool(web.get("up")), v, start_voice, d.get("restart_web") or restart_web, failed)
    rows.insert(2, hear)  # after web and voice
    rows.append(_recogniser(d.get("engine")))
    m = d.get("model") or {}
    rows.append(
        Row("model", "ok", str(m.get("detail", "reachable")))
        if m.get("up")
        else Row(
            "model",
            "warn",
            "unreachable: spoken answers say so, quick commands still work",
            "start the model server (`pa doctor --llm` for detail)",
        )
        if m
        else Row("model", "warn", "no model configured", "set LLM_BASE_URL (see `pa doctor`)")
    )
    a = d.get("announcer") or {}
    if a.get("kill_switch"):
        rows.append(Row("announcer", "warn", "kill switch ON: nothing is spoken or sent", "pa kill off"))
    else:
        rows.append(
            Row("announcer", "ok", ("on" if a.get("enabled") else "off in settings") + ", kill switch off")
        )
    wake = a.get("wake_phrase")
    rows.append(
        Row("wake", "ok", f'"{wake}"')
        if wake
        else Row("wake", "warn", "no wake phrase set", "pa wake --default")
    )
    apps = {
        k: (v if isinstance(v, str) else ("reachable" if v else "down"))
        for k, v in (d.get("apps") or {}).items()
    }
    down = [k for k, v in apps.items() if v == "down"]
    sick = [k for k, v in apps.items() if v == "degraded"]
    if apps and not down and not sick:
        rows.append(Row("apps", "ok", "all up: " + ", ".join(apps)))
    else:
        text = f"up {len(apps) - len(down)}/{len(apps)}; down: {', '.join(down) or 'none'}"
        if sick:
            text += f"; unhealthy (its own health check): {', '.join(sick)}"
        rows.append(
            Row("apps", "warn", text, "`pa services status` shows which; `pa services up` starts them")
        )
    b = d.get("balance")
    if isinstance(b, dict):
        rows.append(
            Row("balance", "ok", b.get("detail", "available"))
            if b.get("available")
            else Row(
                "balance",
                "warn",
                f"unavailable: {b.get('reason', 'unknown')}",
                "start the planner (Balance needs its /api/balance)",
            )
        )
    t = d.get("cpu_c")
    if isinstance(t, int | float):
        lvl = "warn" if t >= WARM_C else "ok"
        hot = lvl != "ok"
        text = f"{t:.0f} C" + (" HOT: heavy work waits" if hot else "")
        rows.append(Row("cpu", lvl, text, "close heavy programs and let it cool" if hot else ""))
    return rows


def exit_code(rows: list[Row]) -> int:
    return 1 if any(r.level == "fail" for r in rows) else 0


def render(rows: list[Row]) -> str:
    mark = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}
    lines = [f"[{mark[r.level]}] {r.label:<10} {r.text}" for r in rows]
    problems = [r for r in rows if r.level != "ok"]
    if problems:
        fixes = [f"  fix {r.label}: {r.fix}" for r in problems if r.fix]
        if fixes:
            lines.extend(["", "What to do:", *fixes])
    else:
        lines.append("")
        lines.append("All good. `pa doctor` has the detailed checks.")
    return "\n".join(lines)


# ---------------------------------------------------------------- probes (never raise)
def _safe(fn: Callable[[], Any], default: Any = None) -> Any:
    try:
        return fn()
    except Exception:
        return default


def _web() -> dict[str, Any]:
    from personal_assistant.agent import doctor_system as ds

    r = ds.web_service()
    return {
        "up": r["status"] == "ok" or r["detail"].startswith("up,"),
        "detail": r["detail"].replace("answering on ", ""),
    }


def _voice() -> dict[str, Any] | None:
    from personal_assistant.voice.native import control

    r = control.request("status", timeout=1.0)
    return r if r.get("ok") and "state" in r else None


def _model() -> dict[str, Any]:
    from personal_assistant.agent import doctor_system as ds
    from personal_assistant.config import load_llm_config

    cfg = load_llm_config()
    if cfg is None:
        return {}
    r = ds.model_reachable(cfg.base_url, cfg.api_key)
    return {"up": r["status"] == "ok", "detail": f"{cfg.model or 'default model'} reachable"}


def _announcer() -> dict[str, Any]:
    from personal_assistant import paths
    from personal_assistant.announce.store import load_settings
    from personal_assistant.data.db import connect
    from personal_assistant.memory.store import SettingsStore

    db = paths.db_path()
    if not db.exists():
        return {}
    conn = connect(db)
    try:
        s = SettingsStore(conn).get_sync()
        return {
            "kill_switch": s.kill_switch,
            "enabled": load_settings(conn).enabled,
            "wake_phrase": s.voice.wake_phrase,
        }
    finally:
        conn.close()


def _apps() -> dict[str, str]:
    """app -> ok | degraded | reachable | down (its /api/health when it has one, else any answer from its base URL)."""
    from personal_assistant.adapters.base import source_cfgs
    from personal_assistant.adapters.health import probe

    return {name: probe(cfg).state for name, cfg in source_cfgs().items()}


def _balance() -> dict[str, Any]:
    import asyncio

    from personal_assistant.adapters.balance import BalanceAdapter
    from personal_assistant.adapters.base import source_cfgs

    rep = asyncio.run(BalanceAdapter(source_cfgs()["momentum"]).snapshot())
    n = len(rep.week.rows) if rep.week else 0
    return {
        "available": rep.available,
        "reason": rep.reason,
        "detail": f"available, {n} measure{'' if n == 1 else 's'} tracked"
        if n
        else "available, no targets set yet",
    }


def _cpu() -> float | None:
    from personal_assistant.coexist.heat import read_cpu_temp_c

    return read_cpu_temp_c()


def _engine() -> dict[str, str] | None:
    from personal_assistant.voice import engine_note

    return engine_note.read()


def gather() -> dict[str, Any]:
    return {
        "web": _safe(_web, {"up": False, "detail": "probe failed"}),
        "voice": _safe(_voice),
        "engine": _safe(_engine),
        "model": _safe(_model, {}),
        "announcer": _safe(_announcer, {}),
        "apps": _safe(_apps, {}),
        "balance": _safe(_balance, {"available": False, "reason": "probe failed"}),
        "cpu_c": _safe(_cpu),
        "restart_web": _safe(
            _restart_web
        ),  # the unit really installed (jarvis-console or personal-assistant)
    }


def _restart_web() -> str:
    from personal_assistant.agent.doctor_system import restart_web

    return restart_web()
