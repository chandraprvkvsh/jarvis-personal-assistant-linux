"""Tools over the user's standalone dev tools: models.check, trace.scan, voicelog.status, desk.open,
desk.switch_window, desk.status.

Risk and consent declarations (the model never chooses them):
  models.check        READ     general   source "models"      ok/fail, model name, ms only; no key, no settings
  trace.scan         CONFIRM  notes     source "tracefence"  reads a file the user names, so the user approves each run
  voicelog.status       READ     general   source "voicelog"      install/running/URL only (voicelog has no server-side read path)
  desk.open           CONFIRM  desktop   source "desktop"     clicks and types on the user's screen; refused on kill switch
  desk.switch_window  CONFIRM  desktop   source "desktop"     same
  desk.status         READ     desktop   source "desktop"     policy forces approval for the desktop class; kill switch is
                                                              not consulted (read-only), but a missing binary is reported
desk.* are registered only when desktop control is on (`desk_enabled`): PA_DESK=1 or `[desk] enabled = true` in
config.toml, or, when neither says anything, when the `jarvis` binary (jarvis-computer-use-agent) is installed. With the binary absent
and desk off they do not exist: not in the registry, not in the model's tool list.
Adapters come from `ctx.env` attributes (`model_harness`, `tracefence`, `voicelog`, `jarvis_computer_use_agent`) when wiring or a test sets
them, otherwise they are built from the environment on first use.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from personal_assistant.adapters._subproc import resolve_binary
from personal_assistant.adapters.jarvis_computer_use_agent import BIN_ENV, DeskAdapter, DeskRefused
from personal_assistant.adapters.model_harness import ModelHarnessAdapter
from personal_assistant.adapters.tracefence import TracefenceAdapter
from personal_assistant.adapters.voicelog import VoicelogAdapter
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

DESK_ENV = "PA_DESK"
DESK_TOOLS = ("desk.open", "desk.switch_window", "desk.status")
DESK_OFF_REPLY = (
    "Desktop control is off. Install jarvis-computer-use-agent, or set PA_DESK=1 (or [desk] enabled = true in config.toml), "
    "then restart the assistant."
)


def desk_enabled() -> bool:
    """Desktop control on? PA_DESK=1/0 wins, then `[desk] enabled = true|false` in config.toml, else whether the `jarvis`
    program (jarvis-computer-use-agent: PA_JARVIS_BIN or PATH) is installed. Read once when the tool registry is built."""
    env = (os.environ.get(DESK_ENV) or "").strip()
    if env in ("0", "1"):
        return env == "1"
    try:
        import tomllib

        from personal_assistant import paths

        desk = tomllib.loads((paths.config_dir() / "config.toml").read_text()).get("desk")
        if isinstance(desk, dict) and isinstance(desk.get("enabled"), bool):
            return bool(desk["enabled"])
    except (OSError, ValueError, UnicodeDecodeError):
        pass
    return resolve_binary(None, BIN_ENV, ("jarvis",)) is not None


class Empty(BaseModel):
    pass


class TracePath(BaseModel):
    path: str = Field(
        min_length=1, max_length=1024, description="Absolute path of a .jsonl/.ndjson/.json agent trace file"
    )


class DeskTarget(BaseModel):
    name: str = Field(min_length=1, max_length=120, description="A plain app name or site address")


class WindowName(BaseModel):
    name: str = Field(min_length=1, max_length=120, description="A plain app or window name")


def _res(ok: bool, summary: str, data: Any = None, **kw: Any) -> ToolResult:
    return ToolResult(ok=ok, summary=summary[:490], data=data, **kw)


def _adapter(ctx: Ctx, attr: str, factory: Callable[[], Any]) -> Any:
    return getattr(ctx.env, attr, None) or factory()


def _kill_switch_reader(ctx: Ctx) -> Callable[[], bool]:
    """Reads the live kill switch from the settings store. Unreadable or absent settings count as ON (fail closed)."""

    def read() -> bool:
        s = getattr(ctx.env, "settings", None)
        if s is None:
            return True
        try:
            return bool(s.get_sync().kill_switch)
        except Exception:
            return True

    return read


def _desk(ctx: Ctx) -> DeskAdapter:
    prior = getattr(ctx.env, "jarvis_computer_use_agent", None)
    binary = getattr(prior, "binary", None) if prior is not None else None
    timeout = getattr(prior, "timeout", 20.0) if prior is not None else 20.0
    return DeskAdapter(binary, kill_switch=_kill_switch_reader(ctx), timeout=timeout)


def _desk_result(verb: str, res: dict[str, Any]) -> ToolResult:
    status = res.get("status")
    out = str(res.get("output") or "")
    withheld = bool(out)  # text from the desktop program is untrusted: shown to the user, not to the model
    if status == "ok":
        return _res(True, f"{verb}: done." + (f" Jarvis said: {out}" if out else ""), withheld=withheld)
    if status == "not_installed":
        return _res(False, f"Jarvis is not installed. {res.get('reason', '')}")
    if status == "refused":
        return _res(False, f"Refused: {res.get('reason', '')}")
    return _res(
        False, f"{verb}: {res.get('reason', 'failed')}" + (f" ({out})" if out else ""), withheld=withheld
    )


def build_devtools(reg: ToolRegistry, *, desk: bool | None = None) -> None:
    """`desk` None = `desk_enabled()`; False leaves desk.* out entirely."""
    with_desk = desk_enabled() if desk is None else desk

    async def models_check(a: Empty, ctx: Ctx) -> ToolResult:
        r = await _adapter(ctx, "model_harness", ModelHarnessAdapter).check()
        s = r["status"]
        if s == "ok":
            return _res(
                True, f"Model endpoint OK: {r['model']}, {r['latency_ms']} ms (whole mh doctor run).", r
            )
        if s == "not_installed":
            return _res(False, f"Model check unavailable: {r['reason']}", r)
        return _res(False, f"Model endpoint problem: {r['reason']}", r)

    async def trace_audit(a: TracePath, ctx: Ctx) -> ToolResult:
        r = await _adapter(ctx, "tracefence", TracefenceAdapter).audit(a.path)
        s = r["status"]
        if s == "not_installed":
            return _res(False, f"tracefence is not installed. {r['reason']}", r)
        if s in {"refused", "error"}:
            return _res(False, f"tracefence: {r['reason']}", r)
        if s == "clean":
            return _res(
                True,
                f"No findings over {r.get('records')} records. This does not prove the trace is safe.",
                r,
            )
        head = "; ".join(f"{f['rule']} {f['severity']} line {f['line']}" for f in r["findings"][:6])
        return _res(True, f"{r['high']} high, {r['medium']} medium. {head}", r)

    async def voicelog_status(a: Empty, ctx: Ctx) -> ToolResult:
        r = await _adapter(ctx, "voicelog", VoicelogAdapter).status()
        if r["running"]:
            return _res(True, f"Voicelog is running. Open {r['url']}", r, link=r["url"])
        where = "installed but not running" if r["installed"] else "not found on this machine"
        return _res(True, f"Voicelog is {where}. {r['hint']}", r, link=r["url"] if r["installed"] else None)

    async def desk_open(a: DeskTarget, ctx: Ctx) -> ToolResult:
        try:
            return _desk_result("Open", await _desk(ctx).open(a.name))
        except DeskRefused as exc:
            return _res(False, f"Refused: {exc}")

    async def desk_switch(a: WindowName, ctx: Ctx) -> ToolResult:
        try:
            return _desk_result("Switch window", await _desk(ctx).switch_window(a.name))
        except DeskRefused as exc:
            return _res(False, f"Refused: {exc}")

    async def desk_status(a: Empty, ctx: Ctx) -> ToolResult:
        res = await _desk(ctx).status()
        if res["status"] == "not_installed":
            return _res(False, f"Jarvis is not installed. {res.get('reason', '')}")
        out = str(res.get("output") or "")
        if res["status"] == "ok":
            return _res(
                True, "Jarvis is installed. Its checks passed.", {"installed": True}, withheld=bool(out)
            )
        if "code" not in res:  # no exit code: stopped before its checks ended, so they reported nothing
            why = res.get("reason") or "no reason given"
            return _res(
                False, f"Jarvis is installed, but its checks did not finish: {why}.", {"installed": True}
            )
        return _res(
            True,
            f"Jarvis is installed; its checks reported a problem. {out}",
            {"installed": True},
            withheld=True,
        )

    def spec(
        name: str, desc: str, args: type[BaseModel], tier: RiskTier, dc: DataClass, source: str, **kw: Any
    ) -> ToolSpec:
        return ToolSpec(
            name=name,
            description=desc,
            args_model=args,
            tier=tier,
            data_class=dc,
            source=source,
            undo=UndoKind.NONE,
            **kw,
        )

    R, C = RiskTier.READ, RiskTier.CONFIRM
    reg.register(
        FnTool(
            spec(
                "models.check",
                "Is the owner's remote model endpoint reachable, which model, and how fast (ok/fail only).",
                Empty,
                R,
                DataClass.GENERAL,
                "models",
                timeout_s=50.0,
            ),
            models_check,
            lambda a: "Check the remote model endpoint (mh doctor)",
        )
    )
    reg.register(
        FnTool(
            spec(
                "trace.scan",
                "Audit an agent trace file offline with tracefence: fixed findings and line numbers only.",
                TracePath,
                C,
                DataClass.NOTES,
                "tracefence",
                timeout_s=40.0,
            ),
            trace_audit,
            lambda a: f"Read and audit the trace file {a.path[:200]} with tracefence (offline)",
        )
    )
    reg.register(
        FnTool(
            spec(
                "voicelog.status",
                "Is Voicelog installed and running, and the URL to open it.",
                Empty,
                R,
                DataClass.GENERAL,
                "voicelog",
                timeout_s=10.0,
            ),
            voicelog_status,
            lambda a: "Check whether Voicelog is running",
        )
    )
    if not with_desk:
        return
    reg.register(
        FnTool(
            spec(
                "desk.open",
                "Open an app or site by name on the owner's desktop through Jarvis.",
                DeskTarget,
                C,
                DataClass.DESKTOP,
                "desktop",
                timeout_s=30.0,
            ),
            desk_open,
            lambda a: f"Jarvis: open {a.name[:100]}",
        )
    )
    reg.register(
        FnTool(
            spec(
                "desk.switch_window",
                "Switch to a named app or window on the owner's desktop through Jarvis.",
                WindowName,
                C,
                DataClass.DESKTOP,
                "desktop",
                timeout_s=30.0,
            ),
            desk_switch,
            lambda a: f"Jarvis: switch to {a.name[:100]}",
        )
    )
    reg.register(
        FnTool(
            spec(
                "desk.status",
                "Is Jarvis installed and are its local checks passing.",
                Empty,
                R,
                DataClass.DESKTOP,
                "desktop",
                timeout_s=30.0,
            ),
            desk_status,
            lambda a: "Run Jarvis's read-only self-checks",
        )
    )
