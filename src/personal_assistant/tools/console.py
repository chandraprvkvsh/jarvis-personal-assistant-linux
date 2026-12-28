"""`console.status|start|stop|open`: the Jarvis Console for natural language. Results hold state only: never a
command line, an environment variable, a log line or anything an app returned."""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

from personal_assistant.console import (
    ConsoleConfigError,
    ConsoleError,
    Result,
    Status,
    Supervisor,
    get_supervisor,
)
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

ID_PATTERN = r"^[a-z][a-z0-9_-]{0,31}$"


class Target(BaseModel):
    service: str = Field(
        default="all", pattern=ID_PATTERN, description="service id (planner, vitalis, work, ...) or all"
    )


def _short(st: Status) -> str:
    return f"{st.id} {st.state}"


def _data(sts: list[Status]) -> list[dict[str, Any]]:
    return [{"id": s.id, "state": s.state, "port": s.port} for s in sts]


def _kill(ctx: Ctx) -> bool | None:
    settings = ctx.env.settings
    if settings is None:
        return None
    try:
        return bool(settings.get_sync().kill_switch)
    except Exception:
        return True


def _sup() -> Supervisor:
    return get_supervisor()


def _fail(msg: str) -> ToolResult:
    return ToolResult(ok=False, summary=msg[:490])


def _results(results: list[Result]) -> ToolResult:
    ok = all(r.ok for r in results)
    text = "; ".join(r.message for r in results)
    return ToolResult(ok=ok, summary=text[:490], data=_data([r.status for r in results]))


def build_console(reg: ToolRegistry) -> None:
    async def status(a: Target, ctx: Ctx) -> ToolResult:
        try:
            sts = await asyncio.to_thread(_sup().status, a.service)
        except (ConsoleError, ConsoleConfigError) as e:
            return _fail(f"Console: {e}")
        return ToolResult(ok=True, summary="; ".join(_short(s) for s in sts)[:490], data=_data(sts))

    async def start(a: Target, ctx: Ctx) -> ToolResult:
        if a.service == "assistant":
            return _fail(
                "Console: assistant is this app, which is already running; it is not started from here"
            )
        kill = _kill(ctx)
        try:
            sup = _sup()
            res = await asyncio.to_thread(lambda: sup.up(a.service, kill_switch=kill))
        except (ConsoleError, ConsoleConfigError) as e:
            return _fail(f"Console: {e}")
        return _results(res)

    async def stop(a: Target, ctx: Ctx) -> ToolResult:
        if a.service == "assistant":
            return _fail("Console: assistant is this app; it cannot be stopped from its own console")
        try:
            res = await asyncio.to_thread(_sup().down, a.service)
        except (ConsoleError, ConsoleConfigError) as e:
            return _fail(f"Console: {e}")
        return _results(res)

    async def open_(a: Target, ctx: Ctx) -> ToolResult:
        if a.service == "all":
            return _fail("Console: say which one to open")
        try:
            sup = _sup()
            url = sup.open_url(a.service)
            st = (await asyncio.to_thread(sup.status, a.service))[0]
        except (ConsoleError, ConsoleConfigError) as e:
            return _fail(f"Console: {e}")
        if st.state != "running":
            return ToolResult(ok=False, summary=f"{_short(st)}; start it first", data=_data([st]))
        return ToolResult(ok=True, summary=f"{a.service} is at {url}", data=_data([st]), link=url)

    def spec(name: str, desc: str, tier: RiskTier, timeout: float = 30.0) -> ToolSpec:
        return ToolSpec(
            name=name,
            description=desc,
            args_model=Target,
            tier=tier,
            data_class=DataClass.GENERAL,
            source="console",
            undo=UndoKind.NONE,
            timeout_s=timeout,
        )

    for name, desc, tier, fn, preview, timeout in (
        (
            "console.status",
            "Is a local app or tool up? State of one service (planner, vitalis, work, ...) or all.",
            RiskTier.READ,
            status,
            "Check which local apps are up",
            30.0,
        ),
        (
            "console.start",
            "Start a local app or tool in the background on 127.0.0.1 (planner, vitalis, work, ...), or all.",
            RiskTier.LOW,
            start,
            "Start a local service",
            90.0,
        ),
        (
            "console.stop",
            "Stop a local app or tool the console started, or all of them.",
            RiskTier.CONFIRM,
            stop,
            "Stop a local service",
            60.0,
        ),
        (
            "console.open",
            "Get the link to a running local app so it can be opened in the browser.",
            RiskTier.READ,
            open_,
            "Get a local app's link",
            30.0,
        ),
    ):
        reg.register(
            FnTool(
                spec(name, desc, tier, timeout), fn, (lambda text: lambda a: f"{text}: {a.service}")(preview)
            )
        )
