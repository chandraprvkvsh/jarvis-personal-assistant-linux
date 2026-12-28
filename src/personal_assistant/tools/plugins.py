"""Plug-in tools in the registry. Registered only for plug-ins that are trusted, unchanged and enabled.

- Names: `plugin_<id>.<tool>` in the registry (the user reads `plugin.<id>.<tool>`). A plug-in can never take a
  built-in name: the registry refuses duplicates and no built-in namespace starts with `plugin_`.
- Tier: exactly as declared and approved by the user, then the normal policy (agent/policy.decide): kill switch, taint
  (LOW -> CONFIRM), health/relationship categories -> HEALTH data class -> CONFIRM. Voice approval never applies
  (plug-in tools are not on the voice allowlist, so they need a click or `pa approve`).
- Results: READ tools return the plug-in's text as DATA (cleaned, capped at 4 KB; the loop fences it again) and their
  source is added to the loop's taint sources, so a turn that read a plug-in is tainted. LOW/CONFIRM tools return only
  our own one-line summary: no plug-in text reaches the model through a write.
- Errors (1.1): a READ tool's `ok: false` message is passed on as DATA (`{"plugin","code","error"}`, <= 300 chars, one
  line, cleaned) on the same tainting, consent-checked path as an answer (so the result is `ok=True` with a `code`: the
  loop taints only on an ok READ). A write's error message goes to the user view only.
- Owner view (1.1): `owner_text`, and everything an `owner_only` tool says, is stored for the user (`pa plugins result`,
  `GET /api/v1/plugins/<id>/last-result`) and never returned here. The audit row records its size only.
- Consent: the effective category (declared AND granted by the user, made stricter by the user's override and by a
  1.1 result's own `category`, else `unclassified`) is checked on every call; a denied category returns
  `withheld=True` and no data.
- Kill switch: every plug-in call is refused while it is on (READ included).
- Audit: one `plugin.call` row per call with the tool name, the plug-in id, an outcome word and the elapsed time.
  Never arguments, never output.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from pydantic import BaseModel

from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind
from personal_assistant.data.db import audit
from personal_assistant.plugins.catalog import PluginCatalog, PluginError, default_catalog
from personal_assistant.plugins.host import CallResult, PluginHost
from personal_assistant.plugins.manifest import Manifest, ToolDecl, args_model, display_name, registry_name
from personal_assistant.security.consent import BOUND, ConsentStore
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

__all__ = ["build_plugins", "shared_host"]

log = logging.getLogger(__name__)
_HOST: PluginHost | None = None


def shared_host(catalog: PluginCatalog | None = None) -> PluginHost:
    """The process-wide host (one child per plug-in)."""
    global _HOST
    if _HOST is None:
        _HOST = PluginHost(catalog or default_catalog())
    return _HOST


def _taint_sources() -> set[str] | None:
    try:
        from personal_assistant.agent import loop
    except Exception:  # pragma: no cover - import failure means we cannot guarantee taint: register nothing
        return None
    return loop.TAINT_SOURCES


def build_plugins(
    reg: ToolRegistry, catalog: PluginCatalog | None = None, host: PluginHost | None = None
) -> list[str]:
    """Register the tools of every ready plug-in. Never raises: a broken plug-in setup registers nothing."""
    try:
        catalog = catalog or default_catalog()
        ready = catalog.ready_ids()
    except Exception as e:  # noqa: BLE001 - the console must start even if the plug-in folder is broken
        log.warning("plug-ins not loaded: %s", type(e).__name__)
        return []
    if not ready:
        return []
    taint = _taint_sources()
    if taint is None:
        return []
    host = host or shared_host(catalog)
    added: list[str] = []
    for pid in ready:
        m = catalog.info(pid).manifest
        if m is None:
            continue
        for t in m.tools:
            name = registry_name(pid, t.name)
            if reg.get(name) is not None:
                log.warning("plug-in tool %s skipped: the name is taken", name)
                continue
            try:
                tool = _make_tool(catalog, host, m, t)
                reg.register(tool)
            except Exception as e:  # noqa: BLE001
                log.warning("plug-in tool %s skipped: %s", name, type(e).__name__)
                continue
            taint.add(tool.spec.source)
            added.append(name)
    return added


def _make_tool(catalog: PluginCatalog, host: PluginHost, m: Manifest, t: ToolDecl) -> FnTool:
    pid = m.id
    name = registry_name(pid, t.name)
    shown = display_name(pid, t.name)
    sensitive = t.category in BOUND or catalog.effective_category(pid, t.category) in BOUND
    spec = ToolSpec(
        name=name,
        # the user names a plug-in by its title ("use the Accept tools plug-in"), so the title
        # is shown next to the id (the same owner-installed manifest text as the description, 60 characters at most)
        description=(
            f"[plug-in {pid}] " + (f"({m.title}) " if m.title.strip().lower() != pid else "") + t.description
        )[:300],
        args_model=args_model(t),
        tier=t.tier,
        data_class=DataClass.HEALTH if sensitive else DataClass.GENERAL,
        source=f"plugin_{pid}",
        undo=UndoKind.NONE,
        undo_note="plug-in actions cannot be undone from here",
        # the per-tool limit (1.1 `timeout_s`, else the host's) covers waiting for the plug-in and the call itself
        timeout_s=2 * (float(t.timeout_s) if t.timeout_s is not None else host.timeout_s) + 2.0,
    )

    async def run(a: BaseModel, ctx: Ctx) -> ToolResult:
        settings = getattr(ctx.env, "settings", None)
        if (
            settings is None
        ):  # no settings store: kill switch and consent unknown, so do not run (fail closed)
            return ToolResult(ok=False, summary=f"{shown} was not run: settings are not available.")
        conn = settings.conn

        def _audit(
            outcome: str, reason: str | None = None, elapsed: float | None = None, category: str | None = None
        ) -> None:
            detail: dict[str, Any] = {"source": pid}
            if reason:
                detail["reason"] = reason
            if elapsed is not None:
                detail["elapsed_s"] = round(elapsed, 2)
            if category:
                detail["category"] = (
                    category  # only when an answer was made stricter than the tool's category
                )
            audit(conn, "assistant", "plugin.call", tool=name, outcome=outcome, detail=detail)

        if settings.get_sync().kill_switch:
            _audit("refused", "kill_switch")
            return ToolResult(ok=False, summary="The kill switch is on, so plug-ins are paused.")
        t0 = time.monotonic()
        try:
            cr: CallResult = await host.call(pid, t.name, a.model_dump(exclude_none=True))
        except PluginError as e:
            _audit("error", e.kind, time.monotonic() - t0)
            if t.tier == RiskTier.READ and e.model_detail:
                # the plug-in's own message, as DATA on the READ path: fenced by the loop, taints the turn, consent-checked
                if not ConsentStore(conn).allowed(catalog.effective_category(pid, t.category)):
                    return ToolResult(
                        ok=True,
                        summary=f"{shown} answered with an error; your privacy settings keep it from the model.",
                        withheld=True,
                    )
                return ToolResult(
                    ok=True,
                    summary=f"{shown} answered with an error ({e.kind}).",
                    data={"plugin": pid, "code": e.kind, "error": e.model_detail},
                )
            return ToolResult(ok=False, summary=f"{shown}: {str(e)[:400]}")
        declared_eff = catalog.effective_category(pid, t.category)
        category = catalog.call_category(pid, t.category, cr.category)
        _audit("ok", None, time.monotonic() - t0, category if category != declared_eff else None)
        if cr.owner_text:
            audit(  # size only: never the text
                conn,
                "assistant",
                "plugin.owner_text",
                tool=name,
                outcome="ok",
                detail={"source": pid, "count": len(cr.owner_text.encode("utf-8"))},
            )
        on_screen = f" Its result is on your screen (Plug-ins page, or `pa plugins result {pid}`)."
        if t.tier != RiskTier.READ:
            return ToolResult(ok=True, summary=f"{shown} done." + (on_screen if cr.owner_text else ""))
        if not ConsentStore(conn).allowed(category):
            return ToolResult(
                ok=True,
                summary=f"{shown} answered; your privacy settings keep the answer from the model.",
                withheld=True,
            )
        summary = f"{shown} answered." + (" More detail is on your screen." if cr.owner_text else "")
        return ToolResult(ok=True, summary=summary, data={"plugin": pid, "text": cr.text})

    def preview(a: BaseModel) -> str:
        args = json.dumps(a.model_dump(exclude_none=True), ensure_ascii=False, default=str)
        return f"Plug-in {shown} with {args}"[:300]

    return FnTool(spec, run, preview)
