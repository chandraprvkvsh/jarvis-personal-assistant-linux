"""Plug-in context contributions as context-pack source callables (same shape as the built-in calendar and vault sources).

Each callable is `async (query) -> [{"id", "text", "category", "ts"}]`. The category comes from the manifest AND the
user's grant (never from the plug-in's reply, contract-v1 style): anything not granted is `unclassified`, which the
pack denies. Text is cleaned and capped by the host; the pack fences it again.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from personal_assistant.plugins.catalog import PluginCatalog, PluginError
from personal_assistant.plugins.host import PluginHost

__all__ = ["plugin_sources"]

Source = Callable[[str], Awaitable[Any]]


def plugin_sources(
    catalog: PluginCatalog, host: PluginHost, *, kill_switch: Callable[[], bool] | None = None
) -> dict[str, Source]:
    """`plugin.<id>.<source>` -> callable, for every ready plug-in. With the kill switch on every call fails (the pack
    then lists the source as down)."""
    out: dict[str, Source] = {}
    for pid in catalog.ready_ids():
        m = catalog.info(pid).manifest
        if m is None:
            continue
        for s in m.sources:

            async def fetch(
                query: str, pid: str = pid, name: str = s.name, declared: str = s.category
            ) -> Any:
                if kill_switch is not None and kill_switch():
                    raise PluginError("the kill switch is on", "kill_switch")
                items = await host.summary(pid, name, query)
                cat = catalog.effective_category(pid, declared)
                return [
                    {"id": f"{pid}.{name}:{i['id']}", "text": i["text"], "category": cat, "ts": None}
                    for i in items
                ]

            out[f"plugin.{pid}.{s.name}"] = fetch
    return out
