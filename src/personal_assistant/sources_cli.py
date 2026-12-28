"""`pa sources` (list the source policies), `pa sources web on|off|test` and
`pa sources web home-city <city>` (the place for weather questions that name none)."""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any


def _list(conn: Any) -> int:
    from personal_assistant.memory.store import SettingsStore

    for name, p in sorted(SettingsStore(conn).get_sync().sources.items()):
        state = "on" if p.enabled else "off"
        share = "shared with the model" if p.share_with_llm else "not shared with the model"
        print(f"{name:<12} {state:<4} {share}")
    return 0


def _web(conn: Any, action: str, value: list[str] | None = None) -> int:
    from personal_assistant.agent import websearch as ws

    if action == "home-city":
        if not value:
            print(f"home city: {ws.home_city(conn) or 'not set'}")
            return 0
        try:
            city = ws.set_home_city(conn, " ".join(value))
        except ValueError as exc:
            print(f"not saved: {exc}")
            return 2
        print(
            f"home city: {city} (only this place name goes to Open-Meteo, for weather questions that name no place)"
        )
        return 0

    if action in {"on", "off"}:
        ws.set_enabled(conn, action == "on")
        print(f"web search {action}")
        if action == "on":
            print(ws.TOGGLE_TEXT)
            print(ws.LEAVES_MACHINE)
            print(ws.wiki_line())
        return 0
    from personal_assistant.adapters.base import SourceUnavailable
    from personal_assistant.adapters.web_search import SearxClient
    from personal_assistant.memory.store import SettingsStore

    try:
        kill = bool(SettingsStore(conn).get_sync().kill_switch)
    except Exception:  # noqa: BLE001 - unreadable settings count as on (fail closed)
        kill = True
    if kill:
        print(ws.KILL_LINE)
        return 1
    if not ws.enabled(conn):  # typing the command is the user pressing the test button
        print("Web search is off; sending one test search because you asked for it.")
    client = SearxClient()
    t0 = time.monotonic()
    try:
        res = asyncio.run(client.query(ws.TEST_QUERY))
    except SourceUnavailable as exc:
        ws.record(conn, "test", None, ok=False)
        print(f"SearXNG at {client.base_url}: not reachable ({exc})")
        return 1
    ms = int((time.monotonic() - t0) * 1000)
    ws.record(conn, "test", None, res, ok=bool(res.results), ms=ms)
    down = f"; engines refusing: {', '.join(res.engines_down)}" if res.engines_down else ""
    print(f"SearXNG at {client.base_url}: {len(res.results)} results in {ms} ms{down}")
    return 0 if res.results else 1


def _run(args: argparse.Namespace) -> int:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    conn = connect(paths.db_path())
    if args.source is None:
        return _list(conn)
    if args.source != "web" or args.action is None:
        print("usage: pa sources [web on|off|test|home-city <city>]")
        return 2
    return _web(conn, args.action, args.value)


def register(sub: Any) -> None:
    p = sub.add_parser(
        "sources", help="list data sources; `pa sources web on|off|test|home-city <city>` for web search"
    )
    p.add_argument("source", nargs="?", choices=["web"], default=None)
    p.add_argument("action", nargs="?", choices=["on", "off", "test", "home-city"], default=None)
    p.add_argument("value", nargs="*", help="home-city: the city name")
    p.set_defaults(func=_run)
