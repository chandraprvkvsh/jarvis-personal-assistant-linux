"""`pa wake [PHRASE | --default | --clear]`: show or set the hands-free wake phrase (same setting as Settings > Voice)."""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Callable

from personal_assistant.voice.native.wake import DEFAULT_WAKE_PHRASE, clean_wake_phrase


def _conn() -> sqlite3.Connection:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def run(args: argparse.Namespace, conn_factory: Callable[[], sqlite3.Connection] = _conn) -> int:
    from personal_assistant.memory.store import SettingsStore

    store = SettingsStore(conn_factory())
    cur = store.get_sync()
    if args.default and args.clear or (args.phrase and (args.default or args.clear)):
        print("error: give a phrase, or --default, or --clear (not a mix)")
        return 2
    if not (args.phrase or args.default or args.clear):
        phrase = cur.voice.wake_phrase
        print(
            f"wake phrase: {phrase}" if phrase else "wake phrase: not set (hands-free has nothing to wake on)"
        )
        print(f"mode: {cur.voice.mode}. Set one with: pa wake '{DEFAULT_WAKE_PHRASE}'  (or --default)")
        return 0
    try:
        new = DEFAULT_WAKE_PHRASE if args.default else clean_wake_phrase(" ".join(args.phrase or []))
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    cur.voice = cur.voice.model_copy(update={"wake_phrase": new})
    import asyncio

    asyncio.run(store.put(cur))
    print(f"wake phrase set to: {new}" if new else "wake phrase cleared")
    if new:
        _warn_other_tools(new)
    print("It applies the next time the voice session starts (restart `pa voice` or reload the page).")
    if new and cur.voice.mode != "handsfree":
        print(
            "Note: the mode is push to talk, so the phrase is not used until you switch to hands-free in Settings."
        )
    return 0


def _warn_other_tools(phrase: str) -> None:
    """Only a tool that is installed or running here makes its wake word a collision (same rule as `pa doctor --coexist`)."""
    from personal_assistant.coexist import doctor
    from personal_assistant.coexist.config import CoexistConfig
    from personal_assistant.voice.native.wake import ALT_WAKE_PHRASE

    c = doctor.check_wake(phrase, CoexistConfig(), vocab=[])
    if c.status == "warn":
        print(
            f"Warning: {c.detail}. Use a rarer phrase such as '{ALT_WAKE_PHRASE}': pa wake '{ALT_WAKE_PHRASE}'"
        )


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("wake", help="show or set the hands-free wake phrase (default: hey jarvis)")
    p.add_argument("phrase", nargs="*", help="two to four words, or just: jarvis")
    p.add_argument("--default", action="store_true", help=f"use '{DEFAULT_WAKE_PHRASE}'")
    p.add_argument("--clear", action="store_true", help="remove the wake phrase")
    p.set_defaults(func=run)
