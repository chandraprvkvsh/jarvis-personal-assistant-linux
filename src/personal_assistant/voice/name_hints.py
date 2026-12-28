"""Names for the speech-to-text hint: `pa speech names add|list|remove`.

The English Whisper models mishear names they have never seen ("call Ana at eight" -> "Call Honor at 8"). faster-whisper
can bias its decoder towards a `hotwords` string; the names the user adds here are passed as that hint.

Privacy and accuracy rules:
- Names are relationship information. Nothing is used until the user adds it (default: empty list, no hint at all).
  People in the rituals table (`rel_people`) are hinted only when the user allowed them here; task titles are never
  mined for names (they mention other people).
- Project names from the sources are added to the hint only together with at least one allowed name, never alone.
- The list lives in the local database (settings key `speech.names`), is used only by the local speech-to-text, and is
  never put into a model prompt. Changes are audited as counts, never the name.
- At most 200 names, de-duplicated without regard to case. On the controlled comparison a long generic hotword list made
  plain speech worse (session.py), so keep the list to names you actually say.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Iterable
from typing import Any

SETTINGS_KEY = "speech.names"
MAX_NAMES = 200
MAX_NAME_LEN = 40
_NAME = re.compile(r"[^\W\d_][\w'\-]*(?: [^\W\d_][\w'\-]*){0,3}")


def clean_name(raw: str) -> str:
    """One to four words of letters (apostrophes and hyphens inside words), at most 40 characters; else ValueError."""
    name = " ".join(str(raw or "").split())
    if not name or len(name) > MAX_NAME_LEN or not _NAME.fullmatch(name):
        raise ValueError("a name is one to four words of letters (at most 40 characters)")
    return name


def allowed_names(conn: sqlite3.Connection) -> list[str]:
    try:
        row = conn.execute("SELECT value_json FROM settings WHERE key=?", (SETTINGS_KEY,)).fetchone()
        val = json.loads(row[0]) if row else []
    except (sqlite3.Error, ValueError, TypeError):
        return []
    out: list[str] = []
    for v in val if isinstance(val, list) else []:
        try:
            out.append(clean_name(v))
        except ValueError:
            continue
    return _dedupe(out)[:MAX_NAMES]


def _save(conn: sqlite3.Connection, names: list[str]) -> None:
    from personal_assistant.data.db import now

    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (SETTINGS_KEY, json.dumps(names, ensure_ascii=False), now()),
    )


def _audit(conn: sqlite3.Connection, change: str, count: int) -> None:
    from personal_assistant.data.db import audit

    audit(conn, "user", "speech.names", detail={"change": change, "count": count})


def add_name(conn: sqlite3.Connection, raw: str) -> bool:
    """Allow one name for the speech hint. False when it is already there (any case)."""
    name = clean_name(raw)
    names = allowed_names(conn)
    if name.lower() in {n.lower() for n in names}:
        return False
    if len(names) >= MAX_NAMES:
        raise ValueError(f"the list is full ({MAX_NAMES} names): remove one first")
    names.append(name)
    _save(conn, names)
    _audit(conn, "add", len(names))
    conn.commit()
    return True


def remove_name(conn: sqlite3.Connection, raw: str) -> bool:
    key = " ".join(str(raw or "").split()).lower()
    names = allowed_names(conn)
    kept = [n for n in names if n.lower() != key]
    if len(kept) == len(names):
        return False
    _save(conn, kept)
    _audit(conn, "remove", len(kept))
    conn.commit()
    return True


def people_not_allowed(conn: sqlite3.Connection) -> list[str]:
    """People in the rituals table that are NOT in the hint (shown to the user only, in the terminal)."""
    allowed = {n.lower() for n in allowed_names(conn)}
    try:
        rows = [r[0] for r in conn.execute("SELECT name FROM rel_people ORDER BY name")]
    except sqlite3.Error:
        return []
    return [n for n in rows if isinstance(n, str) and n.lower() not in allowed]


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        k = it.lower()
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out


def hint_names(conn: sqlite3.Connection, projects: Iterable[str] = ()) -> list[str]:
    """The hint for the local speech-to-text: the allowed names, then project names (only when at least one name is
    allowed); de-duplicated, at most 200. Empty means no hint."""
    names = allowed_names(conn)
    if not names:
        return []
    extra: list[str] = []
    for p in projects:
        try:
            extra.append(clean_name(p))
        except ValueError:
            continue
    return _dedupe([*names, *extra])[:MAX_NAMES]


_TTL_S = 5.0
_cached: tuple[float, list[str]] | None = None


def stored_name_hints() -> list[str]:
    """The hint for the running voice session, read from the saved database (cached 5 s); [] when none or unreadable."""
    global _cached
    if _cached is not None and time.monotonic() - _cached[0] < _TTL_S:
        return list(_cached[1])
    val: list[str] = []
    try:
        from personal_assistant import paths
        from personal_assistant.data.db import connect

        if paths.db_path().exists():
            conn = connect(paths.db_path())
            try:
                val = hint_names(conn)
            finally:
                conn.close()
    except Exception:
        val = []
    _cached = (time.monotonic(), val)
    return list(val)


# ---- CLI -----------------------------------------------------------------------------------------------------------


def _conn() -> sqlite3.Connection:
    from personal_assistant import paths
    from personal_assistant.data.db import connect, migrate

    c = connect(paths.db_path())
    migrate(c)
    return c


def _cmd(args: Any) -> int:
    conn = _conn()
    try:
        if args.names_cmd == "add":
            try:
                added = add_name(conn, " ".join(args.name))
            except ValueError as e:
                print(f"error: {e}")
                return 2
            print("added" if added else "already in the list")
            return 0
        if args.names_cmd == "remove":
            print("removed" if remove_name(conn, " ".join(args.name)) else "not in the list")
            return 0
        names = allowed_names(conn)
        print(
            f"Names for speech recognition ({len(names)} of {MAX_NAMES}; kept local, never sent to the model):"
        )
        for n in names:
            print(f"  {n}")
        if not names:
            print("  (none: no hint is used)")
        others = people_not_allowed(conn)
        if others:
            print(f"People you could add (from your rituals list): {', '.join(others)}")
        return 0
    finally:
        conn.close()


def register(subparsers: Any) -> None:
    sp = subparsers.add_parser("speech", help="speech recognition settings: names it should expect")
    ss = sp.add_subparsers(dest="speech_cmd", required=True)
    nm = ss.add_parser("names", help="names that help the speech recognition (local only; default none)")
    ns = nm.add_subparsers(dest="names_cmd", required=True)
    a = ns.add_parser("add", help="add a name (a person you allow, a project)")
    a.add_argument("name", nargs="+")
    r = ns.add_parser("remove", help="remove a name")
    r.add_argument("name", nargs="+")
    ns.add_parser("list", help="show the names and the people you have not added")
    sp.set_defaults(func=_cmd)
    from personal_assistant.voice import vocab

    vocab.register(ss)  # `pa speech vocab ...`: the initial-prompt vocabulary
