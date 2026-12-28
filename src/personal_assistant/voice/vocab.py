"""The user's speech vocabulary: words the English speech model should expect, passed as Whisper's initial prompt.

`pa speech vocab list|add|remove|reset|off|auto`. names from the user's own local data (rituals people, task,
goal, reminder and pipeline titles; voice/known_names.py) are appended once the user runs `pa speech vocab auto on` (off by
default: names are relationship information). The default list is names this app uses that the English model
has never seen: Momentum, Vitalis, Qwen, Jarvis, Kokoro.

Why an initial prompt and not the hotword hint (voice/name_hints.py): a long hotword list made plain speech worse on the
controlled comparison (session.py), while a short prompt of names measured better (base.en, Kokoro voices): names corpus critical terms 15/24 -> 23/24 and WER 0.101 -> 0.036; the messy-speech corpus
WER 0.339 -> 0.281 but 2 fewer of 95 critical terms; the scenario corpus WER 0.156 -> 0.149, 1 fewer of 47 terms. So
keep the list to words you really say; `off` turns it off, `reset` brings the default back.

Rules: at most 40 entries of 1-4 words each (letters, digits, apostrophes, hyphens), the prompt capped at 300
characters; English-only models only (the multilingual fallback that reads Hinglish gets no prompt). Stored in the local
database (settings key `speech.vocab`), used only by the local speech-to-text, never put into a model prompt; changes
are audited as counts.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from typing import Any

SETTINGS_KEY = "speech.vocab"
DEFAULT_VOCAB = ("Momentum", "Vitalis", "Qwen", "Jarvis", "Kokoro")
# What requests start like, in front of the names. Measured on 38 recorded requests in a noisy room, small.en
# with the noise filter (voice/quiet.py): 18 right with the names alone, 21 with these words; on clear speech no
# difference. No wake name here: the wake check must read what was said (`prompt_without`).
COMMAND_WORDS = (
    "Add a task, delete the task, remind me tomorrow at, what's the weather, how did I sleep, plan my day, "
    "what's due today, explain, note that."
)
MAX_WORDS = 40
MAX_PROMPT_CHARS = 300
_ENTRY = re.compile(r"[^\W_][\w'\-]*(?: [^\W_][\w'\-]*){0,3}")


def clean_entry(raw: str) -> str:
    w = " ".join(str(raw or "").split())
    if not w or len(w) > 40 or not _ENTRY.fullmatch(w):
        raise ValueError("an entry is one to four words of letters or digits (at most 40 characters)")
    return w


def prompt_for(words: list[str] | tuple[str, ...]) -> str | None:
    """'Momentum, Vitalis.' or None for an empty list; whole entries only, within MAX_PROMPT_CHARS."""
    out: list[str] = []
    size = 0
    for w in words:
        if size + len(w) + 2 > MAX_PROMPT_CHARS:
            break
        out.append(w)
        size += len(w) + 2
    return (", ".join(out) + ".") if out else None


def prompt_without(prompt: str | None, words: Any) -> str | None:
    """The prompt without the entries that hold one of `words` (the wake phrase's words, any case).

    While the assistant listens for its wake phrase the name must not be in the prompt: the prompt makes Whisper WRITE
    near names as the name ("hey harvis" -> "Hey, Jarvis"), and the wake check
    reads that text. The same was measured for the hotword hint (voice/session.py `_stt`)."""
    drop = {w.lower() for w in (words or ()) if len(w) >= 3}
    if not prompt or not drop:
        return prompt
    kept = [
        e
        for e in (part.strip() for part in prompt.rstrip(".").split(","))
        if e and not (set(re.findall(r"[a-z0-9']+", e.lower())) & drop)
    ]
    return (", ".join(kept) + ".") if kept else None


def load_vocab(conn: sqlite3.Connection | None) -> list[str]:
    """The saved list; the default when nothing is saved or the value is unreadable; [] when the user turned it off."""
    if conn is None:
        return list(DEFAULT_VOCAB)
    try:
        row = conn.execute("SELECT value_json FROM settings WHERE key=?", (SETTINGS_KEY,)).fetchone()
    except sqlite3.Error:
        return list(DEFAULT_VOCAB)
    if not row:
        return list(DEFAULT_VOCAB)
    try:
        val = json.loads(row[0])
    except (ValueError, TypeError):
        return list(DEFAULT_VOCAB)
    out: list[str] = []
    seen: set[str] = set()
    for v in val if isinstance(val, list) else []:
        try:
            w = clean_entry(v)
        except ValueError:
            continue
        if w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out[:MAX_WORDS]


def _save(conn: sqlite3.Connection, words: list[str], change: str) -> None:
    from personal_assistant.data.db import audit, now

    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (SETTINGS_KEY, json.dumps(words, ensure_ascii=False), now()),
    )
    audit(conn, "user", SETTINGS_KEY, detail={"change": change, "count": len(words)})
    conn.commit()
    global _cached
    _cached = None


def add_word(conn: sqlite3.Connection, raw: str) -> bool:
    w = clean_entry(raw)
    words = load_vocab(conn)
    if w.lower() in {x.lower() for x in words}:
        return False
    if len(words) >= MAX_WORDS:
        raise ValueError(f"the list is full ({MAX_WORDS}): remove one first")
    _save(conn, [*words, w], "add")
    return True


def remove_word(conn: sqlite3.Connection, raw: str) -> bool:
    key = " ".join(str(raw or "").split()).lower()
    words = load_vocab(conn)
    kept = [w for w in words if w.lower() != key]
    if len(kept) == len(words):
        return False
    _save(conn, kept, "remove")
    return True


def reset(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM settings WHERE key=?", (SETTINGS_KEY,))
    from personal_assistant.data.db import audit

    audit(conn, "user", SETTINGS_KEY, detail={"change": "reset", "count": len(DEFAULT_VOCAB)})
    conn.commit()
    global _cached
    _cached = None


def turn_off(conn: sqlite3.Connection) -> None:
    _save(conn, [], "off")


_TTL_S = 5.0
_cached: tuple[float, str | None] | None = None


def stored_prompt() -> str | None:
    """The initial prompt for the running speech model (cached 5 s). No database yet: the default list."""
    global _cached
    if _cached is not None and time.monotonic() - _cached[0] < _TTL_S:
        return _cached[1]
    words: list[str] = list(DEFAULT_VOCAB)
    try:
        from personal_assistant import paths
        from personal_assistant.data.db import connect

        if paths.db_path().exists():
            conn = connect(paths.db_path())
            try:
                words = load_vocab(conn)
                if words:  # "off" means off: no automatic names either
                    from personal_assistant.voice.known_names import auto_terms

                    have = {w.lower() for w in words}
                    words += [t for t in auto_terms(conn) if t.lower() not in have]  # the user's own names
            finally:
                conn.close()
    except Exception:
        words = list(DEFAULT_VOCAB)
    names = prompt_for(words)
    val = f"{COMMAND_WORDS} {names}" if names else None  # "off" is no prompt at all
    _cached = (time.monotonic(), val)
    return val


# ---- CLI (registered under `pa speech` by voice/name_hints.register) ------------------------------------------------


def _cmd(args: Any) -> int:
    from personal_assistant.voice.name_hints import _conn

    conn = _conn()
    try:
        cmd = args.vocab_cmd
        if cmd in ("add", "remove"):
            text = " ".join(args.word)
            try:
                done = add_word(conn, text) if cmd == "add" else remove_word(conn, text)
            except ValueError as e:
                print(f"error: {e}")
                return 2
            print(
                ("added" if done else "already in the list")
                if cmd == "add"
                else ("removed" if done else "not in the list")
            )
            return 0
        if cmd == "reset":
            reset(conn)
            print("default list restored")
            return 0
        if cmd == "off":
            turn_off(conn)
            print("vocabulary prompt off")
            return 0
        if cmd == "auto":
            from personal_assistant.voice import known_names

            if args.state in ("on", "off"):
                known_names.set_enabled(conn, args.state == "on")
                global _cached
                _cached = None
            on = known_names.enabled(conn)
            n = len(known_names.auto_terms(conn))
            print(
                f"automatic names: {'on' if on else 'off'} ({n} from your own people, tasks, goals and pipeline; local only)"
            )
            return 0
        words = load_vocab(conn)
        print(f"Speech vocabulary ({len(words)} of {MAX_WORDS}; local only, never sent to the model):")
        print("  " + (", ".join(words) if words else "(off: no prompt is used)"))
        return 0
    finally:
        conn.close()


def register(speech_subparsers: Any) -> None:
    vp = speech_subparsers.add_parser(
        "vocab", help="words the speech model should expect (names; default list on)"
    )
    vs = vp.add_subparsers(dest="vocab_cmd", required=True)
    a = vs.add_parser("add", help="add a word or name")
    a.add_argument("word", nargs="+")
    r = vs.add_parser("remove", help="remove a word or name")
    r.add_argument("word", nargs="+")
    vs.add_parser("list", help="show the list")
    vs.add_parser("reset", help="bring back the default list")
    vs.add_parser("off", help="use no vocabulary prompt")
    au = vs.add_parser(
        "auto", help="names from your own people, tasks, goals and pipeline (local only; default off)"
    )
    au.add_argument("state", nargs="?", choices=("on", "off", "status"), default="status")
    vp.set_defaults(func=_cmd)
