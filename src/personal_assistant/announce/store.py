"""Announcement rows (the state machine) and the announcer's small runtime state, both in the assistant database."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from personal_assistant.announce import budget
from personal_assistant.announce.models import (
    PENDING,
    QUEUED,
    SETTINGS_KEY,
    STATE_KEY,
    STATES,
    AnnounceSettings,
    Candidate,
)

DAY_S = 86400


@dataclass
class Row:
    key: str
    kind: str
    importance: int
    privacy: str
    state: str
    due_utc: int
    expires_utc: int | None
    deliveries: int
    last_delivered_utc: int | None
    channel: str | None
    reason: str | None
    first_seen_utc: int
    not_before_utc: int | None
    wait_since_utc: int | None
    payload: dict[str, Any]


def _row(r: sqlite3.Row) -> Row:
    return Row(
        r["key"], r["kind"], r["importance"], r["privacy"], r["state"], r["due_utc"], r["expires_utc"],
        r["deliveries"], r["last_delivered_utc"], r["channel"], r["reason"], r["first_seen_utc"],
        r["not_before_utc"], r["wait_since_utc"], json.loads(r["payload_json"] or "{}"),
    )  # fmt: skip


class AnnouncementStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def upsert(self, c: Candidate, now: float) -> bool:
        """Insert as pending when the dedupe key is new. Returns True if the key was new."""
        payload = dict(c.payload)
        payload["_line"], payload["_generic"], payload["_names"] = c.line, c.generic_line, c.names
        payload["_detail"], payload["_suggestion"] = c.detail, c.suggestion
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO announcements(key,kind,importance,privacy,state,due_utc,expires_utc,first_seen_utc,payload_json) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (c.key, c.kind, c.importance, c.privacy, PENDING, int(c.due_utc),
             None if c.expires_utc is None else int(c.expires_utc), int(now), json.dumps(payload)),
        )  # fmt: skip
        return cur.rowcount == 1

    def get(self, key: str) -> Row | None:
        r = self.conn.execute("SELECT * FROM announcements WHERE key=?", (key,)).fetchone()
        return _row(r) if r else None

    def by_state(self, state: str, limit: int = 200) -> list[Row]:
        return [
            _row(r)
            for r in self.conn.execute(
                "SELECT * FROM announcements WHERE state=? ORDER BY due_utc LIMIT ?", (state, limit)
            )
        ]

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(STATES, 0)
        for r in self.conn.execute("SELECT state, COUNT(*) n FROM announcements GROUP BY state"):
            out[r["state"]] = r["n"]
        return out

    def transition(self, key: str, state: str, *, reason: str | None = None, **cols: Any) -> None:
        if state not in STATES:
            raise ValueError(f"unknown state {state}")
        sets = ["state=?", "reason=COALESCE(?,reason)"]
        vals: list[Any] = [state, reason]
        for k, v in cols.items():
            sets.append(f"{k}=?")
            vals.append(v)
        self.conn.execute(f"UPDATE announcements SET {', '.join(sets)} WHERE key=?", (*vals, key))  # noqa: S608

    def delivered(self, key: str, state: str, channel: str, now: float, reason: str | None = None) -> None:
        self.conn.execute(
            "UPDATE announcements SET state=?, channel=?, deliveries=deliveries+1, last_delivered_utc=?, "
            "reason=COALESCE(?,reason) WHERE key=?",
            (state, channel, int(now), reason, key),
        )

    def set_payload(self, key: str, payload: dict[str, Any]) -> None:
        self.conn.execute("UPDATE announcements SET payload_json=? WHERE key=?", (json.dumps(payload), key))

    def set_wait_since(self, key: str, now: float) -> None:
        self.conn.execute(
            "UPDATE announcements SET wait_since_utc=COALESCE(wait_since_utc,?) WHERE key=?", (int(now), key)
        )

    def queued(self) -> list[Row]:
        return self.by_state(QUEUED)

    def keys_of_kind(self, kind: str, states: tuple[str, ...]) -> list[str]:
        q = ",".join("?" * len(states))
        return [
            r["key"]
            for r in self.conn.execute(
                f"SELECT key FROM announcements WHERE kind=? AND state IN({q})",  # noqa: S608
                (kind, *states),
            )
        ]

    def prune(self, now: float, keep_days: int = 14) -> None:
        self.conn.execute(
            "DELETE FROM announcements WHERE state NOT IN('pending','queued') AND first_seen_utc<?",
            (int(now - keep_days * DAY_S),),
        )


def _get_json(conn: sqlite3.Connection, key: str) -> dict[str, Any]:
    r = conn.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
    if not r:
        return {}
    try:
        v = json.loads(r["value_json"])
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}


def _put_json(conn: sqlite3.Connection, key: str, value: dict[str, Any], now: int) -> None:
    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (key, json.dumps(value), now),
    )


def load_settings(conn: sqlite3.Connection) -> AnnounceSettings:
    raw = _get_json(conn, SETTINGS_KEY)
    try:
        s = AnnounceSettings.model_validate(raw)
    except ValueError:
        return AnnounceSettings()
    # new kinds added later keep their defaults
    for k, v in AnnounceSettings().kinds.items():
        s.kinds.setdefault(k, v)
    return s


def save_settings(conn: sqlite3.Connection, s: AnnounceSettings, now: int) -> None:
    _put_json(conn, SETTINGS_KEY, s.model_dump(mode="json"), now)


class RuntimeState:
    """Small mutable state: DND-by-voice, muted kinds, the spoken-utterance log and suggestion counters."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def _load(self) -> dict[str, Any]:
        d = _get_json(self.conn, STATE_KEY)
        d.setdefault("dnd_until", 0)
        d.setdefault("muted", {})
        d.setdefault("spoken_log", [])
        d.setdefault("spoken_src", {})
        d.setdefault("suggest_shown", [])
        d.setdefault("suggest_cooldown", {})
        d.setdefault("spoken_kind", {})
        d.setdefault("learn", {})
        return d

    def _save(self, d: dict[str, Any], now: float) -> None:
        _put_json(self.conn, STATE_KEY, d, int(now))

    def snapshot(self, now: float) -> dict[str, Any]:
        d = self._load()
        d["spoken_log"] = [t for t in d["spoken_log"] if now - t < DAY_S]
        d["suggest_shown"] = [t for t in d["suggest_shown"] if now - t < DAY_S]
        d["spoken_src"] = {
            k: [t for t in v if now - t < 3600]
            for k, v in d["spoken_src"].items()
            if any(now - t < 3600 for t in v)
        }
        d["spoken_kind"] = {
            k: [t for t in v if now - t < DAY_S]
            for k, v in d["spoken_kind"].items()
            if any(now - t < DAY_S for t in v)
        }
        d["muted"] = {k: v for k, v in d["muted"].items() if v > now}
        d["suggest_cooldown"] = {k: v for k, v in d["suggest_cooldown"].items() if v > now}
        return d

    def _mutate(self, now: float, fn: Any) -> None:
        d = self.snapshot(now)
        fn(d)
        self._save(d, now)

    def record_spoken(self, now: float, sources: tuple[str, ...] = (), kinds: tuple[str, ...] = ()) -> None:
        def add(d: dict[str, Any]) -> None:
            d["spoken_log"].append(now)
            for s in set(sources):
                d["spoken_src"].setdefault(s, []).append(now)
            for k in set(kinds):
                d["spoken_kind"].setdefault(k, []).append(now)

        self._mutate(now, add)

    def record_suggestion(self, now: float) -> None:
        self._mutate(now, lambda d: d["suggest_shown"].append(now))

    def cooldown_suggestion(self, rule: str, until: float, now: float) -> None:
        self._mutate(now, lambda d: d["suggest_cooldown"].__setitem__(rule, until))

    def mute_kind(self, kind: str, until: float, now: float) -> None:
        self._mutate(now, lambda d: d["muted"].__setitem__(kind, until))

    def set_dnd_until(self, until: float, now: float) -> None:
        self._mutate(now, lambda d: d.__setitem__("dnd_until", until))

    # ---- interrupt-budget learning (see announce/budget.py)
    def learn(self, kind: str, positive: bool, now: float, why: str) -> None:
        if not budget.learnable(kind):
            return
        self._mutate(
            now,
            lambda d: d["learn"].__setitem__(kind, budget.apply(d["learn"].get(kind), positive, now, why)),
        )

    def learned(self, now: float) -> dict[str, Any]:
        out: dict[str, Any] = self.snapshot(now)["learn"]
        return out

    def reset_learned(self, now: float, kind: str | None = None) -> None:
        def clear(d: dict[str, Any]) -> None:
            if kind is None:
                d["learn"] = {}
            else:
                d["learn"].pop(kind, None)

        self._mutate(now, clear)
