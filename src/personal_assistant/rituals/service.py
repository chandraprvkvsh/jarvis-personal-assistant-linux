"""RitualsService: wires the ritual stores together and answers "what is due today".

Everything is local (the assistant DB) and nothing here calls a model. `due_today` is what the proactive digest calls:
it honours quiet hours, the user's daily prompt cap and an optional interruption-budget hook, redacts private wording
unless `speak_private` is on, and only marks a prompt as shown once it was delivered (`select_today` composes,
`commit_delivered` marks; review M1).
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from datetime import date, datetime, tzinfo
from functools import partial
from typing import Any

from pydantic import ValidationError

from personal_assistant.config import user_tz
from personal_assistant.data.db import audit
from personal_assistant.data.db import now as now_utc
from personal_assistant.proactive import guard as _guard
from personal_assistant.proactive import templates as _tpl
from personal_assistant.rituals.decisions import Decisions
from personal_assistant.rituals.evening import Evenings
from personal_assistant.rituals.models import (
    PRIVATE,
    SETTINGS_KEY,
    RitualError,
    RitualPrompt,
    RitualSettings,
)
from personal_assistant.rituals.recovery import Recovery
from personal_assistant.rituals.relationships import Relationships
from personal_assistant.rituals.week import SAFE, WeekReviews

SCREENED_LINE = "You have 1 item due today. It is in the console under Settings, Rituals today."
GENERIC = {
    "decision.review": "A decision you wrote down is due for a check-back.",
    "premortem.checkback": "A pre-mortem you wrote is due for a check-back.",
    "relationship.digest": "You have {n} reminder{s} for people you care about today.",
}


_GENERIC_RE = re.compile(r"\AYou have \d{1,3} reminders? for people you care about today\.\Z")
APPRECIATION_TEXT = "A moment to write one thing you appreciated this week. Only you write it."


def is_generic_text(text: str) -> bool:
    """True for the fixed, name-free wordings above: safe to deliver even when private speech is off."""
    return text in (
        GENERIC["decision.review"],
        GENERIC["premortem.checkback"],
        APPRECIATION_TEXT,
        _tpl.EVENING_PROMPT,
    ) or bool(_GENERIC_RE.match(text))


class SettingsView:
    """Owner-set switches, stored in `settings` under one key. Unknown or invalid values are refused, never guessed."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def get(self) -> RitualSettings:
        r = self.conn.execute("SELECT value_json FROM settings WHERE key=?", (SETTINGS_KEY,)).fetchone()
        try:
            return RitualSettings.model_validate(json.loads(r["value_json"])) if r else RitualSettings()
        except (ValueError, ValidationError):
            return RitualSettings()  # unreadable: the defaults, which keep every optional nudge off

    def update(self, patch: dict[str, Any]) -> RitualSettings:
        cur = self.get().model_dump()
        try:
            new = RitualSettings.model_validate({**cur, **patch})
        except ValidationError as e:
            fields = sorted({str(err["loc"][0]) if err["loc"] else "?" for err in e.errors()})
            raise RitualError("invalid setting: " + ", ".join(fields)) from None
        if new.recovery_enabled and (new.recovery_after_hour is None or new.recovery_max_days is None):
            raise RitualError(
                "set both recovery thresholds (recovery_after_hour and recovery_max_days) before turning it on"
            )
        self.conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            (SETTINGS_KEY, json.dumps(new.model_dump()), now_utc()),
        )
        audit(self.conn, "user", "rituals.settings", detail={"count": len(patch)})
        return new


def _minutes(hhmm: str) -> int:
    h, _, m = str(hhmm).partition(":")
    return int(h) * 60 + int(m or 0)


class RitualsService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        clock: Callable[[], datetime] | None = None,
        tz: tzinfo | None = None,
        budget_ok: Callable[[str], bool] | None = None,
    ) -> None:
        self.conn = conn
        self.tz: tzinfo = tz or user_tz()
        self._clock = clock or (lambda: datetime.now(self.tz))
        self.budget_ok = (
            budget_ok  # interruption budget of the announcer, when wired: kind -> may I notify now
        )
        self.settings = SettingsView(conn)
        self.week = WeekReviews(conn, self.now, self.today)
        self.decisions = Decisions(conn, self.now, self.today)
        self.evening = Evenings(conn, self.now, self.today)
        self.recovery = Recovery(conn, self.settings.get, self.today)
        self.rel = Relationships(conn, self.now, self.today)
        self.screen_hits: dict[
            str, _guard.Hit
        ] = {}  # prompt id -> why its text was replaced (ids, for the audit row)

    # ---- time
    def now(self) -> datetime:
        d = self._clock()
        return d.replace(tzinfo=self.tz) if d.tzinfo is None else d.astimezone(self.tz)

    def today(self) -> date:
        return self.now().date()

    def _quiet(self) -> tuple[str, str]:
        r = self.conn.execute("SELECT value_json FROM settings WHERE key='briefing'").fetchone()
        cfg: dict[str, Any] = {}
        if r:
            try:
                v = json.loads(r["value_json"])
                cfg = v if isinstance(v, dict) else {}
            except ValueError:
                pass
        return str(cfg.get("quiet_start", "22:00")), str(cfg.get("quiet_end", "07:00"))

    def in_quiet(self, now: datetime) -> bool:
        try:
            a, b = (_minutes(x) for x in self._quiet())
        except ValueError:
            a, b = 22 * 60, 7 * 60
        m = now.hour * 60 + now.minute
        return a <= m < b if a <= b else (m >= a or m < b)

    # ---- once-per-period markers
    def _sent(self, key: str) -> bool:
        return self.conn.execute("SELECT 1 FROM rit_sent WHERE key=?", (key,)).fetchone() is not None

    def _sent_day(self, key: str) -> str | None:
        r = self.conn.execute("SELECT day FROM rit_sent WHERE key=?", (key,)).fetchone()
        return str(r["day"]) if r else None

    def _mark(self, key: str, today: date) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO rit_sent(key,day,ts) VALUES(?,?,?)", (key, today.isoformat(), now_utc())
        )

    # ---- candidates: (prompt, commit-when-delivered)
    def _redact(self, s: RitualSettings, category: str, full: str, generic: str) -> str:
        return generic if category in PRIVATE and not s.speak_private else full

    def _standing(
        self, s: RitualSettings, today: date, *, safe_only: bool, local: datetime | None = None
    ) -> list[tuple[RitualPrompt, Callable[[], None]]]:
        out: list[tuple[RitualPrompt, Callable[[], None]]] = []
        day = today.isoformat()
        ekey = self.evening.due_prompt_key(local or self.now(), s.evening_enabled, s.evening_time)
        if ekey is not None and not self._sent(ekey):
            out.append((RitualPrompt("evening", _tpl.EVENING_PROMPT, 2, "general", ekey), partial(self._mark, ekey, today)))  # fmt: skip
        if s.weekly_review_enabled and today.weekday() >= s.review_weekday and not self.week.has_commitment():
            key = f"weekly_review:{day}"
            if not self._sent(key):
                out.append((RitualPrompt("weekly_review", "Your weekly review is ready: a short summary and three questions.", 2, "general", key), partial(self._mark, key, today)))  # fmt: skip
        cats = SAFE if safe_only else None
        out += self._decision_prompts(s, today, cats)
        return out

    def _decision_prompts(
        self, s: RitualSettings, today: date, cats: tuple[str, ...] | None
    ) -> list[tuple[RitualPrompt, Callable[[], None]]]:
        out: list[tuple[RitualPrompt, Callable[[], None]]] = []
        iso = today.isoformat()
        for kind, table, id_prefix, extra in (
            ("decision.review", "rit_decisions", "decision", "outcome IS NULL"),
            ("premortem.checkback", "rit_premortems", "premortem",
             "status='open' AND NOT EXISTS(SELECT 1 FROM rit_decisions d WHERE d.premortem_id=rit_premortems.id)"),
        ):  # fmt: skip
            sql = f"SELECT id, decision, check_back, category FROM {table} WHERE {extra} AND check_back<=?"
            args: list[Any] = [iso]
            if cats is not None:
                sql += f" AND category IN ({','.join('?' * len(cats))})"
                args += list(cats)
            for r in self.conn.execute(sql + " ORDER BY check_back, id", args).fetchall():
                pid = f"{id_prefix}:{r['id']}"
                first, late = f"{pid}:first", f"{pid}:late"
                first_day = self._sent_day(first)
                if first_day is None:
                    key = first
                elif not self._sent(late) and (today - date.fromisoformat(first_day)).days >= 7:
                    key = late
                else:
                    continue
                verb = "Check back on" if kind == "decision.review" else "Pre-mortem check-back for"
                full = f"{verb}: {r['decision']}"
                text = self._redact(s, r["category"], full, GENERIC[kind])
                out.append((RitualPrompt(kind, text, 3, r["category"], pid), partial(self._mark, key, today)))
        return out

    def _relationship_prompts(
        self, s: RitualSettings, today: date
    ) -> list[tuple[RitualPrompt, Callable[[], None]]]:
        out: list[tuple[RitualPrompt, Callable[[], None]]] = []
        ifs = self.rel.due_ifthens(today)
        dates = self.rel.due_dates(today, s.date_lead_days, self._sent)
        if ifs or dates:
            lines = []
            for d in dates:
                what = d["label"] or d["kind"]
                when = "today" if d["days"] == 0 else f"in {d['days']} day{'' if d['days'] == 1 else 's'}"
                lines.append(f"{d['name']}'s {what} is {when}")
            lines += [f"{i['action']} (when {i['cue']})" for i in ifs]
            n = len(lines)
            full = "For the people you care about: " + "; ".join(lines) + "."
            text = self._redact(
                s,
                "relationship",
                full[:400],
                GENERIC["relationship.digest"].format(n=n, s="" if n == 1 else "s"),
            )

            i_ids = [i["id"] for i in ifs]
            d_keys = [d["key"] for d in dates]

            def commit() -> None:
                self.rel.surface(i_ids, today)
                for k in d_keys:
                    self._mark(k, today)

            out.append(
                (
                    RitualPrompt(
                        "relationship.digest", text, 2, "relationship", f"rel:digest:{today.isoformat()}"
                    ),
                    commit,
                )
            )
        if (
            s.appreciation_enabled
            and today.weekday() >= s.appreciation_weekday
            and not self.rel.appreciated_this_week()
        ):
            key = f"appreciation:{today.isoformat()}"
            if not self._sent(key):
                out.append((RitualPrompt("relationship.appreciation", APPRECIATION_TEXT, 1, "relationship", key), partial(self._mark, key, today)))  # fmt: skip
        return out

    def _recovery_prompt(
        self, s: RitualSettings, today: date
    ) -> list[tuple[RitualPrompt, Callable[[], None]]]:
        st = self.recovery.state()
        if not st["due"] or s.recovery_after_hour is None:
            return []
        key = f"recovery:{st['streak_start']}"
        if self._sent(key):
            return []
        text = self.recovery.text(st["streak"], s.recovery_after_hour)
        return [(RitualPrompt("recovery.gap", text, 1, "health", key), partial(self._mark, key, today))]

    # ---- the one function the proactive digest calls
    def due_today(
        self, now: datetime | None = None, *, respect_quiet: bool = True, mark: bool = True
    ) -> list[RitualPrompt]:
        """What is due today. `mark=True`: obeys the daily cap and the budget hook, and records what it returned so
        nothing repeats (for a caller that delivers right away). `mark=False` (the user's own screen): a plain listing
        with no side effects. The digest uses `select_today` + `commit_delivered` instead."""
        chosen = self._choose(now, respect_quiet=respect_quiet, cap=mark)
        if mark:
            self._commit([p.id for p in chosen], now)
        return chosen

    def select_today(self, now: datetime | None = None) -> list[RitualPrompt]:
        """What a delivery would carry (quiet hours, daily cap and budget applied) WITHOUT marking anything: the caller
        calls `commit_delivered(ids)` once the user actually got it."""
        return self._choose(now, respect_quiet=True, cap=True)

    def commit_delivered(self, ids: list[str] | tuple[str, ...], now: datetime | None = None) -> int:
        """Mark the prompts with these ids as shown (they were delivered). Idempotent; returns how many were marked."""
        return self._commit(list(ids), now)

    def _local(self, now: datetime | None) -> datetime:
        return (
            self.now()
            if now is None
            else (now.replace(tzinfo=self.tz) if now.tzinfo is None else now.astimezone(self.tz))
        )

    def _commit(self, ids: list[str], now: datetime | None) -> int:
        if not ids:
            return 0
        today = self._local(now).date()
        s = self.settings.get()
        n = 0
        for p, commit in self._candidates(s, today, self._local(now)):
            if p.id in ids:
                commit()
                self._mark(f"out:{today.isoformat()}:{p.id}", today)
                n += 1
        return n

    def _candidates(
        self, s: RitualSettings, today: date, local: datetime | None = None
    ) -> list[tuple[RitualPrompt, Callable[[], None]]]:
        cands = (
            self._standing(s, today, safe_only=False, local=local)
            + self._relationship_prompts(s, today)
            + self._recovery_prompt(s, today)
        )
        cands.sort(key=lambda c: (-c[0].priority, c[0].kind, c[0].id))
        return [(self._screen(p), commit) for p, commit in cands]

    def _screen(self, p: RitualPrompt) -> RitualPrompt:
        """A prompt built from the user's own words (a decision, a person's note ...) is shown or spoken only
        after the chat crisis detector and the display-form lint. Crisis: the text becomes the fixed crisis card. Lint:
        a generic line. Never the text; the reason is kept by id for the caller's ids-only audit row."""
        hit = _guard.screen([p.text])
        if hit is None:
            self.screen_hits.pop(p.id, None)
            return p
        self.screen_hits[p.id] = hit
        text = _guard.card_text() if hit.kind == "crisis" else SCREENED_LINE
        return RitualPrompt(p.kind, text, p.priority, p.category, p.id)

    def record_screened(self, prompts: list[RitualPrompt]) -> None:
        """The audit row for each listed prompt whose text was replaced (surface digest, ids only)."""
        for p in prompts:
            hit = self.screen_hits.get(p.id)
            if hit is not None:
                _guard.record(self.conn, hit)

    def _choose(self, now: datetime | None, *, respect_quiet: bool, cap: bool) -> list[RitualPrompt]:
        local = (
            self.now()
            if now is None
            else (now.replace(tzinfo=self.tz) if now.tzinfo is None else now.astimezone(self.tz))
        )
        today = local.date()
        if respect_quiet and self.in_quiet(local):
            return []
        s = self.settings.get()
        cands = self._candidates(s, today, local)
        if not cap:
            return [p for p, _ in cands]
        used = int(
            self.conn.execute(
                "SELECT COUNT(*) FROM rit_sent WHERE key LIKE 'out:%' AND day=?", (today.isoformat(),)
            ).fetchone()[0]
        )
        room = max(s.daily_prompt_cap - used, 0)
        chosen: list[RitualPrompt] = []
        for p, _commit in cands:
            if len(chosen) >= room:
                break
            if self.budget_ok is not None and not self.budget_ok(p.kind):
                continue
            chosen.append(p)
        return chosen

    def due_model_visible(self, now: datetime | None = None) -> list[RitualPrompt]:
        """The only due-list a model tool may show: general and startup items. It never reads a relationship table, the
        activity table or private rows, and it has no side effects."""
        local = self.now() if now is None else now.astimezone(self.tz)
        s = self.settings.get()
        return sorted(
            (
                p
                for p, _ in self._standing(s, local.date(), safe_only=True, local=local)
                if _guard.screen([p.text])
                is None  # the model never gets crisis wording, the card or a linted line
            ),
            key=lambda p: (-p.priority, p.kind, p.id),
        )
