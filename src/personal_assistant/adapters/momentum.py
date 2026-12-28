"""momentum adapter (port 8765, user_version 2): read-only DB reads, writes through its own web forms."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date, datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

import httpx

from personal_assistant.adapters import momentum_records
from personal_assistant.adapters.base import SourceCfg, SourceUnavailable, unclear_5xx
from personal_assistant.adapters.sqlite_ro import SourceDb, Unavailable, open_ro
from personal_assistant.adapters.web_form import WebFormClient, WriteError
from personal_assistant.config import user_tz

ALLOWED = {
    "tasks": frozenset(
        {
            "id",
            "title",
            "next_action",
            "due_date",
            "due_time",
            "priority",
            "estimate_min",
            "status",
            "created_utc",
            "completed_utc",
        }
    ),
    "captures": frozenset({"id", "raw_text", "status", "error", "created_utc"}),
    "goals": frozenset({"id", "statement", "target_date", "status"}),
    "time_blocks": frozenset(
        {"id", "title", "start_utc", "end_utc", "start_local", "end_local", "status", "kind"}
    ),
    "context_sections": frozenset({"section", "body", "updated_utc"}),
    "reminders": frozenset(
        {"id", "title", "fire_local", "tz", "time_mode", "recurrence_id", "active", "created_utc"}
    ),
    "reminder_instances": frozenset(
        {"id", "reminder_id", "due_utc", "status", "snooze_count", "delivered_utc"}
    ),
    # when a repeating reminder starts (no titles or free text live in this table)
    "recurrences": frozenset({"id", "rrule", "dtstart_local", "tz", "time_mode"}),
    "projects": frozenset({"id", "title", "status"}),
    "proposals": frozenset({"id", "batch_id", "kind", "payload_json", "status", "created_utc"}),
    "notifications": frozenset({"id", "kind", "title", "read_utc"}),
    "settings": frozenset({"key", "value_json"}),  # only the reminder daemon's heartbeat is read
}
HEARTBEAT_KEY = "daemon_heartbeat_utc"  # written by `momentum daemon` on every tick (momentum.daemon.tick)
EXPECTED_VERSION = 2
# D2: a Planner with no model saves a capture but cannot structure it (200 + X-Capture-Outcome: saved-unparsed)
UNPARSED_NO_MODEL = "Saved to Planner without parsing, because Planner has no model configured."
UNPARSED_MODEL_ERROR = "Saved to Planner without parsing, because Planner's model did not answer."
UNPARSED_GENERIC = "Saved to Planner without parsing; open the Planner's Capture page to structure it."


def _not_accepted(status: int, what: str) -> SourceUnavailable:
    """A 5xx is the Planner failing (it may have saved first), anything else is the Planner refusing this input."""
    return SourceUnavailable(
        f"momentum answered {status}{unclear_5xx(status)}"
        if status >= 500
        else f"momentum did not accept {what}"
    )


_WEEKDAYS = dict(
    MO="Monday", TU="Tuesday", WE="Wednesday", TH="Thursday", FR="Friday", SA="Saturday", SU="Sunday"
)


def cadence(rrule: Any, start: Any) -> str:
    """A repeat rule in words: "every day at 21:00", "every Monday at 09:00"."""
    parts = dict(x.split("=", 1) for x in str(rrule or "").upper().split(";") if "=" in x)
    clock = str(start or "")[11:16]
    at = f" at {clock}" if clock else ""
    if parts.get("INTERVAL", "1") != "1":
        return "repeats on a schedule"
    codes = [c for c in _WEEKDAYS if c in parts.get("BYDAY", "").split(",")]
    if parts.get("FREQ") == "DAILY" or len(codes) == 7:
        return f"every day{at}"
    if parts.get("FREQ") == "WEEKLY":
        try:
            days = [_WEEKDAYS[c] for c in codes] or [date.fromisoformat(str(start)[:10]).strftime("%A")]
        except ValueError:
            return "every week"
        return f"every {' and '.join(days)}{at}"
    return f"every month{at}" if parts.get("FREQ") == "MONTHLY" else "repeats on a schedule"


class MomentumAdapter:
    def __init__(
        self,
        cfg: SourceCfg | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        tz: str | None = None,
    ) -> None:
        self.cfg = cfg or SourceCfg.default("momentum")
        self.transport = transport
        self.tz = ZoneInfo(tz) if tz else user_tz()

    def _db(self) -> SourceDb:
        try:
            return SourceDb(open_ro(self.cfg.db), ALLOWED)
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None

    def schema_version(self) -> int:
        db = self._db()
        try:
            return db.user_version
        finally:
            db.close()

    async def _rows(
        self, table: str, cols: set[str], sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        """SQLite reads run on a worker thread (each opens and closes its own connection), never on the event loop."""
        return await asyncio.to_thread(self._rows_sync, table, cols, sql, params)

    def _rows_sync(
        self, table: str, cols: set[str], sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        db = self._db()
        try:
            db.require(table, cols)
            return [dict(r) for r in db.rows(sql, params)]
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()

    async def tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        return await self._rows(
            "tasks",
            {"id", "title", "next_action", "due_date", "due_time", "priority", "estimate_min", "status"},
            "SELECT id,title,next_action,due_date,due_time,priority,estimate_min,status FROM tasks WHERE status='active' "
            "ORDER BY due_date IS NULL, due_date, priority LIMIT ?",
            (limit,),
        )

    async def completed_between(self, start_utc: int, end_utc: int) -> list[dict[str, Any]]:
        """Tasks finished in [start, end): used for yesterday's wins in the briefing."""
        return await self._rows(
            "tasks",
            {"id", "title", "status", "completed_utc"},
            "SELECT id,title,completed_utc FROM tasks WHERE status='done' AND completed_utc>=? AND completed_utc<? "
            "ORDER BY completed_utc LIMIT 20",
            (start_utc, end_utc),
        )

    async def stale_tasks(self, older_than_days: int = 14, limit: int = 20) -> list[dict[str, Any]]:
        """Active tasks created long ago and still open (the weekly review's 'stuck' list)."""
        cutoff = int(time.time()) - older_than_days * 86400
        return await self._rows(
            "tasks",
            {"id", "title", "status", "created_utc"},
            "SELECT id,title,due_date,created_utc FROM tasks WHERE status='active' AND created_utc<? "
            "ORDER BY created_utc LIMIT ?",
            (cutoff, limit),
        )

    async def find_records(self, question: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """Everything else the Planner holds that `question` is about, as {id, text, section}
        (adapters/momentum_records.py). Read-only."""
        return await asyncio.to_thread(self._records_sync, question, limit)

    def _records_sync(self, question: str, limit: int) -> list[dict[str, Any]]:
        try:
            db = SourceDb(open_ro(self.cfg.db), momentum_records.ALLOWED)
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        try:
            rows = momentum_records.read_all(db)
            found = momentum_records.find(rows, question, limit)
            have = {f"recent:{r['id']}" for r in found}
            return found + [r for r in momentum_records.recent_reviews(rows) if r["id"] not in have]
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()

    async def records(self, what: str) -> list[dict[str, Any]]:
        """Overdue or finished tasks, projects, habits, or the user's notes about themselves (agent/momentum_reads.py)."""
        now = datetime.now(self.tz)
        if what == "overdue":
            return await self._rows(
                "tasks",
                {"id", "title", "due_date", "priority", "status"},
                "SELECT id,title,due_date,priority FROM tasks WHERE status='active' AND due_date IS NOT NULL AND due_date<? "
                "ORDER BY due_date, priority LIMIT 50",
                (now.date().isoformat(),),
            )
        if what == "done":
            rows = await self._rows(
                "tasks",
                {"id", "title", "status", "completed_utc"},
                "SELECT id,title,completed_utc FROM tasks WHERE status='done' AND completed_utc>=? "
                "ORDER BY completed_utc DESC LIMIT 50",
                (int((now - timedelta(days=31)).timestamp()),),
            )
            return [
                {
                    "id": r["id"],
                    "title": r["title"],
                    "completed_on": self._local(int(r["completed_utc"]))[:10],
                }
                for r in rows
            ]
        if what == "projects":
            return await self._rows(
                "projects", {"id", "title", "status"},
                "SELECT id,title FROM projects WHERE status='active' ORDER BY id LIMIT 30",
            )  # fmt: skip
        if what == "habits":
            monday = (now.date() - timedelta(days=now.weekday())).isoformat()
            await self._rows(
                "recurrences", {"id", "rrule", "dtstart_local"}, "SELECT id FROM recurrences LIMIT 1"
            )
            rows = await self._rows(
                "reminders",
                {"id", "title", "active", "recurrence_id"},
                "SELECT r.id AS id, r.title AS title, c.rrule AS rrule, c.dtstart_local AS dtstart_local, "
                "(SELECT count(*) FROM reminder_instances i WHERE i.reminder_id=r.id AND i.status='acknowledged' "
                "AND i.due_utc>=?) AS done_this_week "
                "FROM reminders r JOIN recurrences c ON c.id=r.recurrence_id WHERE r.active=1 ORDER BY r.id LIMIT 30",
                (int(datetime.fromisoformat(monday).replace(tzinfo=self.tz).timestamp()),),
            )
            return [
                {"id": r["id"], "title": r["title"], "cadence": cadence(r["rrule"], r["dtstart_local"]),
                 "done_this_week": r["done_this_week"]} for r in rows
            ]  # fmt: skip
        if what == "about":
            rows = await self._rows(
                "context_sections",
                {"section", "body"},
                "SELECT section,body FROM context_sections ORDER BY id LIMIT 20",
            )
            return [r for r in rows if str(r.get("body") or "").strip()]
        raise ValueError(what)

    async def goals(self) -> list[dict[str, Any]]:
        return await self._rows(
            "goals",
            {"id", "statement", "target_date", "status"},
            "SELECT id,statement,target_date,status FROM goals WHERE status='active' ORDER BY id LIMIT 200",
        )

    async def time_blocks_today(self) -> list[dict[str, Any]]:
        start = datetime.now(self.tz).replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        return await self._rows(
            "time_blocks",
            {"id", "title", "start_utc", "end_utc", "start_local", "end_local", "status", "kind"},
            "SELECT id,title,start_local,end_local,status,kind FROM time_blocks WHERE start_utc>=? AND start_utc<? "
            "AND status IN('committed','done') ORDER BY start_utc LIMIT 30",
            (int(start.timestamp()), int(end.timestamp())),
        )

    async def reminders(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Reminders that fire from the start of today through the end of tomorrow (user's time zone), soonest first.

        the Planner's reminder service (`momentum daemon`) turns a reminder into a `reminder_instances` row;
        a reminder added through the direct route, with no service running (a console-started Planner runs none), has no
        instance yet. Both are listed: instances as before (`id` = instance id), active one-off reminders without an
        instance with `id` None, `reminder_id`, and status "scheduled" (or "not_delivered" once its time has passed).
        Every row has `due_utc` and `due_local` ("YYYY-MM-DD HH:MM" in the user's zone)."""
        return await asyncio.to_thread(self._reminders_sync, now)

    async def all_reminders(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """The same rows, up to a year ahead: a reminder named by its title is found whatever its day (cancel, move)."""
        rows = await asyncio.to_thread(self._reminders_sync, now, 366, 500)
        first: dict[
            Any, dict[str, Any]
        ] = {}  # a repeating one has many occurrences: the next one stands for it
        for r in rows:
            first.setdefault(r["reminder_id"], r)
        return list(first.values())

    def _local(self, ts: int) -> str:
        return datetime.fromtimestamp(ts, self.tz).strftime("%Y-%m-%d %H:%M")

    def _fire_utc(self, fire_local: Any, tz: Any, mode: Any) -> int | None:
        try:
            naive = datetime.fromisoformat(str(fire_local).replace(" ", "T"))
        except ValueError:
            return None
        if naive.tzinfo is not None:
            return int(naive.timestamp())
        zone = self.tz
        if str(mode or "floating") != "floating" and tz:
            try:
                zone = ZoneInfo(str(tz))
            except (KeyError, ValueError):
                zone = self.tz
        return int(naive.replace(tzinfo=zone).timestamp())

    def _reminders_sync(
        self, now: datetime | None = None, days: int = 2, most: int = 60
    ) -> list[dict[str, Any]]:
        at = (now or datetime.now(self.tz)).astimezone(self.tz)
        start = int(at.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
        end = int((at.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=days)).timestamp())
        now_s = int(at.timestamp())
        db = self._db()
        try:
            db.require("reminders", {"id", "title", "fire_local", "active", "recurrence_id"})
            db.require("reminder_instances", {"id", "reminder_id", "due_utc", "status", "snooze_count"})
            out: list[dict[str, Any]] = []
            for r in db.rows(
                "SELECT i.id AS id, i.reminder_id AS reminder_id, r.title AS title, i.due_utc AS due_utc, "
                "i.status AS status, i.snooze_count AS snooze_count, r.recurrence_id AS recurrence_id "
                "FROM reminder_instances i JOIN reminders r ON r.id=i.reminder_id "
                "WHERE i.status IN('pending','claimed','snoozed','delivered') AND i.due_utc>=? AND i.due_utc<? "
                "ORDER BY i.due_utc LIMIT ?",
                (start, end, most),
            ):
                row = dict(r)
                row["repeats"] = row.pop("recurrence_id", None) is not None  # a cancel must know
                row["due_local"] = self._local(int(row["due_utc"]))
                out.append(row)
            db.require("reminders", {"tz", "time_mode"})
            for r in db.rows(
                "SELECT r.id AS id, r.title AS title, r.fire_local AS fire_local, r.tz AS tz, r.time_mode AS time_mode "
                "FROM reminders r "
                "WHERE r.active=1 AND r.recurrence_id IS NULL AND r.fire_local IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM reminder_instances i WHERE i.reminder_id=r.id) ORDER BY r.id LIMIT 500"
            ):
                due = self._fire_utc(r["fire_local"], r["tz"], r["time_mode"])
                if due is None or not start <= due < end:
                    continue
                out.append({
                    "id": None, "reminder_id": r["id"], "title": r["title"], "due_utc": due,
                    "due_local": self._local(due), "status": "scheduled" if due > now_s else "not_delivered",
                })  # fmt: skip
            # a repeating reminder the service has not picked up yet (no occurrence at all) is listed at its
            # first time, the recurrence's start; once it has an occurrence the instances above speak for it
            for r in self._new_repeating(db):
                due = self._fire_utc(r["dtstart_local"], r["tz"], r["time_mode"])
                if due is None or not start <= due < end:
                    continue
                out.append({
                    "id": None, "reminder_id": r["id"], "title": r["title"], "due_utc": due,
                    "due_local": self._local(due), "status": "scheduled" if due > now_s else "not_delivered",
                })  # fmt: skip
            out.sort(key=lambda x: (int(x["due_utc"]), str(x["title"])))
            return out[:most]
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()

    @staticmethod
    def _new_repeating(db: Any) -> list[Any]:
        try:
            db.require("recurrences", {"id", "dtstart_local", "tz", "time_mode"})
        except Unavailable:
            return []  # a Planner without that table: nothing more to list
        return list(
            db.rows(
                "SELECT r.id AS id, r.title AS title, c.dtstart_local AS dtstart_local, c.tz AS tz, "
                "c.time_mode AS time_mode FROM reminders r JOIN recurrences c ON c.id=r.recurrence_id "
                "WHERE r.active=1 AND NOT EXISTS (SELECT 1 FROM reminder_instances i WHERE i.reminder_id=r.id) "
                "ORDER BY r.id LIMIT 500"
            )
        )

    async def due_since(self, since_utc: int, now: datetime | None = None) -> list[dict[str, Any]]:
        """Reminders that fell due in [since_utc, now] and are not handled yet, oldest first: instances that are
        pending, claimed or delivered, plus active one-off reminders with no instance (id None). The announcer's
        missed-while-off summary and the console's fired list read this; it reaches back past midnight."""
        return await asyncio.to_thread(self._due_since_sync, int(since_utc), now)

    def _due_since_sync(self, since_utc: int, now: datetime | None = None) -> list[dict[str, Any]]:
        now_s = int((now or datetime.now(self.tz)).timestamp())
        db = self._db()
        try:
            db.require(
                "reminders", {"id", "title", "fire_local", "active", "recurrence_id", "tz", "time_mode"}
            )
            db.require("reminder_instances", {"id", "reminder_id", "due_utc", "status", "snooze_count"})
            out: list[dict[str, Any]] = []
            for r in db.rows(
                "SELECT i.id AS id, i.reminder_id AS reminder_id, r.title AS title, i.due_utc AS due_utc, "
                "i.status AS status, i.snooze_count AS snooze_count "
                "FROM reminder_instances i JOIN reminders r ON r.id=i.reminder_id "
                "WHERE i.status IN('pending','claimed','delivered') AND i.due_utc>=? AND i.due_utc<=? "
                "ORDER BY i.due_utc, i.id LIMIT 200",
                (since_utc, now_s),
            ):
                out.append({**dict(r), "due_local": self._local(int(r["due_utc"]))})
            for r in db.rows(
                "SELECT r.id AS id, r.title AS title, r.fire_local AS fire_local, r.tz AS tz, r.time_mode AS time_mode "
                "FROM reminders r WHERE r.active=1 AND r.recurrence_id IS NULL AND r.fire_local IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM reminder_instances i WHERE i.reminder_id=r.id) ORDER BY r.id LIMIT 500"
            ):
                due = self._fire_utc(r["fire_local"], r["tz"], r["time_mode"])
                if due is None or not since_utc <= due <= now_s:
                    continue
                out.append({"id": None, "reminder_id": r["id"], "title": r["title"], "due_utc": due,
                            "due_local": self._local(due), "status": "not_delivered"})  # fmt: skip
            out.sort(key=lambda x: (int(x["due_utc"]), str(x["title"])))
            return out[:200]
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()

    async def came_due(self, since_utc: int, now: datetime | None = None) -> list[dict[str, Any]]:
        """Every reminder whose time fell in [since_utc, now], handled ones too (acknowledged, snoozed, missed),
        oldest first; never a cancelled one. Handled rows carry `delivered_utc`: None when it never fired (acknowledged
        before its time). `due_since` lists only the ones still open."""
        open_ = await self.due_since(since_utc, now)
        done = await asyncio.to_thread(self._handled_since_sync, int(since_utc), now)
        rows = [*open_, *done]
        rows.sort(key=lambda x: (int(x["due_utc"]), str(x["title"])))
        return rows[:200]

    def _handled_since_sync(self, since_utc: int, now: datetime | None) -> list[dict[str, Any]]:
        now_s = int((now or datetime.now(self.tz)).timestamp())
        db = self._db()
        try:
            db.require("reminder_instances", {"id", "reminder_id", "due_utc", "status", "delivered_utc"})
            return [
                {**dict(r), "due_local": self._local(int(r["due_utc"]))}
                for r in db.rows(
                    "SELECT i.id AS id, i.reminder_id AS reminder_id, r.title AS title, i.due_utc AS due_utc, "
                    "i.status AS status, i.delivered_utc AS delivered_utc "
                    "FROM reminder_instances i JOIN reminders r ON r.id=i.reminder_id "
                    "WHERE i.status IN('acknowledged','snoozed','missed') AND i.due_utc>=? AND i.due_utc<=? "
                    "ORDER BY i.due_utc, i.id LIMIT 200",
                    (since_utc, now_s),
                )
            ]
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()

    async def reminder_clock_age(self, now: datetime | None = None) -> float | None:
        """Seconds since the Planner's reminder daemon last ticked; None when it never ran or cannot be read."""
        return await asyncio.to_thread(self.reminder_clock_age_sync, now)

    def reminder_clock_age_sync(self, now: datetime | None = None) -> float | None:
        try:
            db = self._db()
        except SourceUnavailable:
            return None
        try:
            db.require("settings", {"key", "value_json"})
            rows = db.rows("SELECT value_json FROM settings WHERE key=?", (HEARTBEAT_KEY,))
            if not rows:
                return None
            beat = float(json.loads(rows[0]["value_json"]))
        except (Unavailable, ValueError, TypeError):
            return None
        finally:
            db.close()
        return (now or datetime.now(self.tz)).timestamp() - beat

    async def deadlines(
        self, days: int = 7, include_overdue: bool = True, limit: int = 30
    ) -> list[dict[str, Any]]:
        """Active tasks and goals with a due/target date up to `days` ahead (plus overdue), soonest first.
        Read-only SQL; no Momentum change needed. `days_left` is negative when overdue. When there are more than `limit`,
        overdue rows (the most recent ones) take at most half unless the rest leaves room, so a backlog never hides what
        is due next."""
        today = datetime.now(self.tz).date()
        horizon = (today + timedelta(days=days)).isoformat()
        task_cols = {"id", "title", "due_date", "due_time", "priority", "status"}
        goal_cols = {"id", "statement", "target_date", "status"}
        task_sql = "SELECT id,title,due_date,due_time,priority FROM tasks WHERE status='active' AND due_date IS NOT NULL "
        goal_sql = (
            "SELECT id,statement,target_date FROM goals WHERE status='active' AND target_date IS NOT NULL "
        )
        ahead = (today.isoformat(), horizon, limit)
        tasks = await self._rows(
            "tasks",
            task_cols,
            task_sql
            + "AND due_date>=? AND due_date<=? ORDER BY due_date, due_time IS NULL, due_time, priority LIMIT ?",
            ahead,
        )
        goals = await self._rows(
            "goals",
            goal_cols,
            goal_sql + "AND target_date>=? AND target_date<=? ORDER BY target_date LIMIT ?",
            ahead,
        )
        if include_overdue:
            late = (today.isoformat(), limit)
            tasks += await self._rows(
                "tasks", task_cols, task_sql + "AND due_date<? ORDER BY due_date DESC, priority LIMIT ?", late
            )
            goals += await self._rows(
                "goals", goal_cols, goal_sql + "AND target_date<? ORDER BY target_date DESC LIMIT ?", late
            )
        out: list[dict[str, Any]] = []
        for t in tasks:
            out.append({"kind": "task", "id": t["id"], "title": t["title"], "due_date": t["due_date"],
                        "due_time": t["due_time"], "priority": t["priority"]})  # fmt: skip
        for g in goals:
            out.append({"kind": "goal", "id": g["id"], "title": g["statement"], "due_date": g["target_date"],
                        "due_time": None, "priority": None})  # fmt: skip
        for r in out:
            try:
                r["days_left"] = (date.fromisoformat(str(r["due_date"])[:10]) - today).days
            except ValueError:
                r["days_left"] = None
            r["overdue"] = r["days_left"] is not None and r["days_left"] < 0
        out.sort(key=lambda r: (str(r["due_date"]), str(r["due_time"] or "99:99")))
        if len(out) <= limit:
            return out
        overdue = [r for r in out if str(r["due_date"]) < today.isoformat()]
        coming = out[len(overdue) :]
        room = max(limit // 2, limit - len(coming))
        kept = overdue[max(0, len(overdue) - room) :]
        return kept + coming[: limit - len(kept)]

    async def context_sections(self) -> list[dict[str, Any]]:
        """Momentum's standing context (identity, ambitions, constraints, ...), read-only."""
        return await self._rows(
            "context_sections",
            {"section", "body"},
            "SELECT section,body FROM context_sections ORDER BY id LIMIT 8",
        )

    async def proposals(self) -> list[dict[str, Any]]:
        return await self._rows(
            "proposals",
            {"id", "batch_id", "kind", "payload_json", "status", "created_utc"},
            "SELECT id,batch_id,kind,payload_json,created_utc FROM proposals WHERE status='proposed' ORDER BY created_utc LIMIT 30",
        )

    async def unread_notifications(self) -> int:
        rows = await self._rows(
            "notifications",
            {"id", "read_utc"},
            "SELECT COUNT(*) AS n FROM notifications WHERE read_utc IS NULL",
        )
        return int(rows[0]["n"])

    def _form(self) -> WebFormClient:
        return WebFormClient(self.cfg.url, "momentum_csrf", transport=self.transport)

    async def add_task(
        self,
        title: str,
        next_action: str | None = None,
        estimate_min: int | None = None,
        due_date: str | None = None,
        priority: int | None = None,
    ) -> dict[str, Any]:
        t0 = int(time.time()) - 2
        data = {
            "title": title,
            "next_action": next_action or "",
            "estimate_min": str(estimate_min or ""),
            "due_date": due_date or "",
        }
        if priority is not None:  # 1 high, 2 normal, 3 low; absent = the Planner's default
            data["priority"] = str(int(priority))
        try:
            status, raw_loc, hdr = await self._form().post_form_full("/capture/manual", data)
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status != 303 or (urlsplit(raw_loc).path or "/") != "/":
            raise _not_accepted(status, "the task")
        tid = hdr.get("x-task-id", "")
        if tid.isdigit():  # the Planner names the row it created
            return {"id": int(tid)}
        rows = await self._rows(
            "tasks",
            {"id", "title", "created_utc"},
            "SELECT id FROM tasks WHERE title=? AND created_utc>=? ORDER BY id DESC LIMIT 1",
            (title, t0),
        )
        if not rows:
            raise SourceUnavailable("momentum answered but the task was not found")
        return {"id": rows[0]["id"]}

    async def capture_note(self, text: str) -> dict[str, Any]:
        """Send free text to momentum's own capture form. Momentum parses it with its model and creates PROPOSALS the user
        reviews in momentum; nothing is applied. Confirmed by finding the capture row afterwards.

        Outcomes: 303 -> proposals (status from the row). 200 + X-Capture-Outcome saved-unparsed -> the text IS saved but
        not structured (no model in the Planner, or its model failed): returned as status "unstructured" with a plain
        `warning`, not as a failure. 200 + held -> the Planner showed its support page: status "held", nothing saved."""
        t0 = int(time.time()) - 2
        try:
            status, loc, hdr = await WebFormClient(
                self.cfg.url, "momentum_csrf", transport=self.transport, timeout=240.0
            ).post_form_full("/capture", {"text": text, "source": "text"})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        outcome = hdr.get("x-capture-outcome", "")
        if status == 200 and outcome == "held":
            return {"id": None, "status": "held"}
        if status == 200 and outcome == "saved-unparsed":
            rows = await self._capture_rows(text, t0)
            reason = hdr.get("x-capture-reason", "")
            return {
                "id": rows[0]["id"] if rows else None,
                "status": "unstructured",
                "warning": UNPARSED_NO_MODEL if reason == "no-model" else UNPARSED_MODEL_ERROR,
            }
        if (
            status == 200 and not outcome
        ):  # an older Planner without the outcome headers: trust the row it kept
            rows = await self._capture_rows(text, t0)
            if rows and rows[0]["status"] == "failed":
                return {"id": rows[0]["id"], "status": "unstructured", "warning": UNPARSED_GENERIC}
        if status != 303 or (urlsplit(loc).path or "/") not in {"/capture", "/"}:
            raise SourceUnavailable(f"momentum answered {status} to the capture{unclear_5xx(status)}")
        rows = await self._capture_rows(text, t0)
        if not rows:
            raise SourceUnavailable("momentum answered but the capture was not found")
        return {"id": rows[0]["id"], "status": rows[0]["status"]}

    async def _capture_rows(self, text: str, t0: int) -> list[dict[str, Any]]:
        return await self._rows(
            "captures",
            {"id", "raw_text", "created_utc"},
            "SELECT id,status FROM captures WHERE raw_text=? AND created_utc>=? ORDER BY id DESC LIMIT 1",
            (text, t0),
        )

    async def mark_done(self, task_id: int, actual_min: int | None = None) -> dict[str, Any]:
        try:
            await self._form().post_form(f"/tasks/{int(task_id)}/done", {"actual_min": str(actual_min or "")})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        rows = await self._rows("tasks", {"id", "status"}, "SELECT status FROM tasks WHERE id=?", (task_id,))
        if not rows or rows[0]["status"] != "done":
            raise SourceUnavailable("momentum did not mark the task done")
        return {"id": task_id}

    async def snooze(self, instance_id: int, option: str) -> dict[str, Any]:
        """Momentum's snooze puts the instance back to status 'pending' with a later due time and snooze_count + 1, so
        the proof of success is the counter (or a 'snoozed' status), never the status alone."""
        sql = "SELECT status,snooze_count FROM reminder_instances WHERE id=?"
        cols = {"id", "status", "snooze_count"}
        before = await self._rows("reminder_instances", cols, sql, (instance_id,))
        try:
            await self._form().post_form(f"/instances/{int(instance_id)}/snooze", {"option": option})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        rows = await self._rows("reminder_instances", cols, sql, (instance_id,))
        moved = bool(rows) and (
            rows[0]["status"] == "snoozed"
            or (bool(before) and rows[0]["snooze_count"] > before[0]["snooze_count"])
        )
        if not moved:
            raise SourceUnavailable("momentum did not snooze the reminder")
        return {"id": instance_id}

    async def pick_up(self, reminder_id: int) -> dict[str, Any]:
        """The open occurrence of a reminder the Planner's reminder clock has not picked up (listed with `id`
        None). The Planner creates it exactly as its clock would (`/reminders/{id}/pickup`, idempotent), so a reminder
        the assistant fired itself can be snoozed or marked done. Confirmed in the read-only database."""
        try:
            status, _loc, hdr = await self._form().post_form_full(f"/reminders/{int(reminder_id)}/pickup", {})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status in {404, 405}:
            raise SourceUnavailable(
                "this Planner cannot do that until its reminder clock has picked the reminder up; start the reminder "
                "clock (pa console up reminders) or change its time in the Planner"
            )
        if status >= 500:
            raise _not_accepted(status, "that")
        iid = hdr.get("x-reminder-instance-id", "")
        if status != 303 or not iid.isdigit():
            raise SourceUnavailable("momentum has no open reminder like that")
        rows = await self._rows(
            "reminder_instances",
            {"id", "reminder_id"},
            "SELECT id FROM reminder_instances WHERE id=? AND reminder_id=?",
            (int(iid), int(reminder_id)),
        )
        if not rows:
            raise SourceUnavailable("momentum answered but the reminder was not picked up")
        return {"reminder_id": int(reminder_id), "instance_id": int(iid)}

    async def _own_reminder(self, reminder_id: int, title: str) -> None:
        """The approval card names a title: the id must still belong to it."""
        rows = await self._rows(
            "reminders",
            {"id", "title", "active"},
            "SELECT title,active FROM reminders WHERE id=?",
            (reminder_id,),
        )
        if not rows or rows[0]["title"] != title or not rows[0]["active"]:
            raise SourceUnavailable("momentum has no active reminder like that")

    async def stop_reminder(self, reminder_id: int, title: str) -> dict[str, Any]:
        """Switch a reminder off through the Planner's `/reminders/{id}/stop`. Confirmed in the read-only database."""
        await self._own_reminder(int(reminder_id), title)
        try:
            status, _loc, hdr = await self._form().post_form_full(f"/reminders/{int(reminder_id)}/stop", {})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status in {404, 405}:
            raise SourceUnavailable("this Planner is too old to stop a reminder from here")
        rows = await self._rows(
            "reminders", {"id", "active"}, "SELECT active FROM reminders WHERE id=?", (int(reminder_id),)
        )
        if status != 303 or not hdr.get("x-reminder-stopped") or not rows or rows[0]["active"]:
            raise SourceUnavailable("momentum did not stop the reminder")
        return {"reminder_id": int(reminder_id)}

    async def move_reminder(self, reminder_id: int, title: str, when_local: str) -> dict[str, Any]:
        """A new time for a one-off through `/reminders/{id}/move`. Confirmed in the read-only database."""
        await self._own_reminder(int(reminder_id), title)
        when = when_local.replace(" ", "T")
        try:
            status, _loc, hdr = await self._form().post_form_full(
                f"/reminders/{int(reminder_id)}/move", {"when": when}
            )
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status in {404, 405}:
            raise SourceUnavailable("this Planner is too old to move a reminder from here")
        rows = await self._rows(
            "reminders",
            {"id", "fire_local"},
            "SELECT fire_local FROM reminders WHERE id=?",
            (int(reminder_id),),
        )
        if status != 303 or not hdr.get("x-reminder-moved") or not rows or rows[0]["fire_local"] != when:
            raise SourceUnavailable("momentum did not move the reminder")
        return {"reminder_id": int(reminder_id), "fire_local": when}

    async def _task_statuses(self, ids: list[int]) -> dict[int, tuple[str, str]]:
        marks = ",".join("?" for _ in ids)
        rows = await self._rows(
            "tasks",
            {"id", "title", "status"},
            f"SELECT id,title,status FROM tasks WHERE id IN ({marks})",  # noqa: S608 - only placeholders are added
            tuple(ids),
        )
        return {int(r["id"]): (str(r["title"]), str(r["status"])) for r in rows}

    async def drop_tasks(self, tasks: list[tuple[int, str]]) -> dict[str, Any]:
        """Delete open tasks through the Planner's `/tasks/drop`: all or none, and `restore_tasks` puts them back. The
        approval names titles, so every id must still carry its title. Confirmed in the read-only database."""
        ids = [int(i) for i, _ in tasks]
        now_ = await self._task_statuses(ids)
        if any(now_.get(int(i)) != (title, "active") for i, title in tasks):
            raise SourceUnavailable("the task list changed since you approved this; ask again")
        try:
            status, _loc, hdr = await self._form().post_form_full(
                "/tasks/drop", {"ids": ",".join(map(str, ids))}
            )
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status in {404, 405}:
            raise SourceUnavailable("this Planner is too old to delete tasks from here")
        after = await self._task_statuses(ids)
        if status != 303 or not hdr.get("x-task-dropped") or any(after[i][1] != "dropped" for i in ids):
            raise SourceUnavailable("momentum did not delete the tasks")
        return {"task_ids": ids}

    async def restore_tasks(self, ids: list[int]) -> dict[str, Any]:
        """Undo of `drop_tasks`: how many are open again, and how many are not."""
        ids = [int(i) for i in ids]
        try:
            await self._form().post_form_full("/tasks/restore", {"ids": ",".join(map(str, ids))})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        back = sum(s == "active" for _t, s in (await self._task_statuses(ids)).values())
        return {"restored": back, "left": len(ids) - back}

    async def proposal_decide(self, proposal_id: int, accept: bool) -> dict[str, Any]:
        """Approvals page click only (not a tool)."""
        verb = "accept" if accept else "reject"
        try:
            await self._form().post_form(f"/proposals/{int(proposal_id)}/{verb}", {})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        rows = await self._rows(
            "proposals", {"id", "status"}, "SELECT status FROM proposals WHERE id=?", (proposal_id,)
        )
        if not rows or rows[0]["status"] == "proposed":
            raise SourceUnavailable("momentum did not record the decision")
        return {"id": proposal_id, "status": rows[0]["status"]}

    async def ack(self, instance_id: int) -> dict[str, Any]:
        """Acknowledge a reminder instance (Momentum's own /instances/{id}/ack). Idempotent: an already-acknowledged
        instance is reported as such without another POST."""
        sel = "SELECT status FROM reminder_instances WHERE id=?"
        cols = {"id", "status"}
        rows = await self._rows("reminder_instances", cols, sel, (instance_id,))
        if not rows:
            raise SourceUnavailable("momentum has no such reminder")
        if rows[0]["status"] == "acknowledged":
            return {"id": instance_id, "already": True}
        try:
            await self._form().post_form(f"/instances/{int(instance_id)}/ack", {})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        rows = await self._rows("reminder_instances", cols, sel, (instance_id,))
        if not rows or rows[0]["status"] != "acknowledged":
            raise SourceUnavailable("momentum did not acknowledge the reminder")
        return {"id": instance_id, "already": False}

    async def reschedule(self, task_id: int, when: str = "next_slot") -> dict[str, Any]:
        """Ask Momentum to PROPOSE a new slot (`/tasks/{id}/reschedule`). Nothing moves until the user accepts the
        proposal in Momentum; the result says how many proposals were created."""
        data = {"when": "tomorrow"} if when == "tomorrow" else {}
        try:
            status, loc = await self._form().post_form_ex(f"/tasks/{int(task_id)}/reschedule", data)
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status != 303:
            raise SourceUnavailable(
                f"momentum answered {status} to the reschedule request{unclear_5xx(status)}"
            )
        parts = urlsplit(loc)
        batch = (parse_qs(parts.query).get("batch") or [""])[0]
        if parts.path != "/capture" or not batch:
            return {"task_id": task_id, "proposals": 0}  # no slot found, or the task could not be rescheduled
        rows = await self._rows(
            "proposals",
            {"id", "batch_id", "status"},
            "SELECT COUNT(*) AS n FROM proposals WHERE batch_id=? AND status='proposed'",
            (batch,),
        )
        return {"task_id": task_id, "proposals": int(rows[0]["n"]), "batch_id": batch}

    async def set_task_date(self, task_id: int, due_date: str) -> dict[str, Any]:
        """Momentum has no route that edits a task's due date, so (like add_reminder) a plain sentence goes to its own
        capture, which turns it into a PROPOSAL the user accepts in Momentum. The task must exist and still be open."""
        rows = await self._rows(
            "tasks", {"id", "title", "status"}, "SELECT title,status FROM tasks WHERE id=?", (int(task_id),)
        )
        if not rows:
            raise SourceUnavailable("momentum has no such task")
        if rows[0]["status"] == "done":
            raise SourceUnavailable("that momentum task is already done")
        # the user already approved this exact date here, so the Planner's direct route writes it (like
        # /reminders/manual). An older Planner without the route (404/405) gets the capture sentence (a PROPOSAL) instead.
        try:
            status, _loc, hdr = await self._form().post_form_full(
                f"/tasks/{int(task_id)}/due", {"due_date": due_date}
            )
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status not in {404, 405}:
            if status != 303 or hdr.get("x-task-due") != due_date:
                raise _not_accepted(status, "the new due date")
            got = await self._rows(
                "tasks", {"id", "due_date"}, "SELECT due_date FROM tasks WHERE id=?", (int(task_id),)
            )
            if not got or got[0]["due_date"] != due_date:
                raise SourceUnavailable("momentum answered but the due date did not change")
            return {"task_id": task_id, "due_date": due_date, "status": "set", "via": "direct"}
        title = " ".join(str(rows[0]["title"]).split())[:120]
        res = await self.capture_note(f"Change the due date of the task {title} to {due_date}")
        return {"task_id": task_id, "due_date": due_date, "capture_id": res.get("id"), "status": res.get("status"),
                "via": "capture"}  # fmt: skip

    async def add_reminder(self, title: str, when_local: str) -> dict[str, Any]:
        """A one-off reminder through the Planner's direct `/reminders/manual` route (the user already approved it here;
        no model and no proposal needed, so it works when the Planner has no model). Confirmed in the read-only database.
        An older Planner without that route (404/405) gets the old plain sentence through its capture instead, which
        becomes a reminder PROPOSAL the user accepts in momentum."""
        when = when_local.replace(" ", "T")
        try:
            status, _loc, hdr = await self._form().post_form_full(
                "/reminders/manual", {"title": title.strip(), "when": when}
            )
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status in {404, 405}:
            day, _, clock = when.partition("T")
            res = await self.capture_note(f"Remind me to {title.strip()} on {day} at {clock}")
            return {**res, "via": "capture"}
        if status == 200 and hdr.get("x-capture-outcome") == "held":
            return {"reminder_id": None, "status": "held", "via": "direct"}
        rid = hdr.get("x-reminder-id", "")
        if status != 303 or not rid.isdigit():
            raise _not_accepted(status, "the reminder")
        rows = await self._rows(
            "reminders",
            {"id", "title", "fire_local"},
            "SELECT id,fire_local FROM reminders WHERE id=?",
            (int(rid),),
        )
        if not rows:
            raise SourceUnavailable("momentum answered but the reminder was not found")
        return {"reminder_id": rows[0]["id"], "fire_local": rows[0]["fire_local"], "via": "direct"}

    async def add_repeating_reminder(self, title: str, when_local: str, repeat: str) -> dict[str, Any]:
        """A repeating reminder through the same direct route: `repeat` is one value of the closed vocabulary
        in tools/repeating.py and `when_local` the first time it fires. A Planner that knows `repeat` answers with
        `X-Reminder-Repeat`; an older one ignores the field and writes a one-off, reported here as `repeat` None so the
        tool says "set once" instead of claiming a repeat. Confirmed in the read-only database."""
        when = when_local.replace(" ", "T")
        try:
            status, _loc, hdr = await self._form().post_form_full(
                "/reminders/manual", {"title": title.strip(), "when": when, "repeat": repeat}
            )
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status in {404, 405}:
            raise SourceUnavailable("this Planner is too old for repeating reminders")
        if status == 200 and hdr.get("x-capture-outcome") == "held":
            return {"reminder_id": None, "status": "held", "via": "direct"}
        rid = hdr.get("x-reminder-id", "")
        if status != 303 or not rid.isdigit():
            raise _not_accepted(status, "the reminder")
        rows = await self._rows(
            "reminders",
            {"id", "title", "recurrence_id"},
            "SELECT id,recurrence_id FROM reminders WHERE id=?",
            (int(rid),),
        )
        if not rows:
            raise SourceUnavailable("momentum answered but the reminder was not found")
        repeats = hdr.get("x-reminder-repeat") == repeat and rows[0]["recurrence_id"] is not None
        return {"reminder_id": rows[0]["id"], "repeat": repeat if repeats else None, "via": "direct"}

    async def set_task_priority(self, task_id: int, priority: int) -> dict[str, Any]:
        """The user's approved priority change through the Planner's direct `/tasks/{id}/priority` route (1 high, 2 normal, 3 low). The task must exist and be active; the change is confirmed in the read-only database.
        A Planner without the route (404/405) is said plainly: nothing is sent through capture instead."""
        tid, pri = int(task_id), int(priority)
        rows = await self._rows(
            "tasks",
            {"id", "title", "status", "priority"},
            "SELECT title,status,priority FROM tasks WHERE id=?",
            (tid,),
        )
        if not rows:
            raise SourceUnavailable("momentum has no such task")
        if rows[0]["status"] != "active":
            raise SourceUnavailable(f"that momentum task is {rows[0]['status']}")
        try:
            status, _loc, hdr = await self._form().post_form_full(
                f"/tasks/{tid}/priority", {"priority": str(pri)}
            )
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status in {404, 405}:
            raise SourceUnavailable("this Planner is too old to change a task's priority")
        if status != 303 or hdr.get("x-task-priority") != str(pri):
            raise _not_accepted(status, "the priority change")
        after = await self._rows("tasks", {"id", "priority"}, "SELECT priority FROM tasks WHERE id=?", (tid,))
        if not after or int(after[0]["priority"]) != pri:
            raise SourceUnavailable("momentum answered but the priority did not change")
        title = " ".join(str(rows[0]["title"]).split())[:120]
        return {"task_id": tid, "title": title, "priority": pri, "was": rows[0]["priority"]}
