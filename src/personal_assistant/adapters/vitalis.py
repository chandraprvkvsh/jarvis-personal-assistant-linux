"""vitalis adapter (port 8766, user_version 3). Never calls proposal accept or accept-all.

Vitalis has NO JSON write or reminder API (`/api/log/symptom`, `/api/log/lab`, `/api/reminders/due` were never
routes in vitalis/src; the old adapter test faked them). Writes go through the app's own forms (`/log/<kind>`, the same
safety gate as a person typing), and reminders are read from its database read-only. A form answers 303 whether it saved
or refused (the refusal travels in a flash), so a write is proven by the new row id in the database (ids only).

every form write is verified, the quick logs included (`_outcome`): first Vitalis's own verdict on the redirect
target (the flash line of the page the 303 points to: "error" = refused, with its reason; "info" = saved), then the new
row id. A refusal raises SourceUnavailable("vitalis did not save it ..."); no proof either way returns verified=False and
the tool says so. Vitalis itself is not changed.
"""

from __future__ import annotations

import asyncio
import html
import re
import time
from datetime import date, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx

from personal_assistant.adapters import vitalis_records
from personal_assistant.adapters.base import SourceCfg, SourceUnavailable, unclear_5xx
from personal_assistant.adapters.sqlite_ro import SourceDb, Unavailable, open_ro
from personal_assistant.adapters.web_form import WebFormClient, WriteError


class OutcomeUnknown(SourceUnavailable):
    """The form may have been saved: the request went out and no usable answer came back."""


ALLOWED = {
    "notifications": frozenset({"id", "kind", "title", "local_date", "created_utc", "read_utc"}),
    "proposals": frozenset({"id", "status"}),
    "reminders": frozenset({"id", "title", "target_table", "active"}),
    "reminder_instances": frozenset({"id", "reminder_id", "due_utc", "due_local", "status"}),
    # the id is the proof a form write landed; the other columns are read only by `week` (and `duration_min` by the read-back)
    "diet_log": frozenset({"id", "meal_text", "eaten_local", "deleted_utc"}),
    "activity_log": frozenset(
        {"id", "activity_as_stated", "duration_min", "start_local", "created_utc", "deleted_utc"}
    ),
    "sleep_log": frozenset({"id", "night_of", "bed_local", "wake_local", "quality", "notes", "deleted_utc"}),
    "mood_log": frozenset({"id", "mood_as_stated", "rating", "logged_local", "deleted_utc"}),
    "symptom_log": frozenset({"id", "symptom_as_stated", "onset_local", "created_utc", "deleted_utc"}),
    "measurements": frozenset({"id"}),
    "lab_results": frozenset({"id"}),
}
FORM_TABLE = {
    "food": "diet_log", "activity": "activity_log", "sleep": "sleep_log", "mood": "mood_log",
    "symptom": "symptom_log", "measurement": "measurements", "lab": "lab_results",
}  # fmt: skip
REMINDER_CATEGORY = {
    "medications": "medication",
    "appointments": "appointment",
    "habits": "habit",
    "none": "other",
}
QUICK_FIELDS = {
    "food": {"meal", "items", "when", "slot"},
    "activity": {"activity", "minutes", "when", "effort", "notes"},
    "sleep": {"night_of", "bed", "wake", "quality", "awakenings", "notes"},
    "mood": {"mood", "rating", "notes"},
    "measurement": {"kind", "value", "unit", "when", "context"},
}


NOT_SAVED = "vitalis did not save it"  # user-facing; adapters/breaker.py does not count it as an outage
FLASH_MAX = 160
# templates/base.html: <p class="flash flash-{kind}" role="status">{text}</p>
_FLASH = re.compile(r"""<p[^>]{0,80}class=["']flash flash-([a-z]{1,20})["'][^>]{0,80}>([^<]{0,600})""", re.I)


def _asleep_min(bed: Any, wake: Any) -> int | None:
    """Minutes in bed from two clock times (HH:MM, a date before them is ignored); None for anything unlikely."""
    got = [re.search(r"(?:^|T)([01]?\d|2[0-3]):([0-5]\d)$", str(x or "")) for x in (bed, wake)]
    if got[0] is None or got[1] is None:
        return None
    a, b = (int(m.group(1)) * 60 + int(m.group(2)) for m in (got[0], got[1]))
    n = (b - a) % (24 * 60)
    return n if 30 <= n <= 16 * 60 else None


def _hours(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return f"{h} h {m} min" if m else f"{h} hours"


def _s(rows: list[Any]) -> str:
    return "" if len(rows) == 1 else "s"


def _cut(text: Any, n: int) -> str:
    return " ".join(str(text or "").split())[:n]


def _day(raw: Any, today: date) -> str:
    try:
        n = (today - date.fromisoformat(str(raw)[:10])).days
    except ValueError:
        return "undated"
    return "today" if n == 0 else "yesterday" if n == 1 else f"{n} days ago"


class VitalisAdapter:
    def __init__(
        self, cfg: SourceCfg | None = None, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.cfg = cfg or SourceCfg.default("vitalis")
        self.transport = transport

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

    async def today(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._today_sync)

    def _today_sync(self) -> dict[str, Any]:
        db = self._db()
        try:
            db.require("notifications", {"id", "kind", "title", "read_utc", "created_utc"})
            db.require("reminder_instances", {"id", "reminder_id", "due_utc", "status"})
            db.require("reminders", {"id", "title", "active"})
            db.require("proposals", {"id", "status"})
            now = int(time.time())
            notes = [
                dict(r)
                for r in db.rows(
                    "SELECT kind,title FROM notifications WHERE read_utc IS NULL ORDER BY created_utc DESC LIMIT 10"
                )
            ]
            due = [
                dict(r)
                for r in db.rows(
                    "SELECT r.title AS title, i.due_utc AS due_utc FROM reminder_instances i JOIN reminders r ON r.id=i.reminder_id "
                    "WHERE r.active=1 AND i.status IN('pending','snoozed','delivered') AND i.due_utc<=? "
                    "ORDER BY i.due_utc LIMIT 10",
                    (now + 3600,),
                )
            ]
            n = int(db.rows("SELECT COUNT(*) AS n FROM proposals WHERE status='proposed'")[0]["n"])
            return {"notifications": notes, "due_reminders": due, "proposals_pending": n}
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()

    def _form(self, timeout: float = 30.0) -> WebFormClient:
        return WebFormClient(self.cfg.url, "hl_csrf", transport=self.transport, timeout=timeout)

    async def capture(self, text: str) -> dict[str, Any]:
        """Free text to Vitalis's own capture. A redirect to the new batch (or an "info" flash) proves it was taken;
        without either, `verified` is False. A page (200) means Vitalis made no proposals (safety card, or nothing found)."""
        try:
            status, loc = await self._form(240.0).post_form_ex("/log/capture", {"text": text})
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status == 200:
            raise SourceUnavailable("vitalis showed a page instead of proposals; open vitalis to read it")
        if status != 303:
            raise SourceUnavailable(f"unexpected status {status}{unclear_5xx(status)}")
        flash = await self._flash(loc)  # a refused capture also answers 303, with an error flash
        if flash is not None and flash[0] == "error":
            raise SourceUnavailable(f"{NOT_SAVED}: {flash[1]}" if flash[1] else NOT_SAVED)
        path = urlsplit(loc).path or "/"
        proven = path.startswith("/log/batch/") or (flash is not None and flash[0] in ("info", "success"))
        return {"location": path, "verified": proven}

    async def quick_log(self, kind: str, fields: dict[str, str]) -> dict[str, Any]:
        """One quick log through Vitalis's own form. Returns {"location", "id", "safety", "verified"}; raises
        SourceUnavailable when Vitalis is down or did not save the entry (a 303 alone proves nothing)."""
        allowed = QUICK_FIELDS.get(kind)
        if allowed is None:
            raise SourceUnavailable("unsupported vitalis quick log kind")
        clean = {k: v for k, v in fields.items() if k in allowed}
        table = FORM_TABLE[kind]
        before = await asyncio.to_thread(self._max_id, table)
        try:
            status, loc = await self._form().post_form_ex(f"/log/{kind}", clean)
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status not in (200, 303):
            raise SourceUnavailable(f"vitalis answered {status}{unclear_5xx(status)}")
        row, verified = await self._outcome(table, before, status, loc)
        return {
            "location": urlsplit(loc).path or "/",
            "id": row,
            "safety": status == 200,
            "verified": verified,
        }

    async def _flash(self, loc: str) -> tuple[str, str] | None:
        """(kind, text) of the flash line on the page a form's 303 points to, or None. Read once (Vitalis shows a flash
        once); only that one line is taken from the page: plain text, bounded."""
        parts = urlsplit(loc)
        if parts.scheme or parts.netloc or "flash=" not in parts.query:
            return None  # only the app's own relative redirect is followed, and only for its flash
        try:
            resp = await self._form(10.0).get(f"{parts.path or '/'}?{parts.query}")
        except (httpx.HTTPError, WriteError, ValueError):
            return None
        if resp.status_code != 200:
            return None
        m = _FLASH.search(resp.text[:200_000])
        if m is None:
            return None
        text = " ".join(html.unescape(re.sub(r"<[^>]{0,200}>", " ", m.group(2))).split())
        return m.group(1).lower(), re.sub(r"[<>]", "", text)[:FLASH_MAX]

    async def _outcome(
        self, table: str, before: int | None, status: int, loc: str
    ) -> tuple[int | None, bool]:
        """(new row id or None, verified). Raises SourceUnavailable when the entry was refused."""
        flash = await self._flash(loc) if status == 303 else None
        if flash is not None and flash[0] == "error":
            raise SourceUnavailable(
                f"{NOT_SAVED}: {flash[1]}" if flash[1] else f"{NOT_SAVED} (the form refused the entry)"
            )
        after = await asyncio.to_thread(self._max_id, table)
        if before is not None and after is not None:
            if after > before:
                return after, True
            if flash is None or status == 200:
                raise SourceUnavailable(f"{NOT_SAVED} (the form refused the entry)")
        return None, flash is not None and flash[0] in ("info", "success")

    def _max_id(self, table: str) -> int | None:
        """The newest row id of a log table (ids only), or None when the database cannot be read."""
        try:
            db = self._db()
        except SourceUnavailable:
            return None
        try:
            db.require(table, {"id"})
            return int(db.rows(f"SELECT COALESCE(MAX(id),0) AS n FROM {table}")[0]["n"])  # noqa: S608 - fixed names
        except Unavailable:
            return None
        finally:
            db.close()

    async def newest_row(self, kind: str) -> int | None:
        """The newest row id of the table `log_form(kind)` writes, or None when it cannot be read."""
        table = FORM_TABLE.get(kind)
        return None if table is None else await asyncio.to_thread(self._max_id, table)

    async def log_form(self, kind: str, fields: dict[str, Any]) -> dict[str, Any]:
        """One form write (`/log/<kind>`), proven by a new row id. Returns {"id", "safety": bool, "verified": bool}.
        Raises SourceUnavailable when the app is down or refused the entry (a 303 with no new row)."""
        table = FORM_TABLE.get(kind)
        if table is None:
            raise SourceUnavailable("unsupported vitalis log kind")
        clean = {k: str(v) for k, v in fields.items() if v is not None and v != ""}
        before = await asyncio.to_thread(self._max_id, table)
        try:
            status, _loc = await self._form().post_form_ex(f"/log/{kind}", clean)
        except WriteError as exc:
            cause = exc.__cause__
            if isinstance(cause, httpx.HTTPError) and not isinstance(
                cause, httpx.ConnectError | httpx.ConnectTimeout
            ):
                raise OutcomeUnknown(str(exc)) from None
            raise SourceUnavailable(str(exc)) from None
        if status >= 500:
            raise OutcomeUnknown(f"vitalis answered {status}; it may still have gone through")
        if status not in (200, 303):
            raise SourceUnavailable(f"vitalis answered {status}{unclear_5xx(status)}")
        row, verified = await self._outcome(table, before, status, _loc)
        return {"id": row, "safety": status == 200, "verified": verified and row is not None}

    async def set_activity_minutes(self, row_id: int, minutes: int) -> None:
        """Change the minutes of one logged activity, proven by reading the row back. Raises
        SourceUnavailable when the app is down, does not have the form, or refused the change."""
        try:
            status, _loc = await self._form().post_form_ex(
                f"/log/activity/{int(row_id)}/minutes", {"minutes": str(int(minutes))}
            )
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status >= 500:
            raise SourceUnavailable(f"vitalis answered {status}{unclear_5xx(status)}")
        if status != 303 or await asyncio.to_thread(self._activity_minutes, int(row_id)) != int(minutes):
            raise SourceUnavailable(f"{NOT_SAVED} (the form refused the change)")

    def _activity_minutes(self, row_id: int) -> int | None:
        db = self._db()
        try:
            db.require("activity_log", {"id", "duration_min", "deleted_utc"})
            rows = db.rows(
                "SELECT duration_min AS n FROM activity_log WHERE id=? AND deleted_utc IS NULL", (row_id,)
            )
            return int(rows[0]["n"]) if rows and rows[0]["n"] is not None else None
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()

    async def week(self, today: date) -> list[str]:
        """The last seven days of sleep, exercise, food, mood and symptoms as plain lines, every sum done here. Read-only.
        Used only by the advice context, behind the user's private-details consent (agent/advise.py). Medicines, lab
        results, measurements and notes are read by `records`."""
        return await asyncio.to_thread(self._week_sync, today)

    def _week_sync(self, today: date) -> list[str]:
        since = (today - timedelta(days=6)).isoformat()
        until = today.isoformat() + "T99"
        out: list[str] = []
        db = self._db()

        def read(table: str, cols: str, day: str) -> list[dict[str, Any]]:
            names = cols.split(",")
            used = {day} if day.isidentifier() else {day[9 : day.index(",")], "created_utc"}
            db.require(table, {"id", "deleted_utc", *names, *used})
            sql = f"SELECT {cols}, {day} AS day FROM {table} WHERE deleted_utc IS NULL AND {day}>=? AND {day}<=? ORDER BY day, id LIMIT 2000"  # noqa: S608 - fixed names
            return [dict(r) for r in db.rows(sql, (since, until))]

        made = "COALESCE({}, strftime('%Y-%m-%dT%H:%M', created_utc, 'unixepoch', 'localtime'))"
        try:
            # a night is filed under the evening it began
            nights = read("sleep_log", "bed_local,wake_local,quality", "night_of")
            moves = read("activity_log", "activity_as_stated,duration_min", made.format("start_local"))
            meals = read("diet_log", "meal_text", "eaten_local")
            moods = read("mood_log", "mood_as_stated,rating", "logged_local")
            aches = read("symptom_log", "symptom_as_stated", made.format("onset_local"))
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()
        slept = [(n, m) for n in nights if (m := _asleep_min(n["bed_local"], n["wake_local"])) is not None]
        if slept:
            mean = sum(m for _, m in slept) // len(slept)
            short = sum(1 for _, m in slept if m < 6 * 60)
            line = f"Sleep: about {_hours(mean)} a night on average over {len(slept)} logged night{_s(slept)}"
            line += f", {short} of them under 6 hours" if short else ""
            last = slept[-1][0]
            line += f". Last logged night ({_day(last['day'], today)}): {_hours(slept[-1][1])}, in bed {last['bed_local']}, up {last['wake_local']}"
            late = sum(1 for n, _ in slept if "00:00" <= str(n["bed_local"])[-5:] < "05:00")
            line += f". In bed after midnight on {late} of the {len(slept)}" if late else ""
            out.append(line)
        elif nights:
            rated = [n["quality"] for n in nights if n["quality"]]
            out.append(
                f"Sleep: {len(nights)} logged night{_s(nights)}, no times"
                + (f", rated {', '.join(map(str, rated))} out of 5" if rated else "")
            )
        if moves:
            total = sum(m["duration_min"] or 0 for m in moves)
            what = ", ".join(
                f"{_cut(m['activity_as_stated'], 30)}{' ' + str(m['duration_min']) + ' min' if m['duration_min'] else ''} ({_day(m['day'], today)})"
                for m in moves[-5:]
            )
            out.append(
                f"Exercise, last 7 days: {len(moves)} logged{f', {total} minutes in all' if total else ''}: {what}"
            )
        if meals:
            out.append(
                "Food, latest logged: "
                + "; ".join(f"{_cut(m['meal_text'], 60)} ({_day(m['day'], today)})" for m in meals[-6:])
            )
        if moods:
            out.append(
                "Mood, last 7 days: "
                + ", ".join(
                    f"{_cut(m['mood_as_stated'], 40)}{' ' + str(m['rating']) + ' out of 5' if m['rating'] else ''} ({_day(m['day'], today)})"
                    for m in moods[-6:]
                )
            )
        if aches:
            out.append(
                "Symptoms the owner logged, last 7 days: "
                + ", ".join(
                    f"{_cut(a['symptom_as_stated'], 40)} ({_day(a['day'], today)})" for a in aches[-6:]
                )
            )
        missing = [n for n, got in (("sleep", nights), ("exercise", moves), ("food", meals)) if not got]
        if missing:
            out.append("Nothing logged in the last 7 days for: " + ", ".join(missing))
        return out

    async def newest_sleep(self, today: date) -> dict[str, Any] | None:
        """The newest logged night up to `today`, whatever its age, or None. Read-only; the caller holds the consent."""

        def read() -> dict[str, Any] | None:
            db = self._db()
            try:
                db.require("sleep_log", ALLOWED["sleep_log"])
                rows = db.rows(
                    "SELECT night_of,bed_local,wake_local,quality,notes FROM sleep_log "
                    "WHERE deleted_utc IS NULL AND night_of<=? ORDER BY night_of DESC, id DESC LIMIT 1",
                    (today.isoformat(),),
                )
                return dict(rows[0]) if rows else None
            except Unavailable as exc:
                raise SourceUnavailable(str(exc)) from None
            finally:
                db.close()

        return await asyncio.to_thread(read)

    async def records(
        self, question: str, today: date, *, limit: int = 8, only: frozenset[str] = frozenset()
    ) -> list[vitalis_records.Record]:
        """What the user recorded, of any age, that `question` is about (adapters/vitalis_records.py). Read-only."""
        return await asyncio.to_thread(self._records_sync, question, today, limit, only)

    def _records_sync(
        self, question: str, today: date, limit: int, only: frozenset[str]
    ) -> list[vitalis_records.Record]:
        try:
            db = SourceDb(open_ro(self.cfg.db), vitalis_records.ALLOWED)
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        try:
            found = vitalis_records.read_all(db)
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()
        return vitalis_records.find(found, question, today, limit=limit, only=only)

    async def reminders_due(self, hours: int = 48, category: str | None = None) -> dict[str, Any]:
        """Due reminders from the database, read-only (Vitalis has no JSON reminder route)."""
        return await asyncio.to_thread(self._due_sync, int(hours), category)

    def _due_sync(self, hours: int, category: str | None) -> dict[str, Any]:
        db = self._db()
        try:
            db.require("reminders", {"id", "title", "target_table", "active"})
            db.require("reminder_instances", {"id", "reminder_id", "due_utc", "due_local", "status"})
            now = int(time.time())
            # filtered in SQL, before the LIMIT, so one busy category cannot hide another
            tables = [t for t, c in REMINDER_CATEGORY.items() if category and c == category]
            where = f"AND r.target_table IN({','.join('?' * len(tables))}) " if tables else ""
            rows = db.rows(
                "SELECT r.title AS title, r.target_table AS tt, i.due_local AS due_local FROM reminder_instances i "
                "JOIN reminders r ON r.id=i.reminder_id WHERE r.active=1 AND i.status IN('pending','snoozed','delivered') "
                f"AND i.due_utc<=? {where}ORDER BY i.due_utc LIMIT 50",  # noqa: S608 - placeholders only
                (now + max(1, min(hours, 24 * 14)) * 3600, *tables),
            )
        except Unavailable as exc:
            raise SourceUnavailable(str(exc)) from None
        finally:
            db.close()
        items = [
            {
                "title": str(r["title"])[:120],
                "due_local": str(r["due_local"]),
                "category": REMINDER_CATEGORY.get(str(r["tt"]), "other"),
            }
            for r in rows
        ]
        if category:
            items = [i for i in items if i["category"] == category]
        return {"items": items}

    async def log_symptom(self, fields: dict[str, Any]) -> dict[str, Any]:
        res = await self.log_form("symptom", {**fields, "onset": fields.get("onset")})
        return {
            "id": res["id"],
            "safety_cards": ["shown"] if res["safety"] else [],
            "verified": res["verified"],
        }

    async def log_lab(self, fields: dict[str, Any]) -> dict[str, Any]:
        allowed = {"analyte", "value", "unit", "range", "flag", "collected", "lab_name"}
        res = await self.log_form("lab", {k: v for k, v in fields.items() if k in allowed})
        return {
            "id": res["id"],
            "safety_cards": ["shown"] if res["safety"] else [],
            "verified": res["verified"],
        }
