"""User-defined routines: a trigger (time or event) plus ONE tool call, run through the normal policy.

READ tools run; anything that writes (LOW or CONFIRM) only creates an approval, because nobody is there to see it happen;
health, mental-health and desktop tools are refused at definition time. Runs are audited, rate limited and skipped while
the kill switch is on. A new approval is always announced. A run more than CATCH_UP_H late is not made up; it is recorded as "missed".
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable, Iterator
from contextvars import ContextVar
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from personal_assistant.agent.actions import ROUTINES_CID
from personal_assistant.agent.loop_errors import LoopErrors
from personal_assistant.agent.policy import decide
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.data.db import audit, now

MAX_ROUTINES = 25
MIN_EVERY_MINUTES = 15
MIN_GAP_S = 60  # no routine runs twice within a minute (event storms)
MAX_RUNS_PER_DAY = 48
MAX_GLOBAL_RUNS_PER_DAY = 200
CATCH_UP_H = 3
EVENTS = {"briefing_generated", "action_succeeded", "approval_proposed"}
BLOCKED_CLASSES = {DataClass.HEALTH, DataClass.MENTAL_HEALTH, DataClass.DESKTOP}
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
WRITES_NOTICE_KEY = "routines.writes_notice"  # set once the user was told that writing routines now ask
# True only inside a routine's own run (and tasks it starts), so other people's events are never dropped meanwhile
_IN_ROUTINE: ContextVar[bool] = ContextVar("in_routine", default=False)


class RoutineError(ValueError):
    pass


class Trigger(BaseModel):
    kind: str = Field(pattern=r"^(time|event)$")
    spec: dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    tool: str = Field(min_length=3, max_length=60)
    args: dict[str, Any] = Field(default_factory=dict)
    notify: bool = False  # also send the result summary as a desktop notification


class RoutineIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    trigger: Trigger
    action: Action
    enabled: bool = True


def _hm(text: str) -> tuple[int, int]:
    h, _, m = str(text).partition(":")
    hh, mm = int(h), int(m or 0)
    if not (0 <= hh < 24 and 0 <= mm < 60):
        raise ValueError("bad time")
    return hh, mm


def validate_trigger(t: Trigger) -> Trigger:
    try:
        if t.kind == "time":
            spec = t.spec
            if "every_minutes" in spec:
                n = int(spec["every_minutes"])
                if n < MIN_EVERY_MINUTES or n > 24 * 60:
                    raise RoutineError(f"every_minutes must be {MIN_EVERY_MINUTES}..1440")
                return Trigger(kind="time", spec={"every_minutes": n})
            h, m = _hm(spec.get("at", ""))
            days = spec.get("days") or DAYS
            if not isinstance(days, list) or any(d not in DAYS for d in days):
                raise RoutineError(f"days must be a list of {DAYS}")
            return Trigger(kind="time", spec={"at": f"{h:02d}:{m:02d}", "days": list(dict.fromkeys(days))})
        ev = t.spec.get("event")
        if ev not in EVENTS:
            raise RoutineError(f"event must be one of {sorted(EVENTS)}")
        out: dict[str, Any] = {"event": ev}
        if ev == "action_succeeded" and t.spec.get("tool"):
            out["tool"] = str(t.spec["tool"])[:60]
        return Trigger(kind="event", spec=out)
    except (ValueError, TypeError) as exc:
        if isinstance(exc, RoutineError):
            raise
        raise RoutineError("invalid trigger spec") from exc


class RoutineEngine:
    def __init__(
        self,
        conn: sqlite3.Connection,
        assistant: Any,
        settings: Any,
        notifier: Any = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.conn, self.assistant, self.settings, self.notifier = conn, assistant, settings, notifier
        self.clock = clock or (lambda: datetime.now(user_tz()))
        self._errors = LoopErrors(conn, "routine.tick")
        self._bg: set[asyncio.Task[Any]] = set()
        self._notice_tried = False

    # ---- CRUD
    def _validate(self, body: RoutineIn) -> RoutineIn:
        tool = self.assistant.registry.get(body.action.tool)
        if tool is None or not tool.spec.model_callable:
            raise RoutineError(f"unknown tool {body.action.tool!r}")
        if tool.spec.data_class in BLOCKED_CLASSES:
            raise RoutineError("health, mental-health and desktop tools cannot be automated")
        try:
            args = tool.spec.args_model.model_validate(body.action.args)
        except ValidationError as exc:
            e = exc.errors()[0]
            raise RoutineError(
                f"action.args: {'.'.join(str(x) for x in e.get('loc', ()))}: {e.get('msg')}"
            ) from None
        trig = validate_trigger(body.trigger)
        return RoutineIn(
            name=body.name.strip(),
            trigger=trig,
            action=Action(
                tool=body.action.tool, args=args.model_dump(exclude_none=True), notify=body.action.notify
            ),
            enabled=body.enabled,
        )

    @staticmethod
    def _row(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "name": r["name"],
            "trigger": json.loads(r["trigger_json"]),
            "action": json.loads(r["action_json"]),
            "enabled": bool(r["enabled"]),
            "last_run_utc": r["last_run_utc"],
            "last_status": r["last_status"],
            "run_count": r["run_count"],
        }

    def list_all(self) -> list[dict[str, Any]]:
        return [self._row(r) for r in self.conn.execute("SELECT * FROM routines ORDER BY id")]

    def _enabled(self, kind: str) -> Iterator[dict[str, Any]]:
        """The routines switched on for this kind of trigger. An unreadable row is reported and left out."""
        for row in self.conn.execute("SELECT * FROM routines WHERE enabled=1 ORDER BY id").fetchall():
            try:
                r = self._row(row)
                if r["trigger"]["kind"] == kind:
                    yield r
            except (ValueError, KeyError, TypeError) as exc:
                self._errors.failed(exc, f"routine:{row['id']}")

    def get(self, rid: int) -> dict[str, Any]:
        r = self.conn.execute("SELECT * FROM routines WHERE id=?", (rid,)).fetchone()
        if r is None:
            raise KeyError(rid)
        return self._row(r)

    def create(self, body: RoutineIn) -> dict[str, Any]:
        if self.conn.execute("SELECT COUNT(*) FROM routines").fetchone()[0] >= MAX_ROUTINES:
            raise RoutineError(f"at most {MAX_ROUTINES} routines")
        v = self._validate(body)
        cur = self.conn.execute(
            "INSERT INTO routines(name,trigger_json,action_json,enabled,created_utc) VALUES(?,?,?,?,?)",
            (v.name, v.trigger.model_dump_json(), v.action.model_dump_json(), int(v.enabled), now()),
        )
        audit(
            self.conn, "user", "routine.create", outcome="ok", detail={"source": f"routine:{cur.lastrowid}"}
        )
        return self.get(int(cur.lastrowid or 0))

    def update(self, rid: int, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.get(rid)
        merged = {
            "name": patch.get("name", cur["name"]),
            "trigger": patch.get("trigger", cur["trigger"]),
            "action": patch.get("action", cur["action"]),
            "enabled": patch.get("enabled", cur["enabled"]),
        }
        try:
            v = self._validate(RoutineIn.model_validate(merged))
        except ValidationError as exc:
            raise RoutineError(str(exc.errors()[0].get("msg"))) from None
        self.conn.execute(
            "UPDATE routines SET name=?, trigger_json=?, action_json=?, enabled=?, last_status=NULL WHERE id=?",
            (v.name, v.trigger.model_dump_json(), v.action.model_dump_json(), int(v.enabled), rid),
        )
        audit(self.conn, "user", "routine.update", outcome="ok", detail={"source": f"routine:{rid}"})
        return self.get(rid)

    def delete(self, rid: int) -> None:
        self.get(rid)
        self.conn.execute("DELETE FROM routines WHERE id=?", (rid,))
        audit(self.conn, "user", "routine.delete", outcome="ok", detail={"source": f"routine:{rid}"})

    # ---- guards
    def _runs_today(self, rid: int | None = None) -> int:
        """Real runs only: a skipped or missed one did nothing and must not use up the day's limit."""
        since = int(self.clock().replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
        if rid is None:
            return int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM routine_runs WHERE ts>=? AND status IN ('ok','failed','approval')",
                    (since,),
                ).fetchone()[0]
            )
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM routine_runs WHERE ts>=? AND routine_id=? "
                "AND status IN ('ok','failed','approval')",
                (since, rid),
            ).fetchone()[0]
        )

    def _guard(self, r: dict[str, Any]) -> str | None:
        t = now()
        if self.settings.get_sync().kill_switch:
            return "kill switch is on"
        if r["last_run_utc"] and t - r["last_run_utc"] < MIN_GAP_S:
            return "ran less than a minute ago"
        if self._runs_today(r["id"]) >= MAX_RUNS_PER_DAY:
            return "daily limit for this routine"
        if self._runs_today() >= MAX_GLOBAL_RUNS_PER_DAY:
            return "daily limit for all routines"
        return None

    # ---- running
    async def run_routine(self, rid: int, *, reason: str = "manual") -> dict[str, Any]:
        """Run one routine now through the normal policy. Returns {status, summary, approval_id?}."""
        r = self.get(rid)
        blocked = self._guard(r)
        if blocked:
            return self._skip(rid, blocked)
        act = r["action"]
        tool = self.assistant.registry.get(act["tool"])
        if tool is None:
            self._mark_run(rid)
            return self._fail(rid, "tool no longer exists")
        try:
            args = tool.spec.args_model.model_validate(act["args"])
        except ValidationError:  # the tool changed after the routine was saved
            self._mark_run(rid)
            return self._fail(rid, "the saved details no longer fit this tool; edit the routine")
        # Nobody is watching a routine, so every write is treated like one from an untrusted turn: a card, never a run.
        writes = tool.spec.tier != RiskTier.READ
        if writes:
            s = self.settings.get_sync()
            d = decide(
                tool.spec, kill_switch=s.kill_switch, sources=s.sources, tainted=True, origin="routine"
            )
            if not d.refused and d.tier != RiskTier.CONFIRM:  # fail closed if the policy ever stops asking
                self._mark_run(rid)
                return self._fail(rid, "refused: a routine may not write without your approval")
            self.assistant.store.expire_old()
            if self.assistant.store.pending_twin(act["tool"], args.model_dump()) is not None:
                return self._skip(rid, "an identical approval is already waiting")
        self._mark_run(rid)
        token = _IN_ROUTINE.set(True)
        try:
            _events, res, pending = await self.assistant._dispatch(
                uuid4(), ROUTINES_CID, act["tool"], args, tainted=writes, actor="system", origin="routine"
            )
        except Exception as exc:
            return self._fail(rid, type(exc).__name__)
        finally:
            _IN_ROUTINE.reset(token)
        status = "approval" if pending else ("ok" if res.ok else "failed")
        # the card's preview may hold sealed text (a memory), so it stays out of the run list and the audit log
        self._log(rid, status, "waiting for your approval" if pending else res.summary)
        if act.get("notify") and res.ok and self.notifier is not None and not pending:
            await asyncio.to_thread(self.notifier.notify, r["name"][:60], res.summary[:200], urgency="low")
        elif (
            pending and self.notifier is not None
        ):  # whatever `notify` says: an unseen card expires after a day
            await asyncio.to_thread(self.notifier.notify, "Approval needed", r["name"][:60], urgency="low")
        return {"status": status, "summary": res.summary, "reason": reason}

    def _mark_run(self, rid: int) -> None:
        self.conn.execute(
            "UPDATE routines SET last_run_utc=?, run_count=run_count+1 WHERE id=?", (now(), rid)
        )

    def _fail(self, rid: int, why: str) -> dict[str, Any]:
        self._log(rid, "failed", why)
        return {"status": "failed", "summary": why}

    def _skip(self, rid: int, why: str) -> dict[str, Any]:
        """A due routine is tried again every tick, so the same skip is recorded once a day, not every 30 s."""
        since = int(self.clock().replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
        last = self.conn.execute(
            "SELECT status,summary FROM routine_runs WHERE routine_id=? AND ts>=? ORDER BY id DESC LIMIT 1",
            (rid, since),
        ).fetchone()
        if last is None or (last["status"], last["summary"]) != ("skipped", why):
            self._log(rid, "skipped", why)
        return {"status": "skipped", "summary": why}

    def _log(self, rid: int, status: str, summary: str) -> None:
        self.conn.execute(
            "INSERT INTO routine_runs(routine_id,ts,status,summary) VALUES(?,?,?,?)",
            (rid, now(), status, summary[:200]),
        )
        self.conn.execute("UPDATE routines SET last_status=? WHERE id=?", (status, rid))
        audit(
            self.conn,
            "system",
            "routine.run",
            outcome=status,
            detail={"source": f"routine:{rid}", "reason": summary[:120]},
        )

    # ---- triggers
    @staticmethod
    def _last_due(spec: dict[str, Any], at: datetime) -> datetime | None:
        """The most recent scheduled time of a daily routine, up to a week back: today's, or an earlier allowed day's."""
        h, m = _hm(spec["at"])
        for back in range(8):
            due = (at - timedelta(days=back)).replace(hour=h, minute=m, second=0, microsecond=0)
            if due <= at and DAYS[due.weekday()] in spec.get("days", DAYS):
                return due
        return None

    def _changed_since(self, rid: int, ts: int) -> bool:
        """Made, edited or switched on since then: that time was not this routine's to keep."""
        row = self.conn.execute(
            "SELECT 1 FROM audit_log WHERE event IN ('routine.create','routine.update') AND ts>=? "
            "AND json_extract(detail_json,'$.source')=? LIMIT 1",
            (ts, f"routine:{rid}"),
        ).fetchone()
        return row is not None

    def _time_due(self, r: dict[str, Any], at: datetime) -> bool:
        spec = r["trigger"]["spec"]
        last = datetime.fromtimestamp(r["last_run_utc"], at.tzinfo) if r["last_run_utc"] else None
        if "every_minutes" in spec:
            return last is None or at - last >= timedelta(minutes=int(spec["every_minutes"]))
        due_at = self._last_due(spec, at)
        if due_at is None or at - due_at > timedelta(hours=CATCH_UP_H):
            return False  # not yet, or too late to run stale
        if last is not None and last >= due_at:
            return False
        # just after midnight: yesterday evening's run is caught up, unless the routine did not exist then
        return due_at.date() == at.date() or not self._changed_since(r["id"], int(due_at.timestamp()))

    def _missed(self, r: dict[str, Any], at: datetime) -> bool:
        """True when the latest scheduled run is too late to make up and nothing about it is recorded yet."""
        spec = r["trigger"]["spec"]
        due_at = self._last_due(spec, at) if "at" in spec else None
        if due_at is None or at - due_at <= timedelta(hours=CATCH_UP_H):
            return False
        due = int(due_at.timestamp())
        if (r["last_run_utc"] or 0) >= due:
            return False
        if self.conn.execute(
            "SELECT 1 FROM routine_runs WHERE routine_id=? AND ts>=? LIMIT 1", (r["id"], due)
        ).fetchone():
            return False
        return not self._changed_since(r["id"], due)

    async def _tell_writes_need_approval(self) -> None:
        """Once after the upgrade: name the routines that used to write by themselves and now only ask."""
        if self._notice_tried or self.notifier is None:
            return
        self._notice_tried = True  # a failed notification is tried again at the next start, not every tick
        if self.conn.execute("SELECT 1 FROM settings WHERE key=?", (WRITES_NOTICE_KEY,)).fetchone():
            return
        names = []
        for r in [*self._enabled("time"), *self._enabled("event")]:
            tool = self.assistant.registry.get(r["action"].get("tool"))
            if tool is not None and tool.spec.tier != RiskTier.READ:
                names.append(r["name"][:40])
        if names:
            more = f" and {len(names) - 3} more" if len(names) > 3 else ""
            text = f"These now wait for your approval on every run: {', '.join(names[:3])}{more}"
            if not await asyncio.to_thread(
                self.notifier.notify, "Routines need approval", text, urgency="normal"
            ):
                return
        self.conn.execute(
            "INSERT OR REPLACE INTO settings(key,value_json,updated_utc) VALUES(?,'true',?)",
            (WRITES_NOTICE_KEY, now()),
        )

    async def tick(self, at: datetime | None = None) -> list[int]:
        """Run every enabled time routine that is due. Returns the ids that ran."""
        at = at or self.clock()
        ran: list[int] = []
        try:
            await self._tell_writes_need_approval()
        except Exception as exc:  # the notice must not stop the routines
            self._errors.failed(exc, "notice")
        for r in self._enabled("time"):
            try:  # one bad routine must not stop the others
                if self._time_due(r, at):
                    out = await self.run_routine(r["id"], reason="time")
                    if out["status"] != "skipped":
                        ran.append(r["id"])
                elif self._missed(r, at):
                    self._log(r["id"], "missed", f"not run: more than {CATCH_UP_H} hours late")
            except Exception as exc:
                self._errors.failed(exc, f"routine:{r['id']}")
        self._errors.ok()
        return ran

    def fire(self, event: str, payload: dict[str, Any] | None = None) -> None:
        """Event hook (sync, from other services). Runs matching routines in the background; never from a routine's own run."""
        if _IN_ROUTINE.get() or event not in EVENTS:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        t = loop.create_task(self.handle_event(event, payload or {}))
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def handle_event(self, event: str, payload: dict[str, Any]) -> list[int]:
        ran: list[int] = []
        for r in self._enabled("event"):
            try:  # one bad routine must not stop the others
                spec = r["trigger"]["spec"]
                if spec.get("event") != event or (spec.get("tool") and spec["tool"] != payload.get("tool")):
                    continue
                out = await self.run_routine(r["id"], reason=f"event:{event}")
                if out["status"] != "skipped":
                    ran.append(r["id"])
            except Exception as exc:
                self._errors.failed(exc, f"routine:{r['id']}")
        return ran

    async def run(
        self,
        stop: asyncio.Event,
        interval_s: float = 30.0,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        while not stop.is_set():
            try:
                await self.tick()
            except Exception as exc:  # never let the scheduler die, but say what went wrong
                self._errors.failed(exc)
            try:
                if sleep:
                    await sleep(interval_s)
                else:
                    await asyncio.wait_for(stop.wait(), interval_s)
            except TimeoutError:
                pass
