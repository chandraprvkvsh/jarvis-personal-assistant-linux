"""Event probe: reads the existing read adapters and assistant tables and turns what it finds into Candidates.

`Probe.collect` is called by the 60 s tick. It never writes to another app, isolates each source's failure, and
skips sources the user disabled. Health data is only ever counted: no title, kind or text is read into a Candidate.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any

from personal_assistant.announce import briefing, suggest, text
from personal_assistant.announce.models import PENDING, SUPPRESSED, AnnounceSettings, Candidate
from personal_assistant.announce.ownership import owner_for_focus_shield
from personal_assistant.announce.policy import in_quiet
from personal_assistant.announce.store import AnnouncementStore
from personal_assistant.config import user_tz

log = logging.getLogger("personal_assistant.announce")
TZ = user_tz()
REMINDER_TTL_S = 6 * 3600
CHECKIN_WINDOW_S = 600
REMINDER_DEDUPE_S = 30 * 60
MISSED_AFTER_S = (
    180  # first seen this late: it fell due while the assistant was off (the daemon's catch-up threshold)
)
MISSED_LOOKBACK_S = 24 * 3600  # the daemon turns older ones into inbox-only 'missed' cards
MISSED_NAMED = 5
DEADLINE_DAYS = (14, 7, 3, 1, 0)
DONE_STATUSES = {"submitted", "done", "closed", "withdrawn", "rejected", "accepted", "won", "lost"}


def _hm(s: str) -> int:
    h, _, m = s.partition(":")
    return int(h) * 60 + int(m or 0)


class Probe:
    def __init__(
        self,
        env: Any,
        conn: sqlite3.Connection,
        *,
        clock: Callable[[], float],
        source_enabled: Callable[[str], bool] = lambda _s: True,
        briefing_time: Callable[[], str] = lambda: "07:30",
        quiet: Callable[[], tuple[str, str]] = lambda: ("22:00", "07:00"),
        interacted_today: Callable[[], bool] = lambda: False,
    ) -> None:
        self.env, self.conn, self.clock = env, conn, clock
        self.source_enabled, self.briefing_time = source_enabled, briefing_time
        self.quiet, self.interacted_today = quiet, interacted_today
        self.store = AnnouncementStore(conn)

    async def collect(self, cfg: AnnounceSettings) -> tuple[list[Candidate], list[str]]:
        now = self.clock()
        local = datetime.fromtimestamp(now, TZ)
        out: list[Candidate] = []
        failed: list[str] = []
        steps: list[tuple[str, str | None, Any]] = [
            ("reminder.due", "momentum", self._reminders),
            ("plan.checkin", "momentum", self._checkins),
            ("assist.focus_soon", "momentum", self._assist_focus),  # (agent/assist/nudges.py)
            ("assist.overdue", "momentum", self._assist_overdue),
            ("focus.limit", "focus_shield", self._focus),
            ("suggest.tomorrow", "momentum", self._tomorrow),
            ("pace.gym", "focus_shield", self._pace),
            ("followup.overdue", "business_hub", self._followups),
            ("deadline.application", "business_hub", self._deadlines),
            ("briefing.spoken", None, self._spoken_briefing),
            ("briefing.daily", None, self._briefing),
            ("approval.pending", None, self._approvals),
            ("routine.result", None, self._routines),
            ("health.nudge", "vitalis", self._health),
        ]
        for kind, source, fn in steps:
            if not cfg.kind_on(kind) and not (kind == "pace.gym" and cfg.kind_on("pace.outreach")):
                continue
            if source and not self.source_enabled(source):
                continue
            try:
                out += await fn(now, local, cfg)
            except Exception as exc:  # a down app must not stop the others
                failed.append(source or kind)
                log.info("announce probe %s failed: %s", kind, type(exc).__name__)
        return out, failed

    # ---- momentum
    async def _reminders(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        mom = self.env.momentum
        rows = list(await mom.reminders())
        since = getattr(mom, "due_since", None)
        if since is not None:  # reach back past midnight for what fell due while the assistant was off
            seen = {(r.get("id"), r.get("reminder_id"), int(r["due_utc"])) for r in rows}
            for r in await since(int(now - MISSED_LOOKBACK_S)):
                if (r.get("id"), r.get("reminder_id"), int(r["due_utc"])) not in seen:
                    rows.append(r)
        out: list[Candidate] = []
        missed: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
        for r in sorted(rows, key=lambda x: (int(x["due_utc"]), str(x.get("title", "")))):
            due = int(r["due_utc"])
            if not due <= now <= due + MISSED_LOOKBACK_S:
                continue
            if r.get("id") is None:  # not materialised by the Planner's service; keyed by the reminder
                ref, payload = f"r{int(r['reminder_id'])}", {"reminder_id": int(r["reminder_id"])}
            else:
                ref, payload = str(int(r["id"])), {"instance_id": int(r["id"])}
                if r.get("reminder_id") is not None:
                    payload["reminder_id"] = int(r["reminder_id"])
                    if self.store.get(f"momentum.reminder:r{int(r['reminder_id'])}:{due}") is not None:
                        continue  # already said before the Planner's service picked it up
                payload["snoozes"] = int(r.get("snooze_count") or 0)
                if self._recent_sibling(
                    int(r["id"]), f"momentum.reminder:{ref}:{due}", now, payload["snoozes"]
                ):
                    continue
            key = f"momentum.reminder:{ref}:{due}"
            known = self.store.get(key) is not None
            if not known and now - due > MISSED_AFTER_S:
                missed.append((r, key, payload))  # fell due while the assistant was off: one summary, below
                continue
            if now > due + REMINDER_TTL_S:
                continue
            line, generic = text.reminder(str(r.get("title", "")))
            out.append(
                Candidate(
                    key=key, kind="reminder.due", importance=3, line=line,
                    generic_line=generic, due_utc=due, expires_utc=due + REMINDER_TTL_S,
                    payload=payload, detail=line, names=True,
                )
            )  # fmt: skip
        if missed:
            out.append(self._missed_summary(missed, now))
        out += self._open_summaries()
        return out

    def _missed_summary(
        self, missed: list[tuple[dict[str, Any], str, dict[str, Any]]], now: float
    ) -> Candidate:
        """ONE line for every reminder that fell due while the assistant was off, oldest first, at most
        MISSED_NAMED by name. Each covered reminder is recorded as handled by the summary, so none of them is spoken on
        its own later, even after another restart."""
        today = datetime.fromtimestamp(now, TZ).date()
        parts = []
        for r, _key, _p in missed[:MISSED_NAMED]:
            when = datetime.fromtimestamp(int(r["due_utc"]), TZ)
            day = (
                ""
                if when.date() == today
                else ("yesterday " if when.date() == today - timedelta(days=1) else f"{when:%a} ")
            )
            title = text.public_title(str(r.get("title", "")), 10) or "a private reminder"
            parts.append(f"{title} {day}at {when:%H:%M}")
        n = len(missed)
        more = n - len(parts)
        head = f"While I was off, you missed {text.plural(n, 'reminder')}"
        line = head + ": " + ", ".join(parts) + (f", and {more} more" if more else "") + "."
        ids = [int(p["instance_id"]) for _r, _k, p in missed if "instance_id" in p]
        refs = sorted(k for _r, k, _p in missed)
        key = "momentum.missed:" + hashlib.sha256("|".join(refs).encode()).hexdigest()[:16]
        c = Candidate(
            key=key, kind="reminder.due", importance=3, line=line, generic_line=head + ".", due_utc=now,
            expires_utc=now + REMINDER_TTL_S, payload={"instance_ids": ids, "missed": n}, detail=line, names=True,
        )  # fmt: skip
        for (
            r,
            k,
            p,
        ) in missed:  # covered: never spoken on its own (state "suppressed" is never evaluated again)
            one, generic = text.reminder(str(r.get("title", "")))
            due = int(r["due_utc"])
            self.store.upsert(
                Candidate(key=k, kind="reminder.due", importance=3, line=one, generic_line=generic, due_utc=due,
                          expires_utc=due + REMINDER_TTL_S, payload={**p, "summary": key}, detail=one, names=True),
                now,
            )  # fmt: skip
            self.store.transition(k, SUPPRESSED, reason="in the missed-while-off summary")
        return c

    def _open_summaries(self) -> list[Candidate]:
        """A missed summary not yet delivered stays observed until it is (it is not re-derived from the Planner)."""
        out = []
        for r in self.store.by_state(PENDING):
            if r.key.startswith("momentum.missed:"):
                p = r.payload
                out.append(
                    Candidate(
                        key=r.key, kind=r.kind, importance=r.importance, line=str(p.get("_line", "")),
                        generic_line=str(p.get("_generic", "")), due_utc=r.due_utc,
                        expires_utc=None if r.expires_utc is None else float(r.expires_utc),
                        payload={k: v for k, v in p.items() if not k.startswith("_")}, detail=str(p.get("_detail", "")),
                        names=bool(p.get("_names")),
                    )
                )  # fmt: skip
        return out

    def _recent_sibling(self, instance_id: int, key: str, now: float, snoozes: int = 0) -> bool:
        """The same reminder instance announced in the last 30 minutes under another due time: a flapping sibling app
        must not make us talk again and again. A snooze the user asked for is the one exception: answered in the
        response window (the old row is `snoozed`), or  done through the snooze tool, the console or the
        desktop button, which the Planner counts (`snooze_count` is higher than when the sibling was announced)."""
        row = self.conn.execute(
            "SELECT 1 FROM announcements WHERE kind='reminder.due' AND key<>? AND state<>'snoozed' "
            "AND json_extract(payload_json,'$.instance_id')=? AND first_seen_utc>? "
            "AND COALESCE(json_extract(payload_json,'$.snoozes'),0)>=?",
            (key, instance_id, int(now - REMINDER_DEDUPE_S), int(snoozes)),
        ).fetchone()
        return row is not None

    async def _checkins(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        out = []
        day = local.date()
        for b in await self.env.momentum.time_blocks_today():
            start_local = str(b.get("start_local", ""))[-5:]
            try:
                start = datetime.combine(day, datetime.strptime(start_local, "%H:%M").time(), TZ).timestamp()
            except ValueError:
                continue
            if not start <= now <= start + CHECKIN_WINDOW_S:
                continue
            line, generic = text.checkin(str(b.get("title", "")))
            out.append(
                Candidate(
                    key=f"momentum.block:{b['id']}:{day}", kind="plan.checkin", importance=2, line=line,
                    generic_line=generic, due_utc=start, expires_utc=start + CHECKIN_WINDOW_S * 2, detail=line, names=True,
                )
            )  # fmt: skip
        return out

    async def _assist_focus(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        from personal_assistant.agent.assist import nudges

        return await nudges.focus_soon(self.env, now, local)

    async def _assist_overdue(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        from personal_assistant.agent.assist import nudges, prefs

        p = prefs.AssistPrefs.model_validate(prefs._get(self.conn) or {})
        return await nudges.overdue(self.env, self.conn, now, local, (p.work_start, p.work_end))

    # ---- focus-shield
    async def _focus(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        if owner_for_focus_shield(await self.env.focus_shield.notify_via()) != "assistant":
            return []  # the app pops these up itself (or its setting is unreadable): speaking too would double up
        st = await self.env.focus_shield.status()
        day = local.date()
        end = datetime.combine(day + timedelta(days=1), datetime.min.time(), TZ).timestamp()
        out = []
        for name in (st.get("distraction") or {}).get("over_limit") or []:
            line, generic = text.focus_limit(str(name))
            out.append(
                Candidate(
                    key=f"focus.limit:{str(name)[:40]}:{day}", kind="focus.limit", importance=2, line=line,
                    generic_line=generic, due_utc=now, expires_utc=end, detail=line,
                )
            )  # fmt: skip
        return out

    async def _pace(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        if local.hour * 60 + local.minute < _hm(cfg.pace_time):
            return []
        st = await self.env.focus_shield.status()
        end = datetime.combine(local.date() + timedelta(days=1), datetime.min.time(), TZ).timestamp()
        return [s for s in suggest.pace_suggestions(st, local.date(), now, end) if cfg.kind_on(s.kind)]

    # ---- business-hub
    async def _followups(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        if local.hour * 60 + local.minute < _hm(cfg.followup_digest_time):
            return []
        today = local.date()
        rows = await self.env.business_hub.tasks(
            status="open", due_on_or_before=(today - timedelta(days=1)).isoformat(), limit=50
        )
        mine = [
            t for t in rows
            if t.get("kind", "follow_up") == "follow_up" and str(t.get("due_date") or "9999") < today.isoformat()
        ]  # fmt: skip
        if not mine:
            return []
        line, generic, detail = text.followups(len(mine), str(mine[0].get("title", "")))
        end = datetime.combine(today + timedelta(days=1), datetime.min.time(), TZ).timestamp()
        return [
            Candidate(
                key=f"followup.overdue:{today}",
                kind="followup.overdue",
                importance=2,
                line=line,
                generic_line=generic,
                due_utc=now,
                expires_utc=end,
                names=True,
                detail=detail,
            )  # fmt: skip
        ]

    async def _deadlines(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        today = local.date()
        out = []
        for a in await self.env.business_hub.applications(limit=50):
            dl = a.get("deadline_date")
            if not dl or str(a.get("status", "")).lower() in DONE_STATUSES:
                continue
            try:
                left = (date.fromisoformat(str(dl)[:10]) - today).days
            except ValueError:
                continue
            if left not in DEADLINE_DAYS:
                continue
            program = f"{a.get('program', '')} {a.get('cycle_label') or ''}".strip()
            line, generic = text.deadline(left, program)
            end = datetime.combine(today + timedelta(days=1), datetime.min.time(), TZ).timestamp()
            out.append(
                Candidate(
                    key=f"deadline.application:{a.get('id', program)}:{dl}:{left}", kind="deadline.application",
                    importance=3 if left <= 1 else 2, line=line, generic_line=generic, due_utc=now,
                    expires_utc=end, names=True, detail=line,
                )
            )  # fmt: skip
        return out

    # ---- assistant tables
    async def _briefing(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        if local.hour * 60 + local.minute < _hm(self.briefing_time()):
            return []
        day = local.date().isoformat()
        if self.store.get(f"briefing.spoken:{day}") is not None or (
            self.interacted_today() and local.hour < 13
        ):
            return []  # the spoken briefing covers the day once the user is here (and says it better)
        r = self.conn.execute("SELECT summary_json FROM briefings WHERE date=?", (day,)).fetchone()
        if not r:
            return []
        try:
            lines = [text.speakable(str(x), 20) for x in json.loads(r["summary_json"])][:5]
        except ValueError:
            lines = []
        end = datetime.combine(local.date() + timedelta(days=1), datetime.min.time(), TZ).timestamp()
        return [
            Candidate(
                key=f"briefing.daily:{day}",
                kind="briefing.daily",
                importance=2,
                line=text.BRIEFING,
                generic_line=text.BRIEFING,
                due_utc=now,
                expires_utc=end,
                names=True,
                detail=" ".join(f"{x}." for x in lines if x),
            )  # fmt: skip
        ]

    def _existing(self, key: str, make: Callable[[Any], Candidate]) -> tuple[bool, list[Candidate]]:
        """(True, [...]) when the key is already known: a pending row is re-offered from its stored text (no new app
        calls), any other state means it was handled and nothing is offered."""
        row = self.store.get(key)
        if row is None:
            return False, []
        return True, [make(row)] if row.state == PENDING else []

    @staticmethod
    def _from_row(r: Any) -> Candidate:
        p = r.payload
        return Candidate(
            key=r.key, kind=r.kind, importance=r.importance, line=str(p.get("_line", "")),
            generic_line=str(p.get("_generic", "")), due_utc=r.due_utc,
            expires_utc=None if r.expires_utc is None else float(r.expires_utc), names=bool(p.get("_names")),
            detail=str(p.get("_detail", "")), suggestion=bool(p.get("_suggestion")), payload=p,
        )  # fmt: skip

    async def _spoken_briefing(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        """First voice interaction of the day, after the briefing time, before 13:00, outside quiet hours."""
        minute = local.hour * 60 + local.minute
        qs, qe = self.quiet()
        if (
            not self.interacted_today()
            or not _hm(self.briefing_time()) <= minute < 13 * 60
            or in_quiet(minute, qs, qe)
        ):
            return []
        key = f"briefing.spoken:{local.date().isoformat()}"
        known, out = self._existing(key, self._from_row)
        if known:
            return out
        old = self.store.get(f"briefing.daily:{local.date().isoformat()}")
        if old is not None and old.state in ("spoken", "acked"):
            return []  # the ready notice was already heard this morning
        b = await briefing.morning(
            self.env, now, TZ, speak_balance=cfg.speak_balance, speak_private=cfg.speak_balance_private
        )
        end = datetime.combine(local.date(), datetime.min.time(), TZ).timestamp() + 13 * 3600
        return [
            Candidate(
                key=key,
                kind="briefing.spoken",
                importance=2,
                line=b.line,
                generic_line=b.generic,
                due_utc=now,
                expires_utc=end,
                names=b.has_names,
                detail=b.line,
            )  # fmt: skip
        ]

    async def _tomorrow(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        """One suggestion at the pace time: tomorrow's deadlines, answered with yes (read them) or not now."""
        minute = local.hour * 60 + local.minute
        qs, qe = self.quiet()
        if minute < _hm(cfg.pace_time) or in_quiet(minute, qs, qe):
            return []
        key = f"suggest.tomorrow:{local.date().isoformat()}"
        known, out = self._existing(key, self._from_row)
        if known:
            return out
        t = await briefing.tomorrow(self.env)
        if t.count < 1:
            return []
        line = briefing.tomorrow_line(t)
        end = datetime.combine(local.date(), datetime.min.time(), TZ).timestamp() + _hm(qs) * 60
        return [
            Candidate(
                key=key,
                kind="suggest.tomorrow",
                importance=2,
                line=line,
                generic_line=line,
                due_utc=now,
                expires_utc=end,
                names=True,
                detail=briefing.tomorrow_detail(t),
                suggestion=True,
                payload={"rule": "suggest.tomorrow"},
            )  # fmt: skip
        ]

    async def _approvals(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        rows = self.conn.execute(
            "SELECT id, created_utc FROM actions WHERE status='proposed' AND created_utc>=? ORDER BY created_utc LIMIT 10",
            (int(now - 1800),),
        ).fetchall()
        return [
            Candidate(
                key=f"approval.pending:{r['id']}",
                kind="approval.pending",
                importance=2,
                line=text.APPROVAL,
                generic_line=text.APPROVAL,
                due_utc=r["created_utc"],
                expires_utc=r["created_utc"] + 1800,
                detail="It is on screen.",
            )  # fmt: skip
            for r in rows
        ]

    async def _routines(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        if not cfg.speak_routine_results:
            return []  # routines send their own desktop notification; speaking is opt-in
        rows = self.conn.execute(
            "SELECT rr.id, rr.ts, r.name FROM routine_runs rr JOIN routines r ON r.id=rr.routine_id "
            "WHERE rr.ts>=? AND rr.status='ok' ORDER BY rr.ts LIMIT 10",
            (int(now - 600),),
        ).fetchall()
        out = []
        for r in rows:
            line, generic = text.routine(str(r["name"]))
            out.append(
                Candidate(
                    key=f"routine.result:{r['id']}", kind="routine.result", importance=2, line=line,
                    generic_line=generic, due_utc=r["ts"], expires_utc=r["ts"] + 1800, detail=line, names=True,
                )
            )  # fmt: skip
        return out

    # ---- vitalis: counts only
    async def _health(self, now: float, local: datetime, cfg: AnnounceSettings) -> list[Candidate]:
        d = await self.env.vitalis.today()
        n = (
            len(d.get("notifications") or [])
            + len(d.get("due_reminders") or [])
            + int(d.get("proposals_pending") or 0)
        )
        del d  # nothing else is read or kept
        if n <= 0:
            return []
        return [
            Candidate(
                key=f"health.nudge:{local.date()}",
                kind="health.nudge",
                importance=2,
                line=text.NEUTRAL_HEALTH,
                generic_line=text.NEUTRAL_HEALTH,
                due_utc=now,
                privacy="health",
            )  # fmt: skip
        ]
