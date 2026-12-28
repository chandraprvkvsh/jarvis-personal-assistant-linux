"""The announcer: a 60 s tick that probes, applies the policy and delivers; plus the response-window handlers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

from personal_assistant.announce import briefing, budget, grammar, suggest, text
from personal_assistant.announce.deliver import ClientRegistry, SpeechClient
from personal_assistant.announce.models import (
    ACKED,
    EXPIRED,
    KINDS,
    MUTED,
    NOTIFIED,
    PENDING,
    QUEUED,
    SNOOZED,
    SOURCE_OF,
    SPOKEN,
    SUPPRESSED,
    Action,
    AnnounceSettings,
    Candidate,
    Decision,
    Facts,
    SysState,
)
from personal_assistant.announce.ownership import reminder_owner
from personal_assistant.announce.policy import FOOTER, MAX_COALESCED, coalesce, decide, in_quiet
from personal_assistant.announce.probe import Probe
from personal_assistant.announce.store import (
    AnnouncementStore,
    Row,
    RuntimeState,
    load_settings,
    save_settings,
)
from personal_assistant.announce.sysstate import SystemProbe
from personal_assistant.config import assistant_name, user_tz
from personal_assistant.data.db import audit
from personal_assistant.proactive import delivery as pdelivery
from personal_assistant.proactive import policy as ppolicy
from personal_assistant.proactive.gate import ProactiveGate

log = logging.getLogger("personal_assistant.announce")
TZ = user_tz()
TICK_S = 60
SYS_CACHE_S = 30
SUGGEST_COOLDOWN_S = 24 * 3600
ANNOUNCED_WINDOW_S = 6 * 3600  # how long a fired reminder stays "that reminder" (router.FIRED_WINDOW_S)
NO_OUTPUT = "no output"  # queued and not shown yet: the notification is tried again, see RETRY_AFTER_S
UNCONFIRMED = (
    "notification not confirmed"  # it may be on screen: never notified again, only read out in the digest
)
# said aloud twice, never answered, and no notification could be shown: told once more when the user is back
MISSED = "missed: not answered and not shown"
MISSED_HOLD_S = 3600  # with no word heard from the user it joins the ordinary digest after this long
# Waits after the 1st, 2nd, ... failed notification of a row; after the last one it is never notified again (a notifier
# that shows the message and still reports a failure must not repeat it for ever). The row stays queued for the digest.
RETRY_AFTER_S = (60, 60, 300, 900, 3600)
TEST_LINE = "This is a test announcement from your assistant."


@dataclass
class Context:
    """What the last utterance announced; the response window acts on it."""

    keys: list[str]
    deadline: float
    suggestion: dict[str, Any] | None = None  # {"rule", "call", "key"}
    suggestion_open: bool = False
    digest: bool = False


@dataclass
class TickReport:
    spoken: list[str] = field(default_factory=list)
    notified: list[str] = field(default_factory=list)
    queued: list[str] = field(default_factory=list)
    failed_sources: list[str] = field(default_factory=list)
    decisions: dict[str, str] = field(default_factory=dict)


def _planner_ref(payload: dict[str, Any]) -> dict[str, int] | None:
    """How the Planner tools name the reminder behind an announcement: its occurrence, or (fired by the
    announcer because no reminder clock had picked it up) the reminder itself. None when it names neither."""
    iid, rid = payload.get("instance_id"), payload.get("reminder_id")
    if isinstance(iid, int):
        return {"instance_id": iid}
    return {"reminder_id": rid} if isinstance(rid, int) else None


class AnnouncerService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        env: Any,
        *,
        app_settings: Any,
        assistant: Any = None,
        notifier: Any = None,
        clients: ClientRegistry | None = None,
        sysprobe: SystemProbe | None = None,
        clock: Callable[[], float] = time.time,
        briefing_cfg: Callable[[], dict[str, Any]] | None = None,
        tick_s: float = TICK_S,
    ) -> None:
        self.conn, self.env, self.app_settings = conn, env, app_settings
        self.assistant, self.notifier = assistant, notifier
        self.clients = clients or ClientRegistry()
        self.sysprobe = sysprobe or SystemProbe()
        self.clock, self.tick_s = clock, tick_s
        self.briefing_cfg = briefing_cfg or (
            lambda: {"time": "07:30", "quiet_start": "22:00", "quiet_end": "07:00"}
        )
        self.store, self.state = AnnouncementStore(conn), RuntimeState(conn)
        self.pgate = ProactiveGate(conn, clock, TZ)  # the interruption budget (proactive/)
        self.probe = Probe(
            env, conn, clock=clock, source_enabled=self._source_enabled,
            briefing_time=lambda: str(self.briefing_cfg().get("time", "07:30")),
            quiet=self._quiet, interacted_today=self.interacted_today,
        )  # fmt: skip
        self._interacted_day: str | None = None
        self._last_interaction: float | None = None
        self.ctx: Context | None = None
        self.last_sys = SysState()
        self._sys_at: float | None = None
        self.last_report = TickReport()
        self._owner_at: tuple[float, str] | None = None  # (checked at, who notifies Planner reminders)
        self.clock_watch: Callable[[], Any] | None = None  # restarts the reminder clock (limited), per tick
        if hasattr(env, "announced_reminders"):  # the router's "snooze that" / "done" asks what Jarvis fired
            env.announced_reminders = self.announced_reminders

    def announced_reminders(
        self, window_s: float = ANNOUNCED_WINDOW_S, *, answered: bool = False
    ) -> list[dict[str, Any]]:
        """Planner reminders this announcer spoke or notified in the last `window_s` (its own clock) that nobody has
        answered yet, newest first: `instance_id` (None when the Planner's clock had not picked it up), `reminder_id`,
        `due_utc`. Acknowledged, snoozed and muted ones are not listed. A missed-while-off summary stands for the
        reminders it covered. `answered`: every one that was delivered, handled since or not."""
        rows = self.conn.execute(
            "SELECT key, due_utc, payload_json FROM announcements WHERE kind='reminder.due' AND (state IN(?,?) OR ?) "
            "AND last_delivered_utc>=? ORDER BY last_delivered_utc DESC, due_utc DESC LIMIT ?",
            (SPOKEN, NOTIFIED, int(answered), int(self.clock() - window_s), 200 if answered else 20),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            covered = self.conn.execute(
                "SELECT due_utc, payload_json FROM announcements WHERE kind='reminder.due' "
                "AND json_extract(payload_json,'$.summary')=? ORDER BY due_utc DESC LIMIT 20",
                (r["key"],),
            ).fetchall()
            for x in covered or [r]:
                try:
                    p = json.loads(x["payload_json"] or "{}")
                except ValueError:
                    continue
                iid, rid = p.get("instance_id"), p.get("reminder_id")
                if isinstance(iid, int) or isinstance(rid, int):
                    out.append({
                        "instance_id": iid if isinstance(iid, int) else None,
                        "reminder_id": rid if isinstance(rid, int) else None, "due_utc": int(x["due_utc"]),
                    })  # fmt: skip
        return out

    # ---- settings
    def settings(self) -> AnnounceSettings:
        return load_settings(self.conn)

    def update_settings(self, patch: dict[str, Any]) -> AnnounceSettings:
        cur = self.settings().model_dump()
        for k, v in patch.items():
            if k not in cur or v is None:
                continue
            if k in {"kinds", "budget"} and isinstance(v, dict):
                cur[k] = {**cur[k], **v}
            else:
                cur[k] = v
        new = AnnounceSettings.model_validate(cur)  # raises ValueError on a bad value
        save_settings(self.conn, new, int(self.clock()))
        return new

    def _source_enabled(self, source: str) -> bool:
        pol = self.app_settings.get_sync().sources.get(source)
        return pol is None or pol.enabled

    # ---- first interaction of the day (the spoken briefing waits for it)
    def _today(self) -> str:
        return datetime.fromtimestamp(self.clock(), TZ).date().isoformat()

    def note_interaction(self) -> None:
        self._interacted_day = self._today()
        self._last_interaction = self.clock()  # only gated utterances arrive here, never an echo or a TV

    def interacted_today(self) -> bool:
        return self._interacted_day == self._today()

    # ---- interrupt budget: what was learned from "not now" and friends, shown and resettable on the settings page
    def learned_view(self) -> list[dict[str, Any]]:
        return budget.view(self.state.learned(self.clock()), self.settings().budget.kind_per_day)

    def reset_learned(self, kind: str | None = None) -> None:
        self.state.reset_learned(self.clock(), kind)

    def _learn(self, kinds: Any, positive: bool, why: str) -> None:
        now = self.clock()
        for k in set(kinds):
            self.state.learn(k, positive, now, why)

    def _kind_caps(self, base: int, rt: dict[str, Any]) -> dict[str, int]:
        return {k: budget.cap(base, rt["learn"].get(k)) for k in KINDS if budget.learnable(k)}

    # ---- response window
    def window_open(self) -> bool:
        return self.ctx is not None and self.clock() <= self.ctx.deadline

    def suggestion_pending(self) -> bool:
        return self.window_open() and self.ctx is not None and self.ctx.suggestion_open

    # ---- the tick
    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.tick()
            except Exception as exc:  # the loop must survive anything
                log.warning("announce tick failed: %s", type(exc).__name__)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), self.tick_s)

    async def tick(self) -> TickReport:
        now = self.clock()
        rep = TickReport()
        self.last_report = rep
        if self.clock_watch is not None:  # keep the Planner's reminder clock alive (restart-limited)
            try:
                await asyncio.to_thread(self.clock_watch)
            except Exception as exc:
                log.info("reminder clock watch failed: %s", type(exc).__name__)
        cfg = self.settings()
        self.clients.allow_unacked = cfg.allow_unacked_clients
        kill = self.app_settings.get_sync().kill_switch
        if kill or not cfg.enabled:
            return rep
        self._close_stale_suggestion(now)
        cands, rep.failed_sources = await self.probe.collect(cfg)
        digest_c = await self._digest_candidate(cfg, now)
        if digest_c is not None:
            cands = [*cands, digest_c]
        observed = {c.key for c in cands}
        for c in cands:
            self.store.upsert(c, now)
        rows = self._evaluable(observed, now)
        if rows or self.store.queued():  # desktop state is only probed when something might be announced
            await self._refresh_sys(cfg, now)
        rt = self.state.snapshot(now)
        qs, qe = self._quiet()
        local = datetime.fromtimestamp(now, TZ)
        kind_caps = self._kind_caps(cfg.budget.kind_per_day, rt)
        paused = self._voice_paused()

        def facts(row: Row | None = None, *, rule_kind: str = "") -> Facts:
            return Facts(
                now=now, local_hour_min=local.hour * 60 + local.minute, kill_switch=kill, settings=cfg,
                quiet_start=qs, quiet_end=qe, sys=self.last_sys, turn_active=self.clients.any_busy(),
                wait_since=None if row is None or row.wait_since_utc is None else float(row.wait_since_utc),
                spoken_log=tuple(rt["spoken_log"]), source_spoken={k: tuple(v) for k, v in rt["spoken_src"].items()},
                dnd_until=float(rt["dnd_until"]),
                muted_until=rt["muted"], state=None if row is None else row.state,
                deliveries=0 if row is None else row.deliveries,
                last_delivered=None if row is None or row.last_delivered_utc is None else float(row.last_delivered_utc),
                not_before=None if row is None or row.not_before_utc is None else float(row.not_before_utc),
                suggestions_today=len(rt["suggest_shown"]), voice_paused=paused,
                suggestion_cooldown_until=float(rt["suggest_cooldown"].get(rule_kind, 0.0)),
                kind_spoken={k: tuple(v) for k, v in rt["spoken_kind"].items()}, kind_caps=kind_caps,
            )  # fmt: skip

        speak: list[tuple[Row, Decision]] = []
        for row in rows:
            cd, fct = self._candidate(row), facts(row, rule_kind=row.kind)
            d = self._proactive(row, cd, decide(cd, fct), fct, now)
            rep.decisions[row.key] = f"{d.action.value}:{d.rule}"
            await self._apply(row, d, rep, speak, now)

        await self._retry_unshown(rep, now, facts)
        digest = await self._digest(facts(), cfg, rep, now)
        await self._deliver_batch(speak, digest, cfg, rep, now)
        self.store.prune(now)
        return rep

    async def _refresh_sys(self, cfg: AnnounceSettings, now: float) -> None:
        if self._sys_at is not None and now - self._sys_at < SYS_CACHE_S:
            return
        self.last_sys = await asyncio.to_thread(
            self.sysprobe.snapshot, ignore_apps=cfg.meeting_ignore_apps, headphones=cfg.headphones
        )
        self._sys_at = now

    def _quiet(self) -> tuple[str, str]:
        b = self.briefing_cfg()
        return str(b.get("quiet_start", "22:00")), str(b.get("quiet_end", "07:00"))

    def _evaluable(self, observed: set[str], now: float) -> list[Row]:
        rows: list[Row] = []
        for r in self.store.by_state(PENDING):
            if r.key in observed or r.not_before_utc is not None:
                rows.append(r)
            elif r.expires_utc is not None and now > r.expires_utc:
                self.store.transition(r.key, "expired", reason="gone and expired")
        for r in self.store.by_state(SPOKEN):  # one re-announce of an unacknowledged importance 3
            if r.importance == 3 and r.key in observed and r.deliveries in (1, 2):
                rows.append(r)
        return rows

    @staticmethod
    def _candidate(r: Row) -> Candidate:
        p = r.payload
        return Candidate(
            key=r.key, kind=r.kind, importance=r.importance, line=str(p.get("_line", "")),
            generic_line=str(p.get("_generic", "")), due_utc=r.due_utc,
            expires_utc=None if r.expires_utc is None else float(r.expires_utc),
            privacy=r.privacy,  # type: ignore[arg-type]
            names=bool(p.get("_names")), payload=p, detail=str(p.get("_detail", "")),
            suggestion=bool(p.get("_suggestion")),
        )  # fmt: skip

    async def _apply(
        self, row: Row, d: Decision, rep: TickReport, speak: list[tuple[Row, Decision]], now: float
    ) -> None:
        a, k = d.action, row.key
        if (
            d.rule != 2 and a != Action.WAIT
        ):  # a new round (first time, or due again after a snooze): new tries
            self._forget_failures(row)
        if a == Action.SPEAK:
            speak.append((row, d))
        elif a == Action.WAIT:
            if d.rule == 9:
                self.store.set_wait_since(k, now)
        elif a in (Action.DROP, Action.EXPIRE):
            if d.new_state and d.new_state != row.state:
                self.store.transition(k, d.new_state, reason=d.reason)
        elif a == Action.QUEUE:
            self.store.transition(k, QUEUED, reason=d.reason)
            rep.queued.append(k)
        elif a == Action.NOTIFY:
            if d.rule == 2 and not self._may_notify(row, now):
                return  # health stays pending after a failed notification: its next try is not due yet
            sent = await self._notify(self._candidate(row), d)
            if not sent:  # nobody was told, as far as we know: never mark it delivered
                if d.rule == 3:  # said to an empty room, most likely: never dropped without a word
                    row.payload["_missed_at"] = now
                    self.store.set_payload(k, row.payload)
                    self.store.transition(k, QUEUED, reason=MISSED, channel=None)
                    rep.queued.append(k)
                elif d.rule == 2 and not self._count_failure(row, sent, now):
                    # health with no try left (never queued: the digest is spoken)
                    self.store.delivered(k, d.new_state or NOTIFIED, "none", now, UNCONFIRMED)
                elif d.rule != 2:  # health with a try left stays pending
                    self._queue_unshown(row, sent, now)
                    rep.queued.append(k)
            elif d.new_state == QUEUED:  # quiet hours: notified now, also joins the morning digest
                self.store.transition(k, QUEUED, reason=d.reason, channel="notification")
                rep.queued.append(k)
            else:
                self.store.delivered(k, d.new_state or NOTIFIED, "notification", now, d.reason)
                rep.notified.append(k)
            if sent:
                self._digest_delivered(row, now)

    async def _reminder_owner(self) -> str:
        """ "app" while the Planner's reminder daemon beats (it sends the one desktop notification), else
        "assistant". Read at most every 30 s; an unreadable heartbeat means the assistant notifies (never neither)."""
        now = self.clock()
        if self._owner_at is not None and now - self._owner_at[0] < 30:
            return self._owner_at[1]
        fn = getattr(getattr(self.env, "momentum", None), "reminder_clock_age", None)
        try:
            age = await fn() if fn is not None else None
        except Exception:
            age = None
        who = reminder_owner(age)
        self._owner_at = (now, who)
        return who

    async def _notify(self, c: Candidate, d: Decision) -> bool | None:
        """True: shown (or the Planner daemon shows it). False: not shown. None: cannot tell, so never send it again."""
        if c.kind == "reminder.due" and await self._reminder_owner() == "app":
            return True  # the Planner daemon raised (or is raising) this reminder's one desktop notification
        if self.notifier is None:
            return False
        body = c.generic_line if d.generic else c.line
        urgency = "normal" if c.importance >= 2 else "low"
        try:
            sent = await asyncio.to_thread(self.notifier.notify, assistant_name(), body, urgency=urgency)
        except Exception:
            return None
        return None if sent is None else bool(sent)

    @staticmethod
    def _may_notify(r: Row, now: float, what: str = "_notify") -> bool:
        """Whether the row's notification (`what`="_digest": the digest's, for this row) has a try left and it is time."""
        tries = int(r.payload.get(f"{what}_tries", 0))
        return tries <= len(RETRY_AFTER_S) and now >= float(r.payload.get(f"{what}_next", 0))

    def _count_failure(self, r: Row, sent: bool | None, now: float, what: str = "_notify") -> bool:
        """Remember a notification that was not confirmed (kept in the row, so a restart does not start again).
        Returns whether another try is left; there is none when it may have been shown (`sent` is None)."""
        tries = int(r.payload.get(f"{what}_tries", 0)) + 1
        left = sent is False and tries <= len(RETRY_AFTER_S)
        r.payload[f"{what}_tries"] = tries if left else len(RETRY_AFTER_S) + 1
        r.payload[f"{what}_next"] = now + (RETRY_AFTER_S[tries - 1] if left else 0)
        self.store.set_payload(r.key, r.payload)
        return left

    def _forget_failures(self, r: Row) -> None:
        old = [k for k in r.payload if k.startswith(("_notify_", "_digest_"))]
        if old:
            for k in old:
                del r.payload[k]
            self.store.set_payload(r.key, r.payload)

    def _queue_unshown(self, r: Row, sent: bool | None, now: float) -> None:
        self._count_failure(r, sent, now)
        self.store.transition(r.key, QUEUED, reason=UNCONFIRMED if sent is None else NO_OUTPUT, channel=None)

    async def _retry_unshown(self, rep: TickReport, now: float, facts: Callable[[Row], Facts]) -> None:
        """A queued row whose notification failed is tried again (RETRY_AFTER_S), under the same policy as the first
        time: not in Do Not Disturb, behind a lock or for a muted or disabled kind, and generic when the text must hide."""
        for r in self.store.queued():
            if r.reason != NO_OUTPUT or r.channel is not None or not self._may_notify(r, now):
                continue
            if self._drop_if_stale(r, now):
                continue
            f = facts(r)
            quiet = in_quiet(f.local_hour_min, f.quiet_start, f.quiet_end)
            if f.sys.dnd or f.dnd_until > now:
                continue
            if quiet and ppolicy.priority_of_kind(r.kind) is not ppolicy.Priority.P0:
                continue  # the proactive policy holds these until quiet hours end
            c = self._candidate(r)
            d = decide(
                replace(c, expires_utc=None), f
            )  # staleness was judged above: a user-set reminder has none
            if d.action == Action.DROP and d.new_state:
                self.store.transition(r.key, d.new_state, reason=d.reason)
            # SPEAK, or a wait for a quiet moment to speak: a silent notification does not need to wait
            if d.action not in (Action.NOTIFY, Action.SPEAK) and not (
                d.action == Action.WAIT and d.rule == 9
            ):
                continue
            hide = d.generic or f.settings.privacy_mode or not f.sys.screen_private
            sent = await self._notify(c, replace(d, generic=hide))
            if not sent:
                self._queue_unshown(r, sent, now)
                continue
            if quiet:  # still joins the morning digest
                self.store.transition(r.key, QUEUED, channel="notification")
            else:
                self.store.delivered(r.key, NOTIFIED, "notification", now, "shown on retry")
                self._digest_delivered(r, now)
            rep.notified.append(r.key)

    # ---- digest of queued items (DND, locked, quiet hours, no output)
    async def _digest(
        self, f: Facts, cfg: AnnounceSettings, rep: TickReport, now: float
    ) -> tuple[Candidate, list[Row]] | None:
        rows = [
            r for r in self.store.queued() if not self._drop_if_stale(r, now) and not self._still_away(r, now)
        ]
        if not rows:
            return None
        s = self.last_sys
        if (
            in_quiet(f.local_hour_min, f.quiet_start, f.quiet_end)
            or s.dnd is not False  # unknown counts as not clear
            or s.locked is not False
            or s.meeting is not False
            or f.dnd_until > now
        ):
            return None
        return self._queued_digest(rows, cfg, now), rows

    def _still_away(self, r: Row, now: float) -> bool:
        """A missed reminder waits until the user is heard again (or MISSED_HOLD_S), so it is not said to nobody."""
        if r.reason != MISSED:
            return False
        at = float(r.payload.get("_missed_at", 0))
        return now - at < MISSED_HOLD_S and (self._last_interaction is None or self._last_interaction <= at)

    def _queued_digest(self, rows: list[Row], cfg: AnnounceSettings, now: float) -> Candidate:
        counts: dict[str, int] = {}
        missed = [r for r in rows if r.reason == MISSED][:MAX_COALESCED]
        for r in rows:
            if r in missed:
                continue
            label = KINDS.get(r.kind, (r.kind, True))[0]
            counts[label] = counts.get(label, 0) + 1
        told = [f"You missed this at {datetime.fromtimestamp(r.due_utc, TZ):%H:%M}." for r in missed]
        rest = [text.digest_line(counts)] if counts else []
        line = " ".join(
            [*(f"{t} {self._row_text(r, cfg)}" for t, r in zip(told, missed, strict=True)), *rest]
        )
        generic = " ".join(
            [*(f"{t} {r.payload.get('_generic', '')}" for t, r in zip(told, missed, strict=True)), *rest]
        )
        names = any(r.payload.get("_names") for r in rows)
        return Candidate(
            key=f"digest:{int(now)}", kind="digest", importance=2, line=line, generic_line=generic, due_utc=now,
            expires_utc=None, names=names, detail=" ".join(self._row_text(r, cfg) for r in rows)[:600],
        )  # fmt: skip

    def _drop_if_stale(self, r: Row, now: float) -> bool:
        """A queued nudge past its valid_until (expires_utc) is dropped, never read out late."""
        owner_set = (
            ppolicy.priority_of_kind(r.kind) is ppolicy.Priority.P0 and r.kind not in ppolicy.EMERGENCY_KINDS
        )
        if (
            owner_set
        ):  # a user-set reminder already reached them as a silent notification; the digest still lists it
            return False
        if r.expires_utc is not None and now > r.expires_utc:
            self.store.transition(r.key, EXPIRED, reason=ppolicy.STALE_REASON)
            return True
        return False

    # ---- proactive policy: interruption budget, quiet hours, ONE daily digest (see proactive/)
    def _proactive(self, row: Row, c: Candidate, d: Decision, f: Facts, now: float) -> Decision:
        """Applied to every decision that would interrupt the user (speech or notification). Pure policy lives in
        proactive/policy.py; this only maps its verdict onto announcer decisions."""
        ps = self.pgate.settings()
        if (
            ps.digest_enabled
            and row.kind in pdelivery.REPLACED_KINDS
            and d.action in (Action.SPEAK, Action.NOTIFY)
        ):
            return Decision(Action.DROP, 10, pdelivery.REPLACED_REASON, SUPPRESSED)  # there is ONE digest
        if (
            d.action not in (Action.SPEAK, Action.NOTIFY)
            or d.rule == 2
            or row.kind in (pdelivery.KIND, "digest")
        ):
            return d
        quiet = in_quiet(f.local_hour_min, f.quiet_start, f.quiet_end)
        emergency = row.kind in ppolicy.EMERGENCY_KINDS
        n = ppolicy.Nudge(row.key, ppolicy.priority_of_kind(row.kind), emergency, row.expires_utc)
        v = self.pgate.admit(n, quiet=quiet, now=now)
        if v is ppolicy.Verdict.DROP_STALE:
            return Decision(Action.EXPIRE, 4, ppolicy.STALE_REASON, EXPIRED)
        if v is ppolicy.Verdict.DELIVER:
            if (
                emergency and quiet
            ):  # an emergency speaks through quiet hours (other rules, e.g. a meeting, still apply)
                return decide(c, replace(f, quiet_start="00:00", quiet_end="00:00"))
            return d
        if v is ppolicy.Verdict.DELIVER_SILENT:
            return d  # a user-set reminder in quiet hours: the policy's quiet rule already makes it a notification
        if c.suggestion:
            return Decision(Action.WAIT, 10, "held by the proactive policy, suggestion waits")
        if (
            v is ppolicy.Verdict.HOLD_BUDGET
        ):  # never QUEUED: the queued-items digest would speak it a minute later
            return Decision(Action.DROP, 10, ppolicy.HELD_REASON, SUPPRESSED)
        return Decision(Action.QUEUE, 5, ppolicy.QUIET_REASON, QUEUED)

    async def _digest_candidate(self, cfg: AnnounceSettings, now: float) -> Candidate | None:
        """The day's ONE digest, composed once at the chosen time. The row key is per local day, so a restart (or a
        second tick) can never create a second one; a row still pending is re-observed until it is delivered or stale."""
        ps = self.pgate.settings()
        if not ps.digest_enabled:
            return None
        row = self.store.get(pdelivery.key_for(now, TZ))
        if row is not None:
            return self._candidate(row) if row.state == PENDING else None
        if not pdelivery.is_due(now, TZ, ps.digest_time):
            return None
        qs, qe = self._quiet()
        local = datetime.fromtimestamp(now, TZ)
        if in_quiet(local.hour * 60 + local.minute, qs, qe):
            return None  # composed when quiet hours end
        d = await self._compose_digest(cfg, now)
        return pdelivery.candidate(d, now, TZ)

    async def _compose_digest(self, cfg: AnnounceSettings, now: float) -> Any:
        from personal_assistant.proactive.digest import (
            build_digest,  # lazy: proactive.digest imports announce.text
        )
        from personal_assistant.proactive.sources import gather as gather_digest

        src = await gather_digest(
            self.env, now, TZ, conn=self.conn, speak_balance=cfg.speak_balance,
            speak_private=cfg.speak_balance and cfg.speak_balance_private,
        )  # fmt: skip
        d = build_digest(now, src)
        self._digest_guard_audit(d)
        return d

    def _digest_guard_audit(self, d: Any) -> None:
        """The ids-only audit row for a digest the screen replaced (crisis card, or counts only)."""
        if getattr(d, "guard", None) is None:
            return
        from personal_assistant.proactive import guard

        guard.record(self.conn, guard.Hit(d.guard, d.guard_family or "unknown", d.guard_script or "other"))

    def _digest_delivered(self, r: Row, now: float) -> None:
        """The daily digest reached the user: only now are the ritual prompts it carried marked as shown.
        Composition, previews, on-demand digests and suppressed or never-delivered digests use nothing up."""
        ids = r.payload.get("rituals") if r.kind == pdelivery.KIND else None
        if not isinstance(ids, list) or not ids:
            return
        from personal_assistant import rituals

        try:
            rituals.commit_delivered([str(i) for i in ids], datetime.fromtimestamp(now, TZ))
        except (
            Exception
        ) as e:  # a broken ritual store must not break delivery; named by type only (no content)
            log.warning("digest: could not mark ritual prompts as shown (%s)", type(e).__name__)

    async def digest_now(self) -> tuple[str, str]:
        """(full text, counts-only text) for "digest now" / "good morning briefing". The user asked, so budget and quiet
        hours do not apply; the generic text is for guests and speakers. Nothing is stored or sent to a model, and no
        ritual prompt is used up: the scheduled digest still carries them."""
        cfg, now = self.settings(), self.clock()
        await self._refresh_sys(cfg, now)
        d = await self._compose_digest(cfg, now)
        return d.speak_text, d.generic_text

    def _row_text(self, r: Row, cfg: AnnounceSettings) -> str:
        p = r.payload
        generic = cfg.privacy_mode or (
            bool(p.get("_names")) and cfg.headphones_only_names and not self.last_sys.headphones
        )
        return str(p.get("_generic" if generic else "_line", ""))

    # ---- delivery
    async def _deliver_batch(
        self, speak: list[tuple[Row, Decision]], digest: tuple[Candidate, list[Row]] | None,
        cfg: AnnounceSettings, rep: TickReport, now: float,
    ) -> None:  # fmt: skip
        normal = [(r, d) for r, d in speak if not r.payload.get("_suggestion")]
        dig = [x for x in normal if x[0].kind == pdelivery.KIND]
        if dig:  # the digest is read on its own, never merged into "Two things: ..."
            normal = dig[:1]
        sugs = [(r, d) for r, d in speak if r.payload.get("_suggestion")]
        digest_rows: list[Row] = []
        dig_dec: Decision | None = None
        if digest is not None:
            dc, digest_rows = digest
            dig_dec = decide(dc, self._digest_facts(now, cfg))
            if dig_dec.action == Action.NOTIFY:
                # rows with a notification of their own to retry (or one that may be on screen) are not notified twice
                told = [
                    r for r in digest_rows
                    if r.reason not in (NO_OUTPUT, UNCONFIRMED) and self._may_notify(r, now, "_digest")
                ]  # fmt: skip
                if told:
                    if len(told) != len(digest_rows):
                        dc = self._queued_digest(told, cfg, now)
                    sent = await self._notify(dc, dig_dec)
                    for r in told:
                        if sent:
                            self.store.delivered(r.key, NOTIFIED, "notification", now, "digest")
                            self._digest_delivered(r, now)
                        else:  # only the digest is tried again: the row keeps its own reason
                            self._count_failure(r, sent, now, "_digest")
                    if sent:
                        rep.notified.append(dc.key)
                dig_dec = None
            elif dig_dec.action != Action.SPEAK:
                dig_dec = None
        if dig_dec is None:
            digest_rows = []
        lines: list[str] = []
        if digest is not None and dig_dec is not None:
            lines.append(digest[0].line)
        # The most important items are read first (the sort is stable, so equals keep their order), the same
        # sentence is read once ("An approval is waiting." for three cards), and an item whose line does not fit in
        # the utterance is not counted as spoken: it goes on screen, as "And N more on screen." promises.
        normal = sorted(normal, key=lambda x: -x[0].importance)
        overflow: list[tuple[Row, Decision]] = []
        heard: list[tuple[Row, Decision]] = []
        for r, d in normal:
            ln = self._pick_line(r, d)
            if ln not in lines and len(lines) >= MAX_COALESCED:
                overflow.append((r, d))
                continue
            if ln not in lines:
                lines.append(ln)
            heard.append((r, d))
        if overflow:  # coalesce() says how many more are on screen: it counts the lines it is given
            lines += [self._pick_line(r, d) for r, d in overflow]
        normal = heard
        keys = [r.key for r, _ in normal] + [r.key for r in digest_rows]
        chime = any(d.chime for _, d in normal) or dig_dec is not None
        kind = normal[0][0].kind if normal else ("digest" if digest_rows else "")
        if lines:
            await self._speak_or_fall_back(
                lines,
                keys,
                kind,
                chime,
                normal,
                digest_rows,
                digest[0] if digest else None,
                rep,
                now,
                overflow,
            )
        elif sugs and not self.clients.any_busy():
            r, d = sugs[0]  # one suggestion per tick, never mixed into other announcements
            await self._speak_suggestion(r, d, rep, now)

    def _voice_paused(self) -> bool:
        """The user's saved pause, or Freefall is on. Read every tick: `pa pause` may come from another process."""
        try:
            from personal_assistant import voice_switch
            from personal_assistant.voice.native.config_cli import load_native

            return voice_switch.wanted() != "jarvis" or load_native(self.conn).get("enabled") is False
        except Exception:  # noqa: BLE001 - unreadable settings never stop a reminder
            return False

    def _digest_facts(self, now: float, cfg: AnnounceSettings) -> Facts:
        qs, qe = self._quiet()
        rt = self.state.snapshot(now)
        local = datetime.fromtimestamp(now, TZ)
        return Facts(
            now=now, local_hour_min=local.hour * 60 + local.minute, kill_switch=False, settings=cfg,
            quiet_start=qs, quiet_end=qe, sys=self.last_sys, turn_active=self.clients.any_busy(),
            spoken_log=tuple(rt["spoken_log"]), source_spoken={k: tuple(v) for k, v in rt["spoken_src"].items()},
            dnd_until=float(rt["dnd_until"]), muted_until=rt["muted"], voice_paused=self._voice_paused(),
        )  # fmt: skip

    def _pick_line(self, r: Row, d: Decision) -> str:
        return str(r.payload.get("_generic" if d.generic else "_line", ""))

    async def _speak_or_fall_back(
        self, lines: list[str], keys: list[str], kind: str, chime: bool, normal: list[tuple[Row, Decision]],
        digest_rows: list[Row], digest_c: Candidate | None, rep: TickReport, now: float,
        overflow: list[tuple[Row, Decision]] | None = None,
    ) -> None:  # fmt: skip
        utterance = coalesce(lines) + " " + FOOTER
        client: SpeechClient | None = self.clients.pick()
        secs = await client.speak(utterance, keys[0], kind, chime=chime) if client else None
        if secs is not None:
            for r, _ in normal:
                self.store.delivered(r.key, SPOKEN, "voice", now)
                self._digest_delivered(r, now)
            for r in digest_rows:
                self.store.delivered(r.key, SPOKEN, "voice", now, "digest")
                self._digest_delivered(r, now)
            kinds = [r.kind for r, _ in normal] + [r.kind for r in digest_rows]
            self.state.record_spoken(now, tuple(SOURCE_OF.get(k, k) for k in kinds), tuple(kinds))
            rep.spoken += keys
            await self._on_screen(overflow or [], rep, now, "more than three at once")
            # the window opens when the client says playback ended (secs is 0 for acknowledging clients)
            self.ctx = Context(
                keys, self.clock() + secs + 0.5 + self.settings().response_window_s, digest=bool(digest_rows)
            )
            return
        if client is not None and client.busy:
            return  # a turn started meanwhile: try again next tick
        # no voice client: notification, else leave queued for the next digest
        await self._on_screen(normal + (overflow or []), rep, now, "no voice client")
        # a digest that could not be spoken stays queued

    async def _on_screen(
        self, items: list[tuple[Row, Decision]], rep: TickReport, now: float, reason: str
    ) -> None:
        for r, d in items:
            safe = replace(d, generic=d.generic or not self.last_sys.screen_private)
            sent = await self._notify(self._candidate(r), safe)
            if sent:
                self.store.delivered(r.key, NOTIFIED, "notification", now, reason)
                self._digest_delivered(r, now)
                rep.notified.append(r.key)
            else:
                self._queue_unshown(r, sent, now)
                rep.queued.append(r.key)

    async def _speak_suggestion(self, row: Row, d: Decision, rep: TickReport, now: float) -> None:
        client = self.clients.pick()
        if client is None:
            return  # a suggestion is only useful while someone can answer: leave it pending until it expires
        line = self._pick_line(row, d) + " " + suggest.YES_NO_HINT
        secs = await client.speak(line, row.key, row.kind, chime=d.chime)
        if secs is None:
            return
        self.store.delivered(row.key, SPOKEN, "voice", now)
        self.state.record_spoken(now, (SOURCE_OF.get(row.kind, row.kind),), (row.kind,))
        self.state.record_suggestion(now)
        rep.spoken.append(row.key)
        deadline = self.clock() + secs + 0.5 + self.settings().response_window_s
        call = row.payload.get("call")
        self.ctx = Context(
            [row.key], deadline, {"rule": row.kind, "call": call, "key": row.key}, suggestion_open=True
        )

    def _close_stale_suggestion(self, now: float) -> None:
        """Silence on a suggestion counts as no: cool that rule down for 24 h."""
        c = self.ctx
        if c is not None and c.suggestion_open and now > c.deadline and c.suggestion:
            self.state.cooldown_suggestion(c.suggestion["rule"], now + SUGGEST_COOLDOWN_S, now)
            c.suggestion_open = False
            li = self._last_interaction
            if (
                li is not None and c.deadline - li <= budget.SILENCE_WINDOW_S
            ):  # the user is around: silence is a no
                self._learn([c.suggestion["rule"]], False, "silence")

    # ---- response window handlers
    async def handle_intent(self, intent: grammar.Intent, conversation_id: str = "") -> str:
        now = self.clock()
        cfg = self.settings()
        if (
            intent.name == "privacy_off"
        ):  # the safe direction only: a voice (or a TV, or a guest) cannot lift it
            return "Privacy mode can only be turned off in the app."
        if intent.name == "privacy_on":
            self.update_settings({"privacy_mode": True})
            return "Privacy mode is on."
        if intent.name == "quiet":
            mins = int(intent.option or 60)
            self.state.set_dnd_until(now + mins * 60, now)
            return f"Quiet for {text.plural(mins, 'minute') if mins != 60 else 'an hour'}."
        if intent.name == "briefing":
            return await self._briefing_reply(cfg, now)
        ctx = self.ctx
        if ctx is None or now > ctx.deadline:
            return "Nothing to answer."
        keys = ctx.keys
        rows = [r for r in (self.store.get(k) for k in keys) if r is not None]
        if ctx.digest:  # a digest speaks for the rows it contained
            rows = rows or []
        kinds = {r.kind for r in rows}
        if intent.name == "ack":
            self._learn(kinds, True, "acknowledged")
            for k in keys:
                self.store.transition(k, ACKED, reason="acknowledged")
            await self._ack_planner(rows, conversation_id)
            self._end(ctx)
            return "Okay."
        if intent.name == "more":
            self._learn(kinds, True, "asked for more")
            return self._more(rows, cfg)
        if intent.name == "not_today":
            self._learn(kinds, False, "not today")
            midnight = datetime.combine(
                datetime.fromtimestamp(now, TZ).date() + timedelta(days=1), datetime.min.time(), TZ
            ).timestamp()
            for kind in {r.kind for r in rows}:
                self.state.mute_kind(kind, midnight, now)
                for pk in self.store.keys_of_kind(kind, (PENDING,)):
                    self.store.transition(pk, MUTED, reason="not today")
            for k in keys:
                self.store.transition(k, MUTED, reason="not today")
            self._end(ctx)
            return "Okay, quiet on that until tomorrow."
        if intent.name == "later":
            self._learn(kinds, False, "not now")
            return self._later(rows, ctx, now)
        if intent.name == "snooze":
            return await self._snooze(rows, ctx, intent.option or "10m", conversation_id, now)
        if intent.name in {"yes", "no"}:
            return await self._answer_suggestion(intent.name == "yes", ctx, conversation_id, now)
        return "Sorry, I did not catch that."

    async def _briefing_reply(self, cfg: AnnounceSettings, now: float) -> str:
        """ "briefing" on request: the user asked, so quiet hours and budgets do not apply; privacy rules still do."""
        self.note_interaction()
        await self._refresh_sys(cfg, now)
        if self.pgate.settings().digest_enabled:  # ONE digest: on request it replaces the older briefing text
            full, plain = await self.digest_now()
            names = full != plain
            if cfg.privacy_mode or (names and cfg.headphones_only_names and not self.last_sys.headphones):
                return plain
            return full
        b = await briefing.morning(
            self.env, now, TZ, speak_balance=cfg.speak_balance, speak_private=cfg.speak_balance_private
        )
        generic = cfg.privacy_mode or (
            b.has_names and cfg.headphones_only_names and not self.last_sys.headphones
        )
        key = f"briefing.spoken:{datetime.fromtimestamp(now, TZ).date().isoformat()}"
        c = Candidate(
            key=key, kind="briefing.spoken", importance=2, line=b.line, generic_line=b.generic, due_utc=now,
            expires_utc=None, names=b.has_names, detail=b.line,
        )  # fmt: skip
        self.store.upsert(c, now)  # the day is done: the automatic briefing will not repeat it
        self.store.delivered(key, SPOKEN, "voice", now, "on request")
        return b.generic if generic else b.line

    def _end(self, ctx: Context) -> None:
        ctx.deadline = 0

    def _more(self, rows: list[Row], cfg: AnnounceSettings) -> str:
        parts = []
        for r in rows:
            p = r.payload
            names = bool(p.get("_names"))
            if cfg.privacy_mode or (names and cfg.headphones_only_names and not self.last_sys.headphones):
                parts.append("The details are on screen." if names else str(p.get("_generic", "")))
            else:
                parts.append(str(p.get("_detail") or p.get("_line", "")))
        out = " ".join(text.speakable(x, 60) + "." for x in parts if x)
        return out or "There is nothing more."

    def _later(self, rows: list[Row], ctx: Context, now: float) -> str:
        done = False
        for r in rows:
            if r.payload.get("_later"):
                continue
            payload = {**r.payload, "_later": True}
            import json

            self.conn.execute(
                "UPDATE announcements SET payload_json=? WHERE key=?", (json.dumps(payload), r.key)
            )
            self.store.transition(r.key, PENDING, reason="later", not_before_utc=int(now + grammar.LATER_S))
            done = True
        self._end(ctx)
        return (
            "I will remind you again in thirty minutes."
            if done
            else "I already said it twice. It is on screen."
        )

    async def _snooze(self, rows: list[Row], ctx: Context, option: str, cid: str, now: float) -> str:
        from personal_assistant.announce.probe import TZ as PTZ

        any_ok = False
        for r in rows:
            ref = _planner_ref(r.payload)
            if r.kind == "reminder.due" and ref is not None and self.assistant is not None:
                ok = await self._tool(
                    "momentum.snooze_reminder",
                    {**ref, "option": option},
                    cid,
                    tainted=False,
                    actor="router",
                )
                if ok:
                    self.store.transition(r.key, SNOOZED, reason=f"snoozed {option}")
                    any_ok = True
            else:  # other kinds: hold this row and say it again later
                local = datetime.fromtimestamp(now, PTZ)
                until = {
                    "10m": now + 600,
                    "1h": now + 3600,
                    "evening": max(
                        now + 600,
                        datetime.combine(local.date(), datetime.min.time(), PTZ).timestamp() + 18 * 3600,
                    ),
                    "tomorrow": datetime.combine(
                        local.date() + timedelta(days=1), datetime.min.time(), PTZ
                    ).timestamp()
                    + 9 * 3600,
                }[option]
                self.store.transition(r.key, PENDING, reason=f"snoozed {option}", not_before_utc=int(until))
                any_ok = True
        self._end(ctx)
        return "Snoozed." if any_ok else "I could not snooze that."

    async def _ack_planner(self, rows: list[Row], cid: str) -> None:
        """ "done" after a reminder also acknowledges it in the Planner (one instance, or every instance a
        missed-while-off summary covered), so the console list and the Planner agree it is handled."""
        for r in rows:
            if r.kind != "reminder.due":
                continue
            ids = r.payload.get("instance_ids")
            refs = (
                [{"instance_id": i} for i in ids if isinstance(i, int)] if ids else [_planner_ref(r.payload)]
            )
            for ref in refs:
                if ref is not None:
                    await self._tool("momentum.ack_reminder", ref, cid, tainted=False, actor="router")

    async def _answer_suggestion(self, yes: bool, ctx: Context, cid: str, now: float) -> str:
        sug = ctx.suggestion
        if sug is None or not ctx.suggestion_open:
            return "Nothing to answer."
        ctx.suggestion_open = False
        self._end(ctx)
        self.state.cooldown_suggestion(sug["rule"], now + SUGGEST_COOLDOWN_S, now)
        self._learn([sug["rule"]], yes, "yes" if yes else "no")
        if not yes:
            return "Okay."
        call = sug["call"]
        if call is None:  # a read-out suggestion: say the stored detail under the usual privacy rules
            row = self.store.get(sug["key"])
            return self._more([row], self.settings()) if row is not None else "Nothing to answer."
        status = await self._tool(
            call["tool"],
            call["args"],
            cid,
            tainted=True,
            actor="assistant",
            want_status=True,
            channel=suggest.CHANNEL,
        )
        if status == "pending":
            return "That needs your approval. It is on screen."
        return "Done." if status == "ok" else "I could not do that."

    async def _tool(
        self,
        name: str,
        args: dict[str, Any],
        cid: str,
        *,
        tainted: bool,
        actor: str,
        want_status: bool = False,
        channel: str = "announcer",
    ) -> Any:
        """Run a pre-built call through the assistant's normal dispatch (agent/policy.decide, approvals, audit)."""
        a = self.assistant
        if a is None:
            return None if want_status else False
        tool = a.registry.get(name)
        if tool is None:
            return None if want_status else False
        try:
            parsed = tool.spec.args_model.model_validate(args)
            _events, res, pending = await a._dispatch(
                uuid4(), cid or "announcer", name, parsed, tainted=tainted, actor=actor
            )
        except Exception as exc:
            log.info("announce tool %s failed: %s", name, type(exc).__name__)
            return None if want_status else False
        audit(
            self.conn,
            "system",
            "announce_call",
            tool=name,
            outcome="pending" if pending else ("ok" if res.ok else "failed"),
            detail={"source": channel},
        )
        if want_status:
            return "pending" if pending else ("ok" if res.ok else "failed")
        return bool(res.ok)

    # ---- test line
    async def speak_test(self) -> dict[str, str]:
        client = self.clients.pick()
        if client is not None:
            secs = await client.speak(TEST_LINE, "test", "test")
            if secs is not None:
                return {"delivered": "voice"}
        if self.notifier is not None and await asyncio.to_thread(
            self.notifier.notify, assistant_name(), TEST_LINE, urgency="low"
        ):
            return {"delivered": "notification"}
        return {"delivered": "none"}
