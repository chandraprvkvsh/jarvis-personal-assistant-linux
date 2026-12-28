"""Ops snapshot service: nine cards, each ok / stale / unavailable."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from typing import Any

from personal_assistant import ports
from personal_assistant.adapters.base import SourceUnavailable, plain_enum, plain_reason
from personal_assistant.adapters.sqlite_ro import Unavailable
from personal_assistant.agent.pipeline_text import pipeline_lines
from personal_assistant.config import user_tz
from personal_assistant.contracts.ops import OpsCard, OpsItem, OpsSnapshot
from personal_assistant.contracts.settings import Countdown
from personal_assistant.memory.store import SettingsStore
from personal_assistant.tools.base import ToolEnv

TZ = user_tz()
STALE_AFTER_S = 3600
# Source behind each card (None: assistant-computed). Used to filter what is shown to the MODEL.
CARD_SOURCES: dict[str, str | None] = {
    "today": "momentum",
    "goals": "momentum",
    "reminders": "momentum",
    "health": "vitalis",
    "pipeline": "business_hub",
    "fellowship": None,
    "focus": "focus_shield",
    "wellbeing": "wellbeing",
    "assistant": None,
}
NEVER_TO_MODEL = {"health", "wellbeing", "balance"}  # shown to the user only, whatever the source policy says
CardFn = Callable[[], Awaitable[tuple[list[OpsItem], str | None]]]


def days_until(target: str, today: date | None = None) -> int:
    today = today or datetime.now(TZ).date()
    return (date.fromisoformat(target) - today).days


def countdown_item(c: Countdown, today: date | None = None) -> OpsItem:
    d = days_until(c.date, today)
    return OpsItem(label=c.label, value=f"{d} days" if d >= 0 else f"{-d} days ago", detail=c.date)


class OpsServiceImpl:
    def __init__(
        self,
        env: ToolEnv,
        conn: sqlite3.Connection,
        settings: SettingsStore,
        assistant_state: Callable[[], dict[str, Any]] | None = None,
        *,
        cache_ttl_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.env, self.conn, self.settings, self.assistant_state = env, conn, settings, assistant_state
        self.cache_ttl_s, self._clock = cache_ttl_s, clock
        self._snap: tuple[float, OpsSnapshot] | None = None

    async def snapshot(self, *, refresh: bool = False) -> OpsSnapshot:
        if not refresh and self._snap and self._clock() - self._snap[0] < self.cache_ttl_s:
            return self._snap[
                1
            ]  # short cache: several readers (chat, page, briefing) do not each hit every app
        snap = await self._snapshot()
        self._snap = (self._clock(), snap)
        return snap

    async def _snapshot(self) -> OpsSnapshot:
        s = self.settings.get_sync()
        cards: list[OpsCard] = []
        for cid, title, source, fn, link in self._defs():
            pol = s.sources.get(source) if source else None
            if pol is not None and not pol.enabled:
                cards.append(
                    OpsCard(
                        id=cid,
                        title=title,
                        state="unavailable",
                        reason="source disabled in settings",
                        fetched_utc=int(time.time()),
                        link=link,
                    )
                )
                continue
            cards.append(await self._card(cid, title, fn, link))
        return OpsSnapshot(cards=cards, generated_utc=int(time.time()))

    async def _card(self, cid: str, title: str, fn: CardFn, link: str | None) -> OpsCard:
        now = int(time.time())
        try:
            items, note = await fn()
        except Exception as exc:
            reason = str(exc)[:160] or type(exc).__name__
            if isinstance(exc, SourceUnavailable | Unavailable):
                reason = plain_reason(str(exc), (CARD_SOURCES.get(cid) or cid).replace("_", "-"))
            if isinstance(exc, AttributeError) and "NoneType" in reason:
                reason = "source not configured"
            row = self.conn.execute("SELECT * FROM ops_cache WHERE source=? AND ok=1", (cid,)).fetchone()
            if row and row["payload_json"]:
                cached = [OpsItem.model_validate(i) for i in json.loads(row["payload_json"])]
                return OpsCard(
                    id=cid,
                    title=title,
                    state="stale",
                    reason=f"{reason} (showing data from {int(row['fetched_utc'])})",
                    items=cached,
                    link=link,
                    fetched_utc=row["fetched_utc"],
                )
            self.conn.execute(
                "INSERT INTO ops_cache VALUES(?,?,?,?,?) ON CONFLICT(source) DO UPDATE SET ok=0, reason=excluded.reason, fetched_utc=excluded.fetched_utc",
                (cid, None, 0, reason, now),
            )
            return OpsCard(
                id=cid, title=title, state="unavailable", reason=reason, link=link, fetched_utc=now
            )
        self.conn.execute(
            "INSERT INTO ops_cache VALUES(?,?,?,?,?) ON CONFLICT(source) DO UPDATE SET payload_json=excluded.payload_json, ok=1, reason=NULL, fetched_utc=excluded.fetched_utc",
            (cid, json.dumps([i.model_dump() for i in items]), 1, None, now),
        )
        return OpsCard(id=cid, title=title, state="ok", reason=note, items=items, link=link, fetched_utc=now)

    def _defs(self) -> list[tuple[str, str, str | None, CardFn, str | None]]:
        e = self.env

        async def today() -> tuple[list[OpsItem], str | None]:
            tasks = await e.momentum.tasks(limit=8)
            blocks = await e.momentum.time_blocks_today()
            props = await e.momentum.proposals()
            items = [
                OpsItem(label=t["title"], value=t.get("due_date"), detail=t.get("next_action")) for t in tasks
            ]
            items += [
                OpsItem(label=f"Block: {b['title']}", value=f"{b['start_local']}-{b['end_local']}")
                for b in blocks
            ]
            if props:
                items.append(OpsItem(label="Pending proposals", value=str(len(props)), link="/approvals"))
            return items, None

        async def goals() -> tuple[list[OpsItem], str | None]:
            return [
                OpsItem(label=g["statement"], value=g.get("target_date")) for g in await e.momentum.goals()
            ], None

        async def reminders() -> tuple[list[OpsItem], str | None]:
            rows = await e.momentum.reminders()
            return [
                OpsItem(
                    label=r["title"],
                    value=datetime.fromtimestamp(r["due_utc"], TZ).strftime("%a %H:%M"),
                    detail=r["status"],
                )
                for r in rows
            ], None

        async def health() -> tuple[list[OpsItem], str | None]:
            d = await e.vitalis.today()
            items = [OpsItem(label=n["title"], detail=n["kind"]) for n in d["notifications"]]
            items += [OpsItem(label=r["title"], detail="due") for r in d["due_reminders"]]
            if d["proposals_pending"]:
                items.append(
                    OpsItem(
                        label="Proposals to review in vitalis",
                        value=str(d["proposals_pending"]),
                        link=ports.link("vitalis"),
                    )
                )
            return items, None

        async def pipeline() -> tuple[list[OpsItem], str | None]:
            summ = await e.business_hub.summary()
            return [
                OpsItem(label=line) for line in pipeline_lines(summ)
            ], None  # plain words, never raw field names

        async def fellowship() -> tuple[list[OpsItem], str | None]:
            # The nearest upcoming deadline wins. A passed application deadline must not hide the countdown in
            # settings (found in the real voice e2e: "38 days ago" was read out instead of the next deadline).
            s = self.settings.get_sync()
            apps: list[Countdown] = []
            try:
                if e.business_hub is not None:
                    for a in await e.business_hub.applications(limit=50):
                        name = f"{a.get('program', '')} {a.get('cycle_label', '')}".lower()
                        if ("fellowship" in name.split() or "fellowship program" in name) and a.get(
                            "deadline_date"
                        ):
                            label = f"{a['program']} {a.get('cycle_label') or ''}".strip()
                            apps.append(Countdown(label=label, date=a["deadline_date"]))
            except Exception:  # fall back to the setting
                apps = []
            pool = [(c, "") for c in apps] + [(c, "from settings") for c in s.countdowns]
            upcoming = [p for p in pool if days_until(p[0].date) >= 0]
            if upcoming:
                c, note = min(upcoming, key=lambda p: days_until(p[0].date))
                return [countdown_item(c)], note or None
            if apps:
                latest = max(apps, key=lambda c: c.date)
                return [countdown_item(latest)], None
            return [countdown_item(c) for c in s.countdowns], "from settings"

        async def focus() -> tuple[list[OpsItem], str | None]:
            from personal_assistant.agent import focus_status

            st = focus_status.neutral(await e.focus_shield.status())  # the screen card: a neutral name
            items = []
            if isinstance(st, dict):
                for t in st.get("targets", []):
                    items.append(
                        OpsItem(
                            label=focus_status.display(t),
                            value=f"{t.get('done')}/{t.get('target')}",
                            detail=plain_enum(t.get("pace")),
                        )
                    )
            return items, None

        async def wellbeing() -> tuple[list[OpsItem], str | None]:
            await e.wellbeing.health()
            return [OpsItem(label="project-wellbeing", value="up")], None

        async def assistant() -> tuple[list[OpsItem], str | None]:
            st = self.assistant_state() if self.assistant_state else {}
            pend = int(
                self.conn.execute("SELECT COUNT(*) FROM actions WHERE status='proposed'").fetchone()[0]
            )
            return [
                OpsItem(label="Pending approvals", value=str(pend), link="/approvals"),
                OpsItem(
                    label="Model",
                    value="reachable" if st.get("model_ok", True) else "unreachable",
                    detail=st.get("last_delay"),
                ),
                OpsItem(label="Kill switch", value="on" if self.settings.get_sync().kill_switch else "off"),
            ], None

        async def balance() -> tuple[list[OpsItem], str | None]:
            from personal_assistant.agent.balance_brief import local_items

            rep = await e.balance.snapshot()
            if not rep.available:
                raise SourceUnavailable(rep.reason)
            return [OpsItem(label=a, value=b, detail=c or None) for a, b, c in local_items(rep.week)], None

        extra = (
            [("balance", "Balance this week", "momentum", balance, ports.link("momentum", "balance"))]
            if getattr(e, "balance", None) is not None
            else []
        )
        return [
            ("today", "Today", "momentum", today, ports.link("momentum")),
            ("goals", "Goals", "momentum", goals, ports.link("momentum")),
            ("reminders", "Reminders (24h)", "momentum", reminders, ports.link("momentum")),
            ("health", "Health nudges", "vitalis", health, ports.link("vitalis")),
            ("pipeline", "Pipeline", "business_hub", pipeline, ports.link("business_hub")),
            ("fellowship", "Countdown", None, fellowship, None),
            ("focus", "Focus pace", "focus_shield", focus, ports.link("focus_shield")),
            ("wellbeing", "Wellbeing", "wellbeing", wellbeing, ports.link("wellbeing")),
            ("assistant", "Assistant", None, assistant, "/approvals"),
            *extra,
        ]
