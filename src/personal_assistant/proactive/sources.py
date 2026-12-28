"""Gather the plain data one digest needs. Every source fails alone: a missing app or an error becomes `None` (the digest
skips that section); the rituals section also names why it was skipped in `DigestSources.skipped`. Nothing here talks to a model; the data goes to build_digest()."""

from __future__ import annotations

import inspect
import logging
import sqlite3
from datetime import datetime, timedelta, tzinfo
from typing import Any

from personal_assistant.announce.models import KINDS
from personal_assistant.proactive.digest import BalanceItem, DigestSources
from personal_assistant.proactive.policy import HELD_REASON

HELD_WINDOW_S = 36 * 3600
log = logging.getLogger(__name__)


async def _call(obj: Any, name: str, *args: Any, **kw: Any) -> Any:
    fn = getattr(obj, name, None) if obj is not None else None
    if fn is None:
        return None
    try:
        res = fn(*args, **kw)
        return await res if inspect.isawaitable(res) else res
    except Exception:  # a down or odd source must never break the digest
        return None


async def _rituals(now: float, tz: tzinfo, *, mark: bool) -> tuple[list[Any] | None, str | None]:
    """(prompts, skip reason). `mark=True` selects as a delivery would (cap, budget) but marks NOTHING: the announcer
    commits the ids after the digest was actually delivered. `mark=False` is a plain preview listing. Reasons are single words for the digest's source status: `not_bound` (no service bound
    at startup) or `error` (one log line with the exception TYPE only: prompt text never reaches a log)."""
    from personal_assistant import rituals

    if rituals.bound() is None:
        return None, "not_bound"
    try:
        at = datetime.fromtimestamp(now, tz)
        res = rituals.select_today(at) if mark else rituals.due_today(at, mark=False)
        return list(res), None
    except Exception as e:  # a broken ritual store must not break the digest, but it is named, not swallowed
        log.warning("digest: rituals section skipped (%s)", type(e).__name__)
        return None, "error"


async def _refresh_activity(now: float, tz: tzinfo) -> None:
    """Opt-in daily ActivityWatch -> recovery refresh, at most once a day; never breaks the digest."""
    from personal_assistant import rituals

    svc = rituals.bound()
    if svc is None:
        return
    try:
        from personal_assistant.rituals.activity import refresh_daily

        await refresh_daily(svc, datetime.fromtimestamp(now, tz))
    except Exception as e:  # noqa: BLE001
        log.warning("digest: activity refresh skipped (%s)", type(e).__name__)


def _carry_over(now: float, tz: tzinfo) -> str | None:
    """Yesterday's evening 'still open' line (general/startup only), as seen from `now`; None when unavailable."""
    from personal_assistant import rituals

    svc = rituals.bound()
    if svc is None:
        return None
    try:
        return str(svc.evening.carry_over(datetime.fromtimestamp(now, tz).date()) or "") or None
    except Exception:  # a broken store never breaks the digest
        return None


def held_labels(conn: sqlite3.Connection | None, now: float) -> dict[str, int] | None:
    if conn is None:
        return None
    try:
        rows = conn.execute(
            "SELECT kind, COUNT(*) n FROM announcements WHERE state='suppressed' AND reason LIKE ? AND first_seen_utc>=? "
            "GROUP BY kind ORDER BY n DESC, kind",
            (HELD_REASON + "%", int(now - HELD_WINDOW_S)),
        ).fetchall()
    except sqlite3.Error:
        return None
    return {KINDS.get(r["kind"], (r["kind"], True))[0]: int(r["n"]) for r in rows} or None


def _balance_items(rep: Any) -> list[BalanceItem] | None:
    week = getattr(rep, "week", None)
    if not getattr(rep, "available", False) or week is None:
        return None
    return [
        BalanceItem(str(r.label), r.done, r.target, str(r.category), bool(r.available))
        for r in getattr(week, "rows", ())
    ]


async def gather(
    env: Any, now: float, tz: tzinfo, *, speak_private: bool = False, conn: sqlite3.Connection | None = None,
    speak_balance: bool = True, mark: bool = True,
) -> DigestSources:  # fmt: skip
    """`mark=False` for previews (a plain listing). Either way nothing is used up here: see `_rituals`."""
    mom = getattr(env, "momentum", None)
    local = datetime.fromtimestamp(now, tz)
    today = local.date().isoformat()
    tasks = await _call(mom, "tasks", 20)
    if isinstance(tasks, list):
        tasks = [
            t
            for t in tasks
            if isinstance(t, dict) and (not t.get("due_date") or str(t["due_date"])[:10] <= today)
        ]
    reminders = await _call(mom, "reminders")
    blocks = await _call(mom, "time_blocks_today")
    start_today = local.replace(hour=0, minute=0, second=0, microsecond=0)
    start_yesterday = start_today - timedelta(days=1)
    done = await _call(
        mom, "completed_between", int(start_yesterday.timestamp()), int(start_today.timestamp())
    )
    balance = None
    bal = getattr(env, "balance", None)
    if speak_balance and bal is not None:
        balance = _balance_items(await _call(bal, "snapshot"))
    pipeline = None
    summary = await _call(getattr(env, "business_hub", None), "summary")
    if summary is not None:
        from personal_assistant.agent.pipeline_text import pipeline_lines

        pipeline = pipeline_lines(summary, limit=3) or None
    if mark:
        await _refresh_activity(now, tz)
    rituals, rituals_skip = await _rituals(now, tz, mark=mark)
    carry = _carry_over(now, tz)
    return DigestSources(
        tz=tz,
        tasks=tasks if isinstance(tasks, list) else None,
        reminders=reminders if isinstance(reminders, list) else None,
        blocks=blocks if isinstance(blocks, list) else None,
        balance=balance,
        pipeline=pipeline,
        rituals=rituals,
        skipped={"rituals": rituals_skip} if rituals_skip else {},
        carry_over=carry,
        finished_yesterday=len(done) if isinstance(done, list) else None,
        held_labels=held_labels(conn, now),
        speak_private=speak_private,
    )
