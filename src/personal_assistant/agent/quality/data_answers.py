"""Deterministic pre-fetch for everyday data questions.

For an ask `data_intents.detect` recognises, the read tools are called first, through the assistant's own dispatch
(the same policy, kill switch, audit and tool events as any other call), and the answer is written from their results
by `render`. No model call: the facts are verbatim and the answer is there in milliseconds, so the voice's "One
moment." filler never has to play. Nothing here is sent to a model; the saved reply is tagged with the categories it
was built from and marked tainted (it quotes app titles), like the fast router's replies.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any
from uuid import UUID

from personal_assistant.agent.policy import withhold_from_model
from personal_assistant.agent.quality import render as R
from personal_assistant.agent.quality.data_intents import DataAsk, detect, evening
from personal_assistant.security.consent import UNCLASSIFIED

_ARGS: dict[str, dict[str, Any]] = {"momentum.tasks": {"limit": 50}}
_ADAPTER = {"momentum.tasks": "momentum", "momentum.reminders": "momentum", "balance.week": "balance",
            "focus_shield.status": "focus_shield"}  # fmt: skip
_CATS = {"momentum.tasks": "startup", "momentum.reminders": "startup", "focus_shield.status": "startup"}


def compose(ask: DataAsk, f: R.Facts) -> str:
    """The answer text for `ask` from the facts (pure: tested without a loop). Facts first, then at most one next step,
    then one clause for any source that could not be read."""
    down = R.down_clause(f, ask.tools)
    tasks_ok = f.ok.get("momentum.tasks") is True
    rem_ok = f.ok.get("momentum.reminders") is True
    parts: list[str] = []
    step = ""
    p = set(ask.parts)
    day = ask.day or f.today
    if tasks_ok:
        if "done" in p:
            parts.append(R.s_done(f))
        if "left" in p:
            parts.append(R.s_left(f))
        if "when_due" in p:
            parts.append(R.s_when_due(f, ask.title))
        if "due_day" in p:
            parts.append(R.s_day(f, day))
            if day == f.today:
                parts.append(R.s_overdue(f, quiet=True))
            step = R.day_step(f, day)
        if "due_week" in p:
            parts += [R.s_week(f), R.s_overdue(f, quiet=True)]
            step = R.next_step(f)
        if "overdue" in p:
            parts.append(R.s_overdue(f))
            step = R.next_step(f) if R.overdue(f) or "next" in p else ""
        if "open_tasks" in p:
            parts.append(R.s_open(f))
            step = R.next_step(f)
        if "undated" in p:
            parts.append(R.s_undated(f))
        if "about" in p:
            parts.append(R.s_about(f, ask.title))
        if "count_tasks" in p:
            parts.append(R.s_count(f))
            step = R.next_step(f)
        if p & {"plate", "plan"}:
            parts += [R.s_day(f, day), R.s_overdue(f, quiet=True)]
            if not R.on_day(f, day):
                parts.append(R.s_coming(f, day))
            if "plate" in p:
                parts.append(R.s_undated(f))
            step = R.day_step(f, day) if "plan" in p else R.next_step(f)
        if "week_state" in p:
            parts.append(R.s_week_state(f))
            step = R.next_step(f)
        if "next" in p and "due_day" in p and day != f.today:
            step = R.next_step(f)  # "due tomorrow, and what should I do first?": first means now
    if p & {"reminders", "plate", "plan"} and rem_ok:
        parts.append(R.s_reminders(f, ask.day if "reminders" in p else day))
    if "fired" in p and rem_ok:
        parts.append(R.s_fired(f))
    if "next_reminder" in p and rem_ok:
        parts.append(R.s_reminders(f, None, only_next=True))
    if p & {"habits", "week_state"} and f.ok.get("balance.week") is True:
        parts.append(R.s_balance(f, ask.metrics or None))
        if "habits" in p:
            step = R.balance_step(f, ask.metrics or None)
    if "log" in p and f.ok.get("daybook.today") is True:
        parts.append(R.s_log(f))
    if p & {"decisions", "decision"} and f.ok.get("rituals.due") is True:
        parts.append(R.s_decisions(f, ask.title, ask.day))
    # Focus Shield's day starts at midnight: until 4 am its numbers are not those of the day being closed
    same_day = f.now.date() == f.today
    if "focus" in p and same_day and f.ok.get("focus_shield.status") is True:
        parts.append(R.s_focus(f))
    body = " ".join(x for x in parts if x)
    if not body and not down:
        body = "I have nothing to show for that yet."
    return " ".join(x for x in (body, down, step) if x)


def _facts(a: Any) -> R.Facts:
    now = a.clock()
    f = R.Facts(today=now.date(), now=now)
    try:
        from personal_assistant.agent.quality import about_you

        prof = about_you.get(a.settings)
        f.work_start, f.name = prof.work_start or prof.wake_time or "", prof.name
    except Exception:  # noqa: S110 - the profile is optional
        pass
    return f


def with_deliveries(rows: list[dict[str, Any]], env: Any, window_s: float) -> list[dict[str, Any]]:
    """The Planner's rows with what Jarvis itself said. Without the Planner's reminder clock the row stays
    "pending" / "not_delivered" although the announcer spoke or notified the reminder; that one was delivered."""
    said = getattr(env, "announced_reminders", None)
    if said is None:
        return rows
    told = {(k, x.get(k), int(x["due_utc"])) for x in said(window_s, answered=True) for k in ("instance_id", "reminder_id")
            if x.get(k) is not None}  # fmt: skip
    out = []
    for r in rows:
        due = int(r.get("due_utc") or 0)
        mine = {("instance_id", r.get("id"), due), ("reminder_id", r.get("reminder_id"), due)}
        heard = r.get("status") in ("pending", "claimed", "not_delivered") and bool(mine & told)
        out.append({**r, "status": "delivered"} if heard else r)
    return out


def logical_day(now: datetime) -> date:
    """The day the evening questions mean: before 4 am it is still the day being closed, as in the life log."""
    return (now - timedelta(hours=4)).date()


def _kept_from_model(a: Any, spec: Any) -> bool:
    """The user's settings keep this source's text from the model. Fails closed when they cannot be read."""
    try:
        return withhold_from_model(spec, a.settings.get_sync().sources)
    except Exception:  # noqa: BLE001
        return True


async def try_answer(a: Any, turn_id: UUID, cid: str, text: str, tts_recent: bool) -> list[Any] | None:
    """The events of a deterministic data answer, or None when `text` is not a plain data question."""
    now = a.clock()
    today = logical_day(now)
    ask = evening(text, today)
    if ask is None:
        today = now.date()
        ask = detect(text, today)
    if ask is None:
        return None
    tools = [t for t in ask.tools if a.registry.get(t) is not None]
    env = getattr(a, "env", None)
    if "done" in ask.parts:  # an evening recap: the log and Focus Shield are extras, left out when not set up
        tools = [
            t for t in tools if t == "momentum.tasks" or getattr(env, _ADAPTER.get(t, t.split(".")[0]), None)
        ]
    if not tools or any(getattr(env, _ADAPTER[t], None) is None for t in tools if t in _ADAPTER):
        return None  # a source that is not set up at all: the planner path weighs the others (follow-ups, deadlines)
    f = _facts(a)
    f.today = today  # one day for the window, "due today", "tomorrow" and the wording
    events: list[Any] = []
    cats: set[str] = set()
    for name in tools:
        spec = a.registry.get(name)
        try:
            args = spec.spec.args_model.model_validate(_ARGS.get(name, {}))
            evs, res, pending = await a._dispatch(
                turn_id, cid, name, args, tainted=tts_recent, actor="router", origin="router"
            )
        except Exception:
            f.ok[name] = False
            continue
        events.extend(evs)
        if (
            pending or not res.ok
        ):  # a read never waits for approval; if policy says otherwise, it counts as not read
            f.ok[name] = False
            continue
        f.ok[name] = True
        if res.withheld or _kept_from_model(a, spec.spec):
            cats.add(UNCLASSIFIED)  # always denied: a later model turn gets the placeholder, never this reply
        data = res.data
        if name == "momentum.tasks" and isinstance(data, list):
            f.tasks = [x for x in data if isinstance(x, dict)]
            if (
                "done" in ask.parts
            ):  # the tool was allowed and answered: the same source's finished tasks of today
                start = datetime.combine(today, datetime.min.time(), tzinfo=now.tzinfo)
                try:
                    f.done = await env.momentum.completed_between(  # type: ignore[union-attr]
                        int(start.timestamp()), int(now.timestamp()) + 1
                    )
                except Exception:  # noqa: BLE001 - said as not read
                    f.done = None
        elif (
            name == "rituals.due"
        ):  # the journal's own switch and tier decided; private decisions are only counted
            try:
                f.decisions = env.rituals.decisions.logged()  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001
                f.ok[name] = False
        elif name == "momentum.reminders" and isinstance(data, list):
            f.reminders = [x for x in data if isinstance(x, dict)]
            if (
                "fired" in ask.parts
            ):  # the tool was allowed and answered: the same source's past reminders of today
                midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
                try:
                    rows = await env.momentum.came_due(int(midnight.timestamp()), now)  # type: ignore[union-attr]
                    f.reminders = with_deliveries(rows, env, (now - midnight).total_seconds())
                except Exception:  # noqa: BLE001 - said as a source that could not be read
                    f.reminders, f.ok[name] = [], False
        elif name == "balance.week" and isinstance(data, dict):
            f.balance_rows = [x for x in data.get("rows") or [] if isinstance(x, dict)]
            days = data.get("days_left")
            f.balance_days = days if isinstance(days, int) and not isinstance(days, bool) else None
            cats |= {str(x.get("category")) for x in f.balance_rows if x.get("category")}
        elif name == "daybook.today":
            f.log = str(res.summary)
            cats.add("general")
        elif name == "focus_shield.status" and isinstance(data, dict):
            f.focus = data
            cats |= {"health", "relationship"}  # gym and partner targets may be named
        if name != "daybook.today":
            cats.add(_CATS.get(name, "startup"))
    reply = compose(ask, f)
    if a.trace:
        a.trace("data_answer", detail=",".join(ask.parts))
    quoted = bool(
        f.tasks or f.reminders or f.done or f.log or f.decisions
    )  # app titles in the reply: a later model turn replays it as untrusted
    tail: list[Any] = a._reply_events(turn_id, cid, reply, tainted=quoted, cats=sorted(cats))
    return events + tail
