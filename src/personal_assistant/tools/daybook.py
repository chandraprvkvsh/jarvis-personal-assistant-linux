"""Life logger tools.

| tool | tier | data class | voice | model-callable |
|---|---|---|---|---|
| `daybook.log` | CONFIRM | GENERAL | A, origin "daybook" only | no: only the daybook LOG path proposes it |
| `daybook.log_health` | CONFIRM | HEALTH | PHYSICAL (one per batch; carries every Vitalis copy) | no |
| `daybook.undo` | CONFIRM | GENERAL | A, origin "daybook" only | no |
| `daybook.query`, `daybook.today`, `daybook.rules` | READ | GENERAL (source `daybook`, share_with_llm off by default) | - | yes |

`daybook.log` and `daybook.log_health` commit drafts the user saw in ONE read-back; they cannot add, change or invent an
entry (daybook commits only ids of drafts in that batch). Health and relationship rows reach a model as counts only.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind, UndoToken
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry, now_utc

_ID = r"^[A-Za-z0-9_-]{1,64}$"
_DATE = r"^\d{4}-\d{2}-\d{2}$"
UNDO_WINDOW_S = 24 * 3600
# Live: the old line said "ask in chat" to someone who had just asked in chat.
PRIVATE_QUERY = (
    "That is private (health or relationship) log data, so I do not look it up this way. Ask a plain question such "
    "as 'how much did I sleep this week' or 'what did I eat on Monday', or open the Log page."
)
LOST_FIX = " The rest may not have been saved: check the Log page, then say it again."
LOST_NEW = " The new entries may not have been saved: check the Log page, then say them again."
NOT_BACK = "I could not confirm that the old value is back: check the Log page."
UNDO_REST = "The rest could not be undone yet: undo it again."
NOTHING_LEFT = "There was nothing left to undo in that log."
Target = Literal["planner_balance", "focus_shield", "vitalis", "business_hub"]


class Changes(BaseModel):
    """What a correction may change (daybook re-validates all of it)."""

    model_config = {"extra": "forbid"}
    qty: float | None = Field(default=None, ge=0, le=100000)
    unit: (
        Literal["min", "km", "steps", "count", "drinks", "cups", "l", "glasses", "kg", "inr", "rating"] | None
    ) = None
    date: str | None = Field(default=None, pattern=_DATE)
    at: str | None = Field(default=None, pattern=r"^\d\d:\d\d$")
    # the entry's attrs with a meal moved to another slot ("no, that was lunch"); daybook replaces attrs as a whole
    attrs: dict[str, str | int | float | bool] | None = Field(default=None, max_length=12)

    @field_validator("attrs")
    @classmethod
    def _attrs(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        from personal_assistant.adapters.daybook import ATTR_KEYS

        if v is None:
            return None
        if set(v) - ATTR_KEYS or any(isinstance(x, str) and len(x) > 60 for x in v.values()):
            raise ValueError("attrs may only hold the life log's own short fields")
        mins = v.get("minutes")  # or a session's length put right ("the run was 40 minutes, not 32")
        timed = isinstance(mins, int | float) and not isinstance(mins, bool) and 1 <= mins <= 1440
        if v.get("slot") not in ("breakfast", "lunch", "dinner", "snack", "other") and not timed:
            raise ValueError(
                "attrs are only changed to move a meal to another slot or to set a session's minutes"
            )
        return v


class Correction(BaseModel):
    entry_id: str = Field(pattern=_ID)
    changes: Changes


class Commit(BaseModel):
    """One read-back's part: drafts to commit and corrections to apply. `entry_ids` may be empty for the health part
    when it only releases Vitalis copies; `batch_id` is None for a correction alone."""

    batch_id: str | None = Field(default=None, pattern=_ID)
    entry_ids: list[str] = Field(default_factory=list, max_length=40)
    corrections: list[Correction] = Field(default_factory=list, max_length=10)
    channel: Literal["voice_yes", "typed_yes"] = (
        "typed_yes"  # how the general part's yes arrived (daybook.log)
    )

    @field_validator("entry_ids")
    @classmethod
    def _ids(cls, v: list[str]) -> list[str]:
        if any(not re.match(_ID, x) for x in v):
            raise ValueError("entry ids must be daybook ids")
        return v


class Undo(BaseModel):
    batch_id: str = Field(pattern=_ID)


class Where(BaseModel):
    quality: Literal["good"] | None = None
    min_minutes: int | None = Field(default=None, ge=1, le=1440)
    weekdays: bool | None = None
    weekday: bool | None = None


QType = Literal[
    "work.*", "work.deep", "work.total", "exercise.run", "exercise.gym", "exercise.walk", "habit.meditation",
    "habit.reading", "habit.screen_time", "food.meal", "drink.alcohol", "drink.caffeine", "sleep.duration",
    "sleep.bedtime", "startup.action", "spend",
]  # fmt: skip


class Query(BaseModel):
    metric: Literal["days", "count_days", "sum", "avg", "last", "compare_sum", "scorecard"]
    type: QType | None = None
    unit: Literal["min", "km", "count", "drinks"] | None = None
    from_: str | None = Field(default=None, alias="from", pattern=_DATE)
    to: str | None = Field(default=None, pattern=_DATE)
    where: Where | None = None
    ranges: list[list[str]] | None = Field(default=None, max_length=2)

    model_config = {"populate_by_name": True}

    def params(self) -> dict[str, Any]:
        out: dict[str, Any] = {"metric": self.metric}
        for k, v in (("type", self.type), ("unit", self.unit), ("from", self.from_), ("to", self.to)):
            if v is not None:
                out[k] = v
        if self.where is not None:
            w = self.where.model_dump(exclude_none=True)
            if w:
                out["where"] = w
        if self.ranges is not None:
            out["ranges"] = self.ranges
        return out


class Empty(BaseModel):
    pass


def _what(a: Commit, kind: str) -> str:
    n, c = len(a.entry_ids), len(a.corrections)
    bits = [f"log {n} {kind} entr{'y' if n == 1 else 'ies'}"] if n or not c else []
    if c:
        bits.append(f"correct {c} entr{'y' if c == 1 else 'ies'}")
    return " and ".join(bits).capitalize()


def _private(t: str | None) -> bool:
    from personal_assistant.agent.daybook.readback import private_type

    return private_type(t)


def _spec(name: str, desc: str, args: type[BaseModel], tier: RiskTier, dc: DataClass, **kw: Any) -> ToolSpec:
    return ToolSpec(
        name=name, description=desc, args_model=args, tier=tier, data_class=dc, source="daybook", **kw
    )


def _need(ctx: Ctx) -> Any:
    ll = getattr(ctx.env, "daybook", None)
    if ll is None:
        raise RuntimeError("daybook is not configured")
    return ll


def _late(n: int) -> str:
    if not n:
        return ""
    return (
        f" {n} older cop{'y was' if n == 1 else 'ies were'} not made: that app only records the current day."
    )


async def _supersede(
    ll: Any, entry_id: str, changes: dict[str, Any], channel: str, key: str
) -> dict[str, Any]:
    """One correction. No usable answer: asked once more with the same key, so daybook tells what became of the first."""
    try:
        res = await ll.supersede(entry_id, changes, channel, key)
    except SourceUnavailable as exc:
        if "returned 4" in str(exc):
            raise  # refused: nothing to learn
        res = await ll.supersede(entry_id, changes, channel, key)
    return dict(res)


async def _is_live(ll: Any, entry_id: str, day: str) -> bool:
    """Is this entry in the log again? `day` is the corrected entry's: a correction may have moved it by some days."""
    try:
        at = date.fromisoformat(day)
        rows = await ll.entries((at - timedelta(days=40)).isoformat(), (at + timedelta(days=40)).isoformat())
    except (SourceUnavailable, ValueError, OverflowError):
        return False  # cannot tell: never claimed
    return any(e.get("id") == entry_id for e in rows)


def build_daybook(reg: ToolRegistry) -> None:
    from personal_assistant.agent.daybook.projections import (
        copy_lock,
        correct_vitalis_copy,
        drain,
        vitalis_copy,
    )
    from personal_assistant.agent.daybook.readback import receipt

    async def _commit(a: Commit, ctx: Ctx, channel: str) -> ToolResult:
        ll = _need(ctx)
        fixed = moved = stuck = repeats = 0
        fixes: list[dict[str, str]] = []  # each correction's own daybook batch, so an undo can take it back
        lost = ""
        for i, c in enumerate(a.corrections):
            changes = c.changes.model_dump(exclude_none=True)
            if not changes:
                continue
            async with copy_lock():  # no drain between the correction and its Vitalis row
                ref = await vitalis_copy(ll, c.entry_id)
                try:
                    res = await _supersede(ll, c.entry_id, changes, channel, f"{ctx.idempotency_key}-fix{i}")
                except SourceUnavailable:
                    if not fixed:
                        raise  # nothing was changed yet
                    lost = LOST_FIX
                    break
                fixed += 1
                news = [e for e in res.get("entries") or [] if isinstance(e, dict) and e.get("id")]
                new = news[-1] if news else {}
                if res.get("id"):
                    fixes.append({"batch": str(res["id"]), "old": c.entry_id, "new": str(new.get("id", "")),
                                  "date": str(new.get("date", ""))})  # fmt: skip
                if ref is not None:
                    done = await correct_vitalis_copy(ctx.env, ref, res)
                    moved, stuck = moved + (done is True), stuck + (done is False)
        logged = 0
        if a.batch_id and not lost:
            try:
                res = await ll.commit(a.batch_id, channel, ctx.idempotency_key, entry_ids=list(a.entry_ids))
            except SourceUnavailable:
                if not fixed:
                    raise
                res, lost = {}, LOST_NEW  # the corrections are saved: say so and keep them undoable
            found = res.get("result")
            r = found if isinstance(found, dict) else {}
            logged = len(r.get("committed") or [])
            repeats = len(r.get("duplicates") or [])
        counts = await drain(ctx.env)
        logged += fixed
        msg = receipt(
            logged,
            counts.get("written", 0) + counts.get("held_by_target", 0) + moved,
            counts.get("pending", 0),
        )
        if repeats:
            msg += f" {repeats} already in the log with the same values, so not added again."
        msg += lost
        if stuck:
            msg += " Vitalis still shows the old minutes: change that entry in Vitalis."
        if counts.get("held_by_target"):
            msg += " Vitalis showed safety guidance: open Vitalis to read it."
        msg += _late(counts.late)
        payload: dict[str, Any] = {"batch_id": a.batch_id} if a.batch_id else {}
        if fixes:
            payload["fixes"] = fixes
        undo = (
            UndoToken(tool="daybook.log", payload=payload, expires_utc=now_utc() + UNDO_WINDOW_S)
            if payload
            else None
        )
        return ToolResult(ok=True, summary=msg[:480], data={"logged": logged, "copies": counts}, undo=undo)

    async def _undo_fix(fix: dict[str, Any], ctx: Ctx) -> tuple[bool, bool]:
        """Take one correction back: daybook removes the corrected entry and makes the old one live again. Returns
        (the old entry is live again, Vitalis still shows the corrected values)."""
        ll = _need(ctx)
        bid, new, old = (str(fix.get(k, "")) for k in ("batch", "new", "old"))
        moved, res = None, {}
        async with copy_lock():  # no drain between the undo and the Vitalis row
            ref = await vitalis_copy(ll, new) if new else None
            try:
                res = await ll.undo(bid, f"undo-{bid}")
            except SourceUnavailable as exc:
                if "409" not in str(exc) and "already" not in str(exc):
                    raise
            if (
                res and ref is not None
            ):  # the old copy goes back into the same Vitalis row, never a second one
                moved = await correct_vitalis_copy(ctx.env, ref, {"entries": [{"id": old}]})
        gone = [e for e in res.get("entries") or [] if isinstance(e, dict)]
        day = str(fix.get("date") or (gone[-1].get("date") if gone else ""))
        stale = any(
            isinstance(p, dict) and p.get("state") == "stale_at_target" for p in res.get("projections") or []
        )
        # daybook answers 200 even when it could not restore the old entry, so that is looked up
        return await _is_live(ll, old, day), stale and moved is not True

    def _took_back(back: int, lost: int, stale: int) -> str:
        msg = f"Took back {back} correction{'' if back == 1 else 's'}." if back or not lost else ""
        if lost:
            msg += f" {NOT_BACK}"
        if stale:
            msg += " Vitalis still shows the corrected values: change them in Vitalis."
        return msg.strip()

    async def _undo_saved(token: UndoToken, ctx: Ctx) -> ToolResult:
        payload = token.payload
        todo = [f for f in payload.get("fixes") or [] if isinstance(f, dict)]
        batch = {"batch_id": payload["batch_id"]} if payload.get("batch_id") else {}
        back = lost = stale = 0

        def rest(left: dict[str, Any]) -> ToolResult:
            """A later step failed: say what is done, and keep only the steps that are left."""
            return ToolResult(
                ok=False,
                summary=f"{_took_back(back, lost, stale)} {UNDO_REST}"[:480],
                undo=UndoToken(tool=token.tool, payload=left, expires_utc=token.expires_utc),
            )

        while todo:
            try:
                live, shown = await _undo_fix(todo[-1], ctx)
            except SourceUnavailable:
                if not back + lost:
                    raise  # nothing was changed yet
                return rest({**batch, "fixes": todo})
            todo.pop()
            back, lost, stale = back + live, lost + (not live), stale + shown
        if batch:
            try:
                res = await _undo_batch(str(batch["batch_id"]), ctx)
            except SourceUnavailable:
                if not back + lost:
                    raise
                return rest(batch)
            data = res.data if isinstance(res.data, dict) else {}
            if not back + lost:
                nothing = not any(data.get(k) for k in ("undone", "already", "refused"))
                return ToolResult(ok=False, summary=NOTHING_LEFT) if nothing else res
            undone, left, msg = int(data.get("undone", 0)), int(data.get("left", 0)), res.summary + " "
        else:
            undone, left, msg = 0, 0, _late((await drain(ctx.env)).late).strip()
            msg += " " if msg else ""
        msg += _took_back(back, lost, stale)
        return ToolResult(
            ok=back + undone > 0,
            summary=msg[:480],
            data={"undone": undone + back, "left": left + lost + stale},
        )

    async def _undo_batch(batch_id: str, ctx: Ctx) -> ToolResult:
        ll = _need(ctx)
        try:
            res = await ll.undo(batch_id, f"undo-{batch_id}")
        except SourceUnavailable as exc:
            if "returned 409" not in str(exc):
                raise
            # daybook answers 409 both for "already undone" and "too old to undo": its own record tells which
            if (await ll.get_batch(batch_id)).get("status") == "undone":
                return ToolResult(ok=True, summary="That was already undone.", data={"already": True})
            return ToolResult(
                ok=False,
                summary="The life log refused to undo those entries: they are still logged. Use the Log page.",
                data={"refused": True},
            )
        counts = await drain(ctx.env)
        n = sum(1 for e in (res.get("entries") or []) if isinstance(e, dict) and e.get("status") == "deleted")
        stale = sum(
            1
            for p in (res.get("projections") or [])
            if isinstance(p, dict) and p.get("state") == "stale_at_target"
        )
        stale += counts.get("stale_at_target", 0)
        msg = f"Undone: {n} entr{'y' if n == 1 else 'ies'}."
        if stale:
            msg += f" {stale} cop{'y' if stale == 1 else 'ies'} must be removed in the other app (Vitalis has no undo)."
        msg += _late(counts.late)
        return ToolResult(ok=True, summary=msg, data={"undone": n, "left": stale})

    async def log(a: Commit, ctx: Ctx) -> ToolResult:
        return await _commit(a, ctx, a.channel)

    async def log_health(a: Commit, ctx: Ctx) -> ToolResult:
        return await _commit(a, ctx, "click")  # runs only after a physical approval (policy: PHYSICAL)

    async def undo_fn(token: UndoToken, ctx: Ctx) -> ToolResult:
        return await _undo_saved(token, ctx)

    reg.register(
        FnTool(
            _spec(
                "daybook.log",
                "Save the general entries of one life-log read-back (and their Planner / Focus Shield copies).",
                Commit,
                RiskTier.CONFIRM,
                DataClass.GENERAL,
                undo=UndoKind.REMOTE,
                model_callable=False,
                undo_note="say undo that within 24 hours",
            ),  # fmt: skip
            log,
            lambda a: _what(a, "life-log"),
            undo=undo_fn,
        )
    )
    reg.register(
        FnTool(
            _spec(
                "daybook.log_health",
                "Save the health entries of one life-log read-back and every Vitalis copy of it (one approval).",
                Commit,
                RiskTier.CONFIRM,
                DataClass.HEALTH,
                undo=UndoKind.REMOTE,
                model_callable=False,
                undo_note="say undo that within 24 hours; Vitalis copies are removed in Vitalis",
            ),  # fmt: skip
            log_health,
            lambda a: _what(a, "health") + " (and copies)",
            undo=undo_fn,
        )
    )

    async def undo(a: Undo, ctx: Ctx) -> ToolResult:
        return await _undo_batch(a.batch_id, ctx)

    reg.register(
        FnTool(
            _spec(
                "daybook.undo",
                "Undo one life-log batch (within 24 hours).",
                Undo,
                RiskTier.CONFIRM,
                DataClass.GENERAL,
                undo=UndoKind.NONE,
                model_callable=False,
            ),  # fmt: skip
            undo,
            lambda a: "Undo your last life-log save: every entry saved with it, health and other, is removed",
        )
    )

    async def query(a: Query, ctx: Ctx) -> ToolResult:
        # shown to the user as it is (never to the model): it must say what to do next, in the chat they are already in
        from personal_assistant.agent.daybook.readback import answer

        if _private(a.type):
            return ToolResult(
                ok=True,
                summary=PRIVATE_QUERY,
                withheld=True,
            )
        p = a.params()
        res = await _need(ctx).query(p)
        found = res.get("result")
        r = found if isinstance(found, dict) else {}
        if a.metric == "scorecard":  # rules over private types are reported as counts only to a model
            r = {
                "scorecard": [
                    {k: s.get(k) for k in ("rule", "met", "value", "target")}
                    for s in r.get("scorecard") or []
                ]
            }
        return ToolResult(ok=True, summary=answer(p, r)[:480], data=r)

    reg.register(
        FnTool(
            _spec(
                "daybook.query",
                "Answer a question about the owner's own life log (days, sums, last time, rules), "
                "computed from stored entries. General types only.",
                Query,
                RiskTier.READ,
                DataClass.GENERAL,
                undo=UndoKind.NONE,
            ),  # fmt: skip
            query,
            lambda a: "Read the life log",
        )
    )

    async def today(a: Empty, ctx: Ctx) -> ToolResult:
        from personal_assistant.agent.daybook.readback import entry_words
        from personal_assistant.config import user_tz

        d = datetime.now(user_tz())
        d = d - timedelta(days=1) if d.hour < 4 else d
        items = await _need(ctx).entries(d.date().isoformat(), d.date().isoformat())
        general = [e for e in items if not _private(e["type"])]
        private = len(items) - len(general)
        words = "; ".join(entry_words(e, detail=False) for e in general[:20]) or "nothing general yet"
        tail = (
            f" Plus {private} private entr{'y' if private == 1 else 'ies'} (shown on screen only)."
            if private
            else ""
        )
        return ToolResult(
            ok=True,
            summary=f"Today: {words}.{tail}"[:480],
            data={"general": len(general), "private": private},
        )

    reg.register(
        FnTool(
            _spec(
                "daybook.today",
                "Today's life-log entries (general ones; private ones as a count).",
                Empty,
                RiskTier.READ,
                DataClass.GENERAL,
                undo=UndoKind.NONE,
            ),  # fmt: skip
            today,
            lambda a: "Read today's life log",
        )
    )

    async def rules(a: Empty, ctx: Ctx) -> ToolResult:
        rs = await _need(ctx).rules()
        if not rs:
            return ToolResult(ok=True, summary="No life-log rules are set.", data=[])
        names = "; ".join(str(r.get("text") or r.get("id"))[:60] for r in rs[:12])
        return ToolResult(ok=True, summary=f"{len(rs)} rules: {names}"[:480], data=[r.get("id") for r in rs])

    reg.register(
        FnTool(
            _spec(
                "daybook.rules",
                "The owner's life-log rules (dos and don'ts).",
                Empty,
                RiskTier.READ,
                DataClass.GENERAL,
                undo=UndoKind.NONE,
            ),  # fmt: skip
            rules,
            lambda a: "Read the life-log rules",
        )
    )
