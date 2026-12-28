"""Additional tools: ops.days_until, ops.what_changed, notes.quick_note (slice 2) and later slices' tools."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import date, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field

from personal_assistant import ports
from personal_assistant.adapters.base import plain_enum
from personal_assistant.agent import fuzzy
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import (
    DataClass,
    RiskTier,
    ToolResult,
    ToolSpec,
    UndoKind,
    UndoToken,
)
from personal_assistant.security import model_audit
from personal_assistant.security.consent import ConsentStore, category_for_source
from personal_assistant.security.credentials import REFUSAL, holds_secret
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

TZ = user_tz()
QUICK_SOURCE = "assistant://quick-notes"


class DaysUntilArgs(BaseModel):
    target: str = Field(min_length=1, max_length=120)


class Empty(BaseModel):
    pass


class QuickNote(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def _today() -> date:
    return datetime.now(TZ).date()


async def candidates(ctx: Ctx, *, tasks: bool = True, down: list[str] | None = None) -> list[tuple[str, str]]:
    """(label, ISO date) pairs from settings countdowns, business-hub applications, momentum goals and tasks. The name
    of a source that could not be read is added to `down`."""
    down = [] if down is None else down
    out: list[tuple[str, str]] = []
    if ctx.env.settings is not None:
        for c in ctx.env.settings.get_sync().countdowns:
            out.append((c.label, c.date))
    fh, mom = ctx.env.business_hub, ctx.env.momentum
    if fh is not None:
        try:
            for a in await fh.applications(limit=50):
                if a.get("deadline_date"):
                    out.append(
                        (
                            f"{a.get('program', '')} {a.get('cycle_label') or ''} deadline".strip(),
                            a["deadline_date"],
                        )
                    )
        except Exception:  # a down source means fewer candidates; the caller says so
            down.append("Business Hub")
    if mom is not None:
        try:
            for g in await mom.goals():
                if g.get("target_date"):
                    out.append((g["statement"], g["target_date"]))
            for t in (await mom.tasks(limit=50)) if tasks else []:
                if t.get("due_date"):
                    out.append((t["title"], t["due_date"]))
        except Exception:
            down.append("the Planner")
    return out


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DAY_MONTH = re.compile(rf"(?:the )?(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {_MONTH}(?:,? (\d{{4}}))?")
_MONTH_DAY = re.compile(rf"{_MONTH} (?:the )?(\d{{1,2}})(?:st|nd|rd|th)?(?:,? (\d{{4}}))?")


_MONTH_ONLY = (
    r"january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec"
)


def _calendar_day(t: str, today: date) -> date | None:
    """ "15 january", "Jan 15", "new year", "christmas": the next one from today (today counts), or the year said."""
    low = " ".join(t.lower().split()).removeprefix("the ")
    low = re.sub(r"^(?:new year(?:'?s)?(?: day)?)$", "1 january", low)
    low = re.sub(r"^(?:christmas|xmas)(?: day)?$", "25 december", low)
    if m := _DAY_MONTH.fullmatch(low):
        day, month, year = m.group(1), m.group(2), m.group(3)
    elif m := _MONTH_DAY.fullmatch(low):
        month, day, year = m.group(1), m.group(2), m.group(3)
    elif re.fullmatch(_MONTH_ONLY, low):
        month, day, year = low, "1", None  # "until march": its first day
    else:
        return None
    mo = _MONTHS.index(month[:3]) + 1
    for y in [int(year)] if year else range(today.year, today.year + 9):  # 29 February may be years away
        try:
            d = date(y, mo, int(day))
        except ValueError:
            continue
        if year or d >= today:
            return d
    return None


async def days_until(ctx: Ctx, target: str) -> ToolResult:
    t = target.strip().rstrip("?.")
    today = _today()
    m = re.fullmatch(r"\d{4}-\d{2}-\d{2}", t)
    if m:
        try:
            d = date.fromisoformat(t)
        except ValueError:
            return ToolResult(ok=False, summary="That is not a valid date.")
        n = (d - today).days
        return ToolResult(ok=True, summary=_phrase(t, d, n), data={"days": n, "date": t})
    from personal_assistant.agent.router import parse_date

    named = parse_date(
        t.lower().removeprefix("next ").removeprefix("this "), today
    )  # "wednesday", "tomorrow", "in 3 days"
    if named:
        n = (date.fromisoformat(named) - today).days
        return ToolResult(
            ok=True, summary=_phrase(t, date.fromisoformat(named), n), data={"days": n, "date": named}
        )
    cal = _calendar_day(t, today)
    if cal is not None:
        n = (cal - today).days
        return ToolResult(ok=True, summary=_phrase(t, cal, n), data={"days": n, "date": cal.isoformat()})
    fellowship_asked = bool(re.search(r"\b(fellowship|fellowship program)\b", t, re.I))
    down: list[str] = []
    # a task titled "Finish Fellowship deck" is not the Fellowship deadline
    cands = await candidates(ctx, tasks=not fellowship_asked, down=down)
    if fellowship_asked:
        fellowship = [c for c in cands if re.search(r"\b(fellowship|fellowship program)\b", c[0], re.I)]
        if not fellowship and "Business Hub" in down:  # its dates live there: another date is not the answer
            return ToolResult(
                ok=False, summary="I could not read Business Hub, so I cannot tell you the Fellowship date."
            )
        cands = fellowship or cands
    rest = re.sub(
        r"(?i)\b(fellowship|fellowship program|deadline|due|date|application|cutoff|the|my)\b", "", t
    ).strip()
    if (
        fellowship_asked and not rest and cands
    ):  # "the Fellowship deadline": nothing else to match on, take the nearest Fellowship date
        near = min(
            (c for c in cands if date.fromisoformat(c[1]) >= today), key=lambda c: c[1], default=cands[0]
        )
        nd = date.fromisoformat(near[1])
        days = (nd - today).days
        return ToolResult(
            ok=True,
            summary=_phrase(near[0], nd, days),
            data={"days": days, "date": near[1], "label": near[0]},
        )
    best, top = fuzzy.pick(rest or t, cands, lambda c: c[0], min_score=0.4)
    if best is None:
        if top:
            return ToolResult(ok=False, summary="Which one: " + "; ".join(c[0] for c in top) + "?")
        if down:
            return ToolResult(
                ok=False,
                summary=f"I could not read {' or '.join(down)}, so I cannot tell if {t!r} has a date.",
            )
        return ToolResult(ok=False, summary=f"I found no date for {t!r}. Say a date like 2027-01-20.")
    d = date.fromisoformat(best[1])
    n = (d - today).days
    return ToolResult(
        ok=True, summary=_phrase(best[0], d, n), data={"days": n, "date": best[1], "label": best[0]}
    )


def _phrase(label: str, d: date, n: int) -> str:
    if n > 0:
        return f"{label}: {n} days left ({d.isoformat()})"
    if n == 0:
        return f"{label}: today ({d.isoformat()})"
    return f"{label}: {-n} days ago ({d.isoformat()})"


def _flat(cards: list[Any], pols: dict[str, Any], consent: Any = None) -> dict[str, list[str]]:
    from personal_assistant.adapters.ops import CARD_SOURCES, NEVER_TO_MODEL

    out: dict[str, list[str]] = {}
    for c in cards:
        src = CARD_SOURCES.get(c.id)
        if c.id in NEVER_TO_MODEL or c.id == "assistant" or c.state == "unavailable":
            continue
        if src is not None and not (pols.get(src) and pols[src].share_with_llm):
            continue
        if consent is not None and not consent.source_allowed(
            src
        ):  # per-category consent (placeholder not needed: a diff)
            model_audit.record("ops-card", c.id, category_for_source(src), included=False, reason="consent")
            continue
        out[c.id] = [f"{i.label}: {i.value or ''}".strip() for i in c.items]
    return out


async def what_changed(ctx: Ctx) -> ToolResult:
    ops, settings = ctx.env.ops, ctx.env.settings
    if ops is None or settings is None:
        return ToolResult(ok=False, summary="The ops board is not available.")
    snap = await ops.snapshot()
    now_cards = _flat(snap.cards, settings.get_sync().sources, ConsentStore(settings.conn))
    conn = settings.conn
    row = conn.execute("SELECT value_json, updated_utc FROM settings WHERE key='ops_baseline'").fetchone()
    t = int(time.time())

    def store() -> None:
        conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES('ops_baseline',?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            (json.dumps(now_cards), t),
        )

    if row is None:
        store()
        # follow-up: a first look says where things stand, not only that tracking started (re-test turn 31)
        now_lines = [f"{k.replace('_', ' ')}: {'; '.join(v[:3])}" for k, v in now_cards.items() if v]
        where = (" Right now: " + " | ".join(now_lines) + ".") if now_lines else ""
        return ToolResult(
            ok=True,
            summary=(
                "I have no earlier snapshot, so I can't say what changed yet; I will compare against this one from "
                "now on (track changes)." + where
            )[:480],
            data={"added": {}, "removed": {}, "now": now_cards},
        )
    old = json.loads(row["value_json"])
    added = {k: [i for i in v if i not in old.get(k, [])][:8] for k, v in now_cards.items()}
    removed = {k: [i for i in v if i not in now_cards.get(k, [])][:8] for k, v in old.items()}
    added = {k: v for k, v in added.items() if v}
    removed = {k: v for k, v in removed.items() if v}
    if t - int(row["updated_utc"]) >= 3600:
        store()
    if not added and not removed:
        return ToolResult(
            ok=True, summary="Nothing has changed since I last looked.", data={"added": {}, "removed": {}}
        )
    parts = [f"{k}: +{len(v)}" for k, v in added.items()] + [f"{k}: -{len(v)}" for k, v in removed.items()]
    lines = [f"new in {k}: {'; '.join(v[:3])}" for k, v in added.items()] + [
        f"gone from {k}: {'; '.join(v[:3])}" for k, v in removed.items()
    ]
    return ToolResult(
        ok=True,
        summary=("Changes: " + ", ".join(parts) + ". " + " | ".join(lines))[:480],
        data={"added": added, "removed": removed},
    )


def add_quick_note(conn: Any, text: str) -> int:
    """Store a note as a one-chunk markdown document under the assistant's own source. Returns the document id.
    Health or relationship text (by content) goes to a private source that is never shared with a model
    (memory/private_notes.py)."""
    from personal_assistant.memory import private_notes
    from personal_assistant.security.content_category import classify

    t = int(time.time())
    category = classify(text)
    sid = private_notes.source_id(conn, private_notes.source_path(category))
    stamp = datetime.fromtimestamp(t, TZ).strftime("%Y-%m-%d %H:%M")
    rel = f"note-{t}-{hashlib.sha256(text.encode()).hexdigest()[:6]}.md"
    did = conn.execute(
        "INSERT INTO documents(source_id,relpath,sha256,size,mtime,kind,title,status,ingested_utc) VALUES(?,?,?,?,?,'md',?,'ok',?)",
        (sid, rel, hashlib.sha256(text.encode()).hexdigest(), len(text), t, text[:50], t),
    ).lastrowid
    conn.execute(
        "INSERT INTO chunks(document_id,ord,heading,text,char_start,char_end,token_est) VALUES(?,?,?,?,?,?,?)",
        (did, 0, f"Quick note {stamp}", text, 0, len(text), max(1, len(text) // 4)),
    )
    if category is not None:
        private_notes.record_private(conn, "note", int(did or 0), category)
    return int(did or 0)


def build_extra(reg: ToolRegistry) -> None:
    async def run_days(a: DaysUntilArgs, ctx: Ctx) -> ToolResult:
        return await days_until(ctx, a.target)

    reg.register(
        FnTool(
            ToolSpec(
                name="ops.days_until",
                description="Days until a date or named deadline (an ISO date, Fellowship, a goal, an application, a countdown).",
                args_model=DaysUntilArgs,
                tier=RiskTier.READ,
                data_class=DataClass.GENERAL,
                source="ops",
                undo=UndoKind.NONE,
            ),
            run_days,
            lambda a: f"Days until {a.target}",
        )
    )

    async def run_changed(a: Any, ctx: Ctx) -> ToolResult:
        return await what_changed(ctx)

    reg.register(
        FnTool(
            ToolSpec(
                name="ops.what_changed",
                description="What changed on the ops board since the assistant last looked (new and finished items).",
                args_model=Empty,
                tier=RiskTier.READ,
                data_class=DataClass.GENERAL,
                source="ops",
                undo=UndoKind.NONE,
            ),
            run_changed,
            lambda a: "Compare the ops board with the last look",
        )
    )

    async def run_note(a: QuickNote, ctx: Ctx) -> ToolResult:
        if holds_secret(a.text):
            return ToolResult(ok=False, summary=REFUSAL)
        conn = ctx.env.settings.conn if ctx.env.settings is not None else None
        if conn is None:
            return ToolResult(ok=False, summary="Notes storage is not available.")
        did = add_quick_note(conn, a.text.strip())
        return ToolResult(
            ok=True,
            summary="Saved the note.",
            undo=UndoToken(
                tool="notes.quick_note", payload={"document_id": did}, expires_utc=int(time.time()) + 86400
            ),
        )

    async def undo_note(token: UndoToken, ctx: Ctx) -> ToolResult:
        conn = ctx.env.settings.conn if ctx.env.settings is not None else None
        if conn is None:
            return ToolResult(ok=False, summary="Notes storage is not available.")
        cur = conn.execute("DELETE FROM documents WHERE id=?", (int(token.payload["document_id"]),))
        if cur.rowcount == 0:
            return ToolResult(ok=False, summary="That note was not there any more, so nothing was removed.")
        return ToolResult(ok=True, summary="Note removed.")

    reg.register(
        FnTool(
            ToolSpec(
                name="notes.quick_note",
                description="Save a quick free-text note to the user's local notes (searchable later). Local only, undoable.",
                args_model=QuickNote,
                tier=RiskTier.LOW,
                data_class=DataClass.NOTES,
                source="notes",
                undo=UndoKind.LOCAL,
            ),
            run_note,
            lambda a: f"Save note: {a.text}",
            undo_note,
        )
    )


# ---- notes.cite, ops.weekly_review, momentum.capture_note -------------------------------------------------
class CiteArgs(BaseModel):
    chunk_id: int | None = None
    query: str | None = Field(default=None, min_length=1, max_length=300)


class CaptureNote(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


async def notes_cite(ctx: Ctx, chunk_id: int | None, query: str | None) -> ToolResult:
    notes = ctx.env.notes
    if notes is None:
        return ToolResult(ok=False, summary="Notes are not available.")
    hit: dict[str, Any] | None = None
    if chunk_id is not None:
        hit = await notes.read(chunk_id, shared_only=True)
    elif query:
        hits = await notes.search(query, limit=1, shared_only=True)
        hit = hits[0] if hits else None
    else:
        return ToolResult(ok=False, summary="Give a chunk_id or a query to cite.")
    if not hit:
        return ToolResult(ok=False, summary="No matching note passage to cite.")
    src = str(hit.get("source") or "")
    label = "quick notes" if src.startswith("assistant://") else (src.rstrip("/").rsplit("/", 1)[-1] or src)
    cite = {
        "chunk_id": hit["chunk_id"],
        "doc": hit.get("relpath"),
        "heading": hit.get("heading"),
        "source": label,
        "quote": " ".join(str(hit.get("text", "")).split())[:300],
    }
    where = f"{cite['doc']}" + (f" > {cite['heading']}" if cite["heading"] else "")
    return ToolResult(ok=True, summary=f"Source: {where} ({label}).", data=cite)


async def weekly_review(ctx: Ctx) -> ToolResult:
    """Structured review of the last 7 days from the sources (read-only). Unshared or failing sources are left out."""
    from personal_assistant.adapters.balance import gym_words

    today = _today()
    start = datetime.combine(today - timedelta(days=7), datetime.min.time(), TZ)
    end = datetime.combine(today + timedelta(days=1), datetime.min.time(), TZ)
    pols = ctx.env.settings.get_sync().sources if ctx.env.settings is not None else {}

    def shared(src: str) -> bool:
        p = pols.get(src)
        return p is not None and p.enabled and p.share_with_llm

    out: dict[str, Any] = {
        "period": {"start": start.date().isoformat(), "end": today.isoformat()},
        "wins": [], "slipped": [], "stuck": [], "next_week": [], "follow_ups_overdue": [], "pipeline": {}, "deadlines": [], "focus": [],
        "unavailable": [],
    }  # fmt: skip
    iso = today.isoformat()
    nxt = (today + timedelta(days=7)).isoformat()

    async def part(src: str, fn: Any) -> None:
        if not shared(src):
            return
        try:
            await fn()
        except Exception:
            out["unavailable"].append(NAMES_FH.get(src, src))

    async def mom() -> None:
        m = ctx.env.momentum
        if m is None:
            raise RuntimeError("not configured")
        for t in await m.completed_between(int(start.timestamp()), int(end.timestamp())):
            out["wins"].append(t["title"])
        for t in await m.tasks(limit=50):
            d = t.get("due_date")
            if d and d < iso:
                out["slipped"].append(
                    {"title": t["title"], "days_late": (today - date.fromisoformat(d)).days}
                )
            elif d and d <= nxt:
                out["next_week"].append({"title": t["title"], "due": d})
        out["stuck"] = [t["title"] for t in await m.stale_tasks(14, 10)]

    async def fh() -> None:
        f = ctx.env.business_hub
        if f is None:
            raise RuntimeError("not configured")
        for t in await f.tasks(due_on_or_before=iso, limit=50):
            if t.get("kind") == "follow_up" and t.get("due_date"):
                out["follow_ups_overdue"].append(
                    {"title": t["title"], "days_late": (today - date.fromisoformat(t["due_date"])).days}
                )
        s = await f.summary()
        if isinstance(s, dict):
            out["pipeline"] = {k: v for k, v in list(s.items())[:8] if not isinstance(v, list)}
        for a in await f.applications(limit=50):
            d = a.get("deadline_date")
            if d and 0 <= (date.fromisoformat(d) - today).days <= 30:
                out["deadlines"].append(
                    {
                        "label": f"{a.get('program', '')} {a.get('cycle_label') or ''}".strip(),
                        "days": (date.fromisoformat(d) - today).days,
                    }
                )

    async def fg() -> None:
        g = ctx.env.focus_shield
        if g is None:
            raise RuntimeError("not configured")
        from personal_assistant.agent import focus_status
        from personal_assistant.security.consent import ConsentStore

        conn = getattr(
            ctx.env.settings, "conn", None
        )  # no store: fail closed, the relationship target is left out
        st = focus_status.for_model(await g.status(), ConsentStore(conn) if conn is not None else None)
        if isinstance(st, dict):
            for t in st.get("targets", []):
                if isinstance(t, dict) and t.get("key") == "gym":  # the same words as Balance / the pack
                    out["focus"].append(f"{gym_words(t)} ({plain_enum(t.get('pace'))})")
                    continue
                out["focus"].append(
                    f"{focus_status.display(t)}: {t.get('done')}/{t.get('target')} ({plain_enum(t.get('pace'))})"
                )

    await part("momentum", mom)
    await part("business_hub", fh)
    await part("focus_shield", fg)
    summary = (
        f"Week {out['period']['start']} to {out['period']['end']}: {len(out['wins'])} wins, {len(out['slipped'])} slipped, "
        f"{len(out['stuck'])} stuck, {len(out['follow_ups_overdue'])} overdue follow-ups"
        + (f"; unavailable: {', '.join(out['unavailable'])}" if out["unavailable"] else "")
        + "."
    )
    return ToolResult(ok=True, summary=summary, data=out)


NAMES_FH = {"momentum": "momentum", "business_hub": "business-hub", "focus_shield": "focus-shield"}


def build_more(reg: ToolRegistry) -> None:
    async def run_cite(a: CiteArgs, ctx: Ctx) -> ToolResult:
        return await notes_cite(ctx, a.chunk_id, a.query)

    reg.register(
        FnTool(
            ToolSpec(
                name="notes.cite",
                description="Give the exact source (document, heading, quote) for a note passage by chunk_id or query.",
                args_model=CiteArgs,
                tier=RiskTier.READ,
                data_class=DataClass.NOTES,
                source="notes",
                undo=UndoKind.NONE,
            ),
            run_cite,
            lambda a: "Cite a note passage",
        )
    )

    async def run_review(a: Any, ctx: Ctx) -> ToolResult:
        return await weekly_review(ctx)

    reg.register(
        FnTool(
            ToolSpec(
                name="ops.weekly_review",
                description="Structured review of the last 7 days: wins, slipped and stuck tasks, overdue follow-ups, pipeline, deadlines, focus.",
                args_model=Empty,
                tier=RiskTier.READ,
                data_class=DataClass.BUSINESS,
                source="ops",
                undo=UndoKind.NONE,
                timeout_s=60.0,
            ),
            run_review,
            lambda a: "Build the weekly review",
        )
    )

    async def run_capture(a: CaptureNote, ctx: Ctx) -> ToolResult:
        if ctx.env.momentum is None:
            raise RuntimeError("momentum not configured")
        res = await ctx.env.momentum.capture_note(a.text.strip())
        if res.get("status") == "held":
            return ToolResult(ok=False, summary="The Planner held that text and saved nothing.", data=res)
        return ToolResult(
            ok=True,
            summary=res.get("warning") or "Sent to momentum capture. Review the proposals in momentum.",
            data=res,
            link=ports.link("momentum", "capture"),
        )

    reg.register(
        FnTool(
            ToolSpec(
                name="momentum.capture_note",
                description="Send free text to momentum's capture; momentum turns it into proposals you review there. Needs approval.",
                args_model=CaptureNote,
                tier=RiskTier.CONFIRM,
                data_class=DataClass.BUSINESS,
                source="momentum",
                undo=UndoKind.NONE,
                undo_note="review or reject the proposals in momentum",
                timeout_s=240.0,
            ),
            run_capture,
            lambda a: f"Send to momentum capture: {a.text}",
        )
    )
