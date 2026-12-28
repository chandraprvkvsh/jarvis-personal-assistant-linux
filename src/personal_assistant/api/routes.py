"""JSON API under /api/v1. Every non-GET needs session + Origin + CSRF (security.auth.api_guard)."""

from __future__ import annotations

import re
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from personal_assistant.agent.actions import ActionError
from personal_assistant.agent.routines import RoutineError, RoutineIn
from personal_assistant.contracts.services import DocSource, IngestStatus, MemoryItem, Services
from personal_assistant.contracts.settings import AppSettings, SourcePolicy
from personal_assistant.contracts.tools import ActionRecord
from personal_assistant.data.db import audit
from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1", dependencies=[Depends(api_guard)])
CONV_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def svc(request: Request) -> Services:
    return request.app.state.services  # type: ignore[no-any-return]


def conn(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(501, "not available in fake mode")
    return rt.conn


def _action_call(exc: ActionError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


# ---- conversations
class NewConversation(BaseModel):
    title: str | None = Field(default=None, max_length=60)


@router.get("/conversations")
async def list_conversations(request: Request) -> list[dict[str, Any]]:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        return []
    rows = rt.conn.execute(
        "SELECT id,title,updated_utc FROM conversations ORDER BY updated_utc DESC LIMIT 50"
    ).fetchall()
    return [dict(r) for r in rows]


@router.post("/conversations", status_code=201)
async def new_conversation(body: NewConversation, request: Request) -> dict[str, Any]:
    cid = uuid4().hex
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None:
        import time

        t = int(time.time())
        rt.conn.execute(
            "INSERT INTO conversations(id,title,created_utc,updated_utc) VALUES(?,?,?,?)",
            (cid, body.title, t, t),
        )
    return {"id": cid, "title": body.title}


@router.get("/conversations/{cid}/messages")
async def messages(cid: str, request: Request) -> list[dict[str, Any]]:
    if not CONV_ID.match(cid):
        raise HTTPException(422, "bad conversation id")
    db = conn(request)
    rows = db.execute(
        # the newest 500, shown oldest first: a long conversation keeps its latest messages after a reload
        "SELECT * FROM (SELECT id,role,content,source,created_utc FROM messages WHERE conversation_id=? "
        "AND role IN('user','assistant','system_note') ORDER BY id DESC LIMIT 500) ORDER BY id",
        (cid,),
    ).fetchall()
    out = [dict(r) for r in rows]
    cites: dict[int, list[dict[str, Any]]] = {}
    for c in db.execute(
        "SELECT message_id,chunk_id,doc,heading,snippet,source FROM message_citations WHERE message_id IN "
        "(SELECT id FROM messages WHERE conversation_id=?) ORDER BY id",
        (cid,),
    ):
        cites.setdefault(c["message_id"], []).append(
            {k: c[k] for k in ("chunk_id", "doc", "heading", "snippet", "source")}
        )
    for m in out:  # ADDITIVE: citations (source chips) on assistant messages
        if m["id"] in cites:
            m["citations"] = cites[m["id"]]
    return out


@router.get("/conversations/{cid}/approvals")
async def conversation_approvals(cid: str, request: Request) -> list[dict[str, Any]]:
    """What became of the approvals this conversation asked for (approved, denied, expired, still
    waiting), so the Console can redraw the cards after a reload. The same redacted view the Actions page has, minus
    the arguments: id, tool, preview, tier, status, the result line and the two times."""
    if not CONV_ID.match(cid):
        raise HTTPException(422, "bad conversation id")
    store = getattr(svc(request).actions, "store", None)
    if store is None or not hasattr(store, "decided_in"):
        return []  # fake mode: nothing was ever asked
    out = []
    for r in store.decided_in(cid):
        summary = r.result.summary if r.result is not None and isinstance(r.result.summary, str) else ""
        out.append(
            {"id": str(r.id), "tool": r.tool, "preview": r.preview, "tier": r.tier.value, "status": r.status,
             "summary": summary[:300], "created_utc": r.created_utc, "decided_utc": r.decided_utc}
        )  # fmt: skip
    return out


@router.get("/messages/{message_id}/context")
async def message_context_view(message_id: int, request: Request) -> dict[str, Any]:
    """What an advice answer used: ids, categories and the user view. Never item text."""
    from personal_assistant.memory import message_context

    ctx = message_context.context_for(conn(request), message_id)
    if ctx is None:
        raise HTTPException(404, "no context recorded for this message")
    return ctx


# ---- approvals and actions
@router.get("/approvals")
async def approvals(request: Request) -> list[ActionRecord]:
    return await svc(request).approvals.pending()


@router.get("/approvals/{action_id}/forgets")
async def approval_forgets(action_id: UUID, request: Request) -> JSONResponse:
    """What a waiting memory.forget card deletes, passwords masked. For the user's card only: the text is in no
    ActionRecord, event or log."""
    from personal_assistant.agent.forget_view import forget_text

    rec = next((r for r in await svc(request).approvals.pending() if r.id == action_id), None)
    if rec is None:
        raise HTTPException(404, "no such waiting approval")
    text = await forget_text(conn(request), svc(request).memory, rec)
    return JSONResponse({"text": text}, headers={"Cache-Control": "no-store"})


@router.post("/approvals/{action_id}/approve")
async def approve(action_id: UUID, request: Request) -> ActionRecord:
    try:
        return await svc(request).approvals.approve(action_id)
    except ActionError as exc:
        raise _action_call(exc) from None


@router.post("/approvals/{action_id}/reject")
async def reject(action_id: UUID, request: Request) -> ActionRecord:
    try:
        return await svc(request).approvals.reject(action_id)
    except ActionError as exc:
        raise _action_call(exc) from None


@router.get("/actions")
async def actions(request: Request, limit: int = 100) -> list[ActionRecord]:
    return await svc(request).actions.recent(max(1, min(limit, 500)))


@router.post("/actions/{action_id}/undo")
async def undo(action_id: UUID, request: Request) -> ActionRecord:
    try:
        return await svc(request).actions.undo(action_id)
    except ActionError as exc:
        raise _action_call(exc) from None


# ---- memories
class MemoryCreate(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    kind: str = "fact"


class MemoryPatch(BaseModel):
    text: str | None = Field(default=None, max_length=500)
    pinned: bool | None = None
    share_with_llm: bool | None = None


@router.get("/memories")
async def list_memories(request: Request) -> list[MemoryItem]:
    mem = svc(request).memory
    safe = getattr(mem, "list_items_safe", None)  # never a 500 for a row this key cannot open
    return await (safe() if safe is not None else mem.list_items())


def _crisis_answer(request: Request, text: str | None) -> JSONResponse | None:
    """Crisis wording is never stored as a memory (a memory is shared with the model and replayed into later
    turns). The same fixed card the chat and the quick actions give, an ids-only `crisis.shown` row, nothing written."""
    if not text:
        return None
    from personal_assistant.agent import crisis, crisis_audit

    card = crisis.check_crisis_or_gentle(text)
    if card is None:
        return None
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None:
        crisis_audit.record(rt.conn, "quick", text)
    return JSONResponse(
        {"ok": True, "crisis": True, "card": card.model_dump()}, headers={"Cache-Control": "no-store"}
    )


KILL_TEXT = "The kill switch is on, so changes are paused. Turn it off to do this."


async def _kill_on(request: Request) -> bool:
    try:
        return bool((await svc(request).settings.get()).kill_switch)
    except Exception:  # noqa: BLE001
        return True  # cannot tell: fail closed


async def _write_gate(request: Request, event: str) -> None:
    """After the crisis check and before a low-risk write: the kill switch stops it (409, audited), then the
    per-minute cap on the user's low-risk writes (429 with Retry-After). Reads and the crisis card never come here."""
    rt = getattr(request.app.state, "runtime", None)
    if await _kill_on(request):
        if rt is not None:
            audit(rt.conn, "user", event, outcome="refused:kill_switch", detail={"via": "api"})
        raise HTTPException(409, KILL_TEXT)
    from personal_assistant.security import ratelimit

    cap = ratelimit.cap_for(request.app.state)
    wait = cap.allow()
    if wait:
        if rt is not None:
            audit(rt.conn, "user", "rate_limited", outcome="refused", detail={"via": "api", "what": event})
        raise HTTPException(
            429, cap.text(wait), headers={"Retry-After": str(wait), "Cache-Control": "no-store"}
        )


async def memory_adds(
    request: Request, memory_id: int, text: str | None, pinned: bool | None, share: bool | None
) -> bool:
    """True when this edit would ADD to what the model can see: new text, sharing a memory that is not shared, pinning
    one that is not pinned. The same values again add nothing (the /memory page posts the whole row back). A memory
    that cannot be found or read counts as adding (fail closed; the update itself then answers 404)."""
    mem = svc(request).memory
    safe = getattr(mem, "list_items_safe", None)
    try:
        items = await (safe() if safe is not None else mem.list_items())
    except Exception:  # noqa: BLE001
        return True
    cur = next((m for m in items if m.id == memory_id), None)
    if cur is None:
        return True
    if text is not None and text.strip() != (cur.text or "").strip():
        return True
    return bool((share and not cur.share_with_llm) or (pinned and not cur.pinned))


@router.post("/memories", status_code=201, response_model=MemoryItem)
async def create_memory(body: MemoryCreate, request: Request) -> Any:
    if body.kind not in ("fact", "preference"):
        raise HTTPException(422, "bad kind")
    card = _crisis_answer(request, body.text)
    if card is not None:
        return card
    await _write_gate(request, "memory.create")
    return await svc(request).memory.create(body.text, kind=body.kind)  # type: ignore[arg-type]


@router.patch("/memories/{memory_id}", response_model=MemoryItem)
async def patch_memory(memory_id: int, body: MemoryPatch, request: Request) -> Any:
    card = _crisis_answer(request, body.text)
    if card is not None:
        return card
    if await memory_adds(request, memory_id, body.text, body.pinned, body.share_with_llm):
        # new text, sharing with the model and pinning (a pinned memory is always sent) add to what the model sees;
        # un-sharing, un-pinning and deleting only take away, so they work with the kill switch on
        await _write_gate(request, "memory.update")
    try:
        return await svc(request).memory.update(
            memory_id, text=body.text, pinned=body.pinned, share_with_llm=body.share_with_llm
        )
    except KeyError:
        raise HTTPException(404, "no such memory") from None


@router.delete("/memories/{memory_id}", status_code=204)
async def delete_memory(memory_id: int, request: Request) -> None:
    try:
        await svc(request).memory.delete(memory_id)
    except KeyError:
        raise HTTPException(404, "no such memory") from None


# ---- memory suggestions (ADDITIVE): the assistant proposes, the user accepts or dismisses
@router.get("/memory/suggestions")
async def memory_suggestions(request: Request) -> list[dict[str, Any]]:
    rt = getattr(request.app.state, "runtime", None)
    return [] if rt is None else rt.assistant.suggestions.pending()


@router.post("/memory/suggestions/{suggestion_id}/accept", status_code=201, response_model=MemoryItem)
async def accept_suggestion(suggestion_id: int, request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(501, "not available in fake mode")
    # a suggestion kept from before a crisis phrase was known is checked again here, like every other memory write
    text = next((s["text"] for s in rt.assistant.suggestions.pending() if s["id"] == suggestion_id), None)
    card = _crisis_answer(request, text)
    if card is not None:
        return card
    await _write_gate(request, "memory.create")
    try:
        return await rt.assistant.suggestions.accept(suggestion_id, rt.assistant.memory)
    except KeyError:
        raise HTTPException(404, "no such pending suggestion") from None


@router.post("/memory/suggestions/{suggestion_id}/dismiss", status_code=204)
async def dismiss_suggestion(suggestion_id: int, request: Request) -> None:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(501, "not available in fake mode")
    try:
        rt.assistant.suggestions.dismiss(suggestion_id)
    except KeyError:
        raise HTTPException(404, "no such pending suggestion") from None


# ---- search (ADDITIVE): BM25, or BM25 + embeddings by reciprocal rank fusion when semantic search is on
@router.get("/search")
async def search(request: Request, q: str, limit: int = 10) -> dict[str, Any]:
    q = q.strip()
    if not q or len(q) > 300:
        raise HTTPException(422, "q must be 1..300 characters")
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(501, "Search is not available in fake mode.")
    if rt.env.notes is None:
        return {"mode": "bm25", "results": []}
    import asyncio

    mode, hits = await asyncio.to_thread(rt.env.notes.ranked, q, max(1, min(limit, 25)), False)
    return {
        "mode": mode,
        "results": [
            {
                "doc": h["relpath"],
                "heading": h["heading"],
                "snippet": " ".join(h["text"].split())[:240],
                "score": h["score"],
                "source": (h.get("source") or "").rstrip("/").rsplit("/", 1)[-1],
                "chunk_id": h["chunk_id"],
            }
            for h in hits
        ],
    }


class SemanticToggle(BaseModel):
    enabled: bool


@router.get("/search/status")
async def search_status(request: Request) -> dict[str, Any]:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None or rt.semantic is None:
        return {"enabled": False, "available": False, "reason": "not available in fake mode"}
    return rt.semantic.status()  # type: ignore[no-any-return]


@router.post("/search/semantic")
async def search_semantic(body: SemanticToggle, request: Request) -> dict[str, Any]:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None or rt.semantic is None:
        raise HTTPException(501, "not available in fake mode")
    rt.semantic.set_enabled(body.enabled)
    return rt.semantic.status()  # type: ignore[no-any-return]


@router.post("/search/index", status_code=202)
async def search_index(request: Request) -> dict[str, Any]:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None or rt.semantic is None:
        raise HTTPException(501, "not available in fake mode")
    if not rt.semantic.enabled():
        raise HTTPException(409, "semantic search is off")
    n = await rt.semantic.index_async()
    return {"indexed_now": n, **rt.semantic.status()}


# ---- daily briefing (ADDITIVE)
class BriefingSettings(BaseModel):
    enabled: bool | None = None
    time: str | None = Field(default=None, pattern=r"^\d{1,2}:\d{2}$")
    notify: bool | None = None
    quiet_start: str | None = Field(default=None, pattern=r"^\d{1,2}:\d{2}$")
    quiet_end: str | None = Field(default=None, pattern=r"^\d{1,2}:\d{2}$")
    llm_timeout_s: int | None = Field(default=None, ge=1, le=120)


def _briefing(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None or rt.briefing is None:
        raise HTTPException(501, "not available in fake mode")
    return rt.briefing


@router.get("/briefing")
async def get_briefing(request: Request) -> dict[str, Any]:
    """Today's briefing, else the latest one, else {"exists": false}."""
    svc_ = _briefing(request)
    b = svc_.get(svc_.clock().date().isoformat()) or svc_.get()
    return b or {"exists": False}


@router.post("/briefing/generate")
async def generate_briefing(request: Request, force: bool = True, notify: bool = False) -> dict[str, Any]:
    from personal_assistant.agent.briefing import KillSwitchOn

    svc_ = _briefing(request)
    try:
        b = await svc_.generate(force=force)
    except KillSwitchOn:  # a briefing reads every source and calls the model; the service audits the refusal
        raise HTTPException(409, KILL_TEXT) from None
    if notify:
        await svc_.notify_once(b["date"])
        b = svc_.get(b["date"]) or b
    return b  # type: ignore[no-any-return]


@router.get("/briefing/settings")
async def get_briefing_settings(request: Request) -> dict[str, Any]:
    return _briefing(request).config()  # type: ignore[no-any-return]


@router.put("/briefing/settings")
async def put_briefing_settings(body: BriefingSettings, request: Request) -> dict[str, Any]:
    try:
        return _briefing(request).set_config(body.model_dump(exclude_none=True))  # type: ignore[no-any-return]
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


# ---- routines (ADDITIVE): {id,name,trigger:{kind,spec},action:{tool,args,notify},enabled,last_run_utc,last_status,run_count}
class RoutinePatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    trigger: dict[str, Any] | None = None
    action: dict[str, Any] | None = None
    enabled: bool | None = None


def _routines(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None or rt.routines is None:
        raise HTTPException(501, "not available in fake mode")
    return rt.routines


@router.get("/routines")
async def list_routines(request: Request) -> list[dict[str, Any]]:
    return _routines(request).list_all()  # type: ignore[no-any-return]


@router.post("/routines", status_code=201)
async def create_routine(body: RoutineIn, request: Request) -> dict[str, Any]:
    try:
        return _routines(request).create(body)  # type: ignore[no-any-return]
    except RoutineError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/routines/{routine_id}")
async def get_routine(routine_id: int, request: Request) -> dict[str, Any]:
    try:
        return _routines(request).get(routine_id)  # type: ignore[no-any-return]
    except KeyError:
        raise HTTPException(404, "no such routine") from None


@router.patch("/routines/{routine_id}")
async def patch_routine(routine_id: int, body: RoutinePatch, request: Request) -> dict[str, Any]:
    try:
        return _routines(request).update(routine_id, body.model_dump(exclude_none=True))  # type: ignore[no-any-return]
    except KeyError:
        raise HTTPException(404, "no such routine") from None
    except RoutineError as exc:
        raise HTTPException(422, str(exc)) from None


@router.delete("/routines/{routine_id}", status_code=204)
async def delete_routine(routine_id: int, request: Request) -> None:
    try:
        _routines(request).delete(routine_id)
    except KeyError:
        raise HTTPException(404, "no such routine") from None


@router.post("/routines/{routine_id}/run")
async def run_routine(routine_id: int, request: Request) -> dict[str, Any]:
    try:
        return await _routines(request).run_routine(routine_id, reason="manual")  # type: ignore[no-any-return]
    except KeyError:
        raise HTTPException(404, "no such routine") from None


# ---- queue and source health (ADDITIVE)
@router.get("/queue")
async def queue(request: Request) -> dict[str, Any]:
    """{busy, waiting, current:{turn_id,conversation_id,elapsed_s}|null, model:{ok,last_delay_s}, sources:{name:{state,failures,retry_in_s}}}"""
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        return {
            "busy": False,
            "waiting": 0,
            "current": None,
            "model": {"ok": None, "last_delay_s": None},
            "sources": {},
        }
    out = rt.assistant.queue_status()
    out["sources"] = {k: b.snapshot() for k, b in rt.env.breakers.items()}
    return out  # type: ignore[no-any-return]


# ---- sources
class SourceCreate(BaseModel):
    path: str = Field(min_length=1, max_length=1000)
    globs: str | None = Field(default=None, max_length=200)


class SourcePatch(BaseModel):
    enabled: bool | None = None
    share_with_llm: bool | None = None


@router.get("/sources")
async def list_sources(request: Request) -> list[DocSource]:
    return await svc(request).ingest.list_sources()


@router.post("/sources", status_code=201)
async def add_source(body: SourceCreate, request: Request) -> DocSource:
    try:
        return await svc(request).ingest.add_source(body.path, globs=body.globs)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.patch("/sources/{source_id}")
async def patch_source(source_id: int, body: SourcePatch, request: Request) -> DocSource:
    try:
        return await svc(request).ingest.update_source(
            source_id, enabled=body.enabled, share_with_llm=body.share_with_llm
        )
    except KeyError:
        raise HTTPException(404, "no such source") from None
    except ValueError as e:  # a private notes source cannot be shared with the model
        raise HTTPException(409, str(e)) from None


@router.post("/sources/{source_id}/scan")
async def scan_source(source_id: int, request: Request) -> IngestStatus:
    try:
        return await svc(request).ingest.scan(source_id)
    except KeyError:
        raise HTTPException(404, "no such source") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


# ---- settings, ops, kill, health, ptt
@router.get("/settings")
async def get_settings(request: Request) -> AppSettings:
    return await svc(request).settings.get()


@router.put("/settings")
async def put_settings(body: AppSettings, request: Request) -> AppSettings:
    """The UI's whole-object save (appearance, panel layout). It can never LOOSEN a safety setting: a partial
    body, or a page that read the settings before the user changed them, used to switch the kill switch off, share a
    source with the model again and turn web search on, with only a generic audit row. Here the kill switch only goes
    on (off is POST /kill, audited), a source policy only narrows and unknown sources are dropped (widening is the Data
    page or `pa sources`), web search only goes off and its address is kept (both are set on their own screens)."""
    store = svc(request).settings
    cur = await store.get()
    kept: list[str] = []
    turned_on = body.kill_switch and not cur.kill_switch
    if cur.kill_switch and not body.kill_switch:
        kept.append("kill_switch")
    body.kill_switch = cur.kill_switch or body.kill_switch
    sources: dict[str, SourcePolicy] = {}
    for name, pol in cur.sources.items():
        new = body.sources.get(name, pol)
        sources[name] = SourcePolicy(
            enabled=pol.enabled and new.enabled, share_with_llm=pol.share_with_llm and new.share_with_llm
        )
        if (new.enabled and not pol.enabled) or (new.share_with_llm and not pol.share_with_llm):
            kept.append("sources")
    if any(name not in cur.sources for name in body.sources):
        kept.append("sources")
    body.sources = sources
    if (body.web_search_enabled and not cur.web_search_enabled) or body.web_search_url != cur.web_search_url:
        kept.append("web_search")
    body.web_search_enabled = cur.web_search_enabled and body.web_search_enabled
    body.web_search_url = cur.web_search_url
    out = await store.put(body)
    if turned_on:
        _audit_kill(request, True)
    rt = getattr(request.app.state, "runtime", None)
    if kept and rt is not None:  # names of the settings only, never a value
        audit(
            rt.conn, "user", "settings.put_kept", outcome=",".join(dict.fromkeys(kept)), detail={"via": "api"}
        )
    return out


@router.get("/ops")
async def ops(request: Request, refresh: bool = False) -> Any:
    return await svc(request).ops.snapshot(refresh=refresh)


def _audit_kill(request: Request, on: bool) -> None:
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None:
        audit(rt.conn, "user", "kill_switch", outcome="on" if on else "off", detail={"via": "api"})


class Kill(BaseModel):
    on: bool


@router.post("/kill")
async def kill(body: Kill, request: Request) -> dict[str, bool]:
    s = await svc(request).settings.get()
    s.kill_switch = body.on
    await svc(request).settings.put(s)
    _audit_kill(request, body.on)
    return {"kill_switch": body.on}


@router.post("/ptt", status_code=202)
async def ptt(request: Request) -> dict[str, bool]:
    """`pa ptt toggle` style request: the open page (polling `state.ptt_toggles`) starts push-to-talk."""
    request.app.state.ptt_toggles = getattr(request.app.state, "ptt_toggles", 0) + 1
    return {"accepted": True}


@router.post("/momentum/proposals/{proposal_id}/{verb}")
async def momentum_proposal(proposal_id: int, verb: str, request: Request) -> dict[str, Any]:
    """Approvals-page click only (not a model tool): accept or reject one momentum proposal."""
    if verb not in ("accept", "reject"):
        raise HTTPException(404, "unknown action")
    rt = getattr(request.app.state, "runtime", None)
    if rt is None or rt.env.momentum is None:
        raise HTTPException(501, "momentum adapter not available")
    from personal_assistant.adapters.base import SourceUnavailable
    from personal_assistant.data.db import audit

    await _write_gate(request, f"momentum.proposal.{verb}")  # both verbs write to the Planner
    try:
        res = await rt.env.momentum.proposal_decide(proposal_id, verb == "accept")
    except SourceUnavailable as exc:
        raise HTTPException(502, str(exc)) from None
    audit(rt.conn, "user", f"momentum.proposal.{verb}", outcome="ok")
    return dict(res)
