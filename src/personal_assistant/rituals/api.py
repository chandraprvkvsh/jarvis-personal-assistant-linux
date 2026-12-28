"""`/api/v1/rituals`: the user's console page for rituals and relationship support.

Same guard as the other console routes (session middleware, and for writes an allowed Origin plus the CSRF header). These
are the user's own buttons: JSON only, never HTML; every response is `no-store`, `nosniff` and has `<`, `>` and `&`
escaped inside the JSON so the output is inert even if a client renders it wrongly. Error bodies never echo input.
Relationship routes exist here for the user UI and nowhere as a model tool.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from personal_assistant.rituals.models import RitualError, RitualNotFound
from personal_assistant.rituals.service import RitualsService
from personal_assistant.security.auth import api_guard

_CONV_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")  # the same rule as /ws/chat
router = APIRouter(prefix="/api/v1/rituals", dependencies=[Depends(api_guard)])
MAX_BODY = 32 * 1024
_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
_ESC = {ord("<"): "\\u003c", ord(">"): "\\u003e", ord("&"): "\\u0026"}


class SafeJSON(JSONResponse):
    def render(self, content: Any) -> bytes:
        return (
            json.dumps(content, ensure_ascii=True, separators=(",", ":"), default=str)
            .translate(_ESC)
            .encode("ascii")
        )


def _out(body: Any, status: int = 200) -> SafeJSON:
    return SafeJSON(body, status_code=status, headers=_HEADERS)


def _err(status: int, message: str) -> SafeJSON:
    return _out({"error": message}, status)


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswerIn(_Body):
    question: str = Field(max_length=20)
    text: str = Field(max_length=1000)
    category: str | None = Field(default=None, max_length=20)


class EveningAnswerIn(_Body):
    question: str = Field(max_length=20)
    text: str = Field(max_length=1000)
    category: str | None = Field(default=None, max_length=20)


class Top3In(_Body):
    items: list[str] = Field(max_length=10)


class PremortemIn(_Body):
    decision: str = Field(max_length=500)
    reasons: list[str] = Field(max_length=10)
    check_back: str = Field(max_length=10)
    category: str | None = Field(default=None, max_length=20)


class DecisionIn(_Body):
    decision: str = Field(max_length=500)
    options: list[str] = Field(max_length=6)
    confidence: int
    check_back: str = Field(max_length=10)
    category: str | None = Field(default=None, max_length=20)
    premortem_id: int | None = None


class OutcomeIn(_Body):
    outcome: str = Field(max_length=20)
    note: str = Field(default="", max_length=500)


class ActivityIn(_Body):
    day: str = Field(max_length=10)
    last_hour: int
    count: int


class DateIn(_Body):
    kind: str = Field(max_length=20)
    month: int
    day: int
    year: int | None = None
    label: str = Field(default="", max_length=80)


class PrefIn(_Body):
    kind: Literal["likes", "dislikes"]
    text: str = Field(max_length=200)


class NoteIn(_Body):
    text: str = Field(max_length=500)
    name: str | None = Field(default=None, max_length=60)


class IfThenIn(_Body):
    cue: str = Field(max_length=120)
    action: str = Field(max_length=200)
    name: str | None = Field(default=None, max_length=60)
    cadence_days: int = 7
    fade_after: int = 3


def _svc(request: Request) -> RitualsService | None:
    app = request.app
    svc = getattr(app.state, "rituals", None)
    if svc is None:
        conn = getattr(getattr(app.state, "runtime", None), "conn", None)
        if conn is None:
            return None
        svc = RitualsService(conn)
        app.state.rituals = svc
    import personal_assistant.rituals as pkg

    pkg.bind(svc)
    return svc


async def _body(request: Request, model: type[_Body]) -> Any:
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY):
        raise RitualError("request body too large")
    chunks: list[bytes] = []
    seen = 0
    async for chunk in request.stream():
        seen += len(chunk)
        if seen > MAX_BODY:
            raise RitualError("request body too large")
        chunks.append(chunk)
    try:
        data = json.loads(b"".join(chunks) or b"{}")
        if not isinstance(data, dict):
            raise ValueError
        return model.model_validate(data)
    except ValidationError as e:
        fields = sorted({str(err["loc"][0]) if err["loc"] else "body" for err in e.errors()})
        raise RitualError("invalid field: " + ", ".join(fields)) from None
    except (ValueError, RecursionError):
        raise RitualError("body must be a JSON object") from None


def _path_name(name: str) -> str:
    if "/" in name:
        raise RitualError("a name used in a URL cannot contain a slash")
    return name


async def _run(request: Request, fn: Any) -> SafeJSON:
    svc = _svc(request)
    if svc is None:
        return _err(501, "rituals are not running")
    try:
        result = fn(svc)
        if hasattr(result, "__await__"):
            result = await result
        return _out(result)
    except RitualNotFound as e:
        return _err(404, str(e))
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))


# ---- what is due, settings
@router.get("/due")
async def due(request: Request) -> SafeJSON:
    def go(s: RitualsService) -> Any:
        ps = s.due_today(respect_quiet=False, mark=False)
        s.record_screened(ps)  # shown on the user's screen: ids-only audit for a replaced prompt
        return {
            "prompts": [
                {"kind": p.kind, "text": p.text, "priority": p.priority, "category": p.category, "id": p.id}
                for p in ps
            ]
        }

    return await _run(request, go)


@router.get("/settings")
async def get_settings(request: Request) -> SafeJSON:
    return await _run(request, lambda s: s.settings.get().model_dump())


@router.put("/settings")
async def put_settings(request: Request) -> SafeJSON:
    try:
        raw = json.loads((await request.body())[:MAX_BODY] or b"{}")
        if not isinstance(raw, dict):
            raise ValueError
    except (ValueError, RecursionError):
        return _err(422, "body must be a JSON object")
    return await _run(request, lambda s: s.settings.update(raw).model_dump())


# ---- weekly review
@router.get("/week")
async def week(request: Request) -> SafeJSON:
    env = getattr(getattr(request.app.state, "runtime", None), "env", None)

    async def go(s: RitualsService) -> Any:
        from personal_assistant.rituals.sources import adapter_sources

        srcs = (
            adapter_sources(
                momentum=env.momentum, focus_shield=env.focus_shield, balance=env.balance, now=s.now()
            )
            if env is not None
            else {}
        )
        return {"review": await s.week.start(srcs, persist=False)}

    return await _run(request, go)


@router.post("/week/answers")
async def week_answer(request: Request) -> SafeJSON:
    try:
        b: AnswerIn = await _body(request, AnswerIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(request, lambda s: {"review": s.week.answer(b.question, b.text, b.category)})


@router.get("/week/history")
async def week_history(request: Request, weeks: int = 4) -> SafeJSON:
    return await _run(request, lambda s: {"weeks": s.week.history(weeks)})


# ---- evening review
@router.post("/evening/start")
async def evening_start(request: Request, conversation_id: str | None = None) -> SafeJSON:
    """Start today's evening review. With `conversation_id` (the console's Evening button) the review also opens in
    that chat: `say` is its opening line and the next chat answers there are proposed as evening answers."""
    runtime = getattr(request.app.state, "runtime", None)
    env = getattr(runtime, "env", None)
    if conversation_id is not None and not _CONV_ID.match(conversation_id):
        return _err(422, "bad conversation id")

    async def go(s: RitualsService) -> Any:
        from personal_assistant.rituals.sources import evening_sources

        srcs = (
            evening_sources(
                momentum=getattr(env, "momentum", None),
                focus_shield=getattr(env, "focus_shield", None),
                now=s.now(),
            )
            if env is not None
            else {}
        )
        data = await s.evening.start(srcs)
        out: dict[str, Any] = {"evening": data}
        assistant = getattr(runtime, "assistant", None)
        if conversation_id is not None and assistant is not None:
            out["say"] = assistant.begin_evening(conversation_id, data)
        return out

    return await _run(request, go)


@router.get("/evening/last")
async def evening_last(request: Request) -> SafeJSON:
    return await _run(request, lambda s: {"last": s.evening.last()})


@router.get("/evening/history")
async def evening_history(request: Request, days: int = 7) -> SafeJSON:
    return await _run(request, lambda s: {"evenings": s.evening.history(days)})


@router.post("/evening/answers")
async def evening_answer(request: Request) -> SafeJSON:
    try:
        b: EveningAnswerIn = await _body(request, EveningAnswerIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(request, lambda s: {"last": s.evening.answer(b.question, b.text, b.category)})


@router.post("/evening/top3")
async def evening_top3(request: Request) -> SafeJSON:
    try:
        b: Top3In = await _body(request, Top3In)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(
        request, lambda s: s.evening.top3(b.items)
    )  # proposals only: the user confirms each task


# ---- pre-mortems, decisions, calibration
@router.post("/premortems")
async def add_premortem(request: Request) -> SafeJSON:
    try:
        b: PremortemIn = await _body(request, PremortemIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(
        request, lambda s: {"id": s.decisions.add_premortem(b.decision, b.reasons, b.check_back, b.category)}
    )


@router.get("/premortems")
async def premortems(request: Request) -> SafeJSON:
    return await _run(request, lambda s: {"premortems": s.decisions.premortems()})


@router.post("/premortems/{pid}/close")
async def close_premortem(request: Request, pid: int) -> SafeJSON:
    return await _run(request, lambda s: (s.decisions.close_premortem(pid), {"ok": True})[1])


@router.post("/decisions")
async def add_decision(request: Request) -> SafeJSON:
    try:
        b: DecisionIn = await _body(request, DecisionIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(
        request,
        lambda s: {
            "id": s.decisions.add_decision(
                b.decision, b.options, b.confidence, b.check_back, b.category, b.premortem_id
            )
        },
    )


@router.get("/decisions")
async def decisions(request: Request, open: bool = False) -> SafeJSON:  # noqa: A002
    return await _run(request, lambda s: {"decisions": s.decisions.items(open_only=open)})


@router.post("/decisions/{did}/outcome")
async def decision_outcome(request: Request, did: int) -> SafeJSON:
    try:
        b: OutcomeIn = await _body(request, OutcomeIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(
        request, lambda s: (s.decisions.review(did, b.outcome, b.note), {"decision": s.decisions.get(did)})[1]
    )


@router.get("/calibration")
async def calibration(request: Request) -> SafeJSON:
    return await _run(request, lambda s: s.decisions.calibration())


# ---- recovery gap
@router.post("/activity")
async def activity(request: Request) -> SafeJSON:
    try:
        b: ActivityIn = await _body(request, ActivityIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(
        request, lambda s: (s.recovery.record_activity(b.day, b.last_hour, b.count), {"ok": True})[1]
    )


@router.get("/recovery")
async def recovery(request: Request) -> SafeJSON:
    return await _run(request, lambda s: s.recovery.state())


# ---- relationship rituals (owner UI only: no model tool reads any of this)
@router.get("/people")
async def people(request: Request) -> SafeJSON:
    return await _run(request, lambda s: {"people": s.rel.people()})


@router.get("/people/{name}")
async def person(request: Request, name: str) -> SafeJSON:
    return await _run(request, lambda s: s.rel.export(_path_name(name)))


@router.post("/people/{name}/dates")
async def add_date(request: Request, name: str) -> SafeJSON:
    try:
        b: DateIn = await _body(request, DateIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(
        request, lambda s: {"id": s.rel.add_date(_path_name(name), b.kind, b.month, b.day, b.year, b.label)}
    )


@router.post("/people/{name}/prefs")
async def add_pref(request: Request, name: str) -> SafeJSON:
    try:
        b: PrefIn = await _body(request, PrefIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(request, lambda s: {"id": s.rel.add_pref(_path_name(name), b.kind, b.text)})


@router.delete("/people/{name}")
async def forget_person(request: Request, name: str, confirm: bool = False) -> SafeJSON:
    if not confirm:
        return _err(400, "deleting everything about a person needs confirm=true")
    return await _run(
        request, lambda s: s.rel.forget_report(_path_name(name))
    )  # {deleted: counts, not_covered}


@router.post("/appreciations")
async def add_appreciation(request: Request) -> SafeJSON:
    try:
        b: NoteIn = await _body(request, NoteIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(request, lambda s: {"id": s.rel.add_appreciation(b.text, b.name)})


@router.post("/moments")
async def add_moment(request: Request) -> SafeJSON:
    try:
        b: NoteIn = await _body(request, NoteIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(request, lambda s: {"id": s.rel.log_moment(b.text, b.name)})


@router.post("/ifthen")
async def add_ifthen(request: Request) -> SafeJSON:
    try:
        b: IfThenIn = await _body(request, IfThenIn)
    except RitualError as e:
        return _err(413 if "too large" in str(e) else 422, str(e))
    return await _run(
        request, lambda s: {"id": s.rel.add_ifthen(b.cue, b.action, b.name, b.cadence_days, b.fade_after)}
    )


@router.post("/ifthen/{rid}/done")
async def ifthen_done(request: Request, rid: int) -> SafeJSON:
    return await _run(request, lambda s: s.rel.done(rid, s.today()))


@router.delete("/ifthen/{rid}")
async def ifthen_remove(request: Request, rid: int) -> SafeJSON:
    return await _run(request, lambda s: (s.rel.remove_ifthen(rid), {"ok": True})[1])
