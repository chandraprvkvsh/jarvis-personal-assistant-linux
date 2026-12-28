"""The one entry the turn loop calls before its fast router: the user's profile commands and the plain data
questions are answered here without a model; everything else returns None and the turn goes on as before."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from personal_assistant.agent.quality import about_you, data_answers


async def pre_route(a: Any, turn_id: UUID, cid: str, text: str, tts_recent: bool) -> list[Any] | None:
    cmd = about_you.parse(text)
    if cmd is not None and a.registry.get("profile.set_about") is not None:
        _tag_owner_turn(a, cid)
        spec = a.registry.get("profile.set_about")
        args = spec.spec.args_model.model_validate({"field": cmd.field, "value": cmd.value})
        evs, res, pending = await a._dispatch(
            turn_id, cid, "profile.set_about", args, tainted=tts_recent, actor="router", origin="router"
        )
        if pending:
            reply = "I need your approval for that: " + res.summary + " Approve it on the screen."
        else:
            reply = res.summary
        done: list[Any] = a._reply_events(turn_id, cid, reply, cats=[about_you.CATEGORY])
        return list(evs) + done
    if about_you.asks_profile(text):
        _tag_owner_turn(a, cid)
        s = about_you.summary(about_you.get(a.settings))
        reply = (
            f"From your settings: {s}. Change any of it by saying, for example, 'my work day starts at 9'."
            if s
            else "You haven't told me about yourself yet. Say 'call me' and your name, or 'my work day starts at 9'."
        )
        shown: list[Any] = a._reply_events(turn_id, cid, reply, cats=[about_you.CATEGORY])
        return shown
    events = await data_answers.try_answer(a, turn_id, cid, text, tts_recent)
    if events is None:
        # "waht reminders do i hve" went to the model, which said three tasks were due today
        plain = _typos_fixed(text)
        if plain != text:
            events = await data_answers.try_answer(a, turn_id, cid, plain, tts_recent)
    return events


_SHORT_SLIPS = {"hve": "have", "hav": "have", "shwo": "show", "sho": "show", "taks": "tasks", "tsk": "task", "tsks": "tasks",
                "waht": "what", "wat": "what", "wats": "what's", "whats": "what's", "teh": "the"}  # fmt: skip


def _typos_fixed(text: str) -> str:
    """The words a lookup is asked in, spelling repaired. Used for reads only: nothing is written from it."""
    from personal_assistant.agent.routing.classify import normalise

    return normalise(" ".join(_SHORT_SLIPS.get(w.lower(), w) for w in text[:300].split()))


def _tag_owner_turn(a: Any, cid: str) -> None:
    """The user's own profile words ("call me Asha") are general-category text: replayed to a model only while
    `general` is allowed, like the profile line itself (the stored row keeps the words for the user's own view)."""
    try:
        umid = a._turn_umid.get(cid)
        if umid:
            a._tag(umid, [about_you.CATEGORY])
    except Exception:  # noqa: S110 - tagging is best effort; the turn still answers
        pass


def about_line(settings: Any, consent: Any) -> str:
    """The About-you line for a prompt ('' when unset or `general` is not allowed); never raises."""
    try:
        return about_you.model_line(settings, consent)
    except Exception:
        return ""
