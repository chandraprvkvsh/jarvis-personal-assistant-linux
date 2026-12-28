"""The projection drain (5.9 and 7): copies of committed daybook entries into the
apps that can hold them, each through the route that app really has (verified against planner/, work/ and vitalis/ at):

| target | route | backdating |
|---|---|---|
| Planner Balance | form `POST /balance/log` (kind deep_work / sleep (hours) / relationship (+label)), proof: X-Balance-Log-Id; undo: `POST /balance/log/{id}/delete` | 60 days |
| Focus Shield | `POST /api/assistant/v1/life-logs` (gym, relationship_time), `/distraction-logs` (category must exist); Idempotency-Key; undo `/writes/{id}/undo` | today only |
| Vitalis | forms `/log/activity`, `/log/food`, `/log/sleep`, `/log/mood`, `/log/symptom`, `/log/measurement`; hours of sleep ride on the Planner Balance copy; proof: a new row id (ids only) | yes, except mood |
| Business Hub | `POST /api/assistant/v1/interactions` needs a contact/deal/org id: the assistant API has no contact search, so a named contact is not resolvable here | - |

A target that is down leaves the row `pending` (the entry is already safe in daybook); a shape the target cannot hold is
`skipped` with a reason; a Vitalis safety card is `held_by_target`. Nothing here ever raises into a turn.
"""

from __future__ import annotations

import asyncio
import time
import uuid
import weakref
from datetime import datetime
from typing import Any

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.vitalis import NOT_SAVED

__all__ = ["Counts", "copy_lock", "correct_vitalis_copy", "drain", "undo_copy", "vitalis_copy"]

DRAIN_TIMEOUT_S = 8.0
# A drain gives up on a Vitalis form after DRAIN_TIMEOUT_S, but the form itself may run for 30 s and still be saved: an
# attempt without a known outcome is not posted again before this much time has passed.
REPOST_GRACE_S = 60.0
_PART_TIME = {"morning": "08:00", "afternoon": "14:00", "evening": "18:00", "night": "21:00"}
_SLOT_TIME = {"breakfast": "08:30", "lunch": "13:00", "dinner": "20:30", "snack": "16:30"}


class Skip(Exception):
    """The target cannot hold this shape (a reason code, never text from the entry)."""


def _key(p: dict[str, Any], suffix: str = "") -> str:
    base = str(
        p.get("idempotency_key") or uuid.uuid5(uuid.NAMESPACE_URL, f"{p.get('entry_id')}/{p.get('target')}/1")
    )
    return base if not suffix else str(uuid.uuid5(uuid.NAMESPACE_URL, base + suffix))


def _when(e: dict[str, Any]) -> str:
    a = e.get("attrs") or {}
    hhmm = a.get("at") or _SLOT_TIME.get(str(a.get("slot"))) or _PART_TIME.get(str(a.get("part"))) or "12:00"
    return f"{e['date']}T{hhmm}"


def _only_today(env: Any, e: dict[str, Any]) -> None:
    """Focus Shield and Vitalis' mood form stamp the day they are written. daybook skips an older day when the entry is
    committed, but a copy that waited for an app that was down can be delivered a day or more later."""
    from personal_assistant.agent.daybook.route import _logical_today
    from personal_assistant.config import user_tz

    clock = getattr(env, "clock", None)
    now = clock() if callable(clock) else datetime.now(user_tz())
    if e["date"] != _logical_today(now).isoformat():
        raise Skip("skip_no_backdate")


async def _balance(env: Any, p: dict[str, Any], e: dict[str, Any]) -> str:
    from personal_assistant.adapters.base import SourceCfg
    from personal_assistant.adapters.web_form import WebFormClient, WriteError

    t, q = e["type"], e.get("qty")
    if q is None or e.get("unit") != "min" or not 1 <= q <= 1440:
        raise Skip("no_minutes")
    if t == "work.deep":
        form = {"kind": "deep_work", "date": e["date"], "minutes": str(int(q))}
    elif t == "sleep.duration":
        form = {"kind": "sleep", "date": e["date"], "hours": f"{q / 60:.2f}".rstrip("0").rstrip(".")}
    elif t in ("rel.family_time", "rel.friends_time"):
        label = (e.get("attrs") or {}).get("label") or ("family" if t == "rel.family_time" else "friends")
        form = {"kind": "relationship", "date": e["date"], "minutes": str(int(q)), "label": str(label)[:40]}
    else:
        raise Skip("no_kind")
    from personal_assistant.agent.daybook.ledger import BalanceLedger, max_planner_id, planner_rows_after

    bal = getattr(env, "balance", None)
    cfg = getattr(bal, "cfg", None) or SourceCfg.default("momentum")
    ledger: BalanceLedger = getattr(env, "balance_ledger", None) or BalanceLedger()
    key = _key(p)
    prior = ledger.get(key)
    if prior and prior.get("state") == "done":
        return str(prior.get("ref") or "")  # already copied: never posted twice
    mins = int(form["minutes"]) if "minutes" in form else None
    if prior and prior.get("state") == "posting":  # an earlier post ended without a known outcome
        found = planner_rows_after(cfg, prior.get("max_id"), form["kind"], e["date"], mins)
        if isinstance(found, str):
            ledger.done(key, found)
            return found
        if found is False or prior.get("max_id") is None:
            raise Skip("unclear_check_planner")  # cannot prove either way: never risk a second copy
    ledger.posting(key, max_planner_id(cfg))
    client = WebFormClient(cfg.url, "momentum_csrf", transport=getattr(bal, "transport", None))
    try:
        status, _loc, hdr = await client.post_form_full("/balance/log", form)
    except WriteError as exc:
        import httpx

        if isinstance(exc.__cause__, httpx.ConnectError | httpx.ConnectTimeout):
            ledger.forget(key)  # the connection never opened: nothing was sent, a later drain may post
        raise SourceUnavailable(str(exc)) from None  # otherwise stays "posting": the next drain checks first
    ref = hdr.get("x-balance-log-id", "")
    if status == 404:
        ledger.forget(key)
        raise Skip("no_balance_feature")
    if status != 303 or not ref.isdigit():
        ledger.forget(key)
        raise Skip("refused_by_target")
    ledger.done(key, ref)
    return ref


async def _focus(env: Any, p: dict[str, Any], e: dict[str, Any]) -> str:
    fg = getattr(env, "focus_shield", None)
    if fg is None:
        raise SourceUnavailable("focus shield is not configured")
    _only_today(env, e)
    t, q = e["type"], e.get("qty")
    minutes = int(q) if q is not None and e.get("unit") == "min" else None
    if t == "exercise.gym":
        body: dict[str, Any] = {"kind": "gym"}
    elif t == "rel.partner_time":
        body = {"kind": "relationship_time"}  # Focus Shield's stored kind id (shown as "partner time")
    elif t == "habit.screen_time":
        app = (e.get("attrs") or {}).get("app")
        if not app or minutes is None or not 1 <= minutes <= 600:
            raise Skip("no_category")
        try:
            res = await fg.log_distraction({"category_name": str(app)[:60], "minutes": minutes}, _key(p))
        except SourceUnavailable as exc:
            if "returned 400" in str(exc) or "returned 422" in str(
                exc
            ):  # 422: "no active category" (work app)
                raise Skip("no_category") from None
            raise
        return str(res.get("write_id") or res.get("id") or "")
    else:
        raise Skip("no_kind")
    if minutes is not None:
        if not 1 <= minutes <= 1440:
            raise Skip("out_of_range")
        body["minutes"] = minutes
    res = await fg.log_life(body, _key(p))
    return str(res.get("write_id") or res.get("id") or "")


def _measurement(e: dict[str, Any]) -> dict[str, Any]:
    """The fields of Vitalis's measurement form for a weight or a reading, as the user said it."""
    q, a = e.get("qty"), e.get("attrs") or {}
    kind = "weight" if e["type"] == "health.weight" else str(a.get("kind") or "other")
    if kind == "bp" and all(isinstance(a.get(k), int | float) for k in ("systolic", "diastolic")):
        value, unit = f"{a['systolic']:g}/{a['diastolic']:g}", "mmHg"
    elif q is not None:
        value, unit = f"{q:g}", {"f": "F", "mg/dl": "mg/dL"}.get(str(e.get("unit")), str(e.get("unit") or ""))
    else:
        raise Skip("no_value")
    return {"kind": kind, "value": value, "unit": unit, "when": _when(e)}


async def _vitalis(env: Any, p: dict[str, Any], e: dict[str, Any]) -> tuple[str, bool]:
    vit = getattr(env, "vitalis", None)
    if vit is None or not hasattr(vit, "log_form"):
        raise SourceUnavailable("vitalis is not configured")
    t, q, a = e["type"], e.get("qty"), e.get("attrs") or {}
    head = t.split(".")[0]
    if head == "exercise":
        mins = a.get("minutes") if e.get("unit") != "min" else q
        fields: dict[str, Any] = {
            "activity": t.split(".")[1],
            "minutes": int(mins) if isinstance(mins, int | float) and 1 <= mins <= 1440 else None,
            "when": _when(e),
            "notes": f"{q:g} km" if e.get("unit") == "km" and q is not None else None,
        }
        kind = "activity"
    elif t in ("food.meal", "food.junk", "food.sugar"):
        meal = str(a.get("item") or a.get("slot") or ("junk food" if t == "food.junk" else "meal"))[:48]
        # Vitalis has no quality column: the quality rides in the meal text, as on the old log path
        quality = (
            "junk" if t == "food.junk" else {"good": "healthy", "poor": "junk"}.get(str(a.get("quality")))
        )
        if t == "food.sugar":
            quality = "sugar"
        if quality and f"({quality})" not in meal:
            meal = f"{meal} ({quality})"
        slot = a.get("slot") if a.get("slot") in ("breakfast", "lunch", "dinner", "snack") else "other"
        if "brunch" in meal.lower():
            slot = "other"  # brunch is Vitalis' "other" slot on both paths
        fields, kind = {"meal": meal[:60], "slot": slot, "when": _when(e)}, "food"
    elif t in ("drink.alcohol", "drink.caffeine"):
        what = a.get("item") or ("drinks" if t == "drink.alcohol" else "coffee")
        n = f"{q:g} " if q is not None else ""
        fields, kind = {"meal": f"{n}{what}"[:60], "slot": "other", "when": _when(e)}, "food"
    elif t == "sleep.bedtime" and a.get("at"):
        fields, kind = {"night_of": e["date"], "bed": a["at"]}, "sleep"
    elif t == "sleep.wake" and a.get("at"):
        from datetime import date, timedelta

        night = (date.fromisoformat(e["date"]) - timedelta(days=1)).isoformat()
        fields, kind = {"night_of": night, "wake": a["at"]}, "sleep"
    elif t == "mood" and q is not None:
        _only_today(env, e)
        word = {1: "very low", 2: "low", 3: "okay", 4: "good", 5: "very good"}.get(int(q), "logged")
        fields, kind = {"mood": word, "rating": int(q)}, "mood"
    elif t == "health.symptom":
        what = a.get("symptom") or a.get("item")
        if not what:
            raise Skip("no_symptom_words")
        fields, kind = {"symptom": str(what)[:60]}, "symptom"
    elif t in ("health.weight", "health.measurement"):
        fields, kind = _measurement(e), "measurement"
    else:
        raise Skip("no_kind")
    try:
        return await _vitalis_once(env, vit, _key(p), kind, fields)
    except SourceUnavailable as exc:
        if kind in ("measurement", "sleep") and str(exc).startswith(NOT_SAVED):
            # Vitalis answered and said no (weight is off in its profile by default, or it has that night already): closed, not tried again for ever
            raise Skip("refused_by_target") from None
        raise


_SLEEP_KEY = "/vitalis-sleep"


async def _sleep_to_vitalis(env: Any, p: dict[str, Any], e: dict[str, Any]) -> None:
    """Hours of sleep are health: Vitalis gets the night too, not only the Planner's Life Balance. daybook names one
    target per entry, so this rides on the Balance copy. Vitalis down: SourceUnavailable, the copy stays pending and the
    next drain posts only what is missing (both ledgers). Vitalis keeps one row a night: a night it already has wins."""
    vit, a = getattr(env, "vitalis", None), e.get("attrs") or {}
    if vit is None or not hasattr(vit, "log_form") or a.get("nap") or e.get("qty") is None:
        return
    fields = {
        "night_of": e["date"],
        "notes": f"slept {e['qty'] / 60:.2f}".rstrip("0").rstrip(".") + " h (life log)",
    }
    try:
        await _vitalis_once(env, vit, _key(p, _SLEEP_KEY), "sleep", fields)
    except Skip:
        return  # an earlier attempt has no known outcome: never a second row
    except SourceUnavailable as exc:
        if not str(exc).startswith(NOT_SAVED):
            raise


def _sleep_is_in_vitalis(env: Any, p: dict[str, Any]) -> bool:
    from personal_assistant.agent.daybook.ledger import VitalisLedger

    ledger: VitalisLedger = getattr(env, "vitalis_ledger", None) or VitalisLedger()
    return bool((ledger.get(_key(p, _SLEEP_KEY)) or {}).get("state") == "done")


async def _vitalis_once(env: Any, vit: Any, key: str, kind: str, fields: dict[str, Any]) -> tuple[str, bool]:
    """Post one Vitalis form at most once per copy: the form has no Idempotency-Key (see ledger.py)."""
    from personal_assistant.adapters.vitalis import OutcomeUnknown
    from personal_assistant.agent.daybook.ledger import VitalisLedger

    ledger: VitalisLedger = getattr(env, "vitalis_ledger", None) or VitalisLedger()
    prior = ledger.get(key)
    if prior and prior.get("state") == "done":  # saved earlier; only daybook's acknowledgement was lost
        return str(prior.get("ref") or ""), prior.get("held") is True
    newest = await vit.newest_row(kind) if hasattr(vit, "newest_row") else None
    if prior and (newest is None or newest != prior.get("max_id")):
        raise Skip("unclear_check_vitalis")  # a newer row, or unreadable: never a second copy
    if prior and time.time() - float(prior.get("ts") or 0) < REPOST_GRACE_S:
        # its row can land late: look again later
        raise SourceUnavailable("vitalis may still be saving the earlier form")
    ledger.posting(key, newest)
    try:
        res = await vit.log_form(kind, fields)
    except OutcomeUnknown:
        raise  # stays "posting": the next drain checks first
    except SourceUnavailable:
        if not prior:  # not sent, or refused: a later drain may post
            ledger.forget(key)
        raise  # with an earlier attempt still unclear, its record stays (the breaker may have refused this one)
    ref, held = str(res.get("id") or ""), bool(res.get("safety"))
    ledger.done(key, ref, held=held)
    return ref, held


async def _write(env: Any, p: dict[str, Any]) -> tuple[str, str, str | None]:
    """(state, target_ref, reason) for one pending projection."""
    raw = p.get("entry") or {}
    from personal_assistant.adapters.daybook import clean_entry

    e = clean_entry(raw) or {}
    if not e:
        return "skipped", "", "unreadable_entry"
    tgt = p.get("target")
    try:
        if tgt == "planner_balance":
            ref = await _balance(env, p, e)
            if e["type"] == "sleep.duration":
                await _sleep_to_vitalis(env, p, e)
            return "written", ref, None
        if tgt == "focus_shield":
            return "written", await _focus(env, p, e), None
        if tgt == "vitalis":
            ref, held = await _vitalis(env, p, e)
            return ("held_by_target" if held else "written"), ref, ("safety_card" if held else None)
        if tgt == "business_hub":
            raise Skip("no_contact_lookup")
        raise Skip("unknown_target")
    except Skip as s:
        return "skipped", "", str(s)
    except SourceUnavailable:
        return "pending", "", "target_down"
    except Exception:  # noqa: BLE001 - a copy must never take a turn down; the row stays pending
        return "pending", "", "error"


async def undo_copy(env: Any, target: str | None, ref: str | None, key: str) -> str:
    """Undo one written copy where the target can. Returns the new projection state."""
    if not ref:
        return "undone"
    try:
        if target == "focus_shield" and getattr(env, "focus_shield", None) is not None and str(ref).isdigit():
            await env.focus_shield.undo(int(ref))
            return "undone"
        if target == "planner_balance" and str(ref).isdigit():
            from personal_assistant.adapters.base import SourceCfg
            from personal_assistant.adapters.web_form import WebFormClient

            bal = getattr(env, "balance", None)
            cfg = getattr(bal, "cfg", None) or SourceCfg.default("momentum")
            client = WebFormClient(cfg.url, "momentum_csrf", transport=getattr(bal, "transport", None))
            status, _l, _h = await client.post_form_full(f"/balance/log/{int(ref)}/delete", {})
            return "undone" if status == 303 else "stale_at_target"
    except Exception:  # noqa: BLE001
        return "stale_at_target"
    return "stale_at_target"  # Vitalis and Business Hub: no delete route the assistant may use


OUTBOX_MAX = 200  # daybook's own cap for one outbox read


async def vitalis_copy(ll: Any, entry_id: str) -> str | None:
    """The Vitalis activity row that holds this entry's copy (read before the entry is corrected), or None. "" when that
    cannot be told (daybook lists the 200 OLDEST copies, so a newer one may be past the list)."""
    try:
        rows = await ll.outbox("written", target="vitalis", limit=OUTBOX_MAX)
        for p in rows:
            ref = str(p.get("target_ref") or "")
            typ = str((p.get("entry") or {}).get("type"))
            if p.get("entry_id") == entry_id and typ.startswith("exercise.") and ref.isdigit():
                return ref
    except Exception:  # noqa: BLE001 - the correction itself does not depend on this
        return ""
    return "" if len(rows) >= OUTBOX_MAX else None


async def correct_vitalis_copy(env: Any, ref: str, superseded: dict[str, Any]) -> bool | None:
    """The corrected entry's Vitalis copy changes the row the old one wrote; a second row
    would count the run twice. True: changed. False: could not be; the new copy is closed as skipped, so a later drain
    adds no second row, and the user is told. None: this correction makes no Vitalis copy of minutes."""
    ll = env.daybook
    ids = {str(e.get("id")) for e in superseded.get("entries") or [] if isinstance(e, dict)}
    try:
        rows = await ll.outbox("pending", target="vitalis", limit=200)
    except Exception:  # noqa: BLE001 - daybook went away after the correction: the copy waits there
        return None
    p = next((x for x in rows if x.get("entry_id") in ids), None)
    if p is None:
        return None
    e = p.get("entry") or {}
    if not ref and not str(e.get("type")).startswith("exercise."):
        return None
    mins = e.get("qty") if e.get("unit") == "min" else (e.get("attrs") or {}).get("minutes")
    ok = False
    try:
        if isinstance(mins, int | float) and 1 <= mins <= 1440:
            await asyncio.wait_for(env.vitalis.set_activity_minutes(int(ref), int(mins)), DRAIN_TIMEOUT_S)
            ok = True
    except Exception:  # noqa: BLE001 - an app that is down or older: said to the user, never a second row
        ok = False
    state = "written" if ok else "skipped"
    try:
        await ll.ack(str(p["id"]), state, _key(p, f"/ack/{state}/{p.get('attempts', 0)}"),
                     target_ref=ref, reason=None if ok else "change_in_vitalis")  # fmt: skip
    except Exception:  # noqa: BLE001
        return ok
    return ok


_DRAIN_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()


def copy_lock() -> asyncio.Lock:
    """Held by a drain, and by a correction (or its undo) from the daybook change until `correct_vitalis_copy` is done:
    in between, the new copy is pending and a drain would post it as a second row. Not reentrant: never drain inside."""
    return _DRAIN_LOCKS.setdefault(asyncio.get_running_loop(), asyncio.Lock())


class Counts(dict[str, int]):
    """Copies by resulting state. `late`: how many of the skipped ones waited past the only day their app can record."""

    late = 0


async def drain(env: Any, *, limit: int = 50) -> Counts:
    """One drain at a time (`_drain`): two that overlap would both read a copy as pending and post it twice."""
    async with copy_lock():
        return await _drain(env, limit)


async def _drain(env: Any, limit: int) -> Counts:
    """Deliver pending copies and pending undos from daybook's outbox; returns counts by resulting state. A target
    that is down leaves the copy `pending` (no ack: daybook keeps it queued). Never raises."""
    ll = getattr(env, "daybook", None)
    counts = Counts()
    if ll is None:
        return counts
    for queue in ("pending", "failed", "undo_pending"):
        try:
            items = await ll.outbox(queue, limit=limit)
        except Exception:  # noqa: BLE001 - daybook down: nothing to do now, the rows wait
            return counts
        for p in items[:limit]:
            if queue == "undo_pending":
                state = await undo_copy(env, p.get("target"), p.get("target_ref"), _key(p, "/undo"))
                if (
                    state == "undone"
                    and p.get("target") == "planner_balance"
                    and _sleep_is_in_vitalis(env, p)
                ):
                    state = "stale_at_target"  # Vitalis has no undo: the user is told its row is still there
                ref, reason = "", None
            else:
                try:
                    state, ref, reason = await asyncio.wait_for(_write(env, p), DRAIN_TIMEOUT_S)
                except TimeoutError:
                    state, ref, reason = "pending", "", "timeout"
            counts[state] = counts.get(state, 0) + 1
            counts.late += reason == "skip_no_backdate"
            if state == "pending":
                continue  # target down: stays queued in daybook, nothing to acknowledge
            try:
                await ll.ack(str(p["id"]), state, _key(p, f"/ack/{state}/{p.get('attempts', 0)}"),
                             target_ref=ref or None, reason=reason)  # fmt: skip
            except Exception:  # noqa: BLE001,S112 - the target keys are idempotent: the next drain repeats safely
                continue
    return counts
