"""The life logger's turn: one utterance -> gates -> daybook's rules -> [the model
structuring step] -> daybook's normaliser -> a draft batch -> ONE read-back -> at most two proposals (the general part:
one spoken or typed yes; the health part and every Vitalis copy: one physical action).

Called by the turn loop after its crisis gate and before the fast router. Returns None when the utterance is not for
the logger or daybook is not configured or not running (the old single-entry LOG path then keeps the turn).
Nothing is written here: daybook holds drafts, and only an approved `daybook.log` / `daybook.log_health` commits them.
"""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime
from typing import Any
from uuid import UUID

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.daybook import clean_entry
from personal_assistant.agent import clear_yes, health_gate
from personal_assistant.agent.crisis import check_crisis
from personal_assistant.agent.daybook import moodwords, readback, route
from personal_assistant.agent.daybook.structure import PURPOSE, structure, utterance_ref
from personal_assistant.security import content_category

__all__ = ["answer_clarify", "handle", "handle_part", "structuring_allowed"]

INSTRUCTION_CUT = "I left out a part that read like an instruction."
NOT_A_LOG = "That does not read like something to log, so nothing was saved."
NOTHING = "I could not find anything to log in that. Nothing was saved."
PART_KEPT = "Okay, the rest was not logged. What you already approved stays in the log."
NOTHING_LOGGED = "Nothing was logged."
DOWN = "The life log is offline, so I used the simple log instead."
REFUSED = "The life log did not accept that, so nothing was saved. Please say it again in plain words."
FORGET = (
    "I can only remove the last thing you logged: say undo that, within 24 hours. Any other entry is deleted on "
    "the Log page. Nothing was changed."
)
# daybook's own categories: food, drinks, sleep, mood and symptoms are health; partner, family and
# friends time are relationship. content_category only knows clinical words, so these are added for log text.
_LOG_HEALTH = (
    frozenset(
        """ate eat eaten breakfast lunch dinner brunch snack snacked meal meals skipped food pizza burger maggi samosa
    dal rice khichdi sabzi khana chai coffee coffees tea beer beers wine whisky whiskies whiskey drink drinks drank
    alcohol peg pegs sugar sweets dessert slept sleep soya soyi utha woke nap napped bed mood felt feel feeling low sad
    tired exhausted anxious stressed energy upset cried""".split()
    )
    | moodwords.FEELING_TOKENS
)  # every feeling word the mood list reads is health text
_LOG_REL = frozenset(
    "partner girlfriend boyfriend wife husband date family mom mum mummy dad papa parents friends friend sister brother".split()
)
ASK = {
    "date": "Which day was that?",
    "quantity": "How much was it? Say the amount with its unit, for example 5 km or 40 minutes.",
    "activity": "What was it: which activity?",
    "referent": "Which entry do you mean?",
    "implausible": "That number looks unusual. Can you say it again with its unit?",
}
_CLAUSE = re.compile(r"[^,.;!?]+")


def private_category(text: str) -> str | None:
    """'health' | 'relationship' | None for log text: content_category first, then daybook's own category words."""
    cat = content_category.classify(text)
    if cat is not None:
        return cat
    toks = set(route.words(text))
    if toks & _LOG_HEALTH:
        return "health"
    if toks & _LOG_REL:
        return "relationship"
    return None


# A medicine change in the user's words never goes to the structuring model. Vitalis' full input check refuses
# most ("stopped taking my sertraline today"); it lets some plain logs through by design ("tapered my prednisone to
# 5mg"), so this local rule also holds a change verb near a medicine word. Additive: it only ever skips the model.
_MED_CHANGE_VERB = (
    r"(?:stop|stops|stopped|stopping|quit|quits|quitting|discontinu\w*|halv\w*|halve|doubl\w*|tripl\w*|taper\w*|"
    r"wean\w*|titrat\w*|reduc\w*|decreas\w*|increas\w*|lower\w*|upped|upping|bump\w*|switch\w*|swap\w*|"
    r"chang\w*|adjust\w*|cut|cuts|cutting)"
)
_MED_CHANGE = re.compile(
    rf"\b{_MED_CHANGE_VERB}\b(?:\W+\w+){{0,3}}?\W+(?:{health_gate._MED_WORD})\b"
    rf"|\b(?:come|comes|came|coming|go|goes|went|going|gone) off\W+(?:\w+\W+){{0,2}}?(?:{health_gate._MED_WORD})\b"
    rf"|\b(?:{health_gate._MED_WORD})\b(?:\W+\w+){{0,3}}?\W+(?:dose\W+)?{_MED_CHANGE_VERB}\b",
    re.IGNORECASE,
)
_MED_ONLY = frozenset({"health.med"})


def medicine_change(text: str) -> bool:
    """True when the text names a change to a medicine or dose (local rule, linear: every gap is bounded)."""
    return bool(_MED_CHANGE.search(text[:4000]))


async def _structuring_hold(asst: Any, text: str) -> tuple[str, Any] | None:
    """Why the structuring model must not see `text`, or None. ("medicine", None) for the local rule;
    ("blocked", Blocked) for vitalis' full input check; ("unavailable", None) when that check could not run and the
    text is health text (fail closed, as the rest of Jarvis's health handling)."""
    if medicine_change(text):
        return "medicine", None
    dec = await health_gate.check_input(text, client=getattr(asst, "safety_client", None))
    if isinstance(dec, health_gate.Blocked):
        return "blocked", dec
    if isinstance(dec, health_gate.Unavailable) and (
        private_category(text) == "health" or health_gate.health_flavoured(text)
    ):
        return "unavailable", None
    return None


def structuring_allowed(conn: Any, utterance: str) -> tuple[bool, str]:
    """(allowed, reason). The purpose must be on for the live host; private text needs its category's consent too."""
    from personal_assistant.security.consent import ConsentStore

    store = ConsentStore(conn)
    if not store.purpose_allowed(PURPOSE):
        return False, "purpose_off"
    cat = private_category(utterance)
    if cat is not None and not store.allowed(cat):
        return False, f"{cat}_consent_off"
    return True, ""


def _cut_instructions(text: str) -> tuple[str, bool]:
    """Instruction-shaped clauses are removed before extraction (design 5.2c)."""
    out, cut = [], False
    for m in _CLAUSE.finditer(text):
        if content_category._INSTRUCTION.search(m.group(0).lower()):
            cut = True
            continue
        out.append(m.group(0))
    return (",".join(out).strip(" ,") if cut else text), cut


def _anchor(c: dict[str, Any]) -> int | None:
    for k in ("qty_start", "item_start", "at_start"):
        if isinstance(c.get(k), int):
            return int(c[k])
    return None


def _in_residue(c: dict[str, Any], residue: list[dict[str, Any]], text: str) -> bool:
    pos = _anchor(c)
    if pos is None:
        return True  # no span: daybook dedupes by type/date against the rules entries
    return any(int(r.get("start", -1)) <= pos < int(r.get("end", -1)) for r in residue)


def _last_answered(conn: Any) -> str:
    """The newest life-log card that was answered (approved, rejected, undone, expired), or "". Part of the replay key: a
    sentence repeated while its card waits is the same batch, but one repeated after a "no" or an undo is a new batch
    (daybook would replay the cancelled one, whose drafts can no longer be saved)."""
    row = conn.execute(
        "SELECT id FROM actions WHERE tool IN ('daybook.log','daybook.log_health') AND status<>'proposed' "
        "ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    return str(row["id"]) if row is not None else ""


def _replay_key(text: str, channel: str, now: datetime, answered: str = "") -> str:
    bucket = int(now.timestamp()) // 120
    norm = " ".join(text.lower().split())
    return hashlib.sha256(f"{norm}\x00{channel}\x00{bucket}\x00{answered}".encode()).hexdigest()[:32]


async def _model_audit(asst: Any, turn_id: UUID, utterance: str, cat: str, calls: int) -> None:
    from personal_assistant.security import model_audit

    vis = model_audit.ModelVisibility(turn_id=str(turn_id))
    vis.add("log_structuring", utterance_ref(utterance), cat, included=True)
    for _ in range(max(1, calls)):
        try:
            model_audit.write(asst.conn, vis)
        except Exception:  # noqa: BLE001,S112 - audit rows are best effort here (ids only)
            continue


_YES = re.compile(
    r"^(?:yes|yes please|yep|yeah|yup|haan|haan ji|han|ha|haa|ji haan|ji|correct|right|sahi|bilkul)$"
)
CLARIFY_WINDOW_S = 300.0


ON_SCREEN = "That answer holds health data, so it is on your screen, not read aloud."


def _answer_events(asst: Any, turn_id: UUID, cid: str, msg: str, private: bool, source: str) -> list[Any]:
    """An answer from the log. Typed: one plain reply. Spoken and private: the notice is the only text the voice session
    says; the answer itself goes out as one "[daybook.answer: ...]" line, the form that session shows and never speaks
    (voice/session.py `_TOOL_STATUS`). Before the notice and the answer were one text, so both were spoken."""
    if not (private and source == "voice"):
        return asst._reply_events(turn_id, cid, msg, cats=["health"] if private else ["general"])  # type: ignore[no-any-return]
    from personal_assistant.contracts.events import TextDelta, TurnDone

    shown = " ".join(msg.replace("[", "(").replace("]", ")").split())
    mid = asst._save(cid, "assistant", f"{ON_SCREEN} {msg}", source="router")
    asst._tag(mid, ["health"])
    return [
        TextDelta(turn_id=turn_id, text=ON_SCREEN),
        TextDelta(turn_id=turn_id, text=f"\n[daybook.answer: {shown}]\n"),
        TurnDone(turn_id=turn_id, message_id=mid),
    ]


def _user_turns(asst: Any, cid: str) -> int:
    return int(asst._turn_no.get(cid, 0))  # counted by the loop for every turn, whichever path takes it


async def answer_clarify(
    asst: Any, turn_id: UUID, cid: str, text: str, source: str, tts_recent: bool
) -> list[Any] | None:
    """The turn after daybook asked a question that carried its own guess ("8 hours of work?"): "yes" reads the same
    sentence with that guess (one read-back, the usual approvals); "no" drops it; anything else is a new turn."""
    pend = asst._daybook_clarify.pop(cid, None)
    if (
        pend is None
        or time.monotonic() - pend["at"] > CLARIFY_WINDOW_S
        or getattr(asst.env, "daybook", None) is None
        or _user_turns(asst, cid)
        != pend["turns"] + 1  # a turn in between (even one another path took) drops it
    ):
        return None
    if route.is_cancel(text):
        return asst._reply_events(turn_id, cid, "Okay, nothing was logged.")  # type: ignore[no-any-return]
    if clear_yes.is_question(text) or not _YES.match(" ".join(route.words(text))):
        return None  # "yes?" is a question, not a yes to the guess
    return await handle(asst, turn_id, cid, pend["text"], source, tts_recent, accept_guess=True)


async def handle(
    asst: Any,
    turn_id: UUID,
    cid: str,
    text: str,
    source: str,
    tts_recent: bool,
    *,
    accept_guess: bool = False,
) -> list[Any] | None:
    ll = getattr(asst.env, "daybook", None)
    if ll is None:
        return None
    asst._daybook_shown = []
    from personal_assistant.agent import edit_nl

    if edit_nl.is_undo_health(text):  # the router proposes the undo on a card
        return None
    if route.is_cancel(text):
        return await _cancel(asst, turn_id, cid)
    if len(text) <= 400:  # "lgo 35 minutes of pilates": one slip in the leading command verb
        from personal_assistant.agent.intent import repair_lead_verb

        text = repair_lead_verb(text)
    text = route.sleep_question(text)
    kind = route.classify(text)
    if kind is None:
        return None
    if (
        check_crisis(text) is not None
    ):  # the loop's gate ran first; this is defence in depth: nothing is logged
        return None
    if kind == "forget":
        # no deletion by a sentence (a destructive act stays a deliberate one): say how, change nothing
        last = asst._daybook_batches.get(cid)
        if not route.forget_names_the_log(text) and (last is None or time.monotonic() - last[1] > 600):
            return None  # "delete the last one" with no log read-back before it: about something else
        return asst._reply_events(turn_id, cid, FORGET)  # type: ignore[no-any-return]
    if not await ll.up():
        if kind == "log":  # the old single-entry path takes the turn, and the user is told why (one clause)
            asst._daybook_offline = turn_id
        return None
    from personal_assistant.config import user_tz

    now = asst.clock()
    tz = str(getattr(now.tzinfo, "key", None) or getattr(user_tz(), "key", "UTC"))
    channel = "voice" if source == "voice" else "typed"
    clean, cut = _cut_instructions(text[:2000])
    if not clean.strip():
        return asst._reply_events(turn_id, cid, INSTRUCTION_CUT + " " + NOTHING)  # type: ignore[no-any-return]
    prior: list[dict[str, Any]] = []
    if (
        kind == "log"
    ):  # what a correction may refer to: the last three logical days' live entries (ids, no text)
        from datetime import timedelta

        today = route._logical_today(now)
        try:
            prior = await ll.entries((today - timedelta(days=2)).isoformat(), today.isoformat())
        except Exception:  # noqa: BLE001 - no prior: a correction is then asked about, never guessed
            prior = []
        if route.bare_fix(clean):
            # "actually it was 1500": about what was just read back here; with nothing just logged it is not a log
            prior = await _just_logged(asst, cid)
            if not prior:
                return None
        if route._SLOT_FIX.match(" ".join(route.words(clean))):
            # "no, that was lunch": "that" is what was just logged here, else today's entries (daybook asks when
            # more than one meal fits)
            just = await _just_logged(asst, cid)
            prior = (
                just
                if any(str(p.get("type")).startswith("food.") for p in just)
                else [p for p in prior if p.get("date") == today.isoformat()]
            )
    mfix = route.minutes_fix(clean) if kind == "log" else None
    if mfix is not None:
        found = _minutes_fixes(
            mfix, [p for p in prior if p.get("date") == route._logical_today(now).isoformat()]
        )
        if isinstance(found, str):
            return asst._reply_events(turn_id, cid, found)  # type: ignore[no-any-return]
        fixes: dict[str, Any] = {"drafts": [], "residue": [], "own_fixes": found}
        return await _log(asst, turn_id, cid, clean, fixes, source, tts_recent, now, tz, cut, prior)
    if kind == "query":
        ex_range = route.exercise_range(clean, now)
        if ex_range is not None:
            try:
                rows = await ll.entries(ex_range[0], ex_range[1])
            except Exception:  # noqa: BLE001 - daybook went away: the chat paths keep the turn
                return None
            msg = readback.exercise_minutes(rows, ex_range[2])
            return _answer_events(asst, turn_id, cid, msg, readback.private_type("exercise.gym"), source)
        lst = route.listing(clean, now)
        if lst is not None:
            return await _listing(asst, turn_id, cid, lst, source, now)
    ex = await ll.extract(clean, now.isoformat(), tz, channel, prior=prior, accept_guess=accept_guess)
    beh = ex.get("behaviour")
    if (
        beh == "crisis"
    ):  # daybook's own gate caught what the loop's did not: the card, nothing logged, no model
        from personal_assistant.agent import crisis
        from personal_assistant.contracts.events import Crisis, TurnDone

        mid = asst._save(cid, "system_note", crisis.CARD_NOTE)
        return [Crisis(card=crisis.CARD), TurnDone(turn_id=turn_id, message_id=mid)]
    if beh == "query" and isinstance(ex.get("query"), dict):
        return await _query(asst, turn_id, cid, ex["query"], source)
    if kind == "query":
        # daybook did not read "my scorecard this week" as a question, and the model then made up a whole
        # scorecard for a log with no rules. This module's own reading of it goes to the log instead.
        for asked in route.queries(clean, now):
            if asked["metric"] == "scorecard":
                return await _query(asst, turn_id, cid, asked, source)
    check = moodwords.read_check(clean) if kind == "log" and beh in ("no_log", "needs_model", "log") else None
    if check is not None:
        hold = await _structuring_hold(asst, clean)
        if (hold is not None and hold[0] != "unavailable") or health_gate.health_flavoured(check[1]):
            check = None  # medicine or symptom words, or a safety hold, beside the rating: never written as a mood
    if check is not None and isinstance(ex.get("logical_today"), str):
        # the mood check itself (still health: one physical tap, and its copy goes to Vitalis from the log)
        draft = {"type": "mood", "date": ex["logical_today"], "date_basis": "today", "qty": check[0], "unit": "rating",
                 "attrs": {"word": check[1][:40]}, "confidence": 0.9, "source": "rules", **_FEELING_ROUTE["mood"]}  # fmt: skip
        ex = {**ex, "drafts": [draft], "residue": [], "needs_model": False, "behaviour": "log"}
        return await _log(asst, turn_id, cid, clean, ex, source, tts_recent, now, tz, cut, prior)
    if kind == "ask":
        return None  # a question daybook cannot answer: the chat paths keep it
    if beh == "clarify":
        if (ex.get("clarify") or {}).get("reason") == "missing_activity" and not ex.get("drafts"):
            return None  # a bare "log it": the older path knows what the turn before it said
        q = (ex.get("clarify") or {}).get("question")
        if isinstance((ex.get("clarify") or {}).get("guess"), dict) and not accept_guess:
            # memory only, five minutes: a yes to this question re-reads the same sentence with daybook's guess
            asst._daybook_clarify[cid] = {
                "text": clean,
                "at": time.monotonic(),
                "turns": _user_turns(asst, cid),
            }
        return asst._reply_events(turn_id, cid, _safe_line(q) or ASK["quantity"])  # type: ignore[no-any-return]
    if beh in ("log", "needs_model") or (beh == "correct" and _corrections(ex, prior)):
        return await _log(asst, turn_id, cid, clean, ex, source, tts_recent, now, tz, cut, prior)
    if beh in ("correct", "rule", "refuse"):
        msg = {
            "correct": "Deleting or undoing an entry is done with undo that, or on the Log page; nothing was changed.",
            "rule": "I can't set or change rules from chat yet; nothing was changed.",
            "refuse": "That can only be changed on screen; nothing was changed.",
        }[str(beh)]
        return asst._reply_events(turn_id, cid, msg)  # type: ignore[no-any-return]
    return None  # no_log (a plan, a question, someone else's activity): the other paths keep the turn


class _PartAsst:
    """The assistant as `handle` sees it while it reads ONE clause of a compound request: everything is the real
    assistant, except that a reply is kept as a line for the compound answer and is not saved as a turn of its own."""

    def __init__(self, asst: Any) -> None:
        object.__setattr__(self, "_asst", asst)
        object.__setattr__(self, "part_lines", [])
        object.__setattr__(self, "part_cats", set())

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_asst"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_asst"), name, value)

    def _reply_events(self, turn_id: UUID, cid: str, text: str, **kw: Any) -> list[Any]:
        object.__getattribute__(self, "part_lines").append(text)
        object.__getattribute__(self, "part_cats").update(kw.get("cats") or ())
        return []


async def handle_part(
    asst: Any, turn_id: UUID, cid: str, clause: str, source: str, tts_recent: bool
) -> tuple[list[Any], str, set[str]] | None:
    """The log half of a compound request ("add a task to call mom and log 30 min of pilates") through the
    same path as that sentence said alone: daybook's rules, one read-back, the same proposals (a spoken or typed yes
    for the general part, one tap for health and Vitalis copies). (events, the read-back line, its categories), or None
    when the clause is not a log, or the life log is not there or could not read it (the older step then runs)."""
    if getattr(asst.env, "daybook", None) is None or route.is_cancel(clause):
        return None
    if len(clause) <= 400:
        from personal_assistant.agent.intent import repair_lead_verb

        clause = repair_lead_verb(clause)
    if route.classify(clause) != "log":
        return None
    proxy = _PartAsst(asst)
    try:
        events = await handle(proxy, turn_id, cid, clause, source, tts_recent)
    except SourceUnavailable:
        return None
    if events is None or not proxy.part_lines:
        return None
    return list(events), " ".join(proxy.part_lines), set(proxy.part_cats)


def _residue_spans(text: str, residue: Any) -> list[dict[str, Any]]:
    """daybook returns the residue as clauses (strings): locate each in the utterance (left to right)."""
    out: list[dict[str, Any]] = []
    pos = 0
    for r in residue if isinstance(residue, list) else []:
        if isinstance(r, dict) and isinstance(r.get("start"), int):
            out.append(r)
            continue
        if not isinstance(r, str) or not r.strip():
            continue
        # daybook may hand back its normalised spelling ("8 k" for "8k"): match word characters, any spacing
        toks = re.findall(r"\w+", r.lower())
        if not toks:
            continue
        pat = re.compile(r"\W*".join(re.escape(t) if not t.isdigit() else re.escape(t) for t in toks)
                         .replace(r"\W*", r"\W*"), re.I)  # fmt: skip
        m = pat.search(text, pos) or pat.search(text)
        if m is None:
            spaced = re.compile(r"\s*".join(re.escape(c) for c in "".join(toks)), re.I)
            m = spaced.search(text, pos) or spaced.search(text)
        if m is None:
            continue
        out.append({"start": m.start(), "end": m.end(), "text": m.group(0)})
        pos = m.end()
    return out[:12]


_FEELING_ROUTE = {  # the routing daybook's own rules give these two types (re-checked by daybook at the batch)
    "mood": {"category": "health", "target": "vitalis", "projection": "write", "approval": "PHYSICAL"},
    "energy": {"category": "health", "target": "daybook", "projection": "none", "approval": "PHYSICAL"},
}


def _feelings(
    text: str, residue: list[dict[str, Any]], drafts: list[dict[str, Any]], ex: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(drafts, residue left): a residue clause that only states a feeling becomes a mood/energy draft (closed word
    list, agent/daybook/moodwords.py). The day is the one the rest of the log is about; when the log spans several
    days, or daybook already read a mood/energy for it, the clause is left as it was."""
    days = {(d.get("date"), d.get("date_basis")) for d in drafts if isinstance(d.get("date"), str)}
    if len({d for d, _b in days}) > 1:
        return [], residue
    today = ex.get("logical_today")
    if days:
        day, basis = sorted(days, key=lambda x: str(x[1]))[0]
    elif isinstance(today, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", today):
        day, basis = today, "today"
    else:
        return [], residue
    have = {d.get("type") for d in drafts}
    out: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    for r in residue:
        a, b = r.get("start"), r.get("end")
        got = moodwords.read(text[a:b]) if isinstance(a, int) and isinstance(b, int) else []
        if not got or any(kind in have for kind, _r, _w in got):
            left.append(r)
            continue
        for kind, rating, word in got:
            have.add(kind)
            out.append({"type": kind, "date": day, "date_basis": basis if isinstance(basis, str) else "today",
                        "qty": rating, "unit": "rating", "attrs": {"word": word}, "confidence": 0.8,
                        "source": "rules", **_FEELING_ROUTE[kind]})  # fmt: skip
    return out, left


_ONE_PER_DAY = frozenset(
    {"work.total"}
)  # "worked seven hours in the end": the day's total, so it replaces the last one


def _day_totals_as_corrections(
    drafts: list[dict[str, Any]], prior: list[dict[str, Any]], fixes: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    taken = {f["entry_id"] for f in fixes}
    keep: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    for d in drafts:
        olds = [p for p in prior if d.get("type") in _ONE_PER_DAY and p.get("type") == d.get("type")
                and p.get("date") == d.get("date") and p.get("status") == "live" and p.get("id") not in taken]  # fmt: skip
        new = clean_entry({**d, "id": None})
        if not olds or new is None or d.get("qty") is None:
            keep.append(d)
            continue
        old = olds[-1]
        taken.add(old["id"])
        if d.get("qty") != old.get("qty") or d.get("unit") != old.get("unit"):
            ch = {"qty": d["qty"], "unit": d.get("unit")} if d.get("unit") else {"qty": d["qty"]}
            out.append({"entry_id": old["id"], "changes": ch, "old": old, "new": {**new, "id": old["id"]}})
    return keep, out


def _routing_of(d: dict[str, Any]) -> dict[str, Any]:
    return {
        k: d[k]
        for k in ("category", "target", "projection", "approval", "copy_needs_click")
        if d.get(k) is not None
    }


async def _drop_backfilled(ll: Any, drafts: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """A bulk backfill ("every day this week") skips days that already hold the type (daybook does it at commit);
    drop them before the read-back so it shows only what will be added."""
    rng = [d for d in drafts if d.get("date_basis") == "range"]
    if not rng:
        return drafts, 0
    dates = sorted(str(d.get("date")) for d in rng)
    types = sorted({str(d.get("type")) for d in rng})
    try:
        have = await ll.entries(dates[0], dates[-1], types)
    except Exception:  # noqa: BLE001 - daybook still skips them at commit
        return drafts, 0
    held = {(e.get("type"), e.get("date")) for e in have if e.get("status") == "live"}
    keep = [
        d for d in drafts if not (d.get("date_basis") == "range" and (d.get("type"), d.get("date")) in held)
    ]
    return keep, len(drafts) - len(keep)


def _minutes_fixes(
    fix: tuple[str, int, int | None], today: list[dict[str, Any]]
) -> list[dict[str, Any]] | str:
    """The one entry of today a "the run was 40 minutes, not 32" is about, as a correction, or the line that
    says why nothing was changed. Never a guess between two entries."""
    typ, new, old = fix
    word = typ.split(".")[1]
    mine = [e for e in today if e.get("type") == typ and e.get("id") and e.get("status", "live") == "live"]
    hits = [e for e in mine if old is None or _minutes_of(e) == old]
    if not hits:
        why = f"no {word} of {old} minutes" if mine and old is not None else f"no {word}"
        return f"I found {why} in today's log, so nothing was changed."
    if len(hits) > 1:
        return (
            f"Today's log has more than one {word} that fits; change it on the Log page. Nothing was changed."
        )
    e = hits[0]
    if _minutes_of(e) == new:
        return f"That {word} is already logged as {new} minutes."
    if e.get("unit") == "min":
        changes: dict[str, Any] = {"qty": new}
    else:  # daybook replaces attrs as a whole, so the entry's other attrs go with the new minutes
        changes = {"attrs": {**(e.get("attrs") or {}), "minutes": new}}
    # a session's Vitalis copy was released by a tap, so changing it takes one too (a gym session has no copy there)
    fixed = {**e, **changes, "approval": "A" if typ == "exercise.gym" else "PHYSICAL"}
    return [{"entry_id": e["id"], "changes": changes, "old": e, "new": fixed}]


def _minutes_of(e: dict[str, Any]) -> Any:
    return e.get("qty") if e.get("unit") == "min" else (e.get("attrs") or {}).get("minutes")


def _corrections(ex: dict[str, Any], prior: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if ex.get("own_fixes"):
        return list(ex["own_fixes"])
    return _daybook_corrections(ex, prior)


def _daybook_corrections(ex: dict[str, Any], prior: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """daybook's supersede ops against `prior`, as {entry_id, changes, old, new} (changes: qty/unit/date/at only)."""
    out: list[dict[str, Any]] = []
    for op in ex.get("ops") or []:
        if not isinstance(op, dict) or op.get("op") != "supersede":
            continue
        idx = op.get("prior_index")
        if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < len(prior):
            continue
        old = prior[idx]
        new = clean_entry({**(op.get("entry") or {}), "id": None})
        if new is None or not old.get("id") or new["type"] != old["type"]:
            continue
        changes: dict[str, Any] = {}
        for k in ("qty", "unit", "date"):
            if new.get(k) is not None and new.get(k) != old.get(k):
                changes[k] = new[k]
        at_new, at_old = (new.get("attrs") or {}).get("at"), (old.get("attrs") or {}).get("at")
        if at_new and at_new != at_old:
            changes["at"] = at_new
        slot_new, slot_old = (new.get("attrs") or {}).get("slot"), (old.get("attrs") or {}).get("slot")
        if str(new["type"]).startswith("food.") and slot_new and slot_new != slot_old:
            # "no, that was lunch": daybook replaces attrs as a whole, so the meal's other attrs go with the new slot
            changes["attrs"] = {**(old.get("attrs") or {}), "slot": slot_new}
        if changes:
            out.append(
                {"entry_id": old["id"], "changes": changes, "old": old, "new": {**new, "id": old["id"]}}
            )
    return out[:10]


async def _just_logged(asst: Any, cid: str) -> list[dict[str, Any]]:
    """The live entries of the last read-back in this conversation (within ten minutes), oldest first."""
    last = asst._daybook_batches.get(cid)
    if last is None or not last[0] or time.monotonic() - last[1] > 600:
        return []
    try:
        b = await asst.env.daybook.get_batch(last[0])
    except Exception:  # noqa: BLE001 - no batch: the caller falls back to today's entries
        return []
    raw = [x for x in (b.get("entries") or []) if isinstance(x, dict)]
    return [e for e in (clean_entry(x) for x in raw) if e is not None and e["status"] == "live"]


async def _listing(
    asst: Any, turn_id: UUID, cid: str, lst: dict[str, Any], source: str, now: datetime
) -> list[Any] | None:
    """ "What did I eat on Monday" / "what did I log today": that day's stored entries, by code. Never the model, and
    never the chat history: something said but not approved is not in the log."""
    try:
        items = await asst.env.daybook.entries(lst["day"], lst.get("to") or lst["day"])
    except Exception:  # noqa: BLE001 - daybook went away: the chat paths keep the turn
        return None
    items = [e for e in items if e.get("status", "live") == "live"]  # stored entries only, never drafts
    prefix = {"food": "food.", "drink": "drink."}.get(lst["kind"])
    if prefix and not any(
        str(e.get("type")).startswith(prefix) and (lst.get("to") or e.get("date") == lst["day"])
        for e in items
    ):
        from personal_assistant.agent.routing.dispatch import health_details  # late: it imports this package

        if health_details(asst):
            return None  # "No food logged" while Vitalis had yesterday's meals: the Vitalis path answers
    today = route._logical_today(now)
    if lst.get("to"):  # "what is in my life log this month": every day of it, not only today
        msg = readback.span_list(items, lst["day"], lst["to"], today, lst["kind"], lst["slot"])
    else:
        msg = readback.day_list(items, lst["day"], today, lst["kind"], lst["slot"])
    private = lst["kind"] in ("food", "drink") or any(
        readback.private_type(e["type"]) for e in items if lst.get("to") or e.get("date") == lst["day"]
    )
    return _answer_events(asst, turn_id, cid, msg, private, source)


def _safe_line(v: Any) -> str:
    if not isinstance(v, str):
        return ""
    return " ".join(re.sub(r"[\x00-\x1f\x7f<>`]", " ", v).split())[:200]


async def _query(asst: Any, turn_id: UUID, cid: str, q: dict[str, Any], source: str) -> list[Any] | None:
    ll = asst.env.daybook
    res = await ll.query(q)
    r = res.get("result") if isinstance(res.get("result"), dict) else {}
    if q.get("type") == "spend" and not r.get("value"):
        return (
            None  # no spending in the log: the question may be about the company's money, not the user's day
        )
    raw_parts = q.get("parts")
    parts: list[Any] = raw_parts if q.get("metric") == "multi" and isinstance(raw_parts, list) else [q]
    private = any(
        isinstance(x, dict) and (readback.private_type(x.get("type")) or x.get("metric") == "scorecard")
        for x in parts
    )
    msg = readback.answer(q, r)
    return _answer_events(asst, turn_id, cid, msg, private, source)


def _candidate(e: dict[str, Any], utt: str, residue: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The model's validated entry as a daybook /normalise candidate: spans as [start, end] offsets, enums only."""
    spans = [(int(e[f"{s}_start"]), int(e[f"{s}_start"]) + len(e[f"{s}_text"]))
             for s in ("qty", "item", "at", "contact") if isinstance(e.get(f"{s}_start"), int) and e.get(f"{s}_text")]  # fmt: skip
    if spans:
        a, b = min(x for x, _ in spans), max(y for _, y in spans)
    else:  # no span (a feeling, a skipped meal): the residue clause it came from, or all of the residue
        rs = [(int(r["start"]), int(r["end"])) for r in residue if isinstance(r.get("start"), int)]
        if not rs:
            return None
        a, b = min(x for x, _ in rs), max(y for _, y in rs)
    ref = e.get("date_ref")
    ref = "yesterday" if ref == "last_night" else ref
    c: dict[str, Any] = {"type": e["type"], "date_ref": ref, "text_span": [a, b],
                         "confidence": min(0.8, float(e.get("confidence", 0.5)))}  # fmt: skip
    if isinstance(e.get("qty_start"), int) and e.get("qty_text"):
        c["qty_span"] = [e["qty_start"], e["qty_start"] + len(e["qty_text"])]
        unit = {"drink.alcohol": "drinks", "drink.caffeine": "cups"}.get(e["type"])
        if unit:
            c["unit"] = unit
    for k in ("slot", "part"):
        if e.get(k):
            c[k] = e[k]
    if e.get("approx"):
        c["approx"] = True
    return c


def _not_repeats(rules: list[dict[str, Any]], model: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The model's drafts minus those that only repeat what daybook's rules already read: an entry with no amount
    (a meal, a skipped meal, a bedtime, a habit kept) of the same type, day and meal slot. The model sees the whole
    sentence, so it may name the rule-read part again without a span; that must not become a second entry."""

    def slot(d: dict[str, Any]) -> Any:
        a = d.get("attrs")
        return a.get("slot") if isinstance(a, dict) else None

    out = []
    for m in model:
        twin = m.get("qty") is None and any(
            r.get("type") == m.get("type") and r.get("date") == m.get("date") and r.get("qty") is None
            and (slot(r) == slot(m) or slot(r) is None or slot(m) is None)
            for r in rules
        )  # fmt: skip
        if not twin:
            out.append(m)
    return out


async def _log(
    asst: Any, turn_id: UUID, cid: str, clean: str, ex: dict[str, Any], source: str, tts_recent: bool,
    now: datetime, tz: str, cut: bool, prior: list[dict[str, Any]],
) -> list[Any] | None:  # fmt: skip
    ll = asst.env.daybook
    channel = "voice" if source == "voice" else "typed"
    notes = [INSTRUCTION_CUT] if cut or ex.get("removed") else []
    drafts = [d for d in (ex.get("drafts") or []) if isinstance(d, dict)]
    residue = _residue_spans(clean, ex.get("residue"))
    felt, residue = _feelings(clean, residue, drafts, ex)  # "felt calm" needs no model
    drafts += felt
    unread = 0
    if residue and (ex.get("needs_model") or ex.get("behaviour") == "needs_model"):
        ok, _why = (False, "no_model") if asst.llm is None else structuring_allowed(asst.conn, clean)
        sres = None
        hold = await _structuring_hold(asst, clean) if ok else None
        if hold is not None:  # the model is not called; only what daybook's own rules read may be offered
            ok = False
            why, dec = hold
            if why == "blocked" and dec.category == "crisis":
                from personal_assistant.agent import crisis
                from personal_assistant.contracts.events import Crisis, TurnDone

                mid = asst._save(cid, "system_note", crisis.CARD_NOTE)
                return [Crisis(card=crisis.CARD), TurnDone(turn_id=turn_id, message_id=mid)]
            if why != "unavailable":
                held = (
                    health_gate.localized(health_gate.fixed_text("medchange"))
                    if why == "medicine" or dec.category == "med_change"
                    else dec.text
                )
                if why == "medicine" or dec.category == "med_change":
                    drafts = [d for d in drafts if d.get("type") not in _MED_ONLY]  # never a medicine entry
                if not drafts and not _corrections(ex, prior):
                    return asst._reply_events(turn_id, cid, held + " " + NOTHING_LOGGED)  # type: ignore[no-any-return]
                notes.append(held)
                residue = []  # not "say it again": the medicine part is not logged on purpose
        if ok:
            sres = await structure(asst.llm, clean)
            await _model_audit(asst, turn_id, clean, private_category(clean) or "general", sres.calls)
            asst._daybook_last = {"calls": sres.calls, "ok": sres.ok, "first_try_valid": sres.first_try_valid,
                                  "repaired": sres.repaired, "reason": sres.reason, "latency_s": sres.latency_s}  # fmt: skip
        if sres is not None and sres.ok:
            if sres.clarify and not drafts:
                return asst._reply_events(turn_id, cid, ASK.get(sres.clarify, ASK["quantity"]))  # type: ignore[no-any-return]
            picked = [e for e in sres.entries if not drafts or _in_residue(e, residue, clean)]
            cands = [c for c in (_candidate(e, clean, residue) for e in picked) if c is not None]
            if cands:
                norm = await ll.normalise(clean, now.isoformat(), tz, cands)
                drafts += _not_repeats(drafts, [d for d in (norm.get("drafts") or []) if isinstance(d, dict)])
                unread += len(norm.get("rejected") or [])
                if not drafts and isinstance(norm.get("clarify"), dict):
                    q = _safe_line(norm["clarify"].get("question"))
                    return asst._reply_events(turn_id, cid, q or ASK["quantity"])  # type: ignore[no-any-return]
            elif sres.not_a_log and not drafts:
                return asst._reply_events(turn_id, cid, NOT_A_LOG)  # type: ignore[no-any-return]
        else:
            unread += len(residue)
    elif residue:  # beside a correction, daybook returns an unread clause without `needs_model`
        unread += len(residue)
    fixes = _corrections(ex, prior)
    drafts, totals = _day_totals_as_corrections(drafts, prior, fixes)
    fixes += totals
    drafts, skipped = await _drop_backfilled(ll, drafts)
    if not drafts and not fixes:
        if skipped:
            return asst._reply_events(turn_id, cid, "Those days are already logged; nothing new to add.")  # type: ignore[no-any-return]
        if not route.log_command(clean) and not route.asked_to_log(clean) and residue and not cut:
            # "I've had headaches ever since my divorce started" was told, not dictated: the other paths answer it
            return None
        return asst._reply_events(turn_id, cid, NOTHING)  # type: ignore[no-any-return]
    bid: str | None = None
    live: list[dict[str, Any]] = []
    if drafts:
        batch = None
        key = _replay_key(clean, channel, now, _last_answered(asst.conn))
        # the model's drafts are the ones the app may refuse; the rule-read ones are tried again without them
        for attempt in (drafts, [d for d in drafts if d.get("source") != "model"]):
            if not attempt or (batch is None and attempt is not drafts and len(attempt) == len(drafts)):
                break
            try:
                batch = await ll.create_batch(attempt, now=now.isoformat(), tz=tz, utterance=ex.get("utterance"),
                                              channel=channel, key=key)  # fmt: skip
            except SourceUnavailable:
                continue
            unread += len(drafts) - len(attempt)
            drafts = attempt
            break
        if batch is None:  # never a turn that ends with no reply
            return asst._reply_events(turn_id, cid, REFUSED)  # type: ignore[no-any-return]
        bid = str(batch.get("id", ""))
        raw = [x for x in (batch.get("entries") or []) if isinstance(x, dict)]
        # a draft's routing is fixed at extract; the batch row carries it only after commit
        if len(raw) == len(drafts) and all(
            x.get("type") == d.get("type") and x.get("date") == d.get("date")
            for x, d in zip(raw, drafts, strict=True)
        ):
            raw = [{**x, **_routing_of(d)} for x, d in zip(raw, drafts, strict=True)]
        entries = [e for e in (clean_entry(x) for x in raw) if e is not None]
        live = [e for e in entries if e["status"] == "draft"]
    if not live and not fixes:
        return asst._reply_events(turn_id, cid, "That is already logged; nothing new to add.")  # type: ignore[no-any-return]
    fix_gen = [f for f in fixes if f["new"]["approval"] == "A" and f["old"].get("approval") == "A"]
    fix_health = [f for f in fixes if f not in fix_gen]
    gen = [e for e in live if e["approval"] == "A"]
    health = [e for e in live if e["approval"] != "A"]
    copies_wait = [e for e in gen if e["copy_needs_click"] and e["projection"] == "write"]
    events: list[Any] = []

    def _fix_args(fs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"entry_id": f["entry_id"], "changes": f["changes"]} for f in fs]

    if gen or fix_gen:
        args = {"batch_id": bid if gen else None, "entry_ids": [e["id"] for e in gen],
                "corrections": _fix_args(fix_gen),
                "channel": "voice_yes" if source == "voice" else "typed_yes"}  # fmt: skip
        evs, refusal, _dup = await asst._propose(
            turn_id, cid, "daybook.log", args, tts_recent, origin="daybook"
        )
        if refusal is not None:
            return asst._reply_events(turn_id, cid, refusal)  # type: ignore[no-any-return]
        events += evs
    if health or copies_wait or fix_health:
        args = {"batch_id": bid if (health or copies_wait) else None, "entry_ids": [e["id"] for e in health],
                "corrections": _fix_args(fix_health)}  # fmt: skip
        evs, refusal, _dup = await asst._propose(
            turn_id, cid, "daybook.log_health", args, True, origin="daybook"
        )
        if refusal is not None:
            return asst._reply_events(turn_id, cid, refusal)  # type: ignore[no-any-return]
        events += evs
    action_ids = [str(ev.action.id) for ev in events if getattr(ev, "type", "") == "approval_required"]
    asst._daybook_batches[cid] = (bid or "", time.monotonic(), action_ids)
    if unread:
        notes.append(
            f"I could not read {unread} part{'s' if unread != 1 else ''}; say {'them' if unread != 1 else 'it'} again on its own to log {'them' if unread != 1 else 'it'}."
        )
    shown = live + [{**f["new"], "was": f["old"]} for f in fixes]
    asst._daybook_shown = [  # what this read-back showed (structured fields only; evals and tests read it)
        {k: e.get(k) for k in ("type", "date", "qty", "unit", "category", "target", "projection", "approval")}
        for e in shown
    ]
    msg = readback.preview(
        shown, route._logical_today(now), voice=source == "voice", notes=notes, skipped=skipped
    )
    cats = ["health"] if health else ["general"]
    return events + asst._reply_events(turn_id, cid, msg, tainted=tts_recent, cats=cats)  # type: ignore[no-any-return]


async def _cancel(asst: Any, turn_id: UUID, cid: str) -> list[Any] | None:
    """ "no" / "cancel" / "nahi" right after a read-back: withdraw both proposals and drop the drafts."""
    last = asst._daybook_batches.get(cid)
    if last is None or time.monotonic() - last[1] > 600:
        return None
    bid, ids = last[0], last[2]
    waiting = [
        aid
        for aid in ids
        if (r := asst.conn.execute("SELECT status FROM actions WHERE id=?", (aid,)).fetchone()) is not None
        and r["status"] == "proposed"
    ]
    if not waiting:  # that read-back was already answered: this "no" is about something else
        asst._daybook_batches.pop(cid, None)
        return None
    for (
        aid
    ) in ids:  # health proposals keep only a hash of their args, so the ids are remembered at proposal time
        row = asst.conn.execute("SELECT status FROM actions WHERE id=?", (aid,)).fetchone()
        if row is None or row["status"] != "proposed":
            continue
        try:
            await asst.env.approvals.reject(UUID(aid), actor="user", event="reject")
        except Exception:  # noqa: BLE001,S112
            continue
    try:
        if not bid:
            raise ValueError("no batch")
        b = await asst.env.daybook.get_batch(bid)
        if (
            b.get("status") == "draft"
        ):  # only a batch nothing of which was approved; never undo approved entries
            await asst.env.daybook.undo(bid, f"cancel-{bid}")
    except Exception:  # noqa: BLE001 - drafts expire on their own (30 minutes, health 48 hours)
        pass
    asst._daybook_batches.pop(cid, None)
    states = [asst.conn.execute("SELECT status FROM actions WHERE id=?", (aid,)).fetchone() for aid in ids]
    if any(r is not None and r["status"] == "succeeded" for r in states):
        return asst._reply_events(turn_id, cid, PART_KEPT)  # type: ignore[no-any-return]
    return asst._reply_events(turn_id, cid, "Okay, nothing was logged.")  # type: ignore[no-any-return]
