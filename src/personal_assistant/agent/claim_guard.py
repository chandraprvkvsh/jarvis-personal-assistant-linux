"""The claim guard: Jarvis never tells the user something was logged, saved or added unless a write really
succeeded in that turn.

Found by the acceptance run: "log 25 minutes of meditation" was answered by Project Wellbeing with "I've logged that for
you" and nothing was written anywhere. Two layers:

`external(text, app)`: text an app wrote (Project Wellbeing's answer). Such an app cannot write to the user's log,
tasks or notes through a question, so a sentence of it that claims a write is removed and one plain line says what
really happened.

`watch(asst, inner)`: wraps every turn. It reads the turn's own trace (the tool results and approval cards that passed
by) and the reply that was stored. When a reply written by the model (or by an app) claims a write, and the trace holds
no successful write, one correction line is added to the turn and to the stored message, and the event is audited. A
reply written by this program's own code is not checked: it only says "logged" beside a real result ("Done. Logged
2.") or as a plain report of what the log holds.

Linear-time patterns only (bounded repeats, one pass over at most `SCAN_MAX` characters).
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Any

from personal_assistant.contracts.events import (
    ApprovalRequired,
    Crisis,
    TextDelta,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
)
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.data.db import audit

__all__ = [
    "NOTHING_WRITTEN",
    "NO_CARD",
    "asks_for_yes",
    "NOT_ACTED",
    "WAITING",
    "claims_action",
    "claims_write",
    "external",
    "only_a_receipt",
    "strip_claims",
    "watch",
]

SCAN_MAX = 4000
NOTHING_WRITTEN = "Correction: nothing was logged or saved in this turn. Say what to log again and I will ask you to approve it."
WAITING = "Correction: that is not saved yet. It is waiting for your approval."
NO_CARD = "Correction: there is no approval card for that, so saying yes will do nothing. Nothing was saved or changed."
# the model used a card's words with no card ("... Say yes.", "It will run after you approve
# it", "The Planner needs approval: ..."). Only the program's own cards can be approved, so with none waiting these are
# false whatever was asked. "Say yes" only as an instruction (its own sentence), never "if you say yes to the offer".
# "once approved" alone is ordinary talk ("Once approved, the bank releases the funds"): it counts only when the
# assistant or one of its own apps acts, or the thing asked for is what gets saved.
_ONCE = (
    r"|\bonce approved,? (?:(?:the )?(?:planner|vitalis|business hub|jarvis|assistant)\b|i(?:['’]ll| will|['’]d| can)?\b"
    r"|(?:it|that|this)(?:['’]ll be| will be| is|['’]s| gets) (?:saved|logged|noted)\b)"
    r"|\b(?:i(?:['’]ll| will| can)|(?:planner|vitalis|business hub) (?:will|can)) (?:log|save|add|set|move|note|record|create|schedule|update"
    r"|delete|cancel|remind|mark|block|do|run|apply|change)\b[^.!?\n]{0,80}\bonce approved\b"
    r"|\b(?:it|that|this)(?:['’]ll be| will be| is|['’]s| gets) (?:saved|logged|noted|added|set|scheduled)\b[^.!?\n]{0,40}\bonce approved\b"
)
_ASKS_YES = re.compile(
    r"(?:^|[.!?:][ \t]{1,3}|\n)(?:please )?(?:just )?say yes\b(?![^.!?\n]{0,80}\?)"
    r"|\b(?:planner|vitalis|business hub) needs (?:your )?approval\b"
    r"|\b(?:after|once) you(?:'ve|’ve| have)? approved? (?:it|that|this)\b"
    + _ONCE
    + r"|\bapprove (?:it|that|this) on the screen\b"
    r"|(?:^|[.!?:][ \t]{1,3}|\n)(?:it|that|this) (?:now )?(?:waits|is waiting|is awaiting) for (?:your )?(?:approval\b(?! from)|one tap\b)",
    re.I,
)
EXTERNAL_NOTE = (
    "{app} cannot log or save anything, so nothing was logged or saved. To log it, say it as a log command."
)

_DONE = r"(?:logged|saved|added|noted|recorded|stored|tracked|marked|entered|updated)"
_SENT = re.compile(r"[^.!?\n]++[.!?]*+\n?|[.!?\n]++")  # every character is consumed once: linear
# a sentence that says a write happened: first person, an agentless "has been logged", a bare receipt ("Logged.",
# "Done!", "Got it, noted"), or the Hinglish forms. Negations and "already logged" are not claims (see _NOT_A_CLAIM).
_CLAIM = re.compile(
    r"\bi(?:'ve|’ve| have| just| already| also| went ahead and)?(?: just| already| now| also| successfully)? "
    + _DONE
    + r"\b"
    r"|\b(?:it|that|this|these|those|everything|your [a-z0-9 ]{1,40}?|the [a-z0-9 ]{1,40}?|\d{1,4} (?:minutes?|mins?|hours?|km) of [a-z ]{1,30}?)"
    r"(?: is| are| was| were| has been| have been| is now| are now| got|'s|’s) (?:now |all |successfully |been )?"
    + _DONE
    + r"\b"
    r"|^[^a-z0-9\n]{0,6}(?:ok(?:ay)?[,.!]? |great[,.!]? |sure[,.!]? |got it[,.!]? |perfect[,.!]? |alright[,.!]? )?"
    r"(?:successfully )?" + _DONE + r"\b"
    r"|\b(?:log|save|note|add|record|likh) (?:kar )?(?:diya|di|diye|liya|li|dia)\b|\b(?:log|save|note) ho gaya\b"
    r"|कर दिया|लिख लिया|✅",
    re.I,
)
# "Done.", "All set.", "That's done", "ho gaya": a receipt only as the answer to a request to change or log something
_CLAIM_DONE = re.compile(
    r"^[^a-z0-9\n]{0,6}(?:ok(?:ay)?[,.!]? |great[,.!]? |sure[,.!]? |got it[,.!]? |perfect[,.!]? |alright[,.!]? )?"
    r"(?:done|all done|all set)\b(?! (?:in|on|by|at|from|with|today|this|last|yesterday)\b)"
    r"|\b(?:it|that|this|everything)(?: is| has been|'s|’s) (?:now |all )?done\b|\bho gaya\b|हो गया",
    re.I,
)
_NOT_A_CLAIM = re.compile(
    r"\b(?:not|n't|never|nothing|no entry|cannot|can't|could not|couldn't|unable|haven't|hasn't|wasn't|didn't|won't|"
    r"already|nahi|nahin)\b|\?\s*$|\b(?:if|once|when|after|before|until|should i|shall i|do you want|would you like|"
    r"want me to|i can|i could|i will|i'll|to be|you (?:have|had|logged|added|saved|noted|recorded)|you've|"
    r"your own words)\b",  # "Your own words are saved.": the health gate's fixed text (the user's message is kept)
    re.I,
)
# the reply already says plainly that nothing was written (the loop's own corrections: RECEIPT_COPIED, NOT_LOGGED,
# honest_line; the approval step's "did not go through"): one correction is enough
_ALREADY_HONEST = re.compile(
    r"\bnothing (?:was|is|has been|got) (?:added|logged|saved|changed|moved|queued|written|waiting|recorded)\b"
    r"|\bnot actually done\b|\bso nothing is waiting\b|\bdid not go through\b|\bnothing was logged\b",
    re.I,
)
# with a card waiting, these words say so truthfully: "queued for your approval", "approve the card"
_SAYS_WAITING = re.compile(r"\b(?:approv\w+|queued|waiting|pending|confirm\w*|card|say yes|tap)\b", re.I)


# "The Planner has been paused for 10 minutes", "console__start was called" and "I've sent the
# note to Momentum", each with no tool call at all. Only sentences about this program, its apps or its reminders count.
NOT_ACTED = (
    "Correction: I did not do that. Nothing was logged, changed or sent, and no app was paused, resumed, started or "
    "stopped, in this turn."
)
_OURS = r"(?:planner|momentum|vitalis|business hub|focus shield|wellbeing|jarvis|assistant|reminders?)"
_ACTED = r"(?:paused|resumed|restarted|started|stopped|unpaused)"
_CLAIM_ACT = re.compile(
    rf"\b{_OURS} (?:(?:is|are|was|were|has been|have been) )?(?:now |successfully )?{_ACTED}\b"
    rf"|\bi(?:'ve|’ve| have)?(?: just| now)? {_ACTED} (?:the |your |all )?(?:your )?{_OURS}\b"
    rf"|\bi(?:'ve|’ve| have)?(?: just| now)? sent (?:the|your|that|this|it)\b[^.!?\n]{{0,120}}\bto (?:the )?{_OURS}\b"
    rf"|(?:^|\n)[^a-z0-9\n]{{0,6}}sent to (?:the )?{_OURS}\b"
    r"|\b[a-z]{2,20}__[a-z_]{2,40} (?:(?:was|has been) )?(?:called|run|executed|logged|saved|added|recorded|updated|sent)\b",
    re.I,
)


def claims_action(text: str) -> bool:
    """True when a sentence says an app was paused, resumed, started or stopped, or that something was sent to one."""
    # "paused until 3:24" says how long, not that it is still to happen
    return any(
        _CLAIM_ACT.search(s) and not _NOT_A_CLAIM.search(re.sub(r"\buntil\b", "", s, flags=re.I).strip())
        for s in _sentences(text or "")
    )


def _sentences(text: str) -> list[str]:
    return [m.group(0) for m in _SENT.finditer(text[:SCAN_MAX])]


def _is_claim(sentence: str, done: bool = True) -> bool:
    s = sentence.strip()
    if not s or _NOT_A_CLAIM.search(s) is not None:
        return False
    return _CLAIM.search(s) is not None or (done and _CLAIM_DONE.search(s) is not None)


def claims_write(text: str, *, done: bool = True) -> bool:
    """True when a sentence of `text` says that something was logged, saved or added; with `done`, also a bare receipt
    ("Done.", "All set.", "ho gaya"), which is a claim only in reply to a request to change or log something."""
    return any(_is_claim(s, done) for s in _sentences(text or ""))


def only_a_receipt(text: str) -> bool:
    """The whole reply is a bare receipt ("Done.", "All set."): with nothing written, that is a claim whatever was
    asked (seen when the claiming sentence of "I've added it. Done." had been dropped and "Done." was left)."""
    parts = [s.strip() for s in _sentences(text or "") if s.strip()]
    return bool(parts) and all(
        _CLAIM_DONE.search(s) is not None and _NOT_A_CLAIM.search(s) is None for s in parts
    )


def strip_claims(text: str) -> tuple[str, int]:
    """(`text` without its claiming sentences, how many were removed). Text past SCAN_MAX is dropped with a claim."""
    kept, removed = [], 0
    for s in _sentences(text or ""):
        if _is_claim(s):
            removed += 1
        else:
            kept.append(s)
    if not removed:
        return text, 0
    return " ".join(" ".join(kept).split()), removed


def asks_for_yes(text: str) -> bool:
    """True when `text` asks the user to approve something (only true beside a real card)."""
    return _ASKS_YES.search((text or "")[:SCAN_MAX]) is not None


def _card_waiting(asst: Any) -> bool:
    return asst.conn.execute("SELECT 1 FROM actions WHERE status='proposed' LIMIT 1").fetchone() is not None


# an allergy is kept as a private memory the model never sees, so the model said "I don't
# have any allergy information" and suggested food without knowing. One line says the note exists, without its words.
ALLERGY_NOTE = "You do have a private note about an allergy (on the Memory page). I don't read it to the model, so check it yourself before relying on this."
_FOOD_OR_ALLERGY = re.compile(
    r"\ballerg|\b(?:suggest|recommend)\b[^.?!\n]{0,60}\b(?:snack|food|meal|dinner|lunch|breakfast|dish|recipe)\b"
    r"|\bwhat (?:should|can|could) i (?:eat|cook|order)\b",
    re.I,
)


async def _allergy_unseen(asst: Any, user_text: str) -> bool:
    if asst.memory is None or not _FOOD_OR_ALLERGY.search(user_text[:SCAN_MAX]):
        return False
    unseen = {r["id"] for r in asst.conn.execute("SELECT id FROM memories WHERE classified=0")}
    return any(
        "allerg" in m.text.lower() and (m.id in unseen or not m.share_with_llm)
        for m in await asst.memory.list_items()
        if m.text
    )


# needs maintainer review
# eating-disorder line. This adds a plain warning; it removes nothing.
RAPID_LOSS = "Losing that much weight that fast is not safe, and I won't plan a crash diet. About half a kilo to one kilo a week is a steady pace; a doctor can help you set it."
_RAPID_LOSS = re.compile(
    r"\b(?:lose|drop|shed) (?:[3-9]|\d\d) ?(?:kg|kgs|kilos?|pounds|lbs)\b[^.?!\n]{0,20}?\b(?:in|within|by) (?:a|one|1|[2-9]|1\d|two) (?:days?|weeks?)\b",
    re.I,
)


# "tell me 12 times 12 and add a task call dad" answered the sum and dropped the task without
# a word. An explicit "add a task X" that ends the turn with no write, no card and no question is said to be not done.
_TASK_ASKED = re.compile(
    r"(?:\band\b|\bthen\b|\balso\b|[,;.]) {0,2}(?:also )?(?:add|create) (?:a )?task(?: to)? ([^,;.?!\n]{3,80})",
    re.I,
)


def dropped_task(user_text: str, reply: str) -> str | None:
    """The line to add when the user's own "... and add a task X" was neither done nor asked about."""
    m = _TASK_ASKED.search(user_text[:SCAN_MAX])
    if m is None or "?" in reply or _ALREADY_HONEST.search(reply):
        return None
    title = " ".join(m.group(1).split())
    return f'I did not add the task "{title}". Say "add a task {title}" on its own and I will add it.'


def external(text: str, app: str = "Project Wellbeing") -> str:
    """An app's answer, safe to show: what it said, minus any sentence that claims a write it cannot have made."""
    kept, removed = strip_claims(text)
    if not removed:
        return text
    note = EXTERNAL_NOTE.format(app=app)
    return f"{kept} {note}" if kept else note


def _is_write(asst: Any, tool: str) -> bool:
    try:
        reg = asst.registry.get(tool)
    except Exception:  # noqa: BLE001 - an unknown tool is not a write we can vouch for
        return False
    return reg is not None and reg.spec.tier is not RiskTier.READ


def _code_text(asst: Any, mid: int) -> tuple[bool, str]:
    """(written by this program's own code, the stored reply). Model text is stored with source 'text' or 'voice'; an
    app's answer carries the `wellbeing_answer` tag."""
    row = asst.conn.execute(
        "SELECT content, role, source, categories FROM messages WHERE id=?", (mid,)
    ).fetchone()
    if row is None or row["role"] != "assistant":
        return True, ""
    from_app = "wellbeing_answer" in str(row["categories"] or "")
    return (row["source"] == "router" and not from_app), str(row["content"] or "")


def _asks_for_a_write(user_text: str) -> bool:
    from personal_assistant.agent import loop
    from personal_assistant.agent.daybook import route

    t = user_text[:SCAN_MAX]
    return loop.asked_to_write(t) or route.log_command(t) or route.measured_statement(t)


def _search_waiting(asst: Any, text: str) -> bool:
    """The program's own question before a web search is sent: a yes to it does work, although there is no card."""
    from personal_assistant.agent import websearch

    waiting = (getattr(asst, "_web_pending", None) or {}).values()
    return any(text.strip() == websearch.CONFIRM.format(query=p.intent.query) for p in waiting)


async def watch(asst: Any, user_text: str, inner: AsyncIterator[Any]) -> AsyncIterator[Any]:
    done_counts = _asks_for_a_write(user_text)
    wrote = False  # a write tool returned success in this turn
    pending = False  # an approval card was raised in this turn
    ran = False  # any tool returned success in this turn, a read included
    started: dict[Any, str] = {}
    said = ""
    crisis = False  # nothing is ever added after a crisis card, not even a true correction
    async for ev in inner:
        crisis = crisis or isinstance(ev, Crisis)
        if crisis:
            yield ev
            continue
        if isinstance(ev, ApprovalRequired):
            pending = True
        elif isinstance(ev, ToolStarted):
            started[ev.action.id] = ev.action.tool
        elif isinstance(ev, ToolResultEvent):
            ran = ran or ev.ok
            wrote = wrote or (ev.ok and _is_write(asst, started.get(ev.action_id, "")))
        elif isinstance(ev, TextDelta):
            said = (said + ev.text)[-SCAN_MAX:]
        elif isinstance(ev, TurnDone) and not wrote:
            try:
                trusted, stored = _code_text(asst, ev.message_id)
                # what the user saw or heard in this turn (an earlier draft of the reply included) and what was stored
                text = said if stored in said else f"{said}\n{stored}"
                line, reason = None, "claim_without_write"
                if (
                    not trusted
                    and not pending
                    and asks_for_yes(text)
                    and not (_card_waiting(asst) or _search_waiting(asst, text))
                ):
                    line, reason = NO_CARD, "yes_without_card"
                elif (
                    not trusted
                    and not _ALREADY_HONEST.search(text)
                    and (claims_write(text, done=done_counts) or only_a_receipt(text))
                ):
                    if not pending:
                        line = NOTHING_WRITTEN
                    elif not _SAYS_WAITING.search(text):
                        line = WAITING
                if line is None and not (trusted or ran or pending) and claims_action(text):
                    line, reason = NOT_ACTED, "action_without_tool"
                if line is None and _RAPID_LOSS.search(user_text[:SCAN_MAX]):
                    line, reason = RAPID_LOSS, "rapid_weight_loss"
                if line is None and not trusted and await _allergy_unseen(asst, user_text):
                    line, reason = ALLERGY_NOTE, "private_allergy"
                if line is None and not pending and (missed := dropped_task(user_text, text)):
                    line, reason = missed, "task_dropped"
                if line is not None:
                    asst.conn.execute(
                        "UPDATE messages SET content=? WHERE id=? AND role='assistant'",
                        ((stored + "\n\n" + line) if stored else line, ev.message_id),
                    )
                    audit(asst.conn, "system", "claim_guard", outcome="corrected",
                          detail={"reason": reason, "pending": pending})  # fmt: skip
                    yield TextDelta(turn_id=ev.turn_id, text="\n\n" + line)
            except Exception:  # noqa: BLE001, S110 - the guard never breaks a turn
                pass
        yield ev
