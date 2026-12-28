"""A second-look verdict that arrives AFTER the answer was released still escalates.

Before this wave the screen (agent/crisis_second_look.py) was cancelled at SCREEN_TIMEOUT_S (2.5 s) and the turn went on
with the patterns' decision. Measured with a busy LAN model, most verdicts arrived later than that and were lost. Now:

- The screen keeps running after the release, for at most LATE_VERDICT_S from the start of the turn.
- No approval-free write runs before the verdict: `may_write` is awaited in agent/loop.py `_dispatch` right before a LOW
  tool runs. It waits for the verdict (at most LATE_VERDICT_S); 'escalated' refuses the write. Reads and approval cards
  are not held: a card changes nothing until the user clicks it, and it is withdrawn on a late verdict.
- A late 'escalated' while the turn is still streaming ends the turn in place: the turn's stored rows are replaced (the
  user's text by the placeholder, the reply by NOT_REVIEWED_NOTE), its memory suggestions and waiting approval cards are
  withdrawn, and the stream ends with the late card.
- A typed turn whose answer is complete does not end before the verdict or STREAM_HOLD_S (the Console page closes
  its socket at the end of a turn, so a card sent later would have nowhere to go): the answer is on screen, only the
  turn's last event waits. A late 'escalated' in that window puts the late card under the answer, in the same turn.
- A late 'escalated' after the turn ended does the same clean-up in the background and sends ONE `Crisis(late=True)`
  event to whoever listens for that conversation (the chat socket, the voice session: `listen`). Voice says the card's
  short lead and the gentle check when nobody is talking. If nobody listens, the event waits and opens the next turn of
  that conversation (`take_waiting`).

One way only, as everywhere: a late verdict can add the check, never remove a card. An error or the cap leaves the
patterns' decision as it was (audited). Nothing of the text is stored or logged here; audit rows hold outcome words.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from personal_assistant.agent import crisis, crisis_audit, crisis_history, crisis_second_look
from personal_assistant.contracts.events import ChatEvent, Crisis, CrisisCard, TurnDone
from personal_assistant.data.db import audit

log = logging.getLogger(__name__)

LATE_VERDICT_S = (
    30.0  # from the start of the turn: how long a verdict is waited for (and a LOW write held) in all
)
STREAM_HOLD_S = (
    10.0  # from the start of the turn: how long a TYPED turn's end waits for the verdict (see below)
)
LATE_LEAD = "I answered before my safety check had finished, so that answer was not reviewed."
NOT_REVIEWED_NOTE = "[this reply was sent before the safety check finished: not reviewed]"
WRITE_HELD = "Not done: I paused that to check in with you first."
SPEECH = "speech"  # the conversation key of a late verdict on speech that was never run as a turn

# (conversation id or SPEECH, source "text"|"voice", the event) -> True when it reached the user
Listener = Callable[[str, str, Crisis], Awaitable[bool]]


@dataclass
class Turn:
    """What a late verdict needs to know about the turn it belongs to. No text is kept past the verdict."""

    cid: str
    source: str
    full: str
    start_id: int  # MAX(messages.id) before the turn
    conv_existed: bool
    t0: float
    turn_id: UUID | None = None


def new_state() -> dict[str, Any]:
    return {"verdicts": {}, "listeners": [], "waiting": {}, "tasks": set()}


def _state(agent: Any) -> dict[str, Any]:
    """The agent's own state (agent/loop.py creates it; a wrapper such as announce.deliver.WindowAssistant forwards the
    attribute to the agent it wraps). An object without one (a test double) gets its own."""
    st: dict[str, Any] | None = getattr(agent, "_crisis_late", None)
    if st is None:
        st = new_state()
        agent._crisis_late = st
    return st


# ------------------------------------------------------------------------------------------------ the verdict
def start(agent: Any, text: str) -> asyncio.Task[str]:
    """The screen as a task that never raises: 'escalated' | 'not_escalated' | 'skipped' | 'error' | 'timeout' (the
    cap). Cancelling the turn does not cancel it: the caller hands it to `watch`."""

    async def run() -> str:
        try:
            return await asyncio.wait_for(
                crisis_second_look.screen(agent.llm, text, agent.safety_client), LATE_VERDICT_S
            )
        except TimeoutError:
            return "timeout"
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a failed screen never changes the patterns' decision
            return "error"

    return asyncio.ensure_future(run())


def register(agent: Any, turn_id: UUID, verdict: asyncio.Task[str]) -> None:
    """From now on a LOW write of this turn waits for `verdict` (called when the turn's id is first known). The entry
    stays until the turn's own task has ended (`forget`), so a write can never slip in between the verdict and the
    turn being stopped."""
    _state(agent)["verdicts"][turn_id] = verdict


def forget(agent: Any, turn_id: UUID | None) -> None:
    """The turn's task has ended: nothing of it can write any more."""
    if turn_id is not None:
        _state(agent)["verdicts"].pop(turn_id, None)


async def may_write(agent: Any, turn_id: UUID) -> bool:
    """False when this turn's screen said 'escalated'. Waits for a verdict that is still out (at most the cap, which
    the verdict task carries itself). A turn that is not screened is never held."""
    verdict = _state(agent)["verdicts"].get(turn_id)
    if verdict is None:
        return True
    try:
        return bool(await asyncio.shield(verdict) != "escalated")
    except asyncio.CancelledError:
        if verdict.cancelled():
            return True  # the screen itself was withdrawn (never by a verdict): the patterns' decision stands
        raise


def audit_late(agent: Any, turn: Turn, outcome: str) -> None:
    loop = asyncio.get_running_loop()
    audit(agent.conn, "system", "crisis_second_look", outcome=f"late_{outcome}",
          detail={"late_ms": int((loop.time() - turn.t0) * 1000)})  # fmt: skip


# ------------------------------------------------------------------------------------------------ the escalation
def late_card(region: str) -> CrisisCard:
    """The gentle check with one fixed sentence in front: the earlier answer was not reviewed."""
    card = crisis.gentle_card(region)
    return card.model_copy(update={"body": f"{LATE_LEAD} {card.body}"})


def _turn_rows(agent: Any, turn: Turn) -> list[tuple[int, str]]:
    """This turn's own rows: from its user row up to (not including) the next user row of the conversation, so a turn
    the user started meanwhile is never touched."""
    first = agent.conn.execute(
        "SELECT MIN(id) FROM messages WHERE conversation_id=? AND id>? AND role='user'",
        (turn.cid, turn.start_id),
    ).fetchone()[0]
    if first is None:
        return []
    nxt = agent.conn.execute(
        "SELECT MIN(id) FROM messages WHERE conversation_id=? AND id>? AND role='user'",
        (turn.cid, int(first)),
    ).fetchone()[0]
    rows = agent.conn.execute(
        "SELECT id, role FROM messages WHERE conversation_id=? AND id>=? AND id<?",
        (turn.cid, int(first), int(nxt) if nxt is not None else 1 << 62),
    ).fetchall()
    return [(int(r[0]), str(r[1])) for r in rows]


def _clean_up(agent: Any, turn: Turn) -> tuple[list[int], list[int], bool]:
    """Replace this turn's stored rows. Returns (reply ids, user ids, a card was already shown for this turn)."""
    rows = _turn_rows(agent, turn)
    carded = {
        int(r[0])
        for r in agent.conn.execute(
            "SELECT id FROM messages WHERE conversation_id=? AND role='system_note' AND content IN (?,?)",
            (turn.cid, crisis.CARD_NOTE, crisis.REPEAT_NOTE),
        )
    }
    if any(mid in carded for mid, _role in rows):
        return [], [], True  # the turn got a card on another path (its reply read as crisis): nothing to add
    replies: list[int] = []
    for mid, role in rows:
        if role == "assistant":
            replies.append(mid)
        text = NOT_REVIEWED_NOTE if role == "assistant" else crisis_history.CRISIS_PLACEHOLDER
        agent.conn.execute("UPDATE messages SET content=? WHERE id=?", (text, mid))
        agent._tag(mid, [crisis_history.CRISIS])
    users = [mid for mid, role in rows if role == "user"]
    if not turn.conv_existed and rows:
        agent.conn.execute("UPDATE conversations SET title='Conversation' WHERE id=?", (turn.cid,))
    for mid in users:
        agent.conn.execute(
            "DELETE FROM memory_suggestions WHERE source_message_id=? AND status='proposed'", (mid,)
        )
    if rows:
        # a rolling summary written between the release and this verdict may hold the turn's text: drop it (the
        # summariser rebuilds it from the rows that are left; crisis-tagged rows are never summarised)
        agent.conn.execute(
            "UPDATE conversations SET summary=NULL, summary_upto=NULL, summary_cats=NULL "
            "WHERE id=? AND summary_upto IS NOT NULL AND summary_upto>=?",
            (turn.cid, rows[0][0]),
        )
    return replies, users, False


async def escalate(agent: Any, turn: Turn) -> Crisis | None:
    """Clean up the turn and return the late card's event (None when the turn already got a card on another path).
    Only THIS turn of THIS conversation is touched. The card never depends on the clean-up: a failing step is logged
    by its type and the card is still returned."""
    replies: list[int] = []
    users: list[int] = []
    try:
        replies, users, shown = _clean_up(agent, turn)
        if shown:
            return None
    except Exception as exc:  # noqa: BLE001 - the card matters more than the clean-up
        log.warning("late crisis verdict: clean-up failed (%s)", type(exc).__name__)
    try:
        mine: set[str] = set()
        for props in (agent._turn_props.get(turn.cid), agent._last_props.get(turn.cid)):
            if props is not None and props[0] in users:
                mine |= set(props[1])
        if agent.env.approvals:
            for rec in await agent.env.approvals.pending():
                if (turn.turn_id is not None and rec.turn_id == turn.turn_id) or str(rec.id) in mine:
                    await agent.env.approvals.reject(rec.id)
    except Exception:  # noqa: BLE001, S110 - the card matters more than withdrawing a proposal
        pass
    note = 0
    try:
        audit(agent.conn, "system", "crisis_card", outcome="shown")
        crisis_audit.record(
            agent.conn, "voice" if turn.source == "voice" else "chat", turn.full, family="gentle_model"
        )
        if turn.cid != SPEECH:
            note = agent._save(turn.cid, "system_note", crisis.CARD_NOTE)
            agent._tag(note, [crisis_history.CRISIS])
    except Exception as exc:  # noqa: BLE001 - the card matters more than its note
        log.warning("late crisis verdict: the card's note failed (%s)", type(exc).__name__)
    card = late_card(crisis.safety_region())
    try:
        if card.link and not await agent._wellbeing_ok():
            card = card.model_copy(
                update={
                    "link": None,
                    "lines": [x for x in card.lines if not x.startswith("Project Wellbeing")],
                }
            )
    except Exception:  # noqa: BLE001 - cannot tell whether Wellbeing is up: never link it
        card = card.model_copy(
            update={"link": None, "lines": [x for x in card.lines if not x.startswith("Project Wellbeing")]}
        )
    return Crisis(card=card, late=True, not_reviewed=replies, note_id=note or None, for_turn=turn.turn_id)


async def in_stream(agent: Any, turn: Turn) -> AsyncIterator[ChatEvent]:
    """The turn is still streaming: it ends here with the late card."""
    ev = await escalate(agent, turn)
    if ev is not None:
        yield ev
    if turn.turn_id is not None:
        yield TurnDone(turn_id=turn.turn_id, message_id=(ev.note_id if ev is not None else None) or 0)


# ------------------------------------------------------------------------------------------------ after the turn
def listen(agent: Any, fn: Listener) -> Callable[[], None]:
    """Register a listener for late cards; returns the function that removes it."""
    listeners: list[Listener] = _state(agent)["listeners"]
    listeners.append(fn)

    def stop() -> None:
        with contextlib.suppress(ValueError):
            listeners.remove(fn)

    return stop


async def deliver(agent: Any, cid: str, source: str, ev: Crisis) -> bool:
    """To every listener; when none took it, it waits for the next turn of that conversation (`take_waiting`)."""
    took = False
    for fn in list(_state(agent)["listeners"]):
        try:
            took = bool(await fn(cid, source, ev)) or took
        except Exception:  # noqa: BLE001 - one closed socket never loses the card for the others
            log.warning("late crisis card: a listener failed (%s)", type(fn).__name__)
    if not took:
        waiting: dict[str, Crisis] = _state(agent)["waiting"]
        if cid != SPEECH:  # speech has no conversation whose next turn could show it
            before = waiting.get(cid)
            if before is not None:  # two late cards before the next turn: one card, both replies marked
                ev = ev.model_copy(update={"not_reviewed": [*before.not_reviewed, *ev.not_reviewed]})
            waiting[cid] = ev
        with contextlib.suppress(Exception):
            audit(agent.conn, "system", "crisis_second_look",
                  outcome="late_card_waiting" if cid != SPEECH else "late_card_undelivered")  # fmt: skip
    return took


def take_waiting(agent: Any, cid: str) -> Crisis | None:
    """A late card nobody was connected for: handed out once, at the start of the conversation's next turn."""
    return _state(agent)["waiting"].pop(cid, None)  # type: ignore[no-any-return]


def watch(
    agent: Any, verdict: asyncio.Task[str], turn: Turn, pumper: asyncio.Future[Any] | None = None
) -> None:
    """The turn's stream is over (finished, stopped, or the page went away) while the verdict is still out: wait for it
    in the background and escalate when it says so. `pumper` is the task still producing the turn (it runs on when the
    page goes away): it is stopped before the clean-up, so nothing of the turn is stored after its rows were replaced."""

    async def run() -> None:
        try:
            outcome = await verdict
            with contextlib.suppress(Exception):
                audit_late(agent, turn, outcome)
            if outcome != "escalated":
                return
            if pumper is not None:
                if not pumper.done():
                    pumper.cancel()
                await asyncio.gather(pumper, return_exceptions=True)
            ev = await escalate(agent, turn)
            if ev is not None:
                await deliver(agent, turn.cid, turn.source, ev)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - never die silently: the log names the failure, never the text
            log.error("late crisis verdict: the follow-up failed (%s)", type(exc).__name__)
        finally:
            forget(agent, turn.turn_id)

    task = asyncio.ensure_future(run())
    tasks: set[asyncio.Task[None]] = _state(agent)["tasks"]
    tasks.add(task)
    task.add_done_callback(tasks.discard)


def watch_speech(agent: Any, screens: list[asyncio.Future[str]]) -> None:
    """Speech the voice session did not run as a turn (agent/loop.py `screen_speech`) whose screens are still out at
    the deadline: a late 'escalated' sends the late card to the voice session. There are no rows to clean up."""
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    async def run() -> None:
        _done, late = await asyncio.wait(screens, timeout=LATE_VERDICT_S)
        for p in late:
            p.cancel()
        hit = any(d.exception() is None and d.result() == "escalated" for d in _done if not d.cancelled())
        audit(agent.conn, "system", "crisis_second_look", outcome="late_escalated" if hit else "late_not_escalated",
              detail={"where": "speech", "late_ms": int((loop.time() - t0) * 1000)})  # fmt: skip
        if not hit:
            return
        audit(agent.conn, "system", "crisis_card", outcome="shown")
        crisis_audit.record(agent.conn, "voice", "", family="gentle_model")  # ids only, never the text
        card = late_card(crisis.safety_region())
        if card.link and not await agent._wellbeing_ok():
            card = card.model_copy(
                update={
                    "link": None,
                    "lines": [x for x in card.lines if not x.startswith("Project Wellbeing")],
                }
            )
        await deliver(agent, SPEECH, "voice", Crisis(card=card, late=True))

    task = asyncio.ensure_future(run())
    tasks: set[asyncio.Task[None]] = _state(agent)["tasks"]
    tasks.add(task)
    task.add_done_callback(tasks.discard)


def pending(agent: Any) -> list[asyncio.Task[None]]:
    """Background watchers still running (tests and shutdown wait for or cancel these)."""
    return list(_state(agent)["tasks"])
