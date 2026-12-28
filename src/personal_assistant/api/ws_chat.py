"""/ws/chat. Origin and session are checked BEFORE accept. One JSON message per frame, <= 8 KB."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import re
import sqlite3
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from personal_assistant.contracts.events import CLIENT_CHAT_ADAPTER, CancelMessage, ErrorEvent, UserMessage
from personal_assistant.security.auth import ws_allowed

log = logging.getLogger(__name__)
router = APIRouter()
MAX_BYTES = 8192
MAX_TEXT = 4000
# The server refuses a larger frame before buffering it (app.py, uvicorn ws_max_size). Big enough for every frame the
# crisis check reads (CRISIS_PARSE_MAX characters, up to 4 bytes each), far below uvicorn's 16 MiB default.
WS_MAX_FRAME = 4 * 256 * 1024
MAX_TURNS = (
    8  # turns in flight across all sockets (slow ones included) before a new message is answered `busy`
)
MAX_URGENT = (
    2  # over-long crisis messages answered at once per socket; the next one waits, it is never dropped
)
MAX_URGENT_WAITING = (
    16  # over-long crisis messages waiting per socket; only when full does the socket stop reading
)
CONV_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
log = logging.getLogger(__name__)

# A turn that fails on Jarvis's own storage says which problem it is: a busy database is "try again", a full
# disk is "free space first". Fixed sentences only: the error's own text never reaches the page.
BUSY_TEXT = "My own database is busy right now, so nothing was saved. Try again in a moment."
FULL_TEXT = "The disk is full, so I cannot save anything. Free some space, then try again."
READONLY_TEXT = (
    "I cannot write to my own data folder, so nothing was saved. Check its permissions (pa doctor)."
)
DISK_TEXT = (
    "I could not write to my own data (a disk error), so nothing was saved. Check free space, then try again."
)
DAMAGED_TEXT = "My own database could not be read. Nothing was changed. Run: pa doctor"


def failure_event(exc: BaseException) -> ErrorEvent:
    """The error event for a turn that raised: storage problems by name, everything else the generic line."""
    seen = 0
    e: BaseException | None = exc
    while e is not None and seen < 8:
        text = str(e).lower()
        if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT):
            return ErrorEvent(code="storage_full", message=FULL_TEXT, retryable=False)
        if isinstance(e, OSError) and e.errno in (errno.EFBIG, errno.EIO):
            return ErrorEvent(code="storage_error", message=DISK_TEXT, retryable=False)
        if isinstance(e, OSError) and e.errno in (errno.EROFS, errno.EACCES, errno.EPERM):
            return ErrorEvent(code="storage_readonly", message=READONLY_TEXT, retryable=False)
        if isinstance(e, sqlite3.Error):
            if "disk is full" in text:
                return ErrorEvent(code="storage_full", message=FULL_TEXT, retryable=False)
            if "disk i/o error" in text:
                return ErrorEvent(code="storage_error", message=DISK_TEXT, retryable=False)
            if "locked" in text or "busy" in text:
                return ErrorEvent(code="storage_busy", message=BUSY_TEXT, retryable=True)
            if "readonly" in text or "unable to open" in text:
                return ErrorEvent(code="storage_readonly", message=READONLY_TEXT, retryable=False)
            if "malformed" in text or "not a database" in text or "corrupt" in text:
                return ErrorEvent(code="storage_damaged", message=DAMAGED_TEXT, retryable=False)
        e, seen = e.__cause__ or e.__context__, seen + 1
    return ErrorEvent(code="internal", message="Something went wrong.", retryable=True)


WS_POLICY = 1008
WS_TOO_BIG = 1009
TOO_BIG_TEXT = "That message is too big to send (over 8 KiB). Shorten it or split it into parts."
TOO_LONG_TEXT = f"That message is longer than {MAX_TEXT} characters. Shorten it or split it into parts."

BUSY_TURNS_TEXT = "Too many messages at once. Wait for the answers."


class ConversationLocks:
    """One turn at a time per conversation, across every socket: two clients on one conversation can no
    longer both pass the "already waiting" check and queue the same card twice. Entries go away when nobody holds them.
    A turn that has gone slow (a guarded Wellbeing or search call, agent/slow.py) gives the lock back early, so "never
    mind" and other commands still run meanwhile."""

    def __init__(self) -> None:
        self._locks: dict[str, tuple[asyncio.Lock, int]] = {}

    async def acquire(self, cid: str) -> Callable[[], None]:
        lock, n = self._locks.get(cid, (asyncio.Lock(), 0))
        self._locks[cid] = (lock, n + 1)
        try:
            await lock.acquire()
        except BaseException:
            self._drop(cid)
            raise
        done = False

        def release() -> None:
            nonlocal done
            if not done:
                done = True
                lock.release()
                self._drop(cid)

        return release

    def _drop(self, cid: str) -> None:
        lock, n = self._locks[cid]
        if n <= 1:
            self._locks.pop(cid, None)
        else:
            self._locks[cid] = (lock, n - 1)

    def __len__(self) -> int:
        return len(self._locks)


def _turns(app: Any) -> set[asyncio.Task[None]]:
    """Every ordinary turn in flight, across sockets (MAX_TURNS)."""
    turns: set[asyncio.Task[None]] | None = getattr(app.state, "chat_turns", None)
    if turns is None:
        turns = app.state.chat_turns = set()
    return turns


def _no_release() -> None:
    """The release of a turn that never took the conversation lock (a crisis excerpt)."""


def _conv_locks(app: Any) -> ConversationLocks:
    locks = getattr(app.state, "conv_locks", None)
    if locks is None:
        locks = app.state.conv_locks = ConversationLocks()
    return locks


CRISIS_PARSE_MAX = (
    256 * 1024
)  # an over-long frame up to this many characters is still read for crisis wording


def _too_big_text(raw: str) -> str:
    """The length error. The crisis scan reads a bounded part from each end, so an error for a text with an unread middle
    says so and carries the helplines."""
    from personal_assistant.agent import crisis

    if len(raw) <= 2 * crisis.EXCERPT_SCAN_MAX:
        return TOO_BIG_TEXT
    return f"{TOO_BIG_TEXT} I did not read all of it. {crisis.REACH_OUT} {crisis.help_sentence(crisis.safety_region())}"


def _crisis_message(raw: str, msg: UserMessage | None = None) -> UserMessage | None:
    """An over-long chat message used to get a length error and nothing else, so a long message that ends in
    crisis wording never reached the crisis check. When such a message holds wording the card or the gentle check fires
    on, this returns the message with its text cut to a bounded excerpt that fires on its own: the loop then answers
    with the card and stores only its placeholder, never the text. None when there is no such wording (the length error
    stands), the frame is over CRISIS_PARSE_MAX, or it is not a valid user message."""
    from personal_assistant.agent import crisis

    if msg is None:
        if len(raw) > CRISIS_PARSE_MAX:
            return None
        try:
            parsed = CLIENT_CHAT_ADAPTER.validate_json(raw)
        except ValidationError:
            return None
        if not isinstance(parsed, UserMessage):
            return None
        msg = parsed
    if not CONV_ID.match(msg.conversation_id):
        return None
    excerpt = crisis.worded_excerpt(msg.text)
    return None if excerpt is None else msg.model_copy(update={"text": excerpt})


@router.websocket("/ws/chat")
async def ws_chat(ws: WebSocket) -> None:
    sessions = getattr(ws.app.state, "sessions", None)
    if not ws_allowed(ws, sessions):
        await ws.close(code=WS_POLICY)
        return
    await ws.accept()
    assistant = ws.app.state.services.assistant
    locks = _conv_locks(ws.app)
    # this socket's messages run one after another, in the order sent; a turn's events are never mixed
    # with another turn's. A cancel is still read at once (the receive loop below never waits for a turn).
    inbox: asyncio.Queue[UserMessage] = asyncio.Queue(maxsize=64)

    async def send(ev: Any) -> None:
        await ws.send_json(ev.model_dump(mode="json"))

    seen: set[str] = set()  # conversations this socket ran a turn for

    async def late_card(cid: str, source: str, ev: Any) -> bool:
        """The crisis second look answered after a turn of this socket had ended."""
        if source != "text" or cid not in seen:
            return False
        try:
            await send(ev)
        except Exception:  # noqa: BLE001 - the socket is gone: the card waits for the conversation's next turn
            return False
        return True

    from personal_assistant.agent import crisis_late
    from personal_assistant.agent.crisis import crisis_worded

    unlisten = crisis_late.listen(assistant, late_card)

    async def turn(msg: UserMessage, parked: asyncio.Event, *, urgent: bool = False) -> None:
        seen.add(msg.conversation_id)
        # a crisis excerpt is answered at once: no queue, no conversation lock
        release = _no_release if urgent else await locks.acquire(msg.conversation_id)
        try:
            async for ev in assistant.run_turn(msg.conversation_id, msg.text, source="text"):
                await send(ev)
                if getattr(ev, "type", None) == "thinking" and getattr(ev, "phase", None) == "slow":
                    release()  # a slow call waits without any lock (agent/slow.py): the next message may run
                    parked.set()
        except WebSocketDisconnect:
            return
        except Exception as e:  # noqa: BLE001
            log.warning("chat turn failed: %s", type(e).__name__)  # the class only: no user text in the log
            with contextlib.suppress(Exception):
                await send(failure_event(e))
        finally:
            release()

    background: set[asyncio.Task[None]] = set()
    in_flight = _turns(ws.app)
    # its own queue, so a crisis message that waits for a slot never keeps the receive loop from reading a cancel
    urgent_inbox: asyncio.Queue[UserMessage] = asyncio.Queue(maxsize=MAX_URGENT_WAITING)

    async def urgent_worker() -> None:
        while True:
            msg = await urgent_inbox.get()
            # a task of its own: a cancelled turn must not end this worker
            t = asyncio.create_task(turn(msg, asyncio.Event(), urgent=True))
            background.add(t)
            t.add_done_callback(background.discard)
            await asyncio.wait({t})

    async def turned_away(text: str) -> bool:
        """At the turn limit. Crisis wording and a stop request ("never mind", which frees a slow turn) still run."""
        from personal_assistant.agent import crisis, slow
        from personal_assistant.agent.routing import danger

        if len(in_flight) < MAX_TURNS or slow.is_stop(text):
            return False
        # the turn gives the gentle card on this too (agent/loop.py)
        if danger.looks_like_crisis(text.strip()):
            return False
        return await asyncio.to_thread(crisis.long_excerpt, text) is None

    async def worker() -> None:
        while True:
            msg = await inbox.get()
            if await turned_away(msg.text):
                with contextlib.suppress(Exception):
                    await send(ErrorEvent(code="busy", message=BUSY_TURNS_TEXT, retryable=True))
                continue
            parked = asyncio.Event()
            task = asyncio.create_task(turn(msg, parked))
            background.add(task)
            task.add_done_callback(background.discard)
            in_flight.add(task)
            task.add_done_callback(in_flight.discard)
            waiter = asyncio.create_task(parked.wait())
            try:
                await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                waiter.cancel()

    runners = [asyncio.create_task(w()) for w in (worker, *[urgent_worker] * MAX_URGENT)]

    try:
        while True:
            raw = await ws.receive_text()
            if len(raw.encode()) > MAX_BYTES:  # say why before the close, so the page can show it
                # the crisis check comes before the length error (in a worker thread: it is a bounded scan)
                crisis_msg = await asyncio.to_thread(_crisis_message, raw)
                if crisis_msg is not None:
                    await urgent_inbox.put(crisis_msg)  # waits only when full: none is lost
                    continue
                with contextlib.suppress(Exception):
                    await send(ErrorEvent(code="too_long", message=_too_big_text(raw)))
                await ws.close(code=WS_TOO_BIG)
                return
            try:
                msg = CLIENT_CHAT_ADAPTER.validate_json(raw)
            except ValidationError:
                await send(ErrorEvent(code="bad_message", message="Unrecognised message."))
                continue
            if isinstance(msg, CancelMessage):
                await assistant.cancel(msg.turn_id)
            elif isinstance(msg, UserMessage):
                if len(msg.text) > MAX_TEXT:
                    # never a length error for crisis wording
                    crisis_msg = await asyncio.to_thread(_crisis_message, raw, msg)
                    if crisis_msg is None:
                        await send(ErrorEvent(code="too_long", message=TOO_LONG_TEXT))
                        continue
                    await urgent_inbox.put(crisis_msg)
                    continue
                if not CONV_ID.match(msg.conversation_id) or not msg.text.strip():
                    await send(ErrorEvent(code="bad_message", message="Bad conversation id or text."))
                    continue
                if await asyncio.to_thread(crisis_worded, msg.text.strip()):
                    # crisis wording never waits behind a running answer, nor is it refused by a full inbox
                    await urgent_inbox.put(msg)
                    continue
                try:
                    inbox.put_nowait(msg)
                except asyncio.QueueFull:
                    await send(
                        ErrorEvent(
                            code="busy",
                            message=BUSY_TURNS_TEXT,
                            retryable=True,
                        )
                    )
    except WebSocketDisconnect:
        pass
    finally:
        unlisten()
        for r in runners:
            r.cancel()
        for t in list(background):
            t.cancel()
