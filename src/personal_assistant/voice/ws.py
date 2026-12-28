"""/ws/voice WebSocket endpoint. app.py (A) mounts `router`.

Protocol. Client to server, JSON: hello{mode,conversation_id,sample_rate=16000[,output_ok,played_acks]}, played{utterance_id}, ptt_down, ptt_up,
barge_in, stop, speech_end (hands-free, the client's gate has sent the whole utterance and its silence),
stop_check{seq, samples} (the next `samples` samples are a clip of somebody talking over the assistant; the answer is
stop_checked{seq, stop}).
Client to server, binary: PCM16 mono 16 kHz in ~20 ms frames (at most 4096 bytes, at most 60 per
second).
Client to server, JSON (playback acks, browser): played{utterance_id} when the playback worklet has finished an
utterance; output_ok{ok} when the output AudioContext is running (false when suspended, for example a background tab).
Server to client, JSON: stop_heard (a spoken stop: drop all queued audio), ready, vad, transcript, every ChatEvent, tts_begin, tts_end, tts_cancel,
error, approval{state, reason} (ADDITIVE, builder P: the answer to an `approve` message from the hotkey),
announce_begin{announcement_id, kind} (ADDITIVE, builder N: a proactive announcement follows as a normal
utterance: tts_begin, PCM frames, tts_end).
Server to client, binary: u32 LE utterance_id, u32 LE seq, then PCM16 mono at 24 kHz.

Before accepting, the Origin must be a loopback origin on port 8780 and the session cookie must
validate.
Session validation is `app.state.validate_session(cookie_value) -> bool` (A, security/auth.py); with
none set the
socket is refused, except in `--fake` mode (no auth exists there).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import struct
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from personal_assistant import ports, voice_switch
from personal_assistant.agent.voice_approval import attach as attach_approval
from personal_assistant.announce.deliver import attach_voice_client
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import AudioFormat
from personal_assistant.voice.audio import float_to_pcm16, pcm16_to_float
from personal_assistant.voice.runtime import runtime_for

log = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_ORIGINS = ports.ASSISTANT_ORIGINS
COOKIE = "pa_session"
MAX_FRAME_BYTES = 4096
MAX_FRAMES_PER_S = 60
MAX_JSON_BYTES = 4096
HELLO_TIMEOUT_S = 10.0
CHUNK_BYTES = 4800  # 50 ms of 24 kHz PCM16
_CONV_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")

WS_POLICY = 1008
WS_TOO_BIG = 1009
WS_BAD_DATA = 1007


class FrameLimiter:
    """At most `rate` binary frames per rolling second."""

    def __init__(self, rate: int = MAX_FRAMES_PER_S, clock: Callable[[], float] = time.monotonic) -> None:
        self.rate, self._clock = rate, clock
        self._stamps: list[float] = []

    def allow(self) -> bool:
        now = self._clock()
        self._stamps = [t for t in self._stamps if now - t < 1.0]
        if len(self._stamps) >= self.rate:
            return False
        self._stamps.append(now)
        return True


class WSSource:
    """AudioSource fed by the receive loop; bounded, the oldest frame is dropped when the session lags."""

    def __init__(self, maxsize: int = 400) -> None:
        self._q: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize)

    def push(self, frame: np.ndarray) -> None:
        if self._q.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._q.get_nowait()
        self._q.put_nowait(frame)

    def end_of_speech(self) -> None:
        """The client's gate heard the end of the speech: an empty chunk, in order behind the audio before it."""
        self.push(np.zeros(0, dtype=np.float32))

    def close(self) -> None:
        if self._q.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._q.get_nowait()
        self._q.put_nowait(None)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        while True:
            f = await self._q.get()
            if f is None:
                return
            yield f


class WSSink:
    """AudioSink over the socket: 8-byte header + PCM16; frames of cancelled utterances are dropped."""

    def __init__(self, ws: WebSocket) -> None:
        self._ws = ws
        self.probe: Callable[[], None] | None = (
            None  # latency probe (PA_VOICE_TRACE), called after the first frame
        )
        self._cancelled: set[int] = set()
        self._seq: dict[int, int] = {}

    async def play(self, utterance_id: int, pcm: np.ndarray, fmt: AudioFormat) -> None:
        data = float_to_pcm16(pcm)
        for i in range(0, len(data), CHUNK_BYTES):
            if utterance_id in self._cancelled:
                return
            seq = self._seq.get(utterance_id, 0)
            self._seq[utterance_id] = seq + 1
            await self._ws.send_bytes(struct.pack("<II", utterance_id, seq) + data[i : i + CHUNK_BYTES])
            if self.probe is not None and seq == 0:
                self.probe()
            await asyncio.sleep(0)

    async def cancel(self, utterance_id: int) -> None:
        self._cancelled.add(utterance_id)
        self._seq.pop(utterance_id, None)


STOP_CLIP_MAX = 32000  # samples (2 s)


class _StopClip:
    """The native client heard somebody talk over the assistant: the next binary messages are that short clip, looked at for
    the stop phrase only (`session.check_stop`), never a request. Answer: stop_checked{seq, stop}."""

    def __init__(self, session: Any, emit: Callable[[Any], Any]) -> None:
        self._session, self._emit = session, emit
        self._seq, self._need = 0, 0
        self._parts: list[np.ndarray] = []
        self._task: asyncio.Task[None] | None = None

    def expect(self, cmd: dict[str, Any]) -> bool:
        seq, n = cmd.get("seq"), cmd.get("samples")
        if type(seq) is not int or type(n) is not int or not 0 < n <= STOP_CLIP_MAX or not 0 <= seq < 2**32:
            return False
        self._seq, self._need, self._parts = seq, n, []
        return True

    def take(self, data: bytes) -> bool:
        if self._need <= 0:
            return False
        x = pcm16_to_float(data)
        self._parts.append(x)
        self._need -= x.shape[0]
        if self._need <= 0:
            audio, self._parts = np.concatenate(self._parts), []
            # one at a time: a newer clip holds what an unread older one held, and more
            if self._task is not None and not self._task.done():
                self._task.cancel()
            self._task = asyncio.create_task(self._look(self._seq, audio))
        return True

    async def _look(self, seq: int, audio: np.ndarray) -> None:
        stop = False
        with contextlib.suppress(
            Exception
        ):  # a recogniser error: not a stop, and the client may turn the voice up again
            stop = bool(await self._session.check_stop(audio))
        with contextlib.suppress(Exception):
            await self._emit({"type": "stop_checked", "seq": seq, "stop": stop})

    def close(self) -> None:
        if self._task is not None:
            self._task.cancel()


PAUSED_TEXT = "Jarvis is paused, so the microphone is off. Press Resume Jarvis first."
PAUSE_POLL_S = 0.5
# The switch is let go when the session has ended, or after this long: Freefall ends a holder by force after 10 s, and a
# recognition that is still running cannot be cancelled. The tab's audio is cut off before either.
RELEASE_LATEST_S = 5.0


async def _saved_pause() -> bool:
    from personal_assistant.voice.native.cli import native_settings

    if voice_switch.wanted() != "jarvis":  # Freefall is on
        return True
    return (await asyncio.to_thread(native_settings)).get("enabled") is False


async def _take(hold: voice_switch.Hold) -> bool:
    """This tab's share of the switch: Freefall cannot start before the tab's microphone is closed."""
    for _ in range(5):  # another process may be looking at the lock at this very moment
        if hold.take():
            return True
        await asyncio.sleep(0.02)
    return False


async def _paused_error(emit: Callable[[Any], Any]) -> None:
    with contextlib.suppress(Exception):
        await emit({"type": "error", "code": "voice_paused", "message": PAUSED_TEXT, "retryable": False})


async def _close_when_paused(ws: WebSocket, emit: Callable[[Any], Any]) -> None:
    """A browser tab keeps its microphone open as long as this socket lives, so pausing Jarvis (from any place) ends
    it: the page then closes its stream. The native daemon stays connected: it closes its own microphone."""
    while not await _saved_pause():
        await asyncio.sleep(PAUSE_POLL_S)
    await _paused_error(emit)
    await _close(ws, WS_POLICY)


async def _pause_from_voice() -> None:
    from personal_assistant.appshell import voicemode

    await asyncio.to_thread(voicemode.set_paused, True)


def origin_ok(ws: WebSocket) -> bool:
    return ws.headers.get("origin") in ALLOWED_ORIGINS


def session_ok(ws: WebSocket) -> bool:
    validate = getattr(ws.app.state, "validate_session", None)
    if validate is None:
        return bool(getattr(ws.app.state, "fake", False))
    try:
        return bool(validate(ws.cookies.get(COOKIE)))
    except Exception:
        return False


def _dump(obj: Any) -> str:
    return json.dumps(obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj)


async def _voice_settings(ws: WebSocket) -> VoiceSettings:
    try:
        voice: VoiceSettings = (await ws.app.state.services.settings.get()).voice
        return voice
    except Exception:
        return VoiceSettings()


@router.websocket("/ws/voice")
async def ws_voice(ws: WebSocket) -> None:
    if not origin_ok(ws) or not session_ok(ws):
        await ws.close(code=WS_POLICY)  # refused before accept
        return
    await ws.accept()
    try:
        hello = await asyncio.wait_for(_read_json(ws), HELLO_TIMEOUT_S)
    except (TimeoutError, WebSocketDisconnect):
        await _close(ws, WS_POLICY)
        return
    except ValueError:
        await _close(ws, WS_BAD_DATA)
        return
    conv = hello.get("conversation_id")
    if hello.get("type") != "hello" or not isinstance(conv, str) or not _CONV_ID.match(conv):
        await _close(ws, WS_POLICY)
        return
    if hello.get("sample_rate", 16000) != 16000:
        await _close(ws, WS_POLICY)
        return
    mode = hello.get("mode", "ptt")
    if mode not in ("ptt", "handsfree"):
        await _close(ws, WS_POLICY)
        return

    send_lock = asyncio.Lock()

    async def emit(obj: Any) -> None:
        async with send_lock:
            await ws.send_text(_dump(obj))

    native = _caps(hello.get("capabilities")).get("native") is True
    hold = voice_switch.Hold("jarvis")
    if not native and (await _saved_pause() or not await _take(hold)):
        await _paused_error(emit)
        await _close(ws, WS_POLICY)
        return
    try:
        await _serve(ws, emit, hold, hello, conv, mode, native)
    finally:
        hold.release()  # also when the client left, or the server stopped, while the engines were still loading


async def _serve(
    ws: WebSocket,
    emit: Callable[[Any], Any],
    hold: voice_switch.Hold,
    hello: dict[str, Any],
    conv: str,
    mode: str,
    native: bool,
) -> None:
    """One accepted connection: make its session, run it, and take everything down again however it ends."""
    settings = await _voice_settings(ws)
    settings = settings.model_copy(update={"mode": mode})
    try:
        session = await runtime_for(ws.app.state).make_session(
            ws.app.state.services.assistant, settings, emit
        )
    except Exception as e:
        hold.release()
        await emit(
            {
                "type": "error",
                "code": "voice_unavailable",
                "message": f"Voice is unavailable: {str(e)[:200]}",
                "retryable": False,
            }
        )
        await _close(ws, 1011)
        return
    source, sink = WSSource(), WSSink(ws)
    from personal_assistant.voice.session import trace

    sink.probe = lambda: trace(session, "ws_first_bytes")
    events = getattr(
        ws.app.state, "voice_events", None
    )  # optional consumer: played(conv, utt), output_ok(conv, ok)
    if events is not None:
        session.on_played = lambda utt: events.played(conv, utt)
        session.on_output_ok = lambda ok: events.output_ok(conv, ok)
    detach_announcer: Callable[[], None] | None = None
    detach_approval: Callable[[], None] | None = None
    pause_watch: asyncio.Task[None] | None = None
    run: asyncio.Task[None] | None = None
    limiter = FrameLimiter()
    clip = _StopClip(session, emit)  # before the try: its close() runs however early the client goes
    # everything that needs undoing starts inside the try: the client may be gone before `ready` is sent
    try:
        # builder N: proactive speech
        detach_announcer = attach_voice_client(ws.app.state, session, sink, emit, hello)
        # builder P: spoken approvals need a native half-duplex client
        session.client_caps = _caps(hello.get("capabilities"))
        detach_approval = attach_approval(ws.app.state, session)  # builder P: spoken approvals
        session.pause_hook = _pause_from_voice  # "pause Jarvis", said aloud
        if not native:
            pause_watch = asyncio.create_task(_close_when_paused(ws, emit))
        run = asyncio.create_task(session.run(source, sink, conv))
        await emit(
            {"type": "ready", "mode": mode, "output_sample_rate": session.tts.output_format.sample_rate}
        )
        # Jarvis turned off, or the session itself died: the connection ends here, also when the tab hangs and never
        # answers the close
        enders: set[asyncio.Future[Any]] = {run} if pause_watch is None else {run, pause_watch}
        while True:
            recv = asyncio.ensure_future(ws.receive())
            try:
                await asyncio.wait({recv, *enders}, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                recv.cancel()
                raise
            if any(t.done() for t in enders):
                recv.cancel()
                await asyncio.wait([recv])
                if not recv.cancelled():
                    recv.exception()  # retrieved: it may have finished in the same moment
                if pause_watch is None or not pause_watch.done():
                    await _session_died(ws, emit, run)
                break
            msg = recv.result()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                data: bytes = msg["bytes"]
                if len(data) > MAX_FRAME_BYTES or len(data) % 2:
                    await _close(ws, WS_TOO_BIG)
                    break
                if not limiter.allow():
                    await _close(ws, WS_POLICY)
                    break
                # an empty chunk is the end-of-speech mark (WSSource): never made by a binary message
                if data and not clip.take(data):
                    source.push(pcm16_to_float(data))
            elif msg.get("text") is not None:
                if len(msg["text"]) > MAX_JSON_BYTES:
                    await _close(ws, WS_TOO_BIG)
                    break
                try:
                    cmd = json.loads(msg["text"])
                except ValueError:
                    await _close(ws, WS_BAD_DATA)
                    break
                if isinstance(cmd, dict) and cmd.get("type") == "speech_end":
                    source.end_of_speech()
                    continue
                if isinstance(cmd, dict) and cmd.get("type") == "stop_check":
                    if not clip.expect(cmd):
                        await _close(ws, WS_POLICY)
                        break
                    continue
                if not isinstance(cmd, dict) or not await _command(session, cmd, ws.app.state, emit):
                    await _close(ws, WS_POLICY)
                    break
    except WebSocketDisconnect:
        pass
    finally:
        if pause_watch is not None:
            pause_watch.cancel()
        latest = asyncio.get_running_loop().call_later(RELEASE_LATEST_S, hold.release)
        try:
            if detach_announcer is not None:
                detach_announcer()
            if detach_approval is not None:
                detach_approval()
            source.close()
            clip.close()
            await session.stop()
            if run is not None:
                run.cancel()
                # asyncio.wait, not gather: when this handler is itself cancelled while it waits (server shutdown, the test
                # client leaving), gather re-raises the CHILD's CancelledError, which the cancel scope around the handler does
                # not recognise as its own, so the connection ended as "cancelled" instead of closing cleanly. The session now
                # takes a few more loop turns to wind down (follow-up ticker, slow turns), which made that window wide.
                await asyncio.wait([run])
                if not run.cancelled():
                    run.exception()  # retrieved, so a failed run is not reported as "never retrieved"
        finally:
            latest.cancel()
            hold.release()


async def _session_died(ws: WebSocket, emit: Callable[[Any], Any], run: asyncio.Task[None]) -> None:
    """The session task ended while the client is still connected: nobody reads the audio any more. Say so and close, so
    the client shows an error and can connect again, instead of talking to nothing."""
    exc = None if run.cancelled() else run.exception()
    log.warning("voice session ended early: %s", type(exc).__name__, exc_info=exc)
    with contextlib.suppress(Exception):
        await emit(
            {
                "type": "error",
                "code": "voice_error",
                "message": "The voice session stopped. Please connect again.",
                "retryable": True,
            }
        )
    await _close(ws, 1011)


async def _command(session: Any, cmd: dict[str, Any], app_state: Any = None, emit: Any = None) -> bool:
    t = cmd.get("type")
    if t == "ptt_down":
        await session.ptt_down()
    elif t == "ptt_up":
        await session.ptt_up()
    elif t == "barge_in":
        await session.barge_in()
    elif t == "stop":
        stop = getattr(session, "stop_button", None)
        await (stop() if stop is not None else session.cancel_current())
    elif t == "wake_heard":  # the daemon's acoustic wake engine fired; the segment follows
        cb = getattr(session, "acoustic_wake", None)
        if cb is not None:
            cb()
    elif t == "approve":
        # the hotkey (`pa approve`): approves only the action being challenged right now, inside its window
        await _approve(app_state, cmd, emit)
    elif t == "played":  # the client finished playing utterance_id (announcer hook + generic callback)
        uid = cmd.get("utterance_id")
        if not isinstance(uid, int) or isinstance(uid, bool) or not 0 <= uid < 2**32:
            return False
        cb = getattr(session, "announce_played", None)
        if cb is not None:
            cb(uid)
        session.mark_played(uid)
    elif t == "output_ok":
        if not isinstance(cmd.get("ok"), bool):
            return False
        session.set_output_ok(cmd["ok"])
    elif t == "hello":
        # The daemon repeats its hello when only a capability changed (headphones, speaker state): that must not throw away
        # the words being spoken or the held button. When the microphone was given up (paused, or another app is
        # dictating) what was captured is dropped, as before.
        given_up = _caps(cmd.get("capabilities")).get("dictating") is True
        if cmd.get("mode") in ("ptt", "handsfree") and (given_up or cmd["mode"] != session.mode):
            session.set_mode(cmd["mode"])
        if (
            "capabilities" in cmd
        ):  # headphones plugged in or out, output suspended: the daemon says so mid-session
            session.client_caps = _caps(cmd.get("capabilities"))
        upd = getattr(
            session, "announce_hello", None
        )  # additive: output_ok, played_acks may change mid-session
        if upd is not None:
            upd(cmd)
    else:
        return False
    return True


_CAP_KEYS = ("native", "half_duplex", "headphones", "output_ok", "dictating")  # dictating:


def _caps(raw: Any) -> dict[str, bool]:
    """hello.capabilities from the client: only known keys, only real booleans. Absent means none are claimed."""
    if not isinstance(raw, dict):
        return {}
    return {k: raw[k] for k in _CAP_KEYS if isinstance(raw.get(k), bool)}


async def _approve(app_state: Any, cmd: dict[str, Any], emit: Any) -> None:
    from personal_assistant.agent.voice_approval import PhysicalRefused

    mgr = getattr(app_state, "voice_approvals", None)
    state, reason = "refused", "not_available"
    if mgr is not None:
        try:
            if cmd.get("reject") is True:
                await mgr.reject_active()
                state, reason = "rejected", ""
            else:
                await mgr.approve_active("hotkey")
                state, reason = "approved", ""
        except PhysicalRefused as exc:
            reason = exc.reason
        except Exception as exc:
            reason = type(exc).__name__
    if emit is not None:
        with contextlib.suppress(Exception):
            await emit({"type": "approval", "state": state, "reason": reason})


async def _read_json(ws: WebSocket) -> dict[str, Any]:
    text = await ws.receive_text()
    if len(text) > MAX_JSON_BYTES:
        raise ValueError("too large")
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


async def _close(ws: WebSocket, code: int) -> None:
    with contextlib.suppress(Exception):
        await ws.close(code=code)
