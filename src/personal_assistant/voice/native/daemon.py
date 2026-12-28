"""VoiceDaemon: the `pa voice` process. Mic -> LocalGate -> /ws/voice; server audio -> NativeSink."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import struct
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from personal_assistant import voice_switch
from personal_assistant.voice.native import earcons
from personal_assistant.voice.native.control import ControlSocket
from personal_assistant.voice.native.devices import list_devices, pactl_events, pick_device
from personal_assistant.voice.native.frames import to_pcm16
from personal_assistant.voice.native.gate import LocalGate
from personal_assistant.voice.native.sink import NativeSink
from personal_assistant.voice.native.spoken_errors import LOCAL_UTT, ErrorAnnouncer, mic_error_kind
from personal_assistant.voice.native.state import CueSettings, PhaseTracker
from personal_assistant.voice.native.status_file import HEARTBEAT_S, write_status
from personal_assistant.voice.native.stopword import StopSpotter
from personal_assistant.voice.native.wake import (
    MAX_SEGMENT_S,
    MIN_SEGMENT_S,
    NOISY_MESSAGE,
    TRANSCRIBE_CEILING_PER_MIN,
    AcousticWakeGate,
    WakeBudget,
)

log = logging.getLogger("pa.voice")

Mode = Literal["ptt", "handsfree"]
HOLD_AFTER_TTS_S = 0.4
PTT_IDLE_TIMEOUT_S = 8.0  # PTT with no speech for this long stops itself
PTT_MIN_SPEECH_S = 0.25  # less voice than this in one go is a knock or a click, not the question
# Quiet windows (32 ms) after the gate's own 0.7 s before a toggled press ends. Two of 14 questions recorded through a real
# room had a pause of 0.74 s inside the sentence.
PTT_MORE_QUIET = 8
DEVICE_NOTIFY_AFTER_S = 10.0
RESTORE_MODE_TIMEOUT_S = 45.0  # after push to talk: hands-free again even when no turn_done ever comes
RESTORE_NO_SPEECH_S = 5.0  # the same when nothing was said: usually no turn runs at all
TTS_STALL_S = 10.0  # after a server error in mid-speech: no audio for this long means no tts_end will come
APPROVAL_REPLY_TIMEOUT_S = 5.0
LINK_NOTIFY_AFTER_S = (
    30.0  # a web restart takes a few seconds and is silent; a longer outage is announced once
)
SWITCH_POLL_S = 0.2
TOLD_WAIT_S = 0.5  # how long a pause or resume waits for the server before it answers
HEAT_PAUSE_LINE = "The computer is hot; wake listening paused until it cools. Push to talk still works."
HEAT_RESUME_LINE = "Cooled down; wake listening resumed."
HEAT_BLIND_POLLS = 3  # this many looks in a row without a reading: said once
HEAT_BLIND_LINE = (
    "I can't read the computer's temperature any more, so hands-free won't pause when it gets hot."
)
HEAT_BLIND_PAUSED = (
    "Hands-free is paused for heat and I can't read the temperature any more, so it stays paused. "
    "Push to talk still works. Restart the voice service to start listening again."
)
HEAT_NOTICE_S = 600.0  # a spoken heat notice (pause or resume) at most once per 10 minutes: hovering at the limit never nags
AUDIO_REFRESH_MIN_S = 5.0  # PortAudio re-init (picks up a replugged device) at most this often
SINK_RETRY_S = 5.0
# after the assistant spoke, the acoustic wake gate is bypassed (approval answers, follow-ups)
FOLLOWUP_S = 25.0
THINKING_TIMEOUT_S = 60.0
BARGE_WINDOWS = 8  # 8 x 32 ms = 256 ms of the user's voice over the playback (headphones only)
HANDSFREE_SEGMENT_S = 8.0  # a wake segment is never longer
DUCK = 0.2  # Jarvis's volume while the user seems to say something over it
STOP_CHECK_WAIT_S = 2.5  # no answer from the recogniser by then: the volume goes up again
STOP_FRAME = 2048  # samples in one binary message of a clip (the server allows 4096 bytes)
MODEL_DOWN_CODES = frozenset({"unreachable", "server_error", "bad_response", "unsupported", "timeout"})


class DeviceMissing(RuntimeError):
    """The microphone the user chose (by name) is not present right now."""


_REFUSAL_TEXT = {
    "nothing_pending": "no open challenge",
    "not_pending": "no open challenge",
    "locked": "refused: locked",
    "meeting": "refused: meeting",
    "not_available": "unavailable",
}


def approval_reply(ev: dict[str, Any]) -> dict[str, Any]:
    """Map the server's {type: approval, state, reason} to the control-socket answer. `state` stays in the reply
    so `pa approve` knows the server answered and does not retry over HTTP."""
    state, reason = str(ev.get("state", "")), str(ev.get("reason", ""))
    if state in ("approved", "rejected"):
        return {"ok": True, "state": state, "status": state}
    text = _REFUSAL_TEXT.get(reason) or (f"refused: {reason}" if reason else "unavailable")
    return {"ok": False, "state": state or "refused", "reason": reason, "error": text}


class VoiceDaemon:
    def __init__(
        self,
        *,
        mode: Mode,
        gate: LocalGate,
        sink: NativeSink,
        source_factory: Callable[[int | str | None], Any],
        ws_factory: Callable[..., Any],
        notifier: Any,
        sd: Any = None,
        input_name: str | None = None,
        output_name: str | None = None,
        headphones: str = "auto",  # auto | yes | no
        detect_headphones: Callable[[], bool | None] = lambda: None,
        speak: Callable[[str], Any] | None = None,
        control_path: Path | None = None,
        budget: WakeBudget | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Any] = asyncio.sleep,
        hotplug_events: Callable[[], AsyncIterator[str]] | None = None,
        arbiter: Any = None,  # coexistence: voice/native/arbiter.Arbiter (None = off)
        heat: Any = None,  # coexistence: coexist/heat.HeatGuard (None = off)
        coexist_poll_s: float = 3.0,
        acoustic: AcousticWakeGate | None = None,  # optional openWakeWord gate (user-supplied model)
        ceiling: WakeBudget | None = None,  # CPU cap on segments sent for transcription
        barge_in: bool = False,  # headphones only: talking over the assistant interrupts it
        cues: PhaseTracker | None = None,
        errors: ErrorAnnouncer | None = None,
        reload: Callable[[], dict[str, Any]] | None = None,  # re-read settings (pa voice set ...)
        status_path: Path | None = None,  # console status file (status_file.py); None: not written
        wall: Callable[[], float] = time.time,
        load_wake: Callable[[dict[str, Any]], AcousticWakeGate | None]
        | None = None,  # hands-free turned on live
        spotter: StopSpotter | None = None,  # hears "stop" while the assistant talks, on open speakers too
    ) -> None:
        self.mode: Mode = mode
        self._server_mode: Mode = mode
        self.gate, self.sink = gate, sink
        self._source_factory = source_factory
        self._sd = sd
        self.notifier = notifier
        self.input_name, self.output_name = input_name, output_name
        self._hp_setting = headphones
        self._detect = detect_headphones
        self._hp_detected: bool | None = None
        self._speak = speak
        self.budget = budget or WakeBudget(clock=clock)
        self._clock, self._sleep = clock, sleep
        self.ws = ws_factory(
            hello=self._hello, on_event=self._on_event, on_audio=self._on_audio, on_state=self._on_link
        )
        self.control = ControlSocket(self._control, control_path)
        self._muted = False
        self._unmuted = asyncio.Event()  # cleared while paused: the mic supervisor waits on it
        self._unmuted.set()
        self._telling: set[asyncio.Task[None]] = set()  # keeps a slow "told the server" send alive
        self._switch = voice_switch.Hold(
            "jarvis"
        )  # held while the microphone is open: never together with Freefall
        self._source: Any = None
        self.ptt_active = False
        self._ptt_started = 0.0  # when the press began, or when the newest speech in it was heard
        self._ptt_heard = False
        self._ptt_held = False  # "down": only letting go ends it. "toggle": the silence after the question
        self._ptt_quiet = -1  # quiet windows since the question seemed over; -1: it has not
        self._ptt_long = False  # this press already holds a segment the gate cut at its limit
        self._tts_active = False
        self._ended: set[int] = set()
        self._approval_wait: asyncio.Future[dict[str, Any]] | None = None
        self._caps_sent: dict[str, bool] | None = None
        self._events: Callable[[], AsyncIterator[str]] = hotplug_events or pactl_events
        self._was_blocked = False
        self._source_ok = False
        self.last_error: str | None = None
        self._link_error: str | None = (
            None  # the last_error that came from the link, so a reconnect can clear it
        )
        self._restore_at: float | None = None
        self._tts_error_at: float | None = None  # a server error came while an utterance was open
        self._stalled_utt: int | None = None  # the utterance given up on; its audio may still turn up
        self._sink_notified = False  # one notification per speaker outage, not one per retry
        self._stop = asyncio.Event()
        self._tasks: list[asyncio.Task[Any]] = []
        self.sent_frames = 0
        self.arbiter, self.heat, self._coexist_poll_s = arbiter, heat, coexist_poll_s
        self._yielded: list[str] = []
        self._heat_paused = False
        self._heat_said_at = float("-inf")
        self._heat_blind = 0  # looks in a row at a temperature that could not be read
        self._heat_known = False  # it was readable at least once
        self._last_refresh = float("-inf")
        self.acoustic = acoustic
        self._reload, self._load_wake = reload, load_wake
        self._status_path, self._wall = status_path, wall
        self._published: tuple[Any, ...] | None = None
        self._published_at = -1e9
        self._phase_since = wall()
        self.ceiling = ceiling or WakeBudget(limit=TRANSCRIBE_CEILING_PER_MIN, clock=clock)
        self.barge_in = barge_in
        self._seg_buf: list[np.ndarray] = []
        self._armed = False
        self._barged = False
        self._current_utt: int | None = None
        self._thinking_until = 0.0
        self.spotter = spotter
        if spotter is not None:
            self.sink.buffer.on_read = spotter.aec.ref.note
        self._stop_seq = 0  # the last clip sent to the recogniser
        self._stop_answered = 0
        self._stop_sent_at = 0.0
        self._someone_talks = False
        self._mic_drops = 0
        self.stops_heard = 0
        self.cues = cues or PhaseTracker(self.sink.effect, CueSettings(), clock=clock)
        # the server's conversation state; earcons for follow-up open, listening ends, approval needed
        self.conversation_state = "idle"
        self._followup_until = 0.0
        self.conversation_earcons = True
        self.errors = errors or ErrorAnnouncer(
            notifier=notifier,
            play_speech=self._play_local,
            play_effect=self.sink.effect,
            clock=clock,
            quiet=self.cues.quiet,
            can_sound=self._can_sound,
        )

    # ------------------------------------------------------------------ pause
    @property
    def muted(self) -> bool:
        return self._muted

    @muted.setter
    def muted(self, on: bool) -> None:
        """Paused: the microphone stream is CLOSED (another program may have it), what is being said stops and nothing
        new is played. Resumed: the mic supervisor opens a fresh stream."""
        self._muted = on
        if not on:
            self._unmuted.set()
            return
        self._unmuted.clear()
        self.ptt_active = False
        self._tts_active = False
        self._thinking_until = self._followup_until = 0.0
        self.sink.buffer.clear()
        src, self._source = self._source, None
        if src is not None:
            with contextlib.suppress(Exception):
                src.close()
        self._switch.release()

    @staticmethod
    def _freefall_on() -> bool:
        try:
            return voice_switch.wanted() != "jarvis"
        except OSError:
            return True  # the switch cannot be read: stay off

    async def _switch_watch(self) -> None:
        """Freefall was turned on: go off at once. Jarvis was turned on again: back to the saved state."""
        off: bool | None = False
        while True:
            if (on := self._freefall_on()) != off:
                try:
                    cfg = self._reload() if self._reload is not None and not on else {}
                    await self._set_muted(on or cfg.get("enabled") is False)
                    off = on
                except Exception as e:  # keep watching: without this Freefall could never start
                    self.last_error = f"switch: {type(e).__name__}"
                    off = None  # half done: do it again at the next look, whichever app is on by then
            await asyncio.sleep(SWITCH_POLL_S)

    async def _set_muted(self, on: bool) -> None:
        was, self.muted = self.muted, on
        self.gate.reset()
        if on != was:
            await self._told_paused()

    # ------------------------------------------------------------------ state
    def _hello(self) -> dict[str, Any]:
        self._caps_sent = self.capabilities()
        return {"mode": self._server_mode, "capabilities": self._caps_sent}

    def capabilities(self) -> dict[str, bool]:
        """Declared to the server in every hello: it refuses voice approvals on unsafe audio paths."""
        hp = self.headphones
        return {
            "native": True,
            "half_duplex": not hp,
            "headphones": hp,
            "output_ok": self.sink.ok,
            # paused: the announcer must not pick this client either, a reminder is then a notification
            "dictating": bool(self._yielded) or self.muted,  # another app holds the mic: the announcer waits
        }

    @property
    def headphones(self) -> bool:
        if self._hp_setting == "yes":
            return True
        if self._hp_setting == "no":
            return False
        return bool(self._hp_detected)  # unknown counts as speakers (mic gated while speaking)

    def mic_blocked(self) -> bool:
        """Half-duplex: on speakers the mic is dropped from tts_begin until 400 ms after the last frame played."""
        if self.headphones:
            return False
        return (
            self._tts_active
            or self.sink.buffer.pending() > 0
            or self._clock() - self.sink.buffer.last_audio_t < HOLD_AFTER_TTS_S
        )

    def _wake_paused(self) -> bool:
        return self.budget.paused() or self.ceiling.paused()

    def _can_sound(self) -> bool:
        """A spoken error or tone is possible: the speaker works and no other voice tool is talking."""
        if not self.sink.ok or self.muted:
            return False
        return self.arbiter is None or self.arbiter.other_speech() is False

    def _play_local(self, pcm: np.ndarray) -> None:
        """Daemon-made speech (an error line) through our own sink, as a gated utterance (mic dropped meanwhile)."""
        self.sink.buffer.write(LOCAL_UTT, pcm)

    def _followup(self) -> bool:
        return (
            self._tts_active
            or self._clock() - self.sink.buffer.last_audio_t < FOLLOWUP_S
            or self._clock() < self._followup_until
        )

    def _conv_cue(self, tone: np.ndarray) -> None:
        """A conversation earcon: soft, never in quiet hours, never over another voice tool."""
        if self.conversation_earcons and not self.cues.quiet() and self._can_sound():
            self.sink.effect(tone)

    def _on_conversation(self, ev: dict[str, Any]) -> None:
        state = str(ev.get("state", ""))[:20]
        prev, self.conversation_state = self.conversation_state, state
        if state == "followup":
            try:
                secs = min(max(float(ev.get("followup_s", 0.0)), 0.0), 30.0)
            except (TypeError, ValueError):
                secs = 0.0
            # the window opens when our playback ends: keep the acoustic gate open for the window plus what is queued
            queued = self.sink.buffer.pending() / 24000
            self._followup_until = self._clock() + queued + HOLD_AFTER_TTS_S + secs
            self._conv_cue(earcons.followup_open())
        elif state == "ended":
            self._followup_until = 0.0
            if prev != "ended":
                self._conv_cue(earcons.listen_stop())

    def _thinking(self) -> bool:
        return self._clock() < self._thinking_until

    def phase(self) -> tuple[str, str]:
        """(phase, reason): idle | listening | thinking | speaking | paused-by-budget | muted | error."""
        if not self.ws.connected:
            return "error", "not connected to the assistant"
        if self.muted:
            return "muted", ""
        if not self._source_ok:
            return "error", "microphone unavailable"
        if self._tts_active or self.sink.buffer.pending() > 0:
            return "speaking", ""
        if self._thinking():
            return "thinking", ""
        hands = self.mode == "handsfree" and not self.ptt_active
        if hands and self._wake_paused():
            return "paused-by-budget", "noisy room" if self.budget.paused() else "too many segments"
        if hands and self._heat_paused:
            return "paused-by-budget", "computer is hot"
        if hands and self._yielded:
            return "idle", f"{', '.join(self._yielded)} is using the microphone"
        if self.ptt_active or (self.mode == "handsfree" and not self.mic_blocked()):
            return "listening", "push to talk" if self.ptt_active else ""
        return "idle", ""

    def tick_phase(self) -> str:
        ph, why = self.phase()
        self.cues.update(ph, why)
        return ph

    def status(self) -> dict[str, Any]:
        blocked = self.mic_blocked()
        paused = self.mode == "handsfree" and self._wake_paused()
        yielded = self.mode == "handsfree" and bool(self._yielded)
        hot = self.mode == "handsfree" and self._heat_paused
        listening = (
            self._source_ok
            and self.ws.connected
            and not self.muted
            and not blocked
            and not paused
            and not yielded
            and not hot
            and (self.ptt_active if self.mode == "ptt" or yielded or hot else True)
        )
        if not self.ws.connected:
            state = "disconnected"
        elif self.muted:
            state = "muted"
        elif yielded:
            state = "yielded"
        elif hot:
            state = "heat_paused"
        elif paused:
            state = "wake_paused"
        elif blocked:
            state = "speaking"
        elif listening:
            state = "listening"
        else:
            state = "idle"
        return {
            "ok": True,
            "state": state,
            "listening": listening,
            "mode": self.mode,
            "connected": bool(self.ws.connected),
            "muted": self.muted,
            "ptt_active": self.ptt_active,
            "headphones": self.headphones,
            "headphones_setting": self._hp_setting,
            "input": self.input_name or "default",
            "output": self.output_name or "default",
            "mic_ok": self._source_ok or self.muted,  # released on purpose is not broken
            "mic_open": self._source is not None,
            "mic_dropped": int(getattr(self._source, "dropped", 0)),
            "output_ok": self.sink.ok,
            "wake_paused_s": max(
                0, round(max(self.budget.paused_until, self.ceiling.paused_until) - self._clock())
            )
            if paused
            else 0,
            "last_error": self.last_error,
            "yielded_to": list(self._yielded),
            "heat_paused": self._heat_paused,
            "heat_sensor": self.heat is None or self._heat_blind < HEAT_BLIND_POLLS,
            "cpu_temp_c": None if self.heat is None or self.heat.last_c is None else round(self.heat.last_c),
            "other_speech": None if self.arbiter is None else self.arbiter.other_speech(),
            "phase": self.tick_phase(),
            "phase_reason": self.cues.reason,
            "wake_engine": "acoustic" if self.acoustic is not None else "text",
            "barge_in": bool(self.barge_in and self.headphones),
            "stop_by_voice": self.spotter is not None,
            "stops_heard": self.stops_heard,
            "cues": self.cues.settings.mode,
            "quiet_now": self.cues.quiet(),
            "recent_errors": [k for k, _ in self.errors.log[-3:]],
            "conversation": self.conversation_state,
            "followup_open": self._clock() < self._followup_until,
        }

    def _on_link(self, connected: bool, err: str | None) -> None:
        if connected:
            self.sink.buffer.forget_cancelled()
            if self.last_error is not None and self.last_error == self._link_error:
                self.last_error = None  # the link is back; `pa voice status` no longer shows the old refusal
            self._link_error = None
        else:
            # server gone (maybe restarted mid-speech): no tts_end/tts_cancel will ever come, so do not stay deaf
            self._tts_active = False
            self._tts_error_at = self._stalled_utt = None
            self._ended.clear()
            self.sink.buffer.clear()
            if err:
                self.last_error = self._link_error = err

    @staticmethod
    def show_window() -> None:
        """ "Show me": the Jarvis window on the spoken conversation, where the whole answer is."""
        from personal_assistant.appshell.tray import _open_app

        _open_app("--spoken")

    # ------------------------------------------------------------------ server -> daemon
    def _on_audio(self, data: bytes) -> None:
        if len(data) <= 8 or self.muted:
            return
        utt, _seq = struct.unpack("<II", data[:8])
        if self.sink.play_frame(utt, data[8:]) and utt == self._stalled_utt:
            # given up on too early (slow synthesis): it is speaking after all, so the microphone is blocked again
            self._stalled_utt, self._tts_active, self._tts_error_at = None, True, self._clock()

    async def _on_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t in ("stop_checked", "stop_heard"):
            self._on_stop_answer(ev)
        if t in ("tts_begin", "tts_end", "tts_cancel"):
            self._tts_error_at = self._stalled_utt = None
        if t == "tts_begin":
            self._tts_active = not self.muted
            self._thinking_until = 0.0
            u = ev.get("utterance_id")
            self._current_utt = u if isinstance(u, int) else None
        elif t == "tts_end":
            self._tts_active = False
            u = ev.get("utterance_id")
            if isinstance(u, int):
                self._ended.add(u)  # `played` goes out once the sink has drained it
        elif t == "tts_cancel":
            self._tts_active = False
            u = ev.get("utterance_id")
            if isinstance(u, int):
                self._ended.discard(u)
                self.sink.cancel(u)
        elif t == "conversation":
            self._on_conversation(ev)
        elif t == "local_command" and ev.get("name") == "show":
            try:
                await asyncio.to_thread(self.show_window)
            except Exception as e:  # noqa: BLE001 - no desktop: the answer is still in the window when it is opened
                log.warning("the window could not be opened: %s", type(e).__name__)
        elif t == "approval_required":
            self._conv_cue(earcons.approval_needed())
        elif t == "approval":
            w = self._approval_wait
            if w is not None and not w.done():
                w.set_result(ev)
        elif t == "error":
            code = str(ev.get("code", "error"))[:60]
            self.last_error = code
            self._thinking_until = 0.0
            # speech usually goes on after an error, so the mic is never unblocked at once: see _recover
            if self._tts_active:
                self._tts_error_at = self._clock()
            await self._server_error(code)
        elif t == "transcript" and ev.get("final"):
            self._thinking_until = self._clock() + THINKING_TIMEOUT_S  # a wake turn was accepted: thinking
            if not self.ptt_active and self.mode == "handsfree":
                self._conv_cue(earcons.wake_ack())  # heard and accepted (push-to-talk has its own tones)
        elif t == "turn_done":
            self._thinking_until = 0.0
            if self._restore_at is not None:
                await self._restore_mode()

    async def _recover(self) -> None:
        """Undo states that wait for a server message which may never come (called every 0.25 s)."""
        now = self._clock()
        if (
            self._tts_active
            and self._tts_error_at is not None
            and self.sink.buffer.pending() == 0
            and now - max(self._tts_error_at, self.sink.buffer.last_audio_t) >= TTS_STALL_S
        ):
            log.warning("no speech and no tts_end after a server error: listening again")
            self._tts_active, self._tts_error_at = False, None
            self._stalled_utt = self._current_utt
        if self._restore_at is not None and now >= self._restore_at and not self.mic_blocked():
            await self._restore_mode()

    async def _server_error(self, code: str) -> None:
        if code == "wake_paused":
            # the server's wake-candidate budget tripped (it counts only segments that start like the phrase)
            if self.mode == "handsfree" and not self.budget.paused():
                self.budget.trip()
                await self._pause_wake()
        elif code == "tts_failed":
            self.errors.report("tts_failed")
        elif code in MODEL_DOWN_CODES:
            self.errors.report("model_down", sound=False)  # the server already says its own line aloud

    # ------------------------------------------------------------------ mic path
    async def on_window(self, w: np.ndarray) -> None:
        await self._spot_stop(w)
        r1, r2 = self.budget.resumed(), self.ceiling.resumed()
        if r1 or r2:
            await self._resume_wake()
        if self.muted or (self.mode == "handsfree" and self._wake_paused() and not self.ptt_active):
            return
        if (self._yielded or self._heat_paused) and not self.ptt_active:
            return  # coexistence: another tool is listening, or the CPU is hot: no always-on wake listening
        if self.mic_blocked():
            if not self._was_blocked:
                self.gate.reset()
            self._was_blocked = True
            return
        self._was_blocked = False
        out = self.gate.feed(w)
        if self.ptt_active:
            await self._send(w)
            if out.started:
                self._ptt_heard = True
            # the hands-free gate cuts a segment at 8 s (a wake segment is never longer). That is not the end
            # of a dictation: only silence, the idle timeout or the button releases push to talk.
            # A noisy microphone reads a knock, or half of a sentence, as speech that is over. A held key says when the
            # question ends; without one, a sound too short to be a question does not end it.
            self._ptt_long = (
                self._ptt_long or out.cut
            )  # the count starts again at a cut: enough was said before it
            if self.gate.in_speech:
                self._ptt_started, self._ptt_quiet = self._clock(), -1
            elif self._ptt_quiet >= 0:
                self._ptt_quiet += 1
            elif out.ended and not self._ptt_held and (self._ptt_long or out.speech_s >= PTT_MIN_SPEECH_S):
                self._ptt_quiet = 0
            if self._ptt_quiet >= PTT_MORE_QUIET or (
                not self.gate.in_speech and self._clock() - self._ptt_started > PTT_IDLE_TIMEOUT_S
            ):
                await self.ptt("up")
            return
        if self.mode != "handsfree":
            return
        await self._maybe_barge(out.ended)
        gated = self.acoustic is not None and not self._followup()
        if self.acoustic is not None:
            hit = self.acoustic.feed(w)
            if out.started:
                self._seg_buf, self._armed = [], False
            if gated and hit and not self._armed and (self.gate.in_speech or out.ended):
                self._armed = True
                if self.budget.record():  # with the acoustic gate, a detection is the wake candidate
                    self._seg_buf = []
                    await self._pause_wake()
                    return
                self.cues.wake_accepted()  # soft 'wake accepted' tone (only with cues on, never in quiet hours)
                # tells the server the wake phrase was heard acoustically, so a mis-transcribed phrase ("hey jogus")
                # does not drop the request; the text check still runs first
                await self.ws.send_json({"type": "wake_heard"})
                for f in self._seg_buf:
                    await self._send(f)
                self._seg_buf = []
        if gated and not self._armed:
            # held in memory until the wake model fires; dropped at segment end
            self._seg_buf.extend(out.frames)
            if len(self._seg_buf) > int(MAX_SEGMENT_S * 16000 / max(1, w.shape[0])) + 20:
                self._seg_buf = self._seg_buf[-int(MAX_SEGMENT_S * 16000 / max(1, w.shape[0])) :]
        else:
            for f in out.frames:
                await self._send(f)
        if out.ended:
            forwarded = not gated or self._armed
            self._seg_buf, self._armed = [], False
            if forwarded and not out.cut:
                # nothing more is sent now, so say so: the server must not wait for silence that never comes
                await self.ws.send_json({"type": "speech_end"})
            if (
                forwarded
                and MIN_SEGMENT_S <= out.speech_s
                and out.segment_s <= MAX_SEGMENT_S + 0.1
                and self.ceiling.record()
            ):
                await self._pause_wake()

    async def _spot_stop(self, w: np.ndarray) -> None:
        """While the assistant talks (both modes, speakers or headphones): listen for "stop" and nothing else. The clip goes
        to the server's recogniser, which answers `stop_checked`; only a stop phrase does anything."""
        sp = self.spotter
        if sp is None:
            return
        if (drops := int(getattr(self._source, "dropped", 0))) != self._mic_drops:
            self._mic_drops = drops
            sp.restart()
        if self.muted or self.ptt_active or not (self._tts_active or self.sink.buffer.pending() > 0):
            sp.idle()
            self._someone_talks = False
            self._volume_up()
            return
        h = sp.feed(w)
        if h.onset:
            self._someone_talks = True
            if (
                self.headphones or sp.aec.delay is not None
            ):  # before the echo is known, it may be our own voice
                self.sink.buffer.duck(DUCK)
        if h.clip is not None and self.ws.connected:
            self._stop_seq += 1
            self._stop_sent_at = self._clock()
            await self.ws.send_json(
                {"type": "stop_check", "seq": self._stop_seq, "samples": int(h.clip.shape[0])}
            )
            for i in range(0, h.clip.shape[0], STOP_FRAME):
                await self.ws.send_audio(to_pcm16(h.clip[i : i + STOP_FRAME]))
        if h.over:
            self._someone_talks = False
        self._volume_up()

    def _volume_up(self) -> None:
        """Back to the normal volume, unless somebody still talks or a clip is being looked at."""
        waiting = (
            self._stop_answered < self._stop_seq and self._clock() - self._stop_sent_at < STOP_CHECK_WAIT_S
        )
        if not self._someone_talks and not waiting:
            self.sink.buffer.duck(1.0)

    def _on_stop_answer(self, ev: dict[str, Any]) -> None:
        if isinstance(seq := ev.get("seq"), int):
            self._stop_answered = max(self._stop_answered, seq)
        if ev.get("type") == "stop_heard" or ev.get("stop") is True:
            self.stops_heard += 1
            self._hush()
            self._someone_talks = False
            self.gate.reset()  # the word itself is not the next request
            if self.spotter is not None:
                self.spotter.idle()
        self._volume_up()

    def _hush(self) -> None:
        """Silence now; what is still on its way for this utterance is dropped."""
        if self._current_utt is not None:
            self.sink.cancel(self._current_utt)
        self.sink.buffer.clear()
        self._tts_active = False
        self._thinking_until = 0.0

    async def _maybe_barge(self, ended: bool) -> None:
        """Headphones + barge-in: 256 ms of the user's voice over the playback (or while thinking) stops the local
        audio at once and tells the server, which cancels its TTS and the pending model call."""
        if ended:
            self._barged = False
            return
        if (
            self._barged
            or not self.barge_in
            or not self.headphones
            or not (self._tts_active or self.sink.buffer.pending() > 0 or self._thinking())
            or self.gate.voiced_windows < BARGE_WINDOWS
        ):
            return
        self._barged = True
        self._hush()
        await self.ws.send_json({"type": "barge_in"})

    async def _send(self, w: np.ndarray) -> None:
        if await self.ws.send_audio(to_pcm16(w)):
            self.sent_frames += 1

    # ------------------------------------------------------------------ wake budget
    async def _pause_wake(self) -> None:
        self.last_error = "wake word paused (noisy room)"
        self._say(NOISY_MESSAGE)
        await self._set_server_mode("ptt")

    async def _resume_wake(self) -> None:
        self.last_error = None
        if self.mode == "handsfree" and not self.ptt_active:
            await self._set_server_mode("handsfree")

    def _say(self, text: str) -> None:
        if self.muted or (self.arbiter is not None and self.arbiter.other_speech() is not False):
            self.notifier.notify(
                "Voice", text, urgency="low"
            )  # never talk over another tool; unknown = quiet
        elif self._speak is not None:
            self._speak(text)
        else:
            self.notifier.notify("Voice", text, urgency="low")

    async def _set_server_mode(self, m: Mode) -> None:
        self._server_mode = m
        self.gate.reset()
        await self.ws.send_json({"type": "hello", **self._hello()})

    # ------------------------------------------------------------------ control
    async def ptt(self, action: str) -> dict[str, Any]:
        held = action == "down"
        if action == "toggle":
            action = "up" if self.ptt_active else "down"
        if action == "down":
            if self.muted:
                return {"ok": False, "error": "Jarvis is paused; resume it first (`pa resume` or the window)"}
            if self.ptt_active:
                return {"ok": True, "ptt": True}
            if self.arbiter is not None and self.arbiter.dictating():
                return {"ok": False, "error": "another voice tool is dictating; try again when it stops"}
            if not self.ws.connected:
                return {"ok": False, "error": "not connected to the assistant"}
            if self.mode == "handsfree" and self._server_mode != "ptt":
                await self._set_server_mode("ptt")  # temporary, restored after the turn
            # also when the server is already in "ptt" (paused): the pause may end during this press
            if self.mode == "handsfree":
                self._restore_at = self._clock() + RESTORE_MODE_TIMEOUT_S
            self._hush()  # also drops the rest of the sentence that is still on its way from the server
            self.gate.reset()
            self.ptt_active, self._ptt_started, self._ptt_heard = True, self._clock(), False
            self._ptt_held, self._ptt_quiet, self._ptt_long = held, -1, False
            await self.ws.send_json({"type": "ptt_down"})
            self.sink.effect(earcons.listen_start())
            return {"ok": True, "ptt": True}
        if action == "up":
            if not self.ptt_active:
                return {"ok": True, "ptt": False}
            self.ptt_active = False
            if self._ptt_heard:
                self._thinking_until = self._clock() + THINKING_TIMEOUT_S
            # counted from the release: a dictation may be longer than the limit
            if self._restore_at is not None:
                self._restore_at = self._clock() + (
                    RESTORE_MODE_TIMEOUT_S if self._ptt_heard else RESTORE_NO_SPEECH_S
                )
            await self.ws.send_json({"type": "ptt_up"})
            self.gate.reset()
            self.sink.effect(earcons.listen_stop())
            return {"ok": True, "ptt": False}
        return {"ok": False, "error": "ptt needs toggle, down or up"}

    async def _approve(self, *, reject: bool) -> dict[str, Any]:
        """Forward the hotkey to the server (`approve`, or `approve` with reject) and return its `approval` answer."""
        if not self.ws.connected:
            return {"ok": False, "error": "unavailable: not connected to the assistant"}
        if self._approval_wait is not None and not self._approval_wait.done():
            return {"ok": False, "error": "unavailable: another approval is in flight"}
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._approval_wait = fut
        msg: dict[str, Any] = {"type": "approve"}
        if reject:
            msg["reject"] = True
        try:
            if not await self.ws.send_json(msg):
                return {"ok": False, "error": "unavailable: not connected to the assistant"}
            ev = await asyncio.wait_for(fut, APPROVAL_REPLY_TIMEOUT_S)
        except TimeoutError:
            return {"ok": False, "error": "unavailable: no answer from the server"}
        finally:
            self._approval_wait = None
        return approval_reply(ev)

    async def _restore_mode(self) -> None:
        if self.ptt_active or self.muted:
            return  # still owed: a late turn_done of the turn this press cut off must not cancel the restore
        self._restore_at = None
        if self._server_mode != "handsfree":
            # does nothing while yielded, hot or paused: the end of that restores the mode
            await self._resume_listening()

    async def _control(self, cmd: str, arg: str | None) -> dict[str, Any]:
        if cmd == "ptt":
            return await self.ptt(arg or "toggle")
        if cmd == "stop":
            self._hush()
            sent = await self.ws.send_json({"type": "stop"})
            return {"ok": True, "sent": sent}
        if cmd == "mute":
            if arg not in ("on", "off"):
                return {"ok": False, "error": "mute needs on or off"}
            if arg == "off" and self._freefall_on():
                return {"ok": False, "error": "Freefall is on; `pa resume` turns Jarvis on"}
            await self._set_muted(arg == "on")
            self.sink.effect(earcons.muted() if self.muted else earcons.listen_start())
            return {"ok": True, "muted": self.muted}
        if cmd == "approve":
            return await self._approve(reject=arg == "reject")
        if cmd == "status":
            return self.status()
        if cmd == "reload":
            was = self.muted
            cfg = self._reload() if self._reload is not None else {}
            if self.acoustic is not None and self._load_wake is not None and cfg.get("mode") == self.mode:
                gate = await asyncio.to_thread(self._load_wake, cfg)  # the wake phrase may be a new one
                if self.mode == "handsfree":
                    self.acoustic = gate
            switched = await self._switch_mode(cfg.get("mode"), cfg)
            out = self.apply_settings(cfg)
            if switched:
                out["applied"] = sorted([*out["applied"], "mode"])
            if self.muted != was:
                await self._told_paused()
            return out
        if cmd == "devices":
            try:
                devs = list_devices(self._sd) if self._sd is not None else []
            except Exception as e:
                return {"ok": False, "error": f"{type(e).__name__}"}
            return {"ok": True, "devices": devs}
        return {"ok": False, "error": "unknown command"}

    async def _told_paused(self) -> None:
        """Tell the server: stop the running turn when pausing, and (either way) the new capabilities.

        The microphone is already closed or free to open, so a slow server does not hold up the answer: the send
        goes on by itself."""
        task = asyncio.create_task(self._tell_server())
        self._telling.add(task)
        task.add_done_callback(self._telling.discard)
        await asyncio.wait({task}, timeout=TOLD_WAIT_S)

    async def _tell_server(self) -> None:
        if self.muted:
            await self.ws.send_json({"type": "stop"})
        await self.ws.send_json({"type": "hello", **self._hello()})

    async def _switch_mode(self, mode: object, cfg: dict[str, Any]) -> bool:
        """Hands-free <-> push-to-talk without a restart. True when the daemon now runs in the mode that was asked for.
        A press that is under way is finished first in its own way: hands-free starts after its turn."""
        if mode not in ("ptt", "handsfree"):
            return False
        if mode == self.mode:
            return True
        if mode == "handsfree":
            acoustic = await asyncio.to_thread(self._load_wake, cfg) if self._load_wake is not None else None
            if self.mode == "handsfree":
                return True  # a second request was faster
            self.acoustic, self.mode = acoustic, "handsfree"
            self.gate.max_segment_s = HANDSFREE_SEGMENT_S
        else:
            self.mode, self.acoustic = "ptt", None
            self.gate.max_segment_s = None
        self._seg_buf, self._armed, self._barged = [], False, False
        self._followup_until, self._restore_at = 0.0, None
        if self.mode == "ptt":
            if self._server_mode != "ptt":
                await self._set_server_mode("ptt")
        elif self.ptt_active or self._thinking():
            self._restore_at = self._clock() + RESTORE_MODE_TIMEOUT_S
        else:
            await self._resume_listening()  # not while another app has the microphone, or in the heat
        return True

    def apply_settings(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Apply what can change live: enabled (muted when disabled), headphones, barge-in, cues, quiet hours.
        The devices apply at the next start; the mode is _switch_mode."""
        from personal_assistant.voice.native.state import parse_quiet_hours

        if "enabled" in cfg:
            self.muted = not bool(cfg["enabled"]) or self._freefall_on()
            self.gate.reset()
        hp = cfg.get("headphones")
        if hp in ("auto", "yes", "no"):
            self._hp_setting = hp
        if "barge_in" in cfg:
            self.barge_in = bool(cfg["barge_in"])
        if cfg.get("cues") in ("off", "soft"):
            self.cues.settings.mode = cfg["cues"]
        if "quiet_hours" in cfg:
            with contextlib.suppress(ValueError):
                self.cues.settings.quiet_hours = parse_quiet_hours(str(cfg["quiet_hours"]))
        return {"ok": True, "applied": sorted(k for k in cfg if k in (
            "enabled", "headphones", "barge_in", "cues", "quiet_hours"))}  # fmt: skip

    # ------------------------------------------------------------------ run
    def request_stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        await self.control.start()
        try:
            self._hp_detected = await asyncio.to_thread(self._detect)
            self.sink_start()
            self._tasks = [
                asyncio.create_task(self.ws.run()),
                asyncio.create_task(self._mic_supervisor()),
                asyncio.create_task(self._switch_watch()),
                asyncio.create_task(self._headphone_watch()),
                asyncio.create_task(self._played_watch()),
                asyncio.create_task(self._link_watch()),
                asyncio.create_task(self._sink_watch()),
                asyncio.create_task(self._phase_watch()),
                *([asyncio.create_task(self._coexist_watch())] if self.arbiter or self.heat else []),
            ]
            await self._stop.wait()
        finally:
            ending = [*self._tasks, *self._telling]  # a slow send must not outlive the daemon
            for t in ending:
                t.cancel()
            await asyncio.gather(*ending, return_exceptions=True)
            with contextlib.suppress(Exception):
                self.publish_stopped()
            with contextlib.suppress(Exception):
                await self.ws.stop()
            if self._source is not None:
                self._source.close()
            self._switch.release()
            self.sink.close()
            await self.control.close()

    def sink_start(self) -> None:
        try:
            self.sink.device = self._resolve("outputs", self.output_name)
            self.sink.start()
            if self.spotter is not None:
                self.spotter.restart()
            self._sink_notified = False
        except Exception as e:
            self.last_error = f"speaker: {type(e).__name__}: {str(e)[:100]}"
            if self._sink_notified:
                return
            self._sink_notified = True
            self.notifier.notify(
                "Voice", "Cannot open the speaker; the assistant will be silent.", urgency="normal"
            )

    def _resolve(self, kind: str, name: str | None) -> int | None:
        if self._sd is None:
            return None
        try:
            return pick_device(list_devices(self._sd), name, kind=kind)
        except Exception:
            return None  # fall back to the system default

    def _resolve_input(self) -> int | None:
        """The chosen microphone by name. A named device that is absent is an error (the supervisor retries until it
        is back), never a silent fall-back to another microphone; no name means the system default."""
        if self._sd is None or not self.input_name:
            return None
        idx = pick_device(list_devices(self._sd), self.input_name, kind="inputs")
        if idx is None:
            raise DeviceMissing(f"input device '{self.input_name}' not found (unplugged?)")
        return idx

    async def _refresh_audio(self) -> None:
        """PortAudio's device list is a snapshot taken at init: re-init it so an unplugged then replugged device
        shows up, then reopen the speaker. Never while speaking, and at most every few seconds."""
        sd = self._sd
        now = self._clock()
        if (
            sd is None
            or not hasattr(sd, "_terminate")
            or now - self._last_refresh < AUDIO_REFRESH_MIN_S
            or self._tts_active
            or self.sink.buffer.pending() > 0
        ):
            return
        self._last_refresh = now
        try:
            self.sink.close()
            await asyncio.to_thread(sd._terminate)
            await asyncio.to_thread(sd._initialize)
        except Exception as e:
            log.warning("audio re-init failed: %s", type(e).__name__)
        self._forget_output()  # speech may have been queued during the re-init
        self.sink_start()
        await self._redetect()

    async def _link_watch(self) -> None:
        """Announce (once) when the assistant has been unreachable for a while, and again when it is back."""
        down_since: float | None = None
        notified = False
        while True:
            now = self._clock()
            if self.ws.connected:
                if notified:
                    self.notifier.notify("Voice", "The assistant is back.", urgency="low")
                down_since, notified = None, False
            else:
                down_since = now if down_since is None else down_since
                if not notified and now - down_since >= LINK_NOTIFY_AFTER_S:
                    notified = True
                    self.errors.report("link_down")  # notification + one spoken line (rate-limited)
            await self._sleep(2.0)

    async def _sink_watch(self) -> None:
        """The speaker stream died (device removed, server restarted): reopen it instead of staying silent.
        Also in mid-speech: a dead stream plays nothing, and what is queued keeps the microphone blocked."""
        while True:
            await self._sleep(SINK_RETRY_S)
            if self.sink.ok:
                continue
            self.sink.close()
            self._forget_output()
            await self._redetect()  # before any queued speech can play
            self.sink_start()
            await self._redetect()  # tells the server whether the speaker works again

    def _forget_output(self) -> None:
        """The output may have changed (headphones unplugged): unknown counts as speakers, so the microphone stays
        closed while anything is said until the detection has answered."""
        if self._hp_setting == "auto":
            self._hp_detected = None

    async def _redetect(self) -> None:
        """Re-read the output type and the speaker state; tell the server when either changed."""
        if self._hp_setting == "auto":
            self._hp_detected = await asyncio.to_thread(self._detect)
        caps = self.capabilities()
        if caps != self._caps_sent and self.ws.connected:
            self._caps_sent = caps
            await self.ws.send_json({"type": "hello", **self._hello()})

    async def _headphone_watch(self) -> None:
        """Event-driven (`pactl subscribe`) device hot-plug detection; without pactl, or when it exits, poll every
        30 s."""
        while True:
            try:
                async for _ in self._events():
                    await asyncio.sleep(0.5)  # a plug produces a burst of events
                    await self._redetect()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(30)
            await self._redetect()

    async def _coexist_watch(self) -> None:
        """Every few seconds: who else is capturing (yield the wake listener), how hot the CPU is (pause it)."""
        while True:
            for check in (
                self._heat_check,
                self._mic_check,
            ):  # one that fails must not skip the other
                try:
                    await check()
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    log.warning("coexistence probe failed: %s", type(e).__name__)
            await self._sleep(self._coexist_poll_s)

    async def _mic_check(self) -> None:
        if self.arbiter is not None:
            s = await asyncio.to_thread(self.arbiter.refresh)
            await self._set_yield(s.yielded_to if s.mic_yield else [])

    async def _heat_check(self) -> None:
        if self.heat is None:
            return
        await self._heat_step(self.heat.update())
        if self.heat.last_c is not None:
            self._heat_blind, self._heat_known = 0, True
            return
        self._heat_blind += 1
        if self._heat_blind != HEAT_BLIND_POLLS:
            return
        log.warning("the CPU temperature cannot be read: hands-free does not pause when the computer is hot")
        if (
            self._heat_known or self._heat_paused
        ):  # a computer that never had a sensor is not told at every start
            self.notifier.notify(
                "Voice", HEAT_BLIND_PAUSED if self._heat_paused else HEAT_BLIND_LINE, urgency="normal"
            )

    async def _set_yield(self, names: list[str]) -> None:
        was, self._yielded = bool(self._yielded), list(names)
        if bool(names) != was and self.ws.connected and self._caps_sent is not None:
            self._caps_sent = self.capabilities()
            await self.ws.send_json({"type": "hello", **self._hello()})  # the announcer waits while dictating
        if names and not was:
            self.gate.reset()
            if self.mode == "handsfree" and not self.ptt_active:
                await self._set_server_mode("ptt")
            self.notifier.notify(
                "Voice",
                f"Hands-free listening paused: {', '.join(names)} is using the microphone. Push-to-talk still works.",
                urgency="low",
            )
        elif was and not names:
            self.notifier.notify("Voice", "Hands-free listening resumed.", urgency="low")
            await self._resume_listening()

    def _heat_notice(self, line: str) -> None:
        now = self._clock()
        if now - self._heat_said_at < HEAT_NOTICE_S:
            return  # the state change still happens; `pa voice status` shows HOT
        self._heat_said_at = now
        self._say(line)

    async def _heat_step(self, ev: str | None) -> None:
        if ev == "pause":
            self._heat_paused = True
            self.gate.reset()
            if self.mode == "handsfree" and not self.ptt_active:
                await self._set_server_mode("ptt")
            self._heat_notice(HEAT_PAUSE_LINE)
        elif ev == "resume":
            self._heat_paused = False
            self._heat_notice(HEAT_RESUME_LINE)
            await self._resume_listening()

    async def _resume_listening(self) -> None:
        if (
            self.mode == "handsfree"
            and not self._yielded
            and not self._heat_paused
            and not self._wake_paused()
        ):
            if not self.ptt_active:
                await self._set_server_mode("handsfree")

    async def _phase_watch(self) -> None:
        """Keep the phase current (cues play on change) even when nobody asks for the status."""
        while True:
            await asyncio.sleep(0.25)
            with contextlib.suppress(Exception):
                await self._recover()
            with contextlib.suppress(Exception):
                self.tick_phase()
            with contextlib.suppress(Exception):
                self.publish_status()

    def _status_snapshot(self, state: str) -> dict[str, Any]:
        return {
            "state": state,
            "since": self._phase_since,
            "muted": bool(self.muted),
            "mode": "hands_free" if self.mode == "handsfree" else "push_to_talk",
            "headphones": bool(self.headphones),
            "conversation": self.conversation_state,
        }

    def publish_status(self) -> None:
        """Write the console status file on a change, and every HEARTBEAT_S so the reader can tell we are alive."""
        if self._status_path is None:
            return
        ph, _ = self.phase()
        key = (ph, bool(self.muted), self.mode, bool(self.headphones), self.conversation_state)
        if self._published is not None and key[0] != self._published[0]:
            self._phase_since = self._wall()
        now = self._clock()
        if key == self._published and now - self._published_at < HEARTBEAT_S:
            return
        write_status(self._status_snapshot(ph), self._status_path, now=self._wall())
        self._published, self._published_at = key, now

    def publish_stopped(self) -> None:
        if self._status_path is None:
            return
        self._phase_since = self._wall()
        write_status(self._status_snapshot("off"), self._status_path, now=self._wall())
        self._published = None

    async def _played_watch(self) -> None:
        """Send `played{utterance_id}` once the sink has actually drained an utterance the server has ended."""
        while True:
            await asyncio.sleep(0.05)
            for u in [u for u in self._ended if self.sink.buffer.pending_for(u) == 0]:
                self._ended.discard(u)
                await self.ws.send_json({"type": "played", "utterance_id": u})

    async def _mic_supervisor(self) -> None:
        """Open the mic; when the stream dies, re-enumerate and retry with backoff (1, 2, 4 ... 10 s);
        notify once after 10 s without a working mic."""
        delay, failing_since, notified = 1.0, None, False
        while True:
            await self._unmuted.wait()  # paused: no stream at all until the user resumes
            try:
                if not self._switch.take():  # Freefall is on, or has not let go yet
                    await asyncio.sleep(SWITCH_POLL_S)
                    continue
                src = self._source_factory(self._resolve_input())
                src.start()
                self._source, self._source_ok = src, True
                delay, failing_since, notified = 1.0, None, False
                async for w in src.frames():
                    await self.on_window(w)
                err = getattr(src, "error", None)
                if self.muted or self._source is not src:
                    continue  # paused meanwhile (or paused and resumed): wait, then open a fresh stream
                if err is None:
                    return  # source closed on purpose
                raise RuntimeError(err)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._source_ok = False
                self.last_error = f"mic: {type(e).__name__}: {str(e)[:100]}"
                now = self._clock()
                failing_since = failing_since if failing_since is not None else now
                if not notified and now - failing_since >= DEVICE_NOTIFY_AFTER_S:
                    notified = True
                    self.errors.report(mic_error_kind(str(e)))  # notification + one spoken line
                with contextlib.suppress(Exception):
                    if self._source is not None:
                        self._source.close()
                await self._refresh_audio()
                await self._sleep(delay)
                delay = min(delay * 2, 10.0)
