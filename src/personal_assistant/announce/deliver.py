"""Delivery: a connected voice client first, then the desktop notifier, else the row stays queued.

Speech goes out as `announce_begin{announcement_id, kind}` (additive /ws/voice server message) followed by a normal
utterance (tts_begin, PCM frames, tts_end) through the session's own TTS and sink. The response window is a hook
(`session.intercept`) that sees the transcript before the stop-word and wake-phrase rules: exact grammar matches are
answered, nothing else is. The wake phrase is NEVER lifted. Turns that start within 10 s of any TTS output reach the
model marked `tts_recent` (tainted), because they may be an echo or a TV.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

import numpy as np

from personal_assistant.agent.crisis import crisis_worded
from personal_assistant.announce import grammar, text
from personal_assistant.contracts.events import Crisis, ErrorEvent
from personal_assistant.voice.conversation import proactive
from personal_assistant.voice.crisis_variants import crisis_check_card
from personal_assistant.voice.speak.words import digits

log = logging.getLogger("personal_assistant.announce")
TAIL_S = 0.5
ACK_GRACE_S = 3.0
TAINT_AFTER_S = 10.0  # a turn starting within this long after our audio is tainted (possible echo)


class SpeechClient(Protocol):
    @property
    def busy(self) -> bool: ...

    conversation_id: str

    async def speak(self, line: str, announcement_id: str, kind: str, *, chime: bool = False) -> float | None:
        """Play `line`. Returns the audio length in seconds, or None if nothing was played."""


def chime_pcm(sample_rate: int) -> np.ndarray:
    """Two short soft tones (about 0.35 s)."""
    t = np.arange(int(0.12 * sample_rate)) / sample_rate
    env = np.sin(np.pi * t / t[-1]) ** 0.5

    def tone(f: float) -> np.ndarray:
        out: np.ndarray = (0.18 * np.sin(2 * np.pi * f * t) * env).astype(np.float32)
        return out

    gap = np.zeros(int(0.05 * sample_rate), dtype=np.float32)
    return np.concatenate([tone(880.0), gap, tone(1175.0), gap])


class VoiceClient:
    """One connected /ws/voice session (browser tab or native daemon) seen from the announcer."""

    def __init__(
        self,
        session: Any,
        sink: Any,
        emit: Callable[[Any], Any],
        window: Callable[[], bool],
        handle: Callable[[grammar.Intent, str], Any],
        suggestion_pending: Callable[[], bool],
        hello: dict[str, Any] | None = None,
        on_interaction: Callable[[], None] | None = None,
    ) -> None:
        self.session, self.sink, self.emit = session, sink, emit
        self._on_interaction = on_interaction
        self._window, self._handle, self._suggestion = window, handle, suggestion_pending
        self._playing = False
        self._out_end = 0.0
        self._acks_pending: dict[int, asyncio.Future[None]] = {}
        self.acks = False  # the client sends played{utterance_id} when playback ends
        self.output_ok = True  # the client's output device works (not suspended, muted or missing)
        self.update_hello(hello or {})
        self._orig_play = getattr(sink, "play", None)
        if self._orig_play is not None:
            sink.play = self._play  # notes every outgoing utterance (replies too) for echo tainting
        self.conversation_id = ""
        self._hi_utt = 2_000_000_000  # used only if the session exposes no utterance counter
        # a barge-in or stop also silences a running announcement
        self._orig_cancel = getattr(session, "cancel_current", None)
        self._utt: int | None = None
        if self._orig_cancel is not None:
            session.cancel_current = self._cancel_current

    @property
    def busy(self) -> bool:
        return (
            self._playing
            or bool(getattr(self.session, "busy", False))
            or getattr(getattr(self.session, "_slow", None), "speaking", False)
            is True  # a slow tool's answer
            or self.user_speaking()
            or self._challenge_open()
            or proactive.dictating(self.session)  # another app holds the mic (dictation): wait
        )

    def user_speaking(self) -> bool:
        """The VAD is inside an utterance or the talk button is held: the announcer waits, it never talks over the user."""
        s = self.session
        return getattr(s, "_in_speech", False) is True or getattr(s, "_ptt_active", False) is True

    def _challenge_open(self) -> bool:
        """The announcer never speaks while a spoken approval is open (it would mask or confuse the read-back)."""
        fn = getattr(getattr(self.session, "approval", None), "challenge_open", None)
        try:
            return bool(fn()) if callable(fn) else False
        except Exception:
            return True  # fail closed: cannot tell, so stay silent

    async def _cancel_current(self) -> None:
        utt = self._utt
        if utt is not None:
            with contextlib.suppress(Exception):
                await self.sink.cancel(utt)
                await self.emit({"type": "tts_cancel", "utterance_id": utt})
            self._utt = None
        if self._orig_cancel is not None:
            await self._orig_cancel()

    def _next_utt(self) -> int:
        n = getattr(self.session, "_next_utt", None)
        if isinstance(n, int):
            self.session._next_utt = n + 1
            return n
        self._hi_utt += 1
        return self._hi_utt

    async def speak(self, line: str, announcement_id: str, kind: str, *, chime: bool = False) -> float | None:
        if getattr(self.session, "stopped", False) or self._playing:
            return None
        self.conversation_id = getattr(self.session, "_conversation_id", "") or self.conversation_id
        if self._challenge_open() or self.user_speaking() or proactive.dictating(self.session):
            return None
        if not proactive.may_speak_first(kind):
            return None  # only reminders and briefings are spoken first; the rest is a notification
        spoken = text.for_tts(proactive.with_prompt(line, kind))
        # same bookkeeping as the session's own speech: the echo guard and the approval echo memory must know it
        with contextlib.suppress(Exception):
            self.session.echo.note(spoken)
        approval = getattr(self.session, "approval", None)
        if approval is not None:
            with contextlib.suppress(Exception):
                approval.spoken(spoken)
        self._playing = True
        try:
            synth = getattr(self.session, "_synth", None)
            if synth is None:
                tts = self.session.tts
                pcm = await asyncio.to_thread(
                    tts.synthesize,
                    spoken,
                    voice=self.session.settings.voice,
                    speed=self.session.settings.speed,
                )
            else:
                pcm = await synth(spoken)
            fmt = self.session.tts.output_format
            if chime:
                pcm = np.concatenate([chime_pcm(fmt.sample_rate), pcm])
            if self.user_speaking():  # they started talking while we synthesised: stay quiet, try again later
                return None
            utt = self._next_utt()
            self._utt = utt
            await self.emit({"type": "announce_begin", "announcement_id": announcement_id, "kind": kind})
            await self.emit({"type": "tts_begin", "utterance_id": utt, "sample_rate": fmt.sample_rate})
            seconds = float(len(pcm)) / fmt.sample_rate
            ack: asyncio.Future[None] | None = None
            if self.acks:
                ack = asyncio.get_running_loop().create_future()
                self._acks_pending[utt] = ack
            await self.sink.play(utt, pcm, fmt)
            await self.emit({"type": "tts_end", "utterance_id": utt})
            if ack is not None:
                try:  # spoken only once the client says it played: audio length plus 3 s of grace
                    await asyncio.wait_for(ack, seconds + ACK_GRACE_S)
                except TimeoutError:
                    log.info("announce: no played ack for utterance %s", utt)
                    with contextlib.suppress(Exception):
                        await self.sink.cancel(utt)
                        await self.emit({"type": "tts_cancel", "utterance_id": utt})
                    return None
                finally:
                    self._acks_pending.pop(utt, None)
        except Exception as exc:
            log.info("announce speak failed: %s", type(exc).__name__)
            return None
        finally:
            self._playing = False
            self._utt = None
        conv = getattr(self.session, "conversation", None)
        if (
            conv is not None
        ):  # "Snooze or done?": the reply needs no wake phrase (echo and TV guards still apply)
            with contextlib.suppress(Exception):
                clock = getattr(self.session, "_clock", time.monotonic)
                await conv.open_after(clock() + (0.0 if self.acks else float(seconds)), "proactive")
        return 0.0 if self.acks else float(seconds)  # remaining playback: none left once acknowledged

    def detach(self) -> None:
        self.session.intercept = None
        self.session.announce_played = self.session.announce_hello = None
        if self._orig_cancel is not None:
            self.session.cancel_current = self._orig_cancel
        if self._orig_play is not None:
            self.sink.play = self._orig_play

    def update_hello(self, msg: dict[str, Any]) -> None:
        if "played_acks" in msg:
            self.acks = msg["played_acks"] is True
        if "output_ok" in msg:
            self.output_ok = msg["output_ok"] is not False

    def on_played(self, utterance_id: Any) -> None:
        fut = self._acks_pending.get(utterance_id) if isinstance(utterance_id, int) else None
        if fut is not None and not fut.done():
            fut.set_result(None)

    # ---- echo awareness: any model turn that starts soon after our own audio may be that audio coming back
    def note_output(self, seconds: float) -> None:
        now = time.monotonic()
        self._out_end = max(self._out_end, now) + seconds

    def tts_recent(self) -> bool:
        return time.monotonic() < self._out_end + TAINT_AFTER_S

    async def _play(self, utt: int, pcm: Any, fmt: Any) -> None:
        self.note_output(float(len(pcm)) / fmt.sample_rate)
        assert self._orig_play is not None
        await self._orig_play(utt, pcm, fmt)

    def ungated_window(self) -> bool:
        st = getattr(self.session, "settings", None)
        handsfree = getattr(self.session, "_mode", "") == "handsfree"
        return self._window() and handsfree and not getattr(st, "wake_phrase", "x")

    def _bare_ok(self) -> bool:
        """Bare window grammar is trusted from a push-to-talk press or a half-duplex client (its mic is shut while it
        plays, so it cannot hear us). Anything else must start with the wake phrase."""
        if getattr(self.session, "turn_by_ptt", False) is True:
            return True
        caps = getattr(self.session, "client_caps", None) or {}
        return caps.get("native") is True and caps.get("half_duplex") is True

    def _after_wake(self, utterance: str) -> str | None:
        """The text after the wake phrase, or None when there is none configured or the utterance lacks it."""
        cfg = getattr(self.session, "_configured_wake", None)
        phrase = (cfg() if callable(cfg) else "") or ""
        if not phrase.strip() or getattr(self.session, "_mode", "") != "handsfree":
            return None
        from personal_assistant.voice.native.wake import fuzzy_wake_filter

        return fuzzy_wake_filter(utterance, phrase.strip().lower()) or None

    async def intercept(self, utterance: str) -> str | None:
        """Called by the session right after speech-to-text, BEFORE its stop-word and wake-phrase rules.

        Only an exact grammar match is acted on (the response window for announcements; a few global safe commands
        at any time). Nothing else is handled here, so the wake phrase is never lifted for free text.
        """
        sug, win = self._suggestion(), self._window()
        if self._on_interaction is not None and (self._bare_ok() or self._after_wake(utterance) is not None):
            self._on_interaction()  # a gated utterance (press, half-duplex mic or wake phrase), never a TV or an echo
        intent = grammar.parse(utterance, suggestion=sug, window=win)
        if intent is not None and not intent.is_global and not self._bare_ok():
            intent = None  # a bare "snooze" or "more" could be an echo or a TV: it needs a wake phrase, a press, or a half-duplex mic
        if intent is None:
            stripped = self._after_wake(utterance)
            intent = grammar.parse(stripped, suggestion=sug, window=win) if stripped else None
        if intent is None:
            return None
        return str(await self._handle(intent, self.conversation_id or "announcer"))


NOT_TAKEN = (
    "I didn't act on that. Press the button and say it again. "
    f"If you are in danger, call {digits('112')}, or Tele-MANAS on {digits('14416')}, free, any hour."
)


class WindowAssistant:
    """Wraps the session's AssistantService. Grammar is handled earlier (`VoiceClient.intercept`); this only marks
    turns that start soon after TTS output as tainted, and drops free text in the window when nothing gates it."""

    def __init__(self, inner: Any, client: VoiceClient) -> None:
        self._inner, self._client = inner, client

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def _second_look(self, text: str) -> bool:
        """The agent's own crisis screen for speech that will not become a turn (consent is checked there)."""
        screen = getattr(self._inner, "screen_speech", None)
        if screen is None:
            return False
        try:
            return bool(await screen([text]))
        except Exception:  # noqa: BLE001 - the helplines in NOT_TAKEN are said instead
            return False

    async def run_turn(self, conversation_id: str, text_in: str, **kw: Any) -> AsyncIterator[Any]:
        c = self._client
        if c.ungated_window() and not crisis_worded(text_in):
            # hands-free with no wake phrase: inside the window only grammar is accepted. Crisis wording always goes on to
            # the agent's gate, and dropped words are never answered "Done." (which is what an empty turn is given).
            if await self._second_look(text_in):
                yield Crisis(card=crisis_check_card())
            else:
                yield ErrorEvent(code="not_taken", message=NOT_TAKEN)
            return
        if c.tts_recent():
            kw["tts_recent"] = (
                True  # agent/loop.py: the user message is stored tainted, router calls need approval
            )
        async for ev in self._inner.run_turn(conversation_id, text_in, **kw):
            yield ev


class ClientRegistry:
    def __init__(self) -> None:
        self.clients: list[VoiceClient] = []
        self.allow_unacked = True  # clients that never send `played` (older browser page)

    def pick(self) -> VoiceClient | None:
        """An idle client whose output works. Clients that acknowledge playback come first, the newest first."""
        idle = [c for c in self.clients if not c.busy and c.output_ok]
        acked = [c for c in idle if c.acks]
        if acked:
            return acked[-1]
        legacy = [c for c in idle if not c.acks]
        return legacy[-1] if legacy and self.allow_unacked else None

    def any_busy(self) -> bool:
        return any(c.busy for c in self.clients)


def attach_voice_client(
    app_state: Any, session: Any, sink: Any, emit: Callable[[Any], Any], hello: dict[str, Any] | None = None
) -> Callable[[], None]:
    """Called by /ws/voice for each connection. A no-op unless the announcer is installed on the app."""
    svc = getattr(app_state, "announcer", None)
    if svc is None:
        return lambda: None
    client = VoiceClient(
        session, sink, emit, svc.window_open, svc.handle_intent, svc.suggestion_pending, hello,
        on_interaction=svc.note_interaction,
    )  # fmt: skip

    session.assistant = WindowAssistant(session.assistant, client)
    session.intercept = client.intercept
    session.announce_played = client.on_played  # /ws/voice `played{utterance_id}`
    session.announce_hello = client.update_hello  # /ws/voice `hello{output_ok, played_acks}`
    svc.clients.clients.append(client)

    def detach() -> None:
        client.detach()
        session.assistant = (
            session.assistant._inner if isinstance(session.assistant, WindowAssistant) else session.assistant
        )
        with contextlib.suppress(ValueError):
            svc.clients.clients.remove(client)

    return detach
