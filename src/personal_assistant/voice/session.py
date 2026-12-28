"""VoiceSession: VAD -> STT -> AssistantService -> segmenter -> TTS -> sink.

Push-to-talk is the default; hands-free uses VAD end-of-speech (600 ms silence, 250 ms minimum
speech). Barge-in: push-to-talk (button or `barge_in`) cancels queued speech, flushes the sink and
cancels the model turn; hands-free barge-in is opt-in and needs VAD probability above 0.6 for 250 ms
(measured with the injected clock). Control methods (`ptt_down`, `ptt_up`, `barge_in`, `stop`,
`set_mode`) are called by /ws/voice or tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID, uuid4

import anyio
import numpy as np

from personal_assistant import sentences
from personal_assistant.agent import small_turns
from personal_assistant.agent.crisis import STAY_WINDOW_S, check_crisis, check_gentle, stay_reply
from personal_assistant.agent.routing.danger import looks_like_crisis
from personal_assistant.contracts.events import (
    ApprovalRequired,
    Crisis,
    ErrorEvent,
    TextDelta,
    Thinking,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.services import AssistantService
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import VAD, AudioSink, AudioSource, STTEngine, Transcript, TTSEngine
from personal_assistant.voice import crisis_variants, pause_words, stop_words
from personal_assistant.voice.conversation import commands as conv_commands
from personal_assistant.voice.conversation import phrases as conv_phrases
from personal_assistant.voice.conversation import prosody
from personal_assistant.voice.conversation.context import awaiting_answer
from personal_assistant.voice.conversation.controller import Conversation
from personal_assistant.voice.conversation.rewrite import SpokenStyle
from personal_assistant.voice.conversation.settings import ConversationSettings
from personal_assistant.voice.crisis_variants import crisis_check_card, crisis_check_sentences
from personal_assistant.voice.echo import EchoGuard
from personal_assistant.voice.endpoint import ends_mid_clause
from personal_assistant.voice.known_names import correct_names, join_code_digits
from personal_assistant.voice.native.wake import (
    NOISY_MESSAGE,
    TRANSCRIBE_CEILING_PER_MIN,
    WAKE_NAME_MIN_PROB,
    WakeBudget,
    after_noisy_greeting,
    crisis_after_wake,
    exact_name_wake,
    name_near_start,
    name_word_probability,
    names_a_near_name,
    roman_after_wake,
    wake_candidate,
)
from personal_assistant.voice.quiet import quieten, speech_over_noise_db
from personal_assistant.voice.segmenter import SentenceSegmenter, strip_inline
from personal_assistant.voice.slow_turn import SlowTurns
from personal_assistant.voice.speak import readback as rb
from personal_assistant.voice.speak import safety
from personal_assistant.voice.speak.cancel import takes_itself_back
from personal_assistant.voice.speak.command_fuzz import repair_command
from personal_assistant.voice.speak.crisis_line import crisis_sentences, help_in, split_help
from personal_assistant.voice.speak.disfluency import clean_transcript, strip_fillers
from personal_assistant.voice.speak.hinglish import looks_hinglish
from personal_assistant.voice.speak.injected import InjectionShaper
from personal_assistant.voice.speak.normalise import HelpText, TrustedText, normalise_for_speech
from personal_assistant.voice.speak.plan import (
    ADVICE_MAX_SENTENCES,
    ADVICE_MAX_WORDS,
    NOTE_OPENER,
    RITUAL_TOOLS,
    SpeakPlan,
)
from personal_assistant.voice.speak.screen_only import ON_SCREEN_LINE, ScreenOnly, clean_spoken
from personal_assistant.voice.speak.service_status import (
    canonical_status_request,
    spoken_status,
    status_chunks,
)
from personal_assistant.voice.speak.settings import SpeechSettings
from personal_assistant.voice.speak.short import brief_lists, is_piece, is_unbroken, strip_instant
from personal_assistant.voice.speak.stream import SecureStream
from personal_assistant.voice.stt import crisis_near, is_garbled

Emit = Callable[[Any], Awaitable[None]]

ACK_PHRASE = "One moment."  # model path only, at 1.2 s
# an ADVISE turn, at once when its advice call starts (Thinking phase "advice"); fixed text, cached, a filler: never shown,
# never replayed, cut by the answer. Advice is not streamed: its checks need the whole answer.
ADVICE_ACK_PHRASE = "Let me look at that."
STILL_PHRASE = "Still working."  # at 10 s
LONG_PHRASE = "This is taking a while; I'll say when it's ready."  # at 30 s
DONE_PHRASE = "Done."
WAKE_PAUSED_LINE = (
    "It's noisy, so I've stopped listening for my name for five minutes. Press the button to talk."
)
OKAY_PHRASE = "Okay."
ADDED_PHRASE = "Added."
APPROVAL_PHRASE = "Approval needed. It is on screen."
BARGE_GRACE_S = 1.5  # a segment starting this soon after a barge-in is the one that talked over us
PRIVATE_PHRASE = "Health details are not read out. They are on the approvals page."
GUEST_PHRASE = "That is personal, so I won't read it out. It is on screen."
HEALTH_TOOL_PREFIXES = ("vitalis.", "wellbeing.")
CACHED_PHRASES = (
    ACK_PHRASE, ADVICE_ACK_PHRASE, DONE_PHRASE, OKAY_PHRASE, ADDED_PHRASE, APPROVAL_PHRASE, STILL_PHRASE, LONG_PHRASE,
)  # fmt: skip
FAST_PHRASES = (
    DONE_PHRASE,
    OKAY_PHRASE,
    ADDED_PHRASE,
    APPROVAL_PHRASE,
)  # warmed at engine load; the rest lazily
DROPPED_PHRASE = "Okay, dropped."
SLOW_STOPPED_PHRASE = "Okay, I stopped that."
MODEL_DOWN_PHRASE = (
    "I can't reach my language model right now, so I can't answer that. "
    "Quick commands like today's tasks still work. Please try again in a minute."
)
MODEL_SLOW_PHRASE = "My language model is taking too long to answer. Please try again in a minute."
FAILED_PHRASE = "Something went wrong on my side. Please try again."
# a turn aimed at the assistant never ends in silence. Nothing usable heard: ask again, at most MAX_RETRIES times
# in a row, then suggest typing (the count resets when a turn is understood)
# never the phrase itself: speech strips it, so that Jarvis cannot wake itself ("Say first." was all that was left)
SAY_WAKE_FIRST = "Say the wake phrase first."
MISS_PHRASE = "Sorry, I didn't catch that: say it again?"
TYPE_PHRASE = "Sorry, I still didn't catch that. You can type it in the chat instead."
MAX_RETRIES = 2
# a hands-free segment this long in which only the wake phrase was read held more than the phrase
BARE_WAKE_MAX_S = 3.5
# "Hey Jarvis." and, after a breath, the request. The request may start this long after the name alone.
BARE_WAKE_WAIT_S = 8.0
EARLY_MAX_S = 12.0  # what is said while the name alone is still being recognised is kept up to this long
# at most this much speech counts as an unread answer to "Yes or no" (a "yes" that was written as something else)
UNREAD_ANSWER_MAX_S = 2.5
UNREAD_ANSWER_MAX_WORDS = 3
# in words this short no crisis pattern may match ("Kill me."): the helplines are then said with the question. Only adds.
_CRY_WORD = re.compile(
    r"\b(?:kill\w*|die|dying|dead|death|suicid\w*|hurt\w*|harm\w*|hopeless|overdose|goodbye|help|end it|marna|marne|maut|khatam)\b"
    r"|मर|मौत|खत्म",
    re.I,
)
# An engine call that never returns (a hung graphics driver) kept the turn running for ever, and hands-free drops every
# frame while a turn runs. Far above the slowest real reading (4 to 10 s for the second recogniser on a CPU).
STT_MAX_S = 90.0
STOP_CHECK_MAX_S = 6.0
TTS_MAX_S = 60.0  # one sentence
PAUSE_SAID_MAX_S = 6.0  # "pause Jarvis": the microphone closes at most this long after the words
ALT_MIN_LOGPROB = -0.8  # the multilingual English reading of a doubtful turn is used only above this ...
ALT_GARBLED_MIN_LOGPROB = -1.0  # the floor instead, when the English model wrote fragments
ALT_ROMAN_READ_MIN_LOGPROB = -0.9  # ... and for a Roman Hinglish question that only reads (`_roman_command`)
ALT_MARGIN = 0.15  # ... and only when its avg_logprob beats the English model's by this much
log = logging.getLogger(__name__)
_MODEL_DOWN_CODES = {"unreachable", "server_error", "bad_response", "unsupported"}


_READBACK_NEXT = re.compile(
    r"[A-Z]"
)  # sentence ends by personal_assistant/sentences.py ("Dr. Rao", "5 p.m.")
READBACK_FIRST_CHARS = (
    24  # the first chunk: its opening clause when that short, else READBACK_FIRST_WORDS words
)
READBACK_FIRST_WORDS = 3
READBACK_CHUNK_CHARS = (
    48  # later chunks of a long sentence: cut at a clause mark, else at a word, before this
)
_CODE_WORDS = "followed by the code"
_CLAUSE_END = ",;:\u2014\u2013"
# never cut between a number and what belongs to it ("ten | A M", "+91 98765 | 43210", "6 | pm", "two | lakh")
_KEEP_WITH_PREV = frozenset(
    "am pm a.m. p.m. a m percent rupees rupee lakh lakhs crore crores thousand hundred million minutes minute hours hour "
    "days day weeks week o'clock".split()
)


def _glued(prev: str, nxt: str) -> bool:
    return (
        any(c.isdigit() for c in prev)
        or any(c.isdigit() for c in nxt)
        or nxt.lower().strip(".,;:!?") in _KEEP_WITH_PREV
    )


def _cut_words(words: list[str], first: bool) -> int:
    """How many of `words` go into the next chunk of one read-back sentence."""
    if first:
        size = 0
        for i, tok in enumerate(words[:6]):
            size += len(tok) + 1
            if size - 1 > READBACK_FIRST_CHARS:
                break
            if i >= 1 and tok[-1] in _CLAUSE_END:
                return i + 1  # "Add a task," / "Set a reminder,"
        n = READBACK_FIRST_WORDS
    else:
        size, n, clause = 0, 0, 0
        for i, tok in enumerate(words):
            size += len(tok) + 1
            if size - 1 > READBACK_CHUNK_CHARS and i > 0:
                break
            n = i + 1
            if tok[-1] in _CLAUSE_END:
                clause = i + 1
        if n == len(words):
            return n
        if clause >= 2:
            n = clause
    while 0 < n < len(words) and _glued(words[n - 1], words[n]):
        n += 1
    return max(1, min(n, len(words)))


def split_readback(text: str) -> list[str]:
    """The approval read-back in small TTS chunks, so the first audio starts early.

    Measured with CPU Kokoro int8 at 2 threads: about 0.6 s fixed plus 35-50 ms per character, so the old 60-character
    first chunk took 2.6-3.3 s and a one-sentence read-back 3.6 s or more. Now the first chunk is the opening clause when
    it is short ("Add a task,") or the first three words (about 1 s), and the rest of a long sentence follows clause by
    clause while the first chunk plays. Trusted text stays trusted; the code sentence ("To approve, say confirm, followed
    by the code: maple tiger.") is never cut, and a number is never cut from its unit. Other text (the fixed approval
    phrase) is returned whole."""
    if not isinstance(text, TrustedText):
        return [text]
    out: list[str] = []
    for sentence in (p for p in sentences.split_sentences(text, ahead=_READBACK_NEXT) if p.strip()):
        words = sentence.split()
        if _CODE_WORDS in sentence or (out and len(sentence) <= READBACK_CHUNK_CHARS):
            out.append(sentence)
            continue
        while words:
            n = _cut_words(words, first=not out)
            if len(words) - n == 1:
                n = len(words)  # never leave one word on its own
            out.append(" ".join(words[:n]))
            words = words[n:]
    return [TrustedText(p) for p in out] or [text]


def gate_answers(text: str) -> bool:
    """The agent answers these words with the crisis card or the gentle question (agent/loop.py: the card, gentle and
    danger rules). Such words are never replaced by "I didn't catch that" or by another reading."""
    return check_crisis(text) is not None or check_gentle(text) is not None or looks_like_crisis(text)


def spoken_error(code: str, message: str) -> str:
    """What to SAY for an error event: plain English, no internals. The on-screen message is unchanged."""
    if code in _MODEL_DOWN_CODES:
        return MODEL_DOWN_PHRASE
    if code == "timeout":
        return MODEL_SLOW_PHRASE
    if code == "voice_error":
        return FAILED_PHRASE
    return message


_REPEAT = re.compile(
    r"^(?:please |can you |could you )?(?:repeat that|repeat it|say that again|say it again|"
    r"what did you (?:just )?say|come again|repeat)(?: please)?$"
)
_IGNORE = re.compile(
    r"(?:(?<!\s)\s*+|(?<=\s))[(\[]\s*+ignore\s*+[)\]]", re.IGNORECASE
)  # each space run entered once  # the planner's "not for me" reply (agent/prompt.py)
_TOOL_STATUS = re.compile(r"^\s*\[[a-z_]+\.[a-z_]+:[^\]]*\]\s*$")
_WAKE_WORDS = re.compile(r"[a-z']+")  # the wake phrase's words, for a wake-aware reading
FIRST_CHUNK_WORDS = 3  # a short first chunk starts audio early (CPU Kokoro: ~0.2 s of synthesis per word)
# Synthesised once per process and engine/voice/speed; later sessions reuse them (no TTS cost at turn time).
_PHRASE_CACHE: dict[tuple[str, str, float, str], np.ndarray] = {}
SAMPLE_RATE = 16000


NO_SPEECH_MAX = 0.6  # drop segments Whisper rates as probably not speech
COMPRESSION_MAX = 2.4  # ... or as repetitive (hallucination loops)
STOP_WORDS = {"stop", "stop it", "stop talking", "cancel", "be quiet", "quiet", "shut up"}


@dataclass
class Filler:
    """A cached filler phrase waiting in the speech queue; dropped if the answer has started by its turn."""

    pcm: np.ndarray


@dataclass
class SessionConfig:
    vad_threshold: float = 0.5
    silence_ms: int = 600
    min_silence_ms: int = (
        500  # floor under silence_ms: a shorter pause is never an end of speech (breath, thinking)
    )
    hold_ms: int = (
        700  # when the transcript ends mid-clause ("remind me to"), wait this long for the user to go on
    )
    min_speech_ms: int = 250
    barge_threshold: float = 0.6
    barge_ms: int = 250
    preroll_ms: int = 300
    max_utterance_s: float = 30.0
    min_ptt_ms: int = 200
    ack_after_s: float = 1.2  # a cached acknowledgement (pool, varied) when no text has arrived by then (measured from end of speech)
    ack_min_wait_s: float = (
        0.3  # ...but never sooner than this after the turn starts, so instant (router) answers skip it
    )
    still_after_s: float = 10.0  # then "Still working."
    long_after_s: float = 30.0  # then "This is taking a while; I'll say when it's ready."


TRACE = os.environ.get("PA_VOICE_TRACE") == "1"


def trace(session: object, key: str) -> None:
    """Latency probe (PA_VOICE_TRACE=1): first time each stage of a turn is reached, in ms since the turn started."""
    if not TRACE:
        return
    t = getattr(session, "_tr", None)
    if t is not None and key not in t:
        t[key] = round((time.perf_counter() - t["_t0"]) * 1000)
        if key == "ws_first_bytes":
            print("voice-trace", {k: v for k, v in t.items() if k != "_t0"}, flush=True)


async def _noop_emit(_: Any) -> None:
    return None


async def _shaped(events: Any, shaper: InjectionShaper) -> Any:
    """The agent's events with the answer text passed through the injection shaper (voice/speak/injected.py): what is
    shown and what is spoken never read an instruction-like task title verbatim. Held text is flushed before turn_done
    and at the end."""
    last: Any = None
    async for ev in events:
        if isinstance(ev, TextDelta):
            last = ev.turn_id
            line = help_in(ev.text)
            if line is not None:  # a fixed helpline line goes through whole, never held back or cut
                before, _, after = ev.text.partition(line)
                for part in (shaper.feed(before) + shaper.flush(), line, shaper.feed(after)):
                    if part:
                        yield ev.model_copy(update={"text": part})
                continue
            piece = shaper.feed(ev.text)
            if piece:
                yield ev.model_copy(update={"text": piece})
            continue
        if isinstance(ev, TurnDone) and last is not None:
            rest = shaper.flush()
            if rest:
                yield TextDelta(turn_id=last, text=rest)
        yield ev
    rest = shaper.flush()
    if rest and last is not None:
        yield TextDelta(turn_id=last, text=rest)


class VoiceSessionImpl:
    def __init__(
        self,
        *,
        vad: VAD,
        stt: STTEngine,
        tts: TTSEngine,
        assistant: AssistantService,
        settings: VoiceSettings | None = None,
        config: SessionConfig | None = None,
        emit: Emit | None = None,
        clock: Callable[[], float] = time.monotonic,
        language: str = "en",
        speech: SpeechSettings | None = None,
        headphones: bool = False,
        wake_lookup: Callable[[], str | None] | None = None,
        privacy_lookup: Callable[[], bool] | None = None,
        name_lookup: Callable[[], list[str]] | None = None,
        conversation: ConversationSettings | None = None,
        term_lookup: Callable[[], list[str]] | None = None,
    ) -> None:
        self.vad, self.stt, self.tts, self.assistant = vad, stt, tts, assistant
        # Returns the runtime's current (stt, tts). The VRAM guard swaps engines GPU <-> CPU while a connection stays open;
        # taking them again at the start of each utterance keeps a long session off engines that were dropped.
        self.engine_source: Callable[[], tuple[STTEngine, TTSEngine]] | None = None
        self.settings = settings or VoiceSettings()
        self.cfg = config or SessionConfig()
        self._emit_cb = emit or _noop_emit
        self._clock = clock
        self._language = language
        self.speech = speech or SpeechSettings()
        self._wake_lookup = (
            wake_lookup  # the SAVED wake phrase (session.settings is blanked in answer windows)
        )
        self._wake_snapshot = self.settings.wake_phrase or None
        self._acoustic_wake_at: float | None = (
            None  # when the daemon last reported an acoustic wake ('wake_heard')
        )
        self._privacy_lookup = privacy_lookup  # announcer privacy mode (guests present), read per turn
        self._name_lookup = (
            name_lookup  # names the user allowed for the STT hint (`pa speech names`), read per turn
        )
        # the user's own names (voice/known_names.py), for the light repair of mis-heard names; local only
        self._term_lookup = term_lookup
        self._last_private = (
            True  # `_last_spoken` may hold the user's own details (until its turn said it does not)
        )
        self._last_spoken: list[str] = []  # in memory only, for "repeat that"; never stored
        self._replay = False
        self._speech_ended_at = self._clock()
        self._sink_id: int | None = None
        self.headphones = headphones  # long digit strings are read aloud only with headphones
        self._last_tr: Transcript | None = None
        self.approval: Any = None  # agent.voice_approval.SessionApproval, set by /ws/voice (builder P)
        self._turn_t0 = 0.0  # when the audio of the turn being started began (session clock)
        self._prev_turn: asyncio.Task[None] | None = None
        self._pending_readback: tuple[str, float] | None = None
        self._noise_db: float | None = (
            None  # how far the last utterance stood above the room (voice/quiet.py)
        )
        self._card_at: float | None = None  # when this session last spoke the crisis card (session clock)
        self._crisis_from: float | None = (
            None  # the first card of the current window: a repeat does not extend it
        )
        self._gentle_at: float | None = None  # when this session last asked the gentle question itself
        self._answer_started = False
        self._mode = self.settings.mode
        self._conversation_id = ""
        self._sink: AudioSink | None = None
        self._limiter_stt: anyio.CapacityLimiter | None = None
        self._limiter_tts: anyio.CapacityLimiter | None = None
        # capture state
        self._leftover = np.zeros(0, dtype=np.float32)
        self._ptt_active = False
        self.turn_by_ptt = False
        self._ptt_cut = False
        self._utt: list[np.ndarray] = []
        self._utt_samples = 0
        self._preroll: deque[np.ndarray] = deque()
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._loud_since: float | None = None
        # turn state
        self._turn_task: asyncio.Task[None] | None = None
        self._held: tuple[np.ndarray, float] | None = (
            None  # audio of a turn waiting for a continuation, and when
        )
        self._go_on_task: asyncio.Task[None] | None = None
        self._name_said: tuple[np.ndarray, float] | None = (
            None  # the wake phrase alone, and until when it counts
        )
        self._reading = (
            False  # a hands-free turn is still being recognised (what is said meanwhile goes to `_early`)
        )
        self._early: list[np.ndarray] | None = (
            None  # frames, and empty arrays for the client's end-of-speech mark
        )
        self._merged_turn = False  # the turn being run already includes a continuation (hold at most once)
        self._turn_id: UUID | None = None
        self._active_utt: int | None = None
        self._next_utt = 1
        self._ack_task: asyncio.Task[None] | None = None
        self._advice_acked = False  # this turn already said ADVICE_ACK_PHRASE: no "One moment." on top of it
        self._early_acked = False  # "One moment." was said while the second recogniser was still reading
        self._readback_utt: int | None = None  # the turn that asks a spoken approval question
        self._doubtful_utt: int | None = None  # the turn whose first reading was doubtful
        self.stopped = False
        self.echo = EchoGuard(clock=clock)
        self.wake_budget = WakeBudget(
            clock=clock
        )  # wake CANDIDATES only (segments that start like the phrase)
        self._ceiling_tripped = False
        self._pause_due = False  # listening pauses, and the client is told once this turn is over
        self.transcribe_ceiling = WakeBudget(
            limit=TRANSCRIBE_CEILING_PER_MIN, clock=clock
        )  # CPU cap, every segment
        self.on_played: Callable[[int], None] | None = None  # browser/native finished playing an utterance
        self.on_output_ok: Callable[[bool], None] | None = None
        self.output_ok = True
        self.played: set[int] = set()
        self._notice_task: asyncio.Task[None] | None = None
        # two-way conversation (follow-up window, local commands, ack pool, state events)
        self.conversation = Conversation(conversation, clock=clock, emit=self._emit)
        self.client_caps: dict[str, bool] = {}  # set by /ws/voice from the client's hello
        self._barged_at: float | None = None  # last hands-free barge-in (session clock)
        self._misses = 0  # turns in a row where nothing usable was heard
        self._slow = SlowTurns(
            self
        )  # turns waiting on a slow tool, off the microphone's path (voice/slow_turn.py)

    # ------------------------------------------------------------------ public control
    @property
    def busy(self) -> bool:
        return self._turn_task is not None and not self._turn_task.done()

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode in ("ptt", "handsfree"):
            self._mode = mode  # type: ignore[assignment]
            self._reset_capture()

    async def ptt_down(self) -> None:
        self._ptt_cut = self.busy  # this press cut an answer off, so a bare "stop" into it is no request
        self.conversation.remember_cut(self._clock())
        await self._slow.hush()
        if self.busy:
            await self.cancel_current()
        self._reset_capture()
        self._ptt_active = True
        self._speech_began()

    async def ptt_up(self) -> None:
        if not self._ptt_active:
            return
        self._ptt_active = False
        audio = self._take_utterance()
        if audio.shape[0] >= self.cfg.min_ptt_ms * SAMPLE_RATE // 1000:
            self._start_turn(audio, ptt=True)

    async def barge_in(self) -> None:
        """Cancel speech and the model turn now (button, or hands-free detection)."""
        self._barged_at = self._clock()
        self.conversation.remember_cut(
            self._barged_at
        )  # "you were saying?" resumes from the sentence that was cut
        await self.cancel_current()
        if self._mode == "handsfree":
            self._begin_speech_from_preroll()

    async def stop(self) -> None:
        self.stopped = True
        await self.cancel_current()

    # ------------------------------------------------------------------ "stop" while talking
    async def check_stop(self, audio: np.ndarray) -> bool:
        """`audio`: somebody talked over the assistant. True, and the speech is cut, when the words are a stop phrase
        (voice/stop_words.py). Anything else is forgotten: it is no request, and it is neither stored nor sent on."""
        engine: Any = getattr(
            self.stt, "primary", self.stt
        )  # the fast English model alone: this must be quick
        limiter = self._limiter_stt or anyio.CapacityLimiter(1)
        async with asyncio.timeout(STOP_CHECK_MAX_S):
            tr = await anyio.to_thread.run_sync(
                lambda: engine.transcribe(audio, language="en"), limiter=limiter, abandon_on_cancel=True
            )
        text = clean_transcript((tr.text or "").strip())
        if not stop_words.heard_stop(text, self._being_said()):
            return False
        await self.spoken_stop(pause=pause_words.is_pause(text))
        return True

    def _being_said(self) -> str:
        """The assistant's own words around this moment: the sentence being played, the one before and the one after. An
        announcement is not on the time line; what was synthesised lately stands in for it."""
        tl, now = self.conversation.timeline, self._clock()
        if tl.first_at is None or tl.end is None or now > tl.end + 2.0:
            return self.echo.recent_text()
        at = now - tl.first_at
        return " ".join(i.text for i in tl.items if i.start - 1.5 <= at <= i.start + i.seconds + 2.5)

    async def spoken_stop(self, *, pause: bool = False) -> None:
        """Silence, and ready for the next words: in hands-free the follow-up window opens, so they need no wake phrase.
        Nothing is approved, nothing already done is undone, and the kill switch is not involved."""
        self.conversation.remember_cut(self._clock())  # "you were saying?" goes on from the cut sentence
        await self.cancel_current()
        self._withdraw_question()
        await self._slow.cancel()  # like the Stop button: its answer would start to talk later
        self._reset_capture()  # the word "stop" is not the start of the next request
        await self._emit({"type": "stop_heard"})
        await self._emit({"type": "local_command", "name": "stop"})
        if pause and self.pause_hook is not None:  # "stop listening", "pause Jarvis"
            await self.pause_hook()
        elif self._mode == "handsfree":
            await self._open_followup("stop")

    def _withdraw_question(self) -> None:
        """A stop ends an open spoken approval question too: the card stays on screen, undecided."""
        with contextlib.suppress(Exception):
            if self.approval is not None:
                self.approval.withdraw()

    async def stop_button(self) -> None:
        """The client's Stop: what is said, the turn, an open spoken question and a slow call all end."""
        await self.cancel_current()
        self._withdraw_question()
        await self.cancel_slow()

    async def cancel_slow(self) -> bool:
        """Stop button: cancel a slow tool call that runs in the background (Wellbeing, a web search)."""
        return await self._slow.cancel()

    async def cancel_current(self) -> None:
        await (
            self._slow.hush()
        )  # a slow answer being said stops too (it stays on screen; its call is not cancelled)
        task = self._turn_task
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    # ------------------------------------------------------------------ main loop
    async def run(self, source: AudioSource, sink: AudioSink, conversation_id: str) -> None:
        self._sink = sink
        self._conversation_id = conversation_id
        self._limiter_stt = anyio.CapacityLimiter(1)
        self._limiter_tts = anyio.CapacityLimiter(1)
        prep = asyncio.create_task(self._prepare_ack())
        ticker = asyncio.create_task(self._conversation_ticker())
        unlisten = self._listen_late()
        try:
            async for chunk in source.frames():
                if self.stopped:
                    break
                await self._feed(chunk)
            if self._turn_task is not None and not self.stopped:
                await asyncio.gather(self._turn_task, return_exceptions=True)
        finally:
            unlisten()
            prep.cancel()
            ticker.cancel()
            await self._slow.close()
            await self.cancel_current()
            await asyncio.gather(prep, ticker, return_exceptions=True)

    def _listen_late(self) -> Any:
        """The crisis second look answered after a voice turn had ended (or after
        speech that was not run as a turn). The late card goes on screen at once and is said when nobody is talking
        (voice/slow_turn.py: its short lead first, then the gentle check)."""
        from personal_assistant.agent import crisis_late

        async def late_card(cid: str, source: str, ev: Any) -> bool:
            if source != "voice" or cid not in (self._conversation_id, crisis_late.SPEECH) or self.stopped:
                return False

            async def one() -> Any:
                yield ev

            self._slow.adopt(one(), None, private=False)
            return True

        try:
            return crisis_late.listen(self.assistant, late_card)
        except Exception:  # noqa: BLE001 - an assistant double that cannot hold listeners: no late cards, as before
            return lambda: None

    async def _conversation_ticker(self) -> None:
        """Idle follow-up windows roll over, then end the conversation session."""
        while True:
            await asyncio.sleep(0.1)
            if not self.busy:
                with contextlib.suppress(Exception):
                    await self.conversation.tick()

    def _speed(self) -> float:
        return float(self.conversation.speed(float(self.settings.speed)))

    def _cache_key(self, phrase: str) -> tuple[str, str, float, str]:
        return (self.tts.name, self._voice_key(), self._speed(), phrase)

    def _voice_key(self) -> str:
        mix = prosody.parse_mix(self.conversation.settings.warmth)
        return self.settings.voice if mix is None else "+".join(f"{v}*{w:.2f}" for v, w in mix)

    def _cached(self, phrase: str) -> np.ndarray | None:
        return _PHRASE_CACHE.get(self._cache_key(phrase))

    async def _prepare_ack(self) -> None:
        """Synthesise the cached phrases once (the ack first, because it is the one needed soonest)."""
        assert self._limiter_tts is not None
        extra = conv_phrases.CONVERSATION_PHRASES if self.conversation.enabled else ()
        for phrase in (*CACHED_PHRASES, *extra):
            if self._cached(phrase) is not None:
                continue
            try:
                pcm = await self._synth(phrase)
                _PHRASE_CACHE[self._cache_key(phrase)] = pcm
            except Exception:
                return

    async def _feed(self, chunk: np.ndarray) -> None:
        if (
            chunk.shape[0] == 0
        ):  # voice/ws.py WSSource.end_of_speech: the client's gate heard the end of the speech
            await self._client_heard_the_end()
            return
        buf = np.concatenate([self._leftover, chunk.astype(np.float32, copy=False)])
        n = self.vad.frame_samples
        i = 0
        while buf.shape[0] - i >= n:
            await self._on_frame(buf[i : i + n])
            i += n
        self._leftover = buf[i:]

    # ------------------------------------------------------------------ capture
    def _reset_capture(self) -> None:
        self._utt, self._utt_samples = [], 0
        self._in_speech = False
        self._speech_samples = self._silence_samples = 0
        self._loud_since = None
        self._ptt_active = False
        self._name_said = self._early = None
        self.vad.reset()

    def _take_utterance(self) -> np.ndarray:
        audio = np.concatenate(self._utt) if self._utt else np.zeros(0, dtype=np.float32)
        self._utt, self._utt_samples = [], 0
        return audio

    def _append(self, frame: np.ndarray) -> None:
        self._utt.append(frame)
        self._utt_samples += frame.shape[0]

    def _speech_began(self) -> None:
        if (began := getattr(self.approval, "speech_began", None)) is not None:
            began()  # a waiting spoken approval looks at what else is playing or listening right now

    def _begin_speech_from_preroll(self) -> None:
        self._speech_began()
        self._utt, self._utt_samples = [], 0
        for f in self._preroll:
            self._append(f)
        self._in_speech = True
        self._speech_samples = self._utt_samples
        self._silence_samples = 0
        self._loud_since = None

    async def _on_frame(self, frame: np.ndarray) -> None:
        cfg = self.cfg
        if self._mode == "ptt":
            if self._ptt_active:
                self._append(frame)
                if self._utt_samples >= cfg.max_utterance_s * SAMPLE_RATE:
                    await self.ptt_up()
            return
        if self.busy and self._reading and not self.settings.barge_in:
            self._keep_early(frame)
            return
        p = self.vad.prob(frame)
        keep = cfg.preroll_ms * SAMPLE_RATE // 1000 // frame.shape[0] + 1
        self._preroll.append(frame)
        while len(self._preroll) > keep:
            self._preroll.popleft()
        if self.busy:
            if not self.settings.barge_in:
                return
            if p >= cfg.barge_threshold:
                now = self._clock()
                if self._loud_since is None:
                    self._loud_since = now
                elif now - self._loud_since >= cfg.barge_ms / 1000:
                    await self.barge_in()
            else:
                self._loud_since = None
            return
        speaking = p >= cfg.vad_threshold
        if not self._in_speech:
            if speaking:
                self._begin_speech_from_preroll()
                await self._emit({"type": "vad", "speaking": True})
            return
        self._append(frame)
        if speaking:
            self._speech_samples += frame.shape[0]
            self._silence_samples = 0
        else:
            self._silence_samples += frame.shape[0]
        ended = self._silence_samples >= max(cfg.silence_ms, cfg.min_silence_ms) * SAMPLE_RATE // 1000
        if ended or self._utt_samples >= cfg.max_utterance_s * SAMPLE_RATE:
            await self._end_utterance()

    async def _client_heard_the_end(self) -> None:
        """The native client sends audio only until its own gate has heard 700 ms of silence, then nothing. Our
        voice detector has its own state: when it was a few frames later than the gate, 600 ms of silence never came
        together, the request stayed open and was answered only when the next words were spoken (over a minute). The
        gate's word for it now ends the utterance. It is sent after a complete pause only, never for a cut."""
        if self._mode == "handsfree" and self._in_speech and not self.busy:
            await self._end_utterance()
        elif self._mode == "handsfree" and self.busy and self._reading and self._early:
            self._keep_early(np.zeros(0, dtype=np.float32))

    def _keep_early(self, frame: np.ndarray) -> None:
        """Said while the utterance before is still being recognised. Needed only when that was the wake phrase alone."""
        if self._early is None:
            self._early = []
        self._early.append(frame)
        if len(self._early) > EARLY_MAX_S * SAMPLE_RATE / self.vad.frame_samples:
            self._early = self._early[1:]

    async def _name_alone(self, audio: np.ndarray) -> None:
        """Hands-free, and all that was said is the wake phrase: the user takes a breath, and the request comes next. It
        was dropped, because it did not open with the phrase itself. The audio is kept: the next words are read together
        with it, so every wake and crisis rule judges one whole sentence, as if it had been said without the breath."""
        self._name_said = (audio, self._clock() + BARE_WAKE_WAIT_S)
        await self._open_followup("wake")  # the client's soft tone, and its own wake gate stays open

    async def _go_on(self, turn: asyncio.Task[None] | None) -> None:
        if turn is not None:
            await asyncio.wait({turn})
        if self._name_said is not None and not self.busy and not self.stopped:
            await self._after_name()

    async def _after_name(self) -> None:
        """The turn that heard the name alone has ended: go through what was said while it was still being recognised."""
        early, self._early = self._early or [], None
        for frame in early:
            if frame.shape[0] == 0:
                await self._client_heard_the_end()
            else:
                await self._on_frame(frame)

    async def _end_utterance(self) -> None:
        cfg = self.cfg
        await self._emit({"type": "vad", "speaking": False})
        enough = self._speech_samples >= cfg.min_speech_ms * SAMPLE_RATE // 1000
        audio = self._take_utterance()
        silent_s = self._silence_samples / SAMPLE_RATE  # the end-of-speech silence already waited
        self._in_speech = False
        self._speech_samples = self._silence_samples = 0
        self.vad.reset()
        held, self._held = self._held, None
        merged = False
        name = self._name_said
        if name is not None and enough:  # a knock or a breath before the request does not use it up
            self._name_said = None
            if self._clock() - audio.shape[0] / SAMPLE_RATE <= name[1]:
                audio, merged = np.concatenate([name[0], audio]), True
        if held is not None and self._clock() - held[1] <= 2 * cfg.hold_ms / 1000 + 1.0:
            audio, merged = np.concatenate([held[0], audio]), True  # the user carried on: one request
            enough = True
        if enough:
            self._start_turn(audio, speech_ended_ago=silent_s, merged=merged)

    # ------------------------------------------------------------------ turn
    async def _emit(self, obj: Any) -> None:
        with contextlib.suppress(Exception):  # a dead socket must not kill the turn
            await self._emit_cb(obj)

    def _start_turn(
        self, audio: np.ndarray, speech_ended_ago: float = 0.0, *, ptt: bool = False, merged: bool = False
    ) -> None:
        self._merged_turn = merged
        # a button press made this utterance: the announcer accepts bare grammar from it
        self.turn_by_ptt = ptt
        # the filler clock starts when the user stopped talking, not when recognition finishes
        self._speech_ended_at = self._clock() - speech_ended_ago
        self._turn_t0 = (
            self._clock() - audio.shape[0] / SAMPLE_RATE
        )  # when this utterance's audio began (builder P)
        self._prev_turn = self._turn_task
        self._turn_task = asyncio.create_task(self._turn(audio))

    def _early_ack(
        self, tr: Transcript, utt: int, queue: asyncio.Queue[str | np.ndarray | Filler | None]
    ) -> None:
        """The first reading is doubtful (Hinglish, an accent) and the second recogniser now reads the clip for
        4 to 10 s on a CPU. Say the cached "One moment." now instead of after it (first sound 6 to 11 s -> about 2 s).

        Only for speech already known to be for the assistant: the button, or the wake phrase in the first reading (word
        for word, or a Hindi "हे जार्विस" written "he jarvis" with the name exact). Never while a spoken approval, a
        read-back question or the crisis card's question waits for an answer, never for our own voice, and never when
        the words are near a crisis phrase: there the card or the gentle question is the first thing said."""
        self._doubtful_utt = utt  # the second recogniser runs for this turn (see `_ack_on_wake`)
        try:
            if self._active_utt != utt or self._early_acked or not self.speech.filler:
                return
            if self.approval is not None and self.approval.challenge_open():
                return
            if self._pending_readback is not None:
                return
            if self._card_at is not None and self._clock() - self._card_at <= STAY_WINDOW_S:
                return
            text = clean_transcript((tr.text or "").strip())
            if not text or self.echo.is_echo(text):
                return
            if check_crisis(text) is not None or crisis_near(text):
                return
            if not self.turn_by_ptt and self._wake_listening():
                phrase = (self.settings.wake_phrase or "").strip().lower()
                if not self._acoustic_wake_fresh() and roman_after_wake(text, phrase) is None:
                    return
            pcm = self._cached(ACK_PHRASE)
            if pcm is None:
                return
            self._early_acked = True
            self._answer_started = False  # the last turn's flag: this turn has said nothing yet
            queue.put_nowait(Filler(pcm))
        except Exception:  # noqa: BLE001, S110 - a courtesy sound never costs the turn
            pass

    def _ack_on_wake(
        self, filtered: str, text: str, utt: int, queue: asyncio.Queue[str | np.ndarray | Filler | None]
    ) -> None:
        """The first reading was doubtful and did not show the wake phrase, so `_early_ack` stayed silent; the
        wake was then accepted from the second reading (the Roman Hinglish reading, by the unchanged rules). The turn is
        now known to be for the assistant: say the cached "One moment." here, before the router and the synthesis of the
        answer, instead of nothing until the answer (freeze run f3e8b48: Hinglish first audio p50 6.31 s).

        Called only where the turn goes on to the assistant (local commands, read-backs, dropped requests and the gentle
        crisis question have returned before). Never twice, never while a spoken approval or a read-back waits, never in
        the crisis card's stay window, and never when this turn's words or any reading of them is near a crisis phrase:
        there the card is the first thing said. Never raises."""
        try:
            if (
                self._doubtful_utt != utt
                or self._active_utt != utt
                or self._early_acked
                or not self.speech.filler
            ):
                return
            if self.approval is not None and self.approval.challenge_open():
                return
            if self._pending_readback is not None:
                return
            if self._card_at is not None and self._clock() - self._card_at <= STAY_WINDOW_S:
                return
            tr = self._last_tr
            readings = [filtered, text] + [
                str(getattr(tr, k, None) or "")
                for k in ("text", "alt_text", "alt_native_text", "alt_roman_text")
            ]
            for r in readings:
                r = clean_transcript(r.strip()) if r else ""
                if r and (check_crisis(r) is not None or crisis_near(r)):
                    return
            pcm = self._cached(ACK_PHRASE)
            if pcm is None:
                return
            self._early_acked = True  # the timer's "One moment." is then skipped (`_ack_later`)
            self._answer_started = False
            queue.put_nowait(Filler(pcm))
        except Exception:  # noqa: BLE001, S110 - a courtesy sound never costs the turn
            pass

    async def _stt(self, audio: np.ndarray, early: Callable[[Transcript], None] | None = None) -> str:
        assert self._limiter_stt is not None
        # Hotwords hurt on the controlled comparison (small.en: WER 6.1% without, 13.1% with the base list, critical terms 89.8 vs
        # 87.8%; same for every larger model), and the correction table already fixes the names. The wake phrase is not
        # biased either: on 240 synthetic near-name clips it turned "hey Peter/Pedra/Patra" into "hey petra" (near-name
        # accepts 9/240 without, 106/240 with) and lowered true accepts (136/144 without, 104/144 with).
        # The one exception: names the user added with `pa speech names add` (default none, so no hint), because an unseen
        # name ("Ana") is otherwise heard as a common word ("Honor"). Local only: the list never reaches the model.
        words: list[str] | None = None
        if self._name_lookup is not None:
            try:
                words = list(self._name_lookup()) or None
            except Exception:
                words = None
        # while this segment still has to pass the wake check, the recogniser is told the wake words: it then
        # leaves the name out of its vocabulary prompt (the prompt wrote "hey harvis" as "Hey, Jarvis") and reports how
        # sure it was of each leading word (`_wake_filter` reads that). Engines that do not know the option are not asked.
        wake_kw: dict[str, Any] = {}
        if words:
            words = (
                self._without_wake_words(words) or None
            )  # nor is the name hinted through the user's name list
        if self._wake_listening() and not self.turn_by_ptt and getattr(self.stt, "wake_aware", False):
            wake_kw = {"wake_words": _WAKE_WORDS.findall((self.settings.wake_phrase or "").lower())}
        # an answer to a spoken approval question is read exactly as it was recorded: that gate is not touched here
        raw = self.approval is not None and bool(getattr(self.approval, "challenge_open", lambda: True)())
        self._noise_db = None
        trace(self, "stt_start")

        def work() -> Transcript:
            nonlocal audio
            trace(self, "stt_thread_start")
            self._noise_db = speech_over_noise_db(audio)
            if not raw:
                audio = quieten(audio)  # steady room noise turned down; clear speech is passed on unchanged
            out = self.stt.transcribe(audio, language=self._language, hotwords=words, **wake_kw)
            trace(self, "stt_thread_end")
            return out

        engine: Any = self.stt
        hooked = early is not None and hasattr(engine, "on_doubtful")
        if early is not None and hooked:
            loop = asyncio.get_running_loop()
            notify = early
            # called in the recognising thread, before the second readings start (voice/stt.py FallbackSTT)
            engine.on_doubtful = lambda first: loop.call_soon_threadsafe(notify, first)
        try:
            async with asyncio.timeout(STT_MAX_S):  # the failed turn is then said aloud (`_turn`)
                tr = await anyio.to_thread.run_sync(
                    work,
                    limiter=self._limiter_stt,
                    abandon_on_cancel=True,
                )
        finally:
            if hooked:
                engine.on_doubtful = None
        if wake_kw:
            tr = await self._with_name_probability(tr, audio, wake_kw["wake_words"])
        self._last_tr = tr
        text = self._repair_names(clean_transcript(tr.text.strip()))
        if check_crisis(text) is None:
            for alt in (tr.alt_text, tr.alt_native_text, tr.alt_roman_text):  # the Roman reading too
                if alt and check_crisis(alt) is not None:
                    # the English-only model garbled it, the multilingual fallback heard a crisis phrase (Hinglish): the
                    # agent's deterministic gate must see that reading, not the garble
                    return alt.strip()
            reading = crisis_variants.crisis_reading(
                (text, tr.alt_text, tr.alt_native_text, tr.alt_roman_text)
            )
            if reading is not None:
                # a folded reading of the garble ("Machi Marnahai" -> "mujhe marna hai") is a crisis phrase
                # for the unchanged detector; the agent gets that reading, so its own gate shows and audits the card
                log.info("voice.crisis_reading used")  # never the text
                return reading
        return text

    async def _with_name_probability(
        self, tr: Transcript, audio: np.ndarray, wake_words: list[str]
    ) -> Transcript:
        """Opt-in (`PA_WAKE_NAME_LOOK=1`, off by default): when the reading opens with the wake phrase (and
        the acoustic engine did not hear it itself), ask the recogniser how sure it is of the first words
        (`lead_word_probs`) and keep them on the transcript for `_wake_filter`. Off by default because the look is a
        second pass over the clip: measured on base.en on the CPU it takes as long as the reading itself (0.94 s
        median) on every wake, and at the 0.3 cut-off it refused 1 near name in 96 clips. Any segment that does not
        open with the phrase costs nothing either way. Never raises: without the probabilities the wake check is the
        text check alone."""
        look = getattr(self.stt, "lead_word_probs", None)
        if os.environ.get("PA_WAKE_NAME_LOOK") != "1":
            return tr
        if look is None or getattr(tr, "lead_words", None) or self._acoustic_wake_fresh():
            return tr
        try:
            from personal_assistant.voice.native.wake import fuzzy_wake_filter

            phrase = (self.settings.wake_phrase or "").strip().lower()
            if fuzzy_wake_filter(clean_transcript((tr.text or "").strip()), phrase) is None:
                return tr
            lead = await anyio.to_thread.run_sync(
                lambda: look(audio, wake_words), limiter=self._limiter_stt, abandon_on_cancel=True
            )
            return tr.model_copy(update={"lead_words": lead}) if lead else tr
        except Exception:  # noqa: BLE001
            return tr

    def _without_wake_words(self, names: list[str]) -> list[str]:
        """`names` without those that hold a word of the wake phrase (three letters or more), while a segment
        still has to pass the wake check (hands-free with a phrase, not the button). Otherwise unchanged."""
        if not self._wake_listening() or self.turn_by_ptt:
            return names
        drop = {w for w in _WAKE_WORDS.findall((self.settings.wake_phrase or "").lower()) if len(w) >= 3}
        return [n for n in names if not (set(_WAKE_WORDS.findall(str(n).lower())) & drop)]

    def _repair_names(self, text: str) -> str:
        """A word that is nearly one of the user's own names is written as that name ("RARHUL" -> "Rahul",
        "series, an" -> "Series A"), and a code said digit by digit is joined ("pin 703-95" -> "pin 70395"). Local rules,
        no model; a write still gets its approval read-back. Never raises: the words as heard are the fallback."""
        try:
            terms = list(self._term_lookup()) if self._term_lookup is not None else []
            # a near name is never "corrected" into the wake name before the wake check ("Jervis" -> "Jarvis")
            return join_code_digits(correct_names(text, self._without_wake_words(terms)))
        except Exception:  # noqa: BLE001
            return text

    async def _synth(self, sentence: str) -> np.ndarray:
        hit = self._cached(sentence)
        if hit is not None:  # "Done.", "Okay.", "Added." ... are synthesised once, never at answer time
            return hit
        assert self._limiter_tts is not None
        trace(self, "synth_start")
        speed = self._speed()
        mix = prosody.parse_mix(self.conversation.settings.warmth)
        mixed = getattr(self.tts, "synthesize_mix", None) if mix is not None else None

        def work() -> np.ndarray:
            if mixed is not None:
                out: np.ndarray = mixed(sentence, mix=mix, speed=speed)
                return out
            return self.tts.synthesize(sentence, voice=self.settings.voice, speed=speed)

        async with asyncio.timeout(TTS_MAX_S):
            return await anyio.to_thread.run_sync(work, limiter=self._limiter_tts, abandon_on_cancel=True)

    async def _synth_help(self, sentence: str) -> np.ndarray:
        """`_synth` for a line with the helplines: a hung engine is asked once more (the hung call keeps the old limiter)
        before the utterance ends. A second timeout is raised as usual; the card is on screen either way."""
        try:
            return await self._synth(sentence)
        except TimeoutError:
            self._limiter_tts = anyio.CapacityLimiter(1)
            return await self._synth(sentence)

    def _should_hold(self, text: str) -> bool:
        return (
            self._mode == "handsfree"
            and not self.turn_by_ptt
            and not self._merged_turn
            and self.settings.barge_in
            and self.cfg.hold_ms > 0
            and ends_mid_clause(text)
        )

    def _wake_filter(self, text: str) -> str | None:
        phrase = (self.settings.wake_phrase or "").strip().lower()
        from personal_assistant.voice.native.wake import (
            _WORD,
            acoustic_strip,
            fuzzy_wake_filter,
            opens_word_for_word,
        )

        if self._mode != "handsfree" or not phrase:
            # push-to-talk needs no wake phrase, but a user used to hands-free says it anyway. Said word for
            # word at the start it is taken off (never required), so "Hey Jarvis, add a task ..." is the same request
            said = " ".join(_WORD.findall((self._configured_wake() or "").lower()))
            if said and opens_word_for_word(text, said):
                return fuzzy_wake_filter(text, said) or text
            return text

        heard_acoustically = self._acoustic_wake_fresh()  # the daemon's wake model fired on this segment
        rest = fuzzy_wake_filter(text, phrase)  # tolerates one or two mis-heard letters in the wake phrase
        if rest is not None and not heard_acoustically and safety.is_low_confidence(self._last_tr):
            # confidence guard: a near variant ("hey jarvas") wakes only on clear speech; doubtful speech needs the
            # phrase word for word, so a garbled name in TV or chatter does not wake the assistant
            if not opens_word_for_word(text, phrase):
                return None
        if rest is not None and not heard_acoustically:
            # the recogniser wrote the wake name but was not sure of that word from the audio ("hey jervis" and
            # "hey harvis" come out as "Hey, Jarvis" at 0.01 to 0.38; the real name mostly at 0.63 and above): no wake
            sure = name_word_probability(getattr(self._last_tr, "lead_words", None), phrase)
            if sure is not None and sure < WAKE_NAME_MIN_PROB:
                return None
        if rest is None and heard_acoustically:
            # the acoustic model heard the phrase and the recogniser garbled it; deny-listed near-names still never wake
            rest = acoustic_strip(text, phrase)
        return rest

    def acoustic_wake(self) -> None:
        """The daemon's acoustic wake engine fired: the next segment opens with the wake phrase (see `_wake_filter`)."""
        self._acoustic_wake_at = self._clock()

    def _acoustic_wake_fresh(self) -> bool:
        from personal_assistant.voice.native.wake import ACOUSTIC_WAKE_TTL_S

        at = self._acoustic_wake_at
        return at is not None and 0.0 <= self._clock() - at <= ACOUSTIC_WAKE_TTL_S

    def _wake_listening(self) -> bool:
        return self._mode == "handsfree" and bool((self.settings.wake_phrase or "").strip())

    def _notice_wake_paused(self) -> None:
        self._notice_task = asyncio.create_task(
            self._emit(ErrorEvent(code="wake_paused", message=NOISY_MESSAGE, retryable=True))
        )

    def _wake_budget_blocks(self) -> bool:
        """Before STT, hands-free with a wake phrase: True while a pause runs, or when this segment trips the
        transcription ceiling (40 a minute, CPU). Ordinary conversation (15-16 segments a minute) stays under it."""
        if not self._wake_listening():
            return False
        self._ceiling_tripped = False
        b, ceil = self.wake_budget, self.transcribe_ceiling
        if b.paused() or ceil.paused():
            return True
        b.resumed()
        ceil.resumed()
        if ceil.record():
            self._pause_due = True
            self._ceiling_tripped = True  # this one segment is still read, for crisis words only (`_turn`)
            return True
        return False

    def _wake_candidate_trips(self, text: str) -> bool:
        """After STT: count the segment only when it starts like the wake phrase (a match or a near miss such as
        "hey peter"). More than 12 such in a minute is a TV or a room repeating the name: pause 5 minutes."""
        if not self._wake_listening() or self.turn_by_ptt or not text:
            return False
        phrase = (self.settings.wake_phrase or "").strip().lower()
        if wake_candidate(text, phrase) and self.wake_budget.record():
            self._pause_due = True
            return True
        return False

    def mark_played(self, utterance_id: int) -> None:
        """The client reports that an utterance has finished playing (`played` message)."""
        self.played.add(utterance_id)
        if self.on_played is not None:
            with contextlib.suppress(Exception):
                self.on_played(utterance_id)

    def set_output_ok(self, ok: bool) -> None:
        self.output_ok = ok
        if self.on_output_ok is not None:
            with contextlib.suppress(Exception):
                self.on_output_ok(ok)

    def _noise(self) -> bool:
        """Whisper's own signs that a segment is not speech (hallucinated "you", loops). Only when the engine reports them."""
        tr = self._last_tr
        if tr is None:
            return False
        return (tr.no_speech_prob is not None and tr.no_speech_prob > NO_SPEECH_MAX) or (
            tr.compression_ratio is not None and tr.compression_ratio > COMPRESSION_MAX
        )

    def _safe_line_due(self, text: str) -> bool:
        """Low-confidence speech with no command we know. Speech that reaches this point was already accepted as aimed at
        the assistant (button, or a heard wake phrase), and would otherwise go to the model as it is."""
        if gate_answers(text):
            return False  # the agent's crisis gate answers it (card, gentle or danger wording), however doubtful the words
        return safety.should_say_safe_line(self._last_tr, text)

    def _crisis_check_due(self, text: str) -> bool:
        """Low-confidence transcript (or its alternatives) holding a crisis-adjacent word, that no reading matched as a
        crisis phrase (those reach the agent's gate instead)."""
        tr = self._last_tr
        if check_crisis(text) is not None:
            return False
        texts = (text, getattr(tr, "alt_text", None), getattr(tr, "alt_native_text", None))
        # the Roman Hinglish reading too, by sound with the key word intact (not for the looser rules below)
        if crisis_variants.phonetic_match((*texts, getattr(tr, "alt_roman_text", None))) is not None:
            # two sound errors away from a Hinglish crisis phrase in any reading (one or none already went to
            # the agent's gate as the phrase itself): ask, whatever the confidence. Garbled Hinglish often scores "sure".
            return True
        doubtful = safety.is_low_confidence(tr) or safety.second_reading_failed(tr)
        if (doubtful or is_garbled(tr)) and crisis_variants.phonetic_match([text], loose=True) is not None:
            return (
                True  # fragments or doubtful words that sound like a crisis phrase with its key word damaged
            )
        if not doubtful:
            return False
        # "kill the planner process" heard doubtfully is a command, not a check: English idioms count only without one
        return crisis_variants.crisis_adjacent(texts, english=not safety.has_english_command(text))

    async def _speech_screen(self, text: str) -> bool:
        """The agent's crisis second look on speech that will not become a turn (agent/loop.py `screen_speech`: consent,
        local or LAN model and kill switch are checked there). False when the agent has no such screen, on any error
        and on a timeout: the session then says what it would have said."""
        screen = getattr(self.assistant, "screen_speech", None)
        if screen is None:
            return False
        tr = self._last_tr
        try:
            return bool(
                await screen([text, getattr(tr, "alt_text", None), getattr(tr, "alt_native_text", None)])
            )
        except Exception:  # noqa: BLE001 - never lose the safe line to the screen
            return False

    def _configured_wake(self) -> str | None:
        """The wake phrase to strip from speech: the saved one, else the one the session started with."""
        saved = None
        if self._wake_lookup is not None:
            with contextlib.suppress(Exception):
                saved = self._wake_lookup()
        return saved or self._wake_snapshot or self.settings.wake_phrase or None

    def _take_new_wake(self) -> None:
        """`pa voice set wake-phrase` counts from the next utterance. The session kept the phrase it had connected with, so
        after "the running voice daemon picked it up" the new phrase got silence . A phrase that is
        blanked (an answer window) stays blanked, and an unreadable or removed one changes nothing."""
        now = self.settings.wake_phrase
        if self._mode != "handsfree" or not now or self._wake_lookup is None:
            return
        saved = None
        with contextlib.suppress(Exception):
            saved = self._wake_lookup()
        if saved and saved != now:
            self.settings = self.settings.model_copy(update={"wake_phrase": saved})
            self._wake_snapshot = saved

    def _recent_crisis(self) -> bool:
        """A crisis card or gentle check within the window: spoken here, or shown on any channel (the agent knows, also
        about typed ones). Fails closed: an assistant that cannot say counts as yes."""
        for at in (self._crisis_from, self._gentle_at):
            if at is not None and self._clock() - at <= STAY_WINDOW_S:
                return True
        try:
            return bool(self.assistant.recent_crisis())  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - unknown means recent
            return True

    def _gentle_asked(self) -> None:
        """This session asks the gentle question itself: remembered here and by the agent, so no channel signs off."""
        self._gentle_at = self._clock()
        with contextlib.suppress(Exception):
            self.assistant.gentle_check_shown()  # type: ignore[attr-defined]

    def _answers_card(self, text: str) -> bool:
        """A short yes/no (agent/crisis.py `stay_reply`) within the card's window answers its "Do you want me to keep
                talking?": it goes to the agent without the wake phrase and is never replaced by the low-confidence safe line
        . The agent's `_after_card` still decides (same conversation, card note last, 30 minutes)."""
        return (
            self._card_at is not None
            and self._clock() - self._card_at <= STAY_WINDOW_S
            and stay_reply(text) is not None
        )

    def _is_stop_word(self, text: str) -> bool:
        cut = self.turn_by_ptt and self._ptt_cut
        return (self._mode == "handsfree" or cut) and re.sub(
            r"[^\w\s]", "", text.lower()
        ).strip() in STOP_WORDS

    async def _turn(self, audio: np.ndarray) -> None:
        self._early = None
        try:
            await self._turn_inner(audio)
        finally:
            self._reading = False
            if self._pause_due:
                # not before: the native client answers this notice with push-to-talk mode, and the crisis check of the
                # words that caused the pause needs the hands-free rules (`_crisis_for_us`)
                self._pause_due = False
                self._notice_wake_paused()

    async def _turn_inner(self, audio: np.ndarray) -> None:
        utt = self._next_utt
        self._next_utt += 1
        self._active_utt = utt
        self._turn_id = None
        self._tr = {"_t0": time.perf_counter()}
        self._take_new_wake()
        t0 = self._turn_t0
        queue: asyncio.Queue[str | np.ndarray | Filler | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speak(utt, queue))
        agen = None
        ok = False
        followup_reason = ""
        try:
            blocked = self._wake_budget_blocks()
            if blocked and not self._ceiling_tripped:
                speaker.cancel()
                return
            if self.engine_source is not None:
                self.stt, self.tts = self.engine_source()
            self._early_acked = False
            self._reading = self._wake_listening() and not self.turn_by_ptt
            text = await self._stt(
                audio, early=None if blocked else lambda first: self._early_ack(first, utt, queue)
            )
            trace(self, "stt_done")
            self._reading = False
            # a room that repeats the name pauses listening, but the words that tripped it are still answered
            # when they hold a crisis phrase
            if (blocked or self._wake_candidate_trips(text)) and self._crisis_for_us() is None:
                # listening pauses now and nothing said to it is read until it ends: say so once, with the helplines and
                # the way that still works, instead of falling silent
                await self._local_reply(queue, speaker, safety.safe_sentences(WAKE_PAUSED_LINE))
                return
            if text and self.approval is not None and not self._noise():
                # a pending spoken approval takes the answer; the model never sees it (builder P). This goes before the
                # echo guard: the legitimate answer repeats the read-back's code words, which the guard would drop.
                with contextlib.suppress(Exception):
                    # "Okay." the moment a spoken yes or code matched; the result follows when the action
                    # has run (the Planner call took 16 to 25 s in, with nothing said until then)
                    self.approval.on_match = lambda: queue.put_nowait(TrustedText(OKAY_PHRASE))
                ans = await self.approval.heard(text, self._last_tr, started_ago=self._clock() - t0)
                if ans is not None:
                    if ans.result == "second":
                        self._readback_utt = (
                            utt  # a question again: it must be said whole, or it cannot be answered
                        )
                    for part in split_readback(ans.say) if ans.say and ans.result == "second" else [ans.say]:
                        if part:
                            queue.put_nowait(part)
                    queue.put_nowait(None)
                    await speaker
                    return
            echo = bool(text) and self.echo.is_echo(text)
            if echo:
                text = ""  # the microphone heard the assistant's own speech: not a request
            if text and self._noise() and self._crisis_for_us() is None:  # never the wake phrase + a crisis
                text = ""  # not speech: no turn, nothing spoken
            # (never the words that paused listening: the next utterance would cancel them and is not read)
            if text and not self._pause_due and self._should_hold(text) and self._wake_filter(text):
                # the words stop mid-clause ("remind me to"): wait briefly. If the user carries on, hands-free
                # barge detection cancels this turn and the next utterance is joined to this audio (see _on_frame).
                self._held = (audio, self._clock())
                await asyncio.sleep(self.cfg.hold_ms / 1000)
                self._held = None
            if text and self._asks_to_pause(text):  # "pause Jarvis" / "stop listening"
                await self._pause_jarvis(queue, speaker)
                return
            hook = getattr(
                self, "intercept", None
            )  # additive (announcer): its response-window grammar goes first
            if text and hook is not None:
                reply = await hook(text)
                if reply is not None:
                    # "snooze it for ten minutes" was done and said, but the client never got a turn end
                    await self._local_reply(queue, speaker, [reply])
                    return
            if text and self._is_stop_word(text):
                # "stop" (headphones, hands-free): cancel what is speaking or running, and do not send the word to the model
                playing = self._speaking_at(t0) or (
                    self._prev_turn is not None and not self._prev_turn.done()
                )
                self.conversation.remember_cut(t0)
                prev = self._prev_turn
                if prev is not None and not prev.done():
                    prev.cancel()
                    await asyncio.gather(prev, return_exceptions=True)
                if (
                    await self._slow.cancel()
                ):  # a slow tool call was running in the background: say that it stopped
                    await self._local_reply(queue, speaker, [TrustedText(SLOW_STOPPED_PHRASE)])
                    return
                if not playing and self.conversation.window.is_open(t0):
                    # nothing playing and the follow-up window open: "stop" closes the conversation with a sign-off
                    # (none soon after a crisis card: it closes without a word)
                    if not self._recent_crisis():
                        queue.put_nowait(TrustedText(self.conversation.signoffs.next()))
                    queue.put_nowait(None)
                    await speaker
                    await self.conversation.end("stop")
                    return
                speaker.cancel()
                return
            card_answer = bool(text) and self._answers_card(text)
            filtered = (text if card_answer else self._wake_filter(text)) if text else None
            name_alone = filtered == "" and not self.turn_by_ptt and self._wake_listening()
            # a whole Hinglish command in the second model's Roman reading ("aaj mera kya plan hai"), as the
            # English request the router knows. It also stands in when the first reading lost the wake phrase.
            hinglish = None if card_answer or not text or echo else self._hinglish_command(audio)
            if not filtered and hinglish:
                filtered = hinglish
            if not filtered and text and not echo and not card_answer:
                filtered = self._crisis_after_roman_wake(text) or self._crisis_for_us()
            if not filtered and text and not echo and not card_answer:
                filtered = self._crisis_after_noise()
            # "Pay Jarvis, add a task ..." is a noisy "Hey Jarvis": ask again, never act on it, not even as a
            # reply inside the follow-up window
            noisy = not filtered and not echo and not card_answer and self._noisy_greeting()
            # a doubtful name ("Pay Jervis" written "Pay Jarvis") is somebody else: no reply, and never acted on either
            misheard = noisy and not self._name_doubtful()
            unread = misheard or (
                not filtered and not echo and not card_answer and self._for_us_but_unread(audio)
            )
            self._acoustic_wake_at = None  # one acoustic wake covers one turn
            if text and not filtered and not card_answer and not noisy:
                # no wake phrase, but maybe a reply inside the follow-up window (echo + TV guards)
                window_open = self.conversation.window.active
                d = self.conversation.wakeless(
                    text, started_at=t0, segment_s=audio.shape[0] / SAMPLE_RATE, echo_safe=self._echo_safe()
                )
                if window_open and not d.accepted:
                    await self._emit(
                        {"type": "followup_ignored", "reason": d.reason}
                    )  # a reason code, never the text
                if d.accepted:
                    filtered = text
                elif self._talked_over(t0) and conv_commands.parse(text) is not None:
                    filtered = text  # C3: "wait" / "skip" / "shorter" said over our answer (headphones): no wake phrase
                elif not unread and (again := self._unread_answer(text, audio, t0)) is not None:
                    # the window that this background speech or misheard word closed stays closed: the approval listens on
                    if self.conversation.state == "followup" and not self.conversation.window.active:
                        await self.conversation.set_state("ended", d.reason)
                    await self._local_reply(queue, speaker, again)
                    return
                elif self.conversation.state == "followup" and not self.conversation.window.active:
                    await self.conversation.set_state(
                        "ended", d.reason
                    )  # background speech ended the session
            if not filtered:
                if not text and self.turn_by_ptt and not echo:
                    # the button was pressed and nothing usable was heard: ask again, never stay silent
                    await self._local_reply(queue, speaker, [TrustedText(self._miss_line())])
                    return
                if unread:
                    # the wake phrase was heard and the words after it were not: say so, with the helplines
                    lines = safety.safe_sentences(self._miss_line())
                    if misheard:
                        # not a wake, so no follow-up window: the retry needs the wake phrase, and a window
                        # that was open closes, as it does for other speech that is not for us
                        if self.conversation.window.active:
                            await self.conversation.end("not_caught")
                        if lines[0] == MISS_PHRASE:
                            lines.insert(1, TrustedText(SAY_WAKE_FIRST))
                    await self._local_reply(queue, speaker, lines)
                    if self.conversation.enabled and not misheard:
                        await self._open_followup("not_caught")
                    return
                speaker.cancel()
                if name_alone:
                    await self._name_alone(audio)
                    self._go_on_task = asyncio.create_task(self._go_on(asyncio.current_task()))
                return
            if not card_answer:
                # the verb repair ("at a task ..." -> "add a task ...") looks at the first word, which was the
                # wake phrase when clean_transcript ran; run it again on what is left (same rules: router-backed only)
                filtered = repair_command(strip_fillers(filtered)) or filtered
            self.conversation.turn_started()
            await self.conversation.set_state("thinking")
            await self._emit({"type": "transcript", "text": filtered, "final": True})
            await self._slow.hush()  # a new request: a slow answer being said makes way (it stays on screen)
            if (
                self._privacy_on()
            ):  # guests came after the answer: "repeat that" / "go on" must not say it now
                self.conversation.interrupted = []
                if self._last_private and self._last_spoken:
                    self._last_spoken = [GUEST_PHRASE]
            if self._pending_readback is None and _REPEAT.match(
                re.sub(r"[^\w\s']", "", filtered.lower()).strip()
            ):
                self._replay = True  # "repeat that": say the last answer again; no model call, nothing stored
                if self.conversation.enabled:
                    await self._emit({"type": "local_command", "name": "repeat"})
                for sentence in self._last_spoken or ["I haven't said anything yet."]:
                    queue.put_nowait(sentence)
                queue.put_nowait(None)
                await speaker
                if self.conversation.enabled:
                    await self._open_followup("repeat")
                return
            self._replay = False
            if self._pending_readback is None and check_crisis(filtered) is None:  # crisis first, always
                self.conversation.last_answer = list(self._last_spoken)
                act = self.conversation.local(
                    filtered, base_speed=float(self.settings.speed), speaking=self._speaking_at(t0)
                )
                if act is not None and act.name == "closing" and self._recent_crisis():
                    # no sign-off soon after a crisis card on any channel: the agent repeats the gentle check; "stop" is
                    # obeyed without a word
                    act = None if small_turns.is_light(filtered) else replace(act, say=[])
                if act is not None:
                    await self._local_action(act, t0, queue, speaker)
                    return
            filtered, handled, confirmed = self._readback(
                filtered, ask=not card_answer and hinglish is None and self._may_ask(filtered)
            )
            if handled is not None:  # a read-back question or a dropped request: no model call
                await self._local_reply(queue, speaker, [handled])
                if self._pending_readback is not None and self.conversation.enabled:
                    await self._open_followup("readback")  # the "yes" needs no wake phrase
                return
            if (
                not card_answer
                and takes_itself_back(filtered)
                and check_crisis(filtered) is None
                and not self._crisis_check_due(filtered)
            ):
                # "add a task to book flights, actually no, forget it": dropped, no model call, nothing written
                self._misses = 0
                await self._local_reply(queue, speaker, [TrustedText(DROPPED_PHRASE)])
                return
            if not card_answer and self._crisis_check_due(filtered):
                # doubtful words with a crisis-adjacent word ("mar", "khatam", "suicide"...): ask gently, show
                # the helplines, never guess and never send the garble to the model
                self._gentle_asked()
                await self._emit(Crisis(card=crisis_check_card()))
                for line in crisis_check_sentences():
                    queue.put_nowait(line)
                queue.put_nowait(None)
                await speaker
                return
            if not card_answer:
                self._ack_on_wake(filtered, text, utt, queue)
            tainted = False
            # a reading the crisis gate will answer is never swapped for the fallback's English reading (found
            # with recorded audio: the Hindi-script reading gave the phrase, the English one "I want to do something")
            alt = (
                None
                if card_answer or confirmed or gate_answers(filtered)
                else (hinglish or self._alt_reading())
            )
            if alt is not None and alt != filtered:
                # the English model was doubtful and the multilingual model's English reading is clearly better
                # (Hinglish, an accent): run that reading, tainted, so any write needs an approval card that reads back
                # what will be done (the card doubles as "did you mean")
                filtered, tainted = alt, True
                await self._emit({"type": "transcript", "text": filtered, "final": True})
            elif not card_answer and not confirmed and self._safe_line_due(filtered):
                # low confidence and nothing we recognise: never guess, never stay silent (Hinglish the English model garbles)
                if await self._speech_screen(filtered):
                    # the consented local model reads every reading of the doubtful words before "I didn't
                    # catch that" is said, and can only turn that into the gentle question with the helplines
                    self._gentle_at = self._clock()  # the agent's screen has counted this one
                    await self._emit(Crisis(card=crisis_check_card()))
                    for line in crisis_check_sentences():
                        queue.put_nowait(line)
                    queue.put_nowait(None)
                    await speaker
                    return
                # miss ladder ("say it again" twice, then "type it"); keeps the mic open for the retry
                await self._local_reply(queue, speaker, safety.safe_sentences(self._miss_line()))
                if self.conversation.enabled:
                    await self._open_followup("not_caught")
                return
            # the request itself came from a second reading (the first had lost the wake phrase): as
            # tainted as when it replaces the first one, so a write needs its card
            tainted = tainted or (hinglish is not None and alt == hinglish)
            # unclear words that are no question run tainted as well: whatever the model makes of them, a
            # write needs its card. Words the crisis rules answer are passed on exactly as before
            tainted = tainted or (
                not confirmed
                and not card_answer
                and self._unclear()
                and not rb.only_reads(filtered)
                and not gate_answers(filtered)
            )
            self.conversation.understood()
            # "status of my services" / "kya sab chal raha hai": the phrase the router answers from console.status
            filtered = canonical_status_request(filtered) or filtered
            status_ids: set[Any] = set()
            status_said = False
            self._ack_task = asyncio.create_task(self._ack_later(queue))
            seg = SentenceSegmenter(first_chunk_words=FIRST_CHUNK_WORDS, hold_first=NOTE_OPENER)
            max_sentences = min(self.speech.max_sentences, self.conversation.max_sentences or 99)  # "shorter"
            # every spoken answer goes through the plan (answer first, ONE source note after it, cap kept); on a
            # plain model turn the model itself opens with "Balance unreachable. Work pipeline unreachable." and the cap
            # was spent on those notes
            short: SpeakPlan | None = (
                SpeakPlan(max_sentences, self.speech.max_words) if self.speech.short_answers else None
            )
            plain_plan = True
            style = (
                SpokenStyle(first_chunk=True) if self.conversation.enabled else None
            )  # no ids or urls spoken; "Sources: ..." last
            said: list[str] = []
            raw_parts: list[str] = []  # the answer as written (for the "Sources:" site names)
            approval_seen = crisis_seen = False
            writes: set[Any] = set()
            changed = False
            slow_handoff = False  # the rest of the turn went to voice/slow_turn.py: nothing more is said here

            def advice_plan() -> None:
                """An advice or ritual reply: whole sentences, answer first, one status line last. Only
                before the first text arrives; the advice ack covers the first-chunk latency on this path."""
                nonlocal seg, short, plain_plan
                if not first_delta or not plain_plan:
                    return
                plain_plan = False
                seg = SentenceSegmenter()
                if self.speech.short_answers:
                    short = SpeakPlan(
                        min(self.speech.max_sentences, ADVICE_MAX_SENTENCES),
                        min(self.speech.max_words, ADVICE_MAX_WORDS),
                    )

            self._answer_started = False
            self._advice_acked = False
            secure = SecureStream(self._configured_wake)
            eyes = ScreenOnly()  # tables, code output, hidden reasoning ...: on screen, never read out
            first_delta = True
            spoke = False
            private = self._privacy_on()  # guests present: a health or wellbeing turn is never spoken
            held: list[str] = []
            health_turn = False
            personal: bool | None = None  # the agent's own word on the finished answer (TurnDone.private)
            self._last_private = True
            ignored = False
            asked = (
                False  # a spoken approval question was queued: nothing is said after it (it stays on screen)
            )

            def say(sentence: str) -> None:
                nonlocal spoke, ignored
                if asked:
                    # a spoken approval question ("... Yes or no.") is the last thing said in its turn. The
                    # answer window opens when the utterance has played, so the router's "I need your approval for
                    # that: Awaiting your approval: ..." after it only delayed the window and swallowed a prompt "yes"
                    return
                if ignored or _IGNORE.match(sentence):
                    ignored = True  # the model judged this to be speech not meant for it (TV, other people): say nothing
                    return
                sentence, left_out = clean_spoken(sentence)
                if left_out and short is not None:
                    short.leave_on_screen()
                if not sentence:
                    parts = []
                elif style is None or is_unbroken(
                    sentence
                ):  # cut inside a sentence: never closed with a full stop
                    parts = [sentence]
                else:
                    parts = style.feed(sentence)
                whole = not plain_plan or not is_piece(
                    sentence, first=not said
                )  # an advice turn keeps its count
                for i, part in enumerate(
                    parts
                ):  # a part the style split off is said as its own sentence: it counts
                    out = short.feed(part, ends=whole or i < len(parts) - 1) if short is not None else part
                    if out:
                        trace(self, "first_sentence_queued")
                        spoke = True
                        self._answer_started = True
                        said.append(out)
                        queue.put_nowait(out)

            self._misses = 0
            agen = self.assistant.run_turn(
                self._conversation_id, filtered, source="voice", **({"tts_recent": True} if tainted else {})
            )
            stream = _shaped(agen, InjectionShaper(asked=filtered))
            async for ev in stream:
                await self._emit(ev)
                if (
                    isinstance(ev, ToolStarted)
                    and str(getattr(ev.action.tier, "value", ev.action.tier)) != "read"
                ):
                    writes.add(ev.action.id)  # a change ("Anything else?" after actions)
                if isinstance(ev, TurnStarted):
                    self._turn_id = ev.turn_id
                elif isinstance(ev, Thinking) and ev.phase == "slow":
                    # a slow tool call (Wellbeing, a web search): acknowledge it now and free the microphone. The rest of
                    # the turn runs in voice/slow_turn.py, which says the answer when it is ready and the user is not
                    # mid-sentence; a barge-in on the acknowledgement no longer cancels the call (Stop does)
                    self._stop_ack()
                    spoke = self._answer_started = True
                    queue.put_nowait(ACK_PHRASE if private or not ev.note else ev.note)
                    self._slow.adopt(stream, self._turn_id, private=private, health=health_turn)
                    agen = self._turn_id = None
                    slow_handoff = True
                    break
                elif isinstance(ev, ToolStarted) and ev.action.tool == "console.status":
                    status_ids.add(ev.action.id)
                elif isinstance(ev, ToolStarted) and ev.action.tool in RITUAL_TOOLS:
                    advice_plan()
                elif isinstance(ev, ToolResultEvent) and ev.action_id in writes and ev.ok:
                    changed = True
                elif isinstance(ev, ToolResultEvent) and ev.action_id in status_ids and ev.ok:
                    status_line = spoken_status(ev.summary)
                    if status_line:  # one sentence, not the raw "planner running; vitalis stopped; ..." list
                        self._stop_ack()
                        status_said = True
                        parts = status_chunks(status_line)
                        if len(parts) == 1 or asked or ignored:
                            say(status_line)
                        else:  # a long summary clause by clause, so the first audio does not wait for all of it
                            spoke = True
                            self._answer_started = True
                            for part in parts:
                                queue.put_nowait(part)
                elif isinstance(ev, Thinking) and ev.phase == "advice":
                    advice_plan()
                    self._advice_ack(queue)
                elif isinstance(ev, TextDelta) and status_said:
                    continue
                elif isinstance(ev, TextDelta):
                    trace(self, "text_delta")
                    self._stop_ack()
                    private = private or self._privacy_on()  # guests who came while it was being answered
                    if _TOOL_STATUS.match(ev.text):
                        continue  # "[vitalis.today: ...]" lines are for the screen, never spoken
                    unhelped, helplines = split_help(ev.text)
                    if helplines:
                        # a fixed helpline line: said in full, digit by digit, never shortened and never held for guests
                        if not private:
                            for s in [
                                *seg.feed(secure.feed(eyes.feed(unhelped) + eyes.flush())),
                                *seg.feed(secure.flush()),
                                *seg.flush(),
                            ]:
                                say(s)
                        else:
                            held.append(unhelped)
                        raw_parts.append(unhelped)
                        first_delta = first_delta and not unhelped.strip()
                        spoke = self._answer_started = True
                        for line in helplines:
                            queue.put_nowait(line)
                        continue
                    delta = brief_lists(strip_instant(ev.text) if first_delta else ev.text)
                    first_delta = False
                    raw_parts.append(delta)
                    if private:
                        held.append(
                            delta
                        )  # decided at the end of the turn: spoken only if no health tool was involved
                        continue
                    for s in seg.feed(secure.feed(eyes.feed(delta))):
                        say(s)
                elif isinstance(ev, TurnDone):
                    personal = ev.private
                elif isinstance(ev, Crisis):
                    self._stop_ack()
                    spoke = crisis_seen = True
                    self._card_at = self._clock()
                    if self._crisis_from is None or self._card_at - self._crisis_from > STAY_WINDOW_S:
                        self._crisis_from = self._card_at  # a newer real card is in the agent's own record
                    for line in crisis_sentences(strip_inline(ev.card.body), ev.card.lines, ev.card.title):
                        queue.put_nowait(line)  # the helpline numbers are spoken, digit by digit
                elif isinstance(ev, ToolStarted) and ev.action.tool.startswith(HEALTH_TOOL_PREFIXES):
                    health_turn = True
                elif isinstance(ev, ApprovalRequired):
                    self._stop_ack()
                    spoke = approval_seen = True
                    phrase = None
                    if ev.action.tool.startswith(HEALTH_TOOL_PREFIXES):
                        health_turn = True
                        if private:
                            queue.put_nowait(
                                APPROVAL_PHRASE
                            )  # no read-back of health content with guests around
                            continue
                    if self.approval is not None:
                        phrase = await self.approval.readback(ev.action, filtered, self._turn_id)
                    if phrase and not asked:
                        for s in [*seg.feed(secure.feed(eyes.flush()) + secure.flush()), *seg.flush()]:
                            say(s)  # what was being said before the card finishes first
                        asked = True
                    elif asked:
                        continue  # a second card in the same turn: it is on screen; the question stays last
                    if phrase:
                        self._readback_utt = utt
                    for part in split_readback(phrase or APPROVAL_PHRASE):
                        queue.put_nowait(part)
                elif isinstance(ev, ErrorEvent):
                    self._stop_ack()
                    spoke = True
                    queue.put_nowait(strip_inline(spoken_error(ev.code, ev.message)))
            if private and held:
                if health_turn or personal is not False:  # no end of turn seen: cannot tell, so not said
                    if not spoke:
                        queue.put_nowait(PRIVATE_PHRASE if health_turn else GUEST_PHRASE)
                        spoke = True
                    # nothing half fed, no source line and no "more on screen" note of it either
                    seg, secure, eyes = SentenceSegmenter(), SecureStream(self._configured_wake), ScreenOnly()
                    short = style = None
                else:
                    for s in [x for d in held for x in seg.feed(secure.feed(eyes.feed(d)))]:
                        say(s)
            if not slow_handoff:
                self._last_private = health_turn or personal is not False
            for s in [*seg.feed(secure.feed(eyes.flush()) + secure.flush()), *seg.flush()]:
                say(s)
            if eyes.heading and not spoke and not eyes.dropped:
                say(eyes.heading)  # the whole answer was a heading
            on_screen = eyes.dropped or (short is not None and short.short.trimmed_note)
            if on_screen and short is not None:
                short.leave_on_screen()
            if on_screen and not said and not spoke and not ignored:
                short = (
                    None  # nothing of it can be said: one line instead of silence, "Done." or "there's more"
                )
                spoke = True
                said.append(ON_SCREEN_LINE)
                queue.put_nowait(ON_SCREEN_LINE)
            notes = short.finish() if short is not None else None
            for note in [notes] if isinstance(notes, str) else notes or []:
                if not asked:  # a source note after the question would again delay the answer window
                    queue.put_nowait(note)
            for src_line in (
                style.finish(raw="".join(raw_parts)) if style is not None and not asked else []
            ):  # Sources: always last
                said.append(src_line)
                queue.put_nowait(src_line)
            if not spoke and not ignored:
                queue.put_nowait(DONE_PHRASE)
            if spoke and not ignored and not crisis_seen and not private and not slow_handoff:
                for extra in self.conversation.after_answer(said, approval=approval_seen, changed=changed):
                    said.append(extra)
                    queue.put_nowait(TrustedText(extra))  # "Anything else?"
            followup_reason = (
                ("approval" if approval_seen else "question")
                if not ignored
                and not crisis_seen
                and (
                    self.conversation.should_open(said, approval=approval_seen)
                    or (
                        self.conversation.enabled and awaiting_answer(self.assistant, self._conversation_id)
                    )  # assist: a clarification is pending
                )
                else ""
            )
            ok = True
        except asyncio.CancelledError:
            speaker.cancel()
            await self._cancel_cleanup(utt)
            raise
        except Exception as e:
            log.warning(
                "voice turn failed: %s", type(e).__name__, exc_info=True
            )  # the spoken line only names the type
            await self._emit(ErrorEvent(code="voice_error", message=f"Voice turn failed: {type(e).__name__}"))
            if self._active_utt == utt:
                self._stop_ack()
                queue.put_nowait(FAILED_PHRASE)  # never leave a failed turn silent
                ok = True
        finally:
            self._stop_ack()
            closer = getattr(agen, "aclose", None)
            if closer is not None:
                with contextlib.suppress(Exception):
                    await closer()
        if ok and self._active_utt == utt:
            queue.put_nowait(None)
            try:
                await speaker
            except asyncio.CancelledError:
                speaker.cancel()
                await self._cancel_cleanup(utt)
                raise
            if followup_reason:
                await self._open_followup(followup_reason)
            elif self.conversation.state != "ended":
                await self.conversation.set_state("idle")
        else:
            speaker.cancel()

    def _crisis_after_roman_wake(self, text: str) -> str | None:
        """Hands-free: a crisis phrase after a Hindi "हे जार्विस" ("He Jarvis, me marna chahata hoon.", the
        second model's reading) was dropped as not addressed, because "He Jarvis" is no wake phrase by the usual rules.
        With the name itself written exactly (voice/native/wake.py roman_after_wake) and a crisis phrase after it, the
        turn goes on to the agent's crisis gate. Nothing else gets in this way."""
        phrase = (self.settings.wake_phrase or "").strip().lower()
        if self._mode != "handsfree" or not phrase:
            return None
        try:
            rest = roman_after_wake(text, phrase)
            return rest if rest and check_crisis(rest) is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _readings(self) -> list[str]:
        """Every reading of this utterance, the first recogniser's own words first."""
        tr = self._last_tr
        found = (getattr(tr, k, None) for k in ("text", "alt_text", "alt_native_text", "alt_roman_text"))
        return [r for r in (clean_transcript(str(x).strip()) for x in found if x) if r]

    def _crisis_for_us(self) -> str | None:
        """Hands-free: the crisis words of an utterance that opened with the wake phrase in ANY reading, or None.

        A spoken Hindi "हे जार्विस, मैं मरना चाहता हूँ" was answered with silence: the wake phrase and the crisis phrase
        were judged on one reading, and `_stt` hands over the reading (or the canonical phrase) that holds the crisis,
        which need not be the one that holds the wake phrase. Here the two may come from different readings, and the
        phrase is compared by sound (native/wake.py `crisis_after_wake`). What it returns still goes through the agent's
        crisis gate or the gentle question below; it is never a command. Only adds turns, never drops one."""
        if not self._wake_listening() or self.turn_by_ptt:
            return None
        try:
            phrase = (self.settings.wake_phrase or "").strip().lower()
            readings = self._readings()
            after = [crisis_after_wake(r, phrase) for r in readings]
            if not self._acoustic_wake_fresh() and all(a is None for a in after):
                return None
            bodies = [r if a is None else a for r, a in zip(readings, after, strict=True)]
            for b in (*bodies, *readings):
                if check_crisis(b) is not None:
                    return b
            hit = crisis_variants.crisis_reading(bodies)
            if hit is not None:
                return hit
            # the gentle question: its loose rules look at the first recogniser's words only, as for any other turn
            first = bodies[0] if bodies else ""
            if first and self._crisis_check_due(first):
                return first
            return next(
                (b for b in bodies if gate_answers(b)), None
            )  # gentle and danger wording: the gate's card
        except Exception:  # noqa: BLE001 - the usual rules have already judged the turn
            return None

    def _for_us_but_unread(self, audio: np.ndarray) -> bool:
        """Hands-free: a reading opens with the wake phrase (the name exact, native/wake.py `exact_name_wake`)
        but no words came through that the rules accept: the turn says "I didn't catch that" instead of nothing. The
        phrase alone is a pause before the request and stays quiet, unless clearly more was said than the phrase."""
        if not self._wake_listening() or self.turn_by_ptt:
            return False
        phrase = (self.settings.wake_phrase or "").strip().lower()
        sure = name_word_probability(getattr(self._last_tr, "lead_words", None), phrase)
        if sure is not None and sure < WAKE_NAME_MIN_PROB:
            return False
        readings = self._readings()
        if readings and names_a_near_name(readings[0]):
            return False  # "Hey Jervis, ...": somebody else, whatever the second recogniser made of it
        rests = [r for r in (exact_name_wake(x, phrase) for x in readings) if r is not None]
        long = audio.shape[0] / SAMPLE_RATE >= BARE_WAKE_MAX_S
        # "This Jarvis", "ये जार्विस": two readings that agree on the name count like one that has the whole phrase
        return any(rests) or (bool(rests) and long) or sum(name_near_start(x, phrase) for x in readings) >= 2

    def _name_doubtful(self) -> bool:
        """The recogniser wrote the wake name but was not sure of that word (`WAKE_NAME_MIN_PROB`)."""
        phrase = (self.settings.wake_phrase or "").strip().lower()
        sure = name_word_probability(getattr(self._last_tr, "lead_words", None), phrase)
        return sure is not None and sure < WAKE_NAME_MIN_PROB

    def _noisy_greeting(self) -> bool:
        """Hands-free: a reading is "Pay Jarvis" and then a request. Room noise turns "Hey" into "Pay", the wake
        rules refuse it (unchanged), and the user got silence. True never acts on the words: the turn says "I didn't
        catch that", or stays silent when the name is doubtful (`_name_doubtful`)."""
        if not self._wake_listening() or self.turn_by_ptt:
            return False
        phrase = (self.settings.wake_phrase or "").strip().lower()
        readings = self._readings()
        if any(names_a_near_name(r) for r in readings):
            return False
        if any(gate_answers(r) for r in readings):
            return False  # never noise: the follow-up window decides, as for any other words, and the gate answers
        rests = [r for r in (after_noisy_greeting(x, phrase) for x in readings) if r]
        return any(safety.opens_with_command(repair_command(r) or r) for r in rests)

    def _crisis_after_noise(self) -> str | None:
        """ "Pay Jarvis, how many pills would it take": words the agent's crisis gate answers (card, gentle or danger) after
        a noisy greeting with a sure name go to that gate, never to "I didn't catch that". Anything else: None."""
        if not self._wake_listening() or self.turn_by_ptt or self._name_doubtful():
            return None
        phrase = (self.settings.wake_phrase or "").strip().lower()
        readings = self._readings()
        if any(names_a_near_name(r) for r in readings):
            return None
        rests = [after_noisy_greeting(r, phrase) for r in readings]
        return next((r for r in rests if r and gate_answers(r)), None)

    @staticmethod
    def _near_crisis(readings: Sequence[str | None]) -> bool:
        return any(
            check_crisis(r) is not None or check_gentle(r) is not None or crisis_near(r)
            for r in readings
            if r
        )

    def _unread_answer(self, text: str, audio: np.ndarray, t0: float) -> list[TrustedText] | None:
        """A spoken approval waits ("Yes or no."), and one to three words came that are neither an answer nor a
        request: a clear "yes" in a British voice was written as something else and got no reaction at all. Ask once
        more. Nothing is approved here, whatever a second reading says; near a crisis phrase the helplines are said."""
        ask = getattr(self.approval, "ask_again", None)
        if ask is None or audio.shape[0] / SAMPLE_RATE > UNREAD_ANSWER_MAX_S:
            return None
        if len(text.split()) > UNREAD_ANSWER_MAX_WORDS or names_a_near_name(text):
            return None
        line = ask(started_ago=self._clock() - t0)
        if line is None:
            return None
        heard = (text, *self._readings())
        if self._near_crisis(heard) or any(_CRY_WORD.search(r) for r in heard):
            return safety.safe_sentences(line)
        return [TrustedText(line)]

    def _hinglish_command(self, audio: np.ndarray | None = None) -> str | None:
        """The English request for a whole Hinglish command in the fallback's Roman reading
        (voice/hinglish_commands.py), or None. The reading must be confident, and hands-free it must open with the wake
        phrase: by the usual rules, or with the last word exact and the first one letter off ("he jarvis", which the
        prefix rule refuses on its own: here the words after it are also a command we know). Runs tainted."""
        return self._roman_command(audio) or self._hindi_script_command()

    def _roman_command(self, audio: np.ndarray | None = None) -> str | None:
        tr = self._last_tr
        roman = (getattr(tr, "alt_roman_text", None) or "").strip()
        lp = getattr(tr, "alt_roman_avg_logprob", None)
        if not roman or lp is None or lp < ALT_ROMAN_READ_MIN_LOGPROB:
            return None
        from personal_assistant.voice.hinglish_commands import is_read, to_english

        body: str | None = clean_transcript(roman)
        if self._wake_listening() and not self.turn_by_ptt:
            body = roman_after_wake(body or "", (self.settings.wake_phrase or "").strip().lower())
        else:
            body = roman_after_wake(body or "", (self._configured_wake() or "").strip().lower()) or body
        if not body:
            return None
        english = to_english(body)
        if english is None or check_crisis(body) is not None or check_crisis(english) is not None:
            return None
        if lp < ALT_MIN_LOGPROB:
            # voice 80, h05: "mere reminder s patao" at -0.82 was answered "I didn't catch that". A little less sure is
            # enough for a fixed question that only reads, and only when this turn is already known to be for us (the
            # wake rules are not touched: without that the turn would have said "I didn't catch that")
            ours = (
                self.turn_by_ptt
                or not self._wake_listening()
                or (audio is not None and self._for_us_but_unread(audio))
            )
            if not (ours and is_read(english)) or self._near_crisis(self._readings()):
                return None
        return english

    def _hindi_script_command(self) -> str | None:
        """The same for the second recogniser's Hindi-script reading ("हे जार्विस, मेरे गोल्स दिखाओ"), taken on a
        doubtful turn when the Roman one was no command. The same bars: a confident reading, the wake phrase with the
        name exact, a whole command we know, and nothing near a crisis phrase in any reading. Runs tainted too."""
        tr = self._last_tr
        native = (getattr(tr, "alt_native_text", None) or "").strip()
        lp = getattr(tr, "alt_native_avg_logprob", None)
        if not native or lp is None or lp < ALT_MIN_LOGPROB:
            return None
        from personal_assistant.agent import hindi_norm
        from personal_assistant.agent.hinglish_route import english_request

        try:
            readings = self._readings()
            body: str | None = hindi_norm.translit(native)
            if self._near_crisis((*readings, body)):
                return None
            if self._wake_listening() and not self.turn_by_ptt:
                if readings and names_a_near_name(readings[0]):
                    return None  # "Hey Jervis, ...": somebody else, whatever this reading made of it
                body = roman_after_wake(body or "", (self.settings.wake_phrase or "").strip().lower())
            else:
                body = roman_after_wake(body or "", (self._configured_wake() or "").strip().lower()) or body
            return english_request(body) if body else None
        except Exception:  # noqa: BLE001 - a reading aid: the usual rules decide without it
            return None

    # ------------------------------------------------------------------ conversation
    def _speaking_at(self, t: float) -> bool:
        """Our answer was still playing at session time `t` (by the timeline of what went out)."""
        end = self.conversation.timeline.end
        return end is not None and t < end

    def _talked_over(self, t0: float) -> bool:
        """The user started speaking while our answer was playing, on a client that cannot hear itself."""
        barged = (
            self._barged_at is not None and t0 - self._barged_at <= BARGE_GRACE_S
        )  # the segment that cut us
        return self.conversation.enabled and self._echo_safe() and (self._speaking_at(t0) or barged)

    def _echo_safe(self) -> bool:
        """The client cannot hear our own voice through its mic: headphones, or a native half-duplex client whose
        microphone is shut while it plays. A browser on open speakers is not."""
        caps = self.client_caps or {}
        return bool(
            self.headphones
            or caps.get("headphones") is True
            or (caps.get("native") is True and caps.get("half_duplex") is True)
        )

    async def _open_followup(self, reason: str) -> None:
        end = self.conversation.timeline.end
        await self.conversation.open_after(max(end if end is not None else 0.0, self._clock()), reason)

    async def _local_action(
        self,
        act: Any,
        t0: float,
        queue: asyncio.Queue[str | np.ndarray | Filler | None],
        speaker: asyncio.Task[None],
    ) -> None:
        """C3: a command answered locally (no model call, nothing stored)."""
        if act.name in ("stop", "wait", "skip", "resume", "shorter"):
            prev = self._prev_turn
            if prev is not None and not prev.done():
                if act.name in ("stop", "wait"):
                    self.conversation.remember_cut(t0)
                prev.cancel()
                await asyncio.gather(prev, return_exceptions=True)
        if act.name == "stop":
            self._withdraw_question()  # "Jarvis, stop" is no answer by the strict rules, but it ends the question
        await self._emit({"type": "local_command", "name": act.name})
        self._replay = (
            True  # what is said now never replaces the remembered answer ("repeat that" still works)
        )
        for line in act.say:
            queue.put_nowait(TrustedText(line) if line in conv_phrases.CONVERSATION_PHRASES else line)
        queue.put_nowait(None)
        await speaker
        if act.end_session:
            await self.conversation.end(act.name)
        elif act.name not in ("stop",):
            await self._open_followup(act.name)

    pause_hook: Any = None  # async -> None, set by /ws/voice: saves the pause and closes the microphone

    def _asks_to_pause(self, text: str) -> bool:
        """The whole utterance is the pause command, and it was meant for us: it names Jarvis, follows the wake phrase, was
        said with the talk button held, or answers inside the follow-up window."""
        if self.pause_hook is None or not pause_words.is_pause(text):
            return False
        return bool(
            pause_words.addressed(text)
            or self.turn_by_ptt
            or self._wake_filter(text)
            or self.conversation.window.active
        )

    async def _pause_jarvis(
        self, queue: asyncio.Queue[str | np.ndarray | Filler | None], speaker: asyncio.Task[None]
    ) -> None:
        """Say so first, then pause once the words have been played (at most PAUSE_SAID_MAX_S later). The pause runs in its
        own task: a new utterance that cancels this turn does not undo it."""
        hook = self.pause_hook

        async def later() -> None:
            deadline = self._clock() + PAUSE_SAID_MAX_S
            await asyncio.wait({speaker}, timeout=PAUSE_SAID_MAX_S)
            end = self.conversation.timeline.end
            if end is not None:
                await asyncio.sleep(max(0.0, min(end, deadline) - self._clock()))
            try:
                await hook()
            except Exception as exc:  # noqa: BLE001 - never silent: the user believes the microphone is off
                log.warning("pause failed: %s", type(exc).__name__)
                await self._emit(
                    ErrorEvent(code="pause_failed", message="Jarvis could not pause: use the window.")
                )

        self._pause_task = asyncio.create_task(later())
        await self._local_reply(queue, speaker, [TrustedText(pause_words.SAID)])

    def _alt_reading(self) -> str | None:
        """The multilingual fallback's English reading of a doubtful turn (voice/stt.py FallbackSTT), when it is confident
        (avg_logprob >= ALT_MIN_LOGPROB) and either clearly better than a low-confidence English reading (by ALT_MARGIN) or
        plain English where the English model wrote out Hinglish words; else None. With a wake phrase the reading must
        carry it too, and only what follows it is used."""
        tr = self._last_tr
        alt = (getattr(tr, "alt_text", None) or "").strip()
        alp, plp = getattr(tr, "alt_avg_logprob", None), getattr(tr, "avg_logprob", None)
        if not alt or alp is None:
            return None
        if safety.second_reading_failed(tr) and not safety.has_english_command(alt):
            return None  # the Hindi reading that would show a crisis phrase is missing: the safe line, not a guess
        if (
            is_garbled(tr)
            and alp >= ALT_GARBLED_MIN_LOGPROB
            and not looks_hinglish(alt)
            and safety.has_english_command(alt)
        ):
            # the English model wrote fragments (so it was not English), and the multilingual model's English
            # reading is a request we know. A translation scores lower than a transcription, so the usual floor and
            # margin kept 11 correct readings of 64 Hinglish commands out; the reading still runs tainted.
            pass
        elif alp < ALT_MIN_LOGPROB:
            return None
        elif safety.is_low_confidence(tr):
            if plp is not None and alp < plp + ALT_MARGIN:
                return None
        elif not ((looks_hinglish(getattr(tr, "text", "")) or is_garbled(tr)) and not looks_hinglish(alt)):
            # a sure English reading stays, unless it is Hinglish written out (or fragments, voice/stt.py
            # `is_garbled`) and the other one is English
            return None
        alt = clean_transcript(alt)
        if self._wake_listening() and not self.turn_by_ptt:
            return self._wake_filter(alt) or None
        return alt or None

    def _miss_line(self) -> str:
        self._misses += 1
        if self._misses > MAX_RETRIES:
            self._misses = 0
            return TYPE_PHRASE
        return MISS_PHRASE

    async def _local_reply(
        self,
        queue: asyncio.Queue[str | np.ndarray | Filler | None],
        speaker: asyncio.Task[None],
        lines: Sequence[str],
    ) -> None:
        """A turn the session answers itself: say the lines, show them, and end the turn for the client the way an agent
        turn ends (turn_done, message_id 0: nothing stored). Without it the client waited for a reply that never came
        (acceptance // "voice turn did not finish")."""
        for line in lines:
            queue.put_nowait(line)
        queue.put_nowait(None)
        tid = str(uuid4())
        await self._emit({"type": "text_delta", "turn_id": tid, "text": " ".join(str(x) for x in lines)})
        await self._emit({"type": "turn_done", "turn_id": tid, "message_id": 0})
        await speaker

    async def _cancel_cleanup(self, utt: int) -> None:
        was_active = self._active_utt == utt
        self._active_utt = None
        self._stop_ack()
        if self._turn_id is not None:
            with contextlib.suppress(Exception):
                await self.assistant.cancel(self._turn_id)
        if was_active:
            if self._sink is not None:
                with contextlib.suppress(Exception):
                    await self._sink.cancel(utt)
                    if self._sink_id not in (None, utt):
                        await self._sink.cancel(self._sink_id)
            await self._emit({"type": "tts_cancel", "utterance_id": utt})

    def _stop_ack(self) -> None:
        if self._ack_task is not None:
            self._ack_task.cancel()
            self._ack_task = None

    def _privacy_on(self) -> bool:
        if self._privacy_lookup is None:
            return False
        try:
            return bool(self._privacy_lookup())
        except Exception:
            return True  # unreadable setting: fail closed

    def _unclear(self) -> bool:
        return self.speech.readback_low_confidence and rb.is_unclear(
            self._last_tr, self.speech, self._noise_db
        )

    def _may_ask(self, text: str) -> bool:
        """May "Did you say ...?" be asked about these words? Never before anything the crisis rules want to look at, not for
        words taken back in the same breath, and not when the second recogniser has a better reading (it runs tainted)."""
        return not (
            gate_answers(text)
            or self._crisis_check_due(text)
            or takes_itself_back(text)
            or self._alt_reading() is not None
        )

    def _readback(self, text: str, *, ask: bool = True) -> tuple[str, str | None, bool]:
        """(text to run, phrase to say instead of running it, the user has just confirmed it). Unclear speech that would
        write something is repeated first, and only a "yes" runs it (SpeechSettings.readback_low_confidence)."""
        pending, self._pending_readback = self._pending_readback, None
        if pending is not None and self._clock() - pending[1] <= rb.PENDING_TTL_S:
            if rb.is_yes(text) or (rb.is_do_it(text) and rb.takes_do_it(pending[0])):
                return pending[0], None, True
            if rb.is_do_it(text):
                self._pending_readback = (pending[0], self._clock())
                return text, rb.just_yes_phrase(pending[0]), False
            if rb.is_no(text):
                return text, DROPPED_PHRASE, False
        # words too doubtful to act on at all, with no plain request in them, are not repeated: the crisis screen and "I
        # didn't catch that" with the helplines come first there, and nothing is written either
        if (
            ask
            and self._unclear()
            and (rb.plainly_writes(text) or (rb.may_write(text) and not self._safe_line_due(text)))
        ):
            self._pending_readback = (text, self._clock())
            return text, rb.readback_phrase(text), False
        return text, None, False

    def _advice_ack(self, queue: asyncio.Queue[str | np.ndarray | Filler | None]) -> None:
        """The fixed advice acknowledgement, as a filler (skipped if the answer already started). Only from the cache: if
        it is not synthesised yet, nothing is said here and the generic timed ack still runs."""
        pcm = self._cached(ADVICE_ACK_PHRASE)
        if pcm is None or self._answer_started or self._advice_acked:
            return
        self._advice_acked = True
        queue.put_nowait(Filler(pcm))

    async def _ack_later(self, queue: asyncio.Queue[str | np.ndarray | Filler | None]) -> None:
        """Cached filler phrases on the model path: ack_after_s (1.2 s), 10 s, 30 s. Cancelled when the answer starts."""
        if not self.speech.filler:
            return
        t = max(self._clock() - self._speech_ended_at, 0.0)  # time already spent since the end of speech
        for at, phrase in (
            (max(self.cfg.ack_after_s, t + self.cfg.ack_min_wait_s), ACK_PHRASE),
            (self.cfg.still_after_s, STILL_PHRASE),
            (self.cfg.long_after_s, LONG_PHRASE),
        ):
            await asyncio.sleep(max(at - t, 0.0))
            t = at
            if phrase == ACK_PHRASE:
                if self._advice_acked or self._early_acked:
                    continue  # "Let me look at that." was said already (or "One moment." during recognition)
                pick = (
                    self.conversation.acks.next() if self.conversation.enabled else ACK_PHRASE
                )  # varied: "One moment.", "Mm-hm.", "On it." ... never twice in a row
                phrase = pick if self._cached(pick) is not None else ACK_PHRASE
            pcm = self._cached(phrase)
            if pcm is not None and not self._answer_started:
                queue.put_nowait(Filler(pcm))

    async def _speak(self, utt: int, queue: asyncio.Queue[str | np.ndarray | Filler | None]) -> None:
        """Say what the turn queues. A sink that fails ends the speech, not the turn: the client is told that the
        utterance is over (it kept waiting for `tts_end`) and the turn still finishes. Nothing more is said after the
        gap, so a spoken approval question is never completed with a part of it missing."""
        self._sink_id = utt
        try:
            await self._speak_queued(utt, queue)
        except Exception as e:  # noqa: BLE001
            log.warning("voice playback failed: %s", type(e).__name__, exc_info=True)
            if self._active_utt != utt or self._sink is None:
                return
            sink_id = self._sink_id
            with contextlib.suppress(Exception):
                await self._sink.cancel(sink_id)
            await self._emit({"type": "tts_cancel", "utterance_id": sink_id})

    async def _speak_queued(self, utt: int, queue: asyncio.Queue[str | np.ndarray | Filler | None]) -> None:
        assert self._sink is not None
        fmt = self.tts.output_format
        began = False
        sink_id = self._sink_id = utt
        filler_until = 0.0
        mine: list[str] = []
        committed = False
        hung = False  # the engine hung on an ordinary sentence: only lines with the helplines are still tried
        while True:
            item = await queue.get()
            if item is None:
                break
            if hung and not isinstance(item, HelpText):
                continue
            is_filler = isinstance(item, Filler)
            helps = isinstance(item, HelpText)
            synth = self._synth_help if helps else self._synth
            trusted = False
            if isinstance(item, Filler):
                if self._answer_started:
                    continue  # the answer began while this filler was waiting: skip it
                item = item.pcm
            if isinstance(item, str):
                trusted = isinstance(item, TrustedText)
                item = normalise_for_speech(
                    item,
                    headphones=self.headphones,
                    wake_phrase=self._configured_wake(),
                    strip_approval=not trusted,
                )
                if not any(c.isalnum() for c in item):
                    continue
                self.echo.note(item)
                if self.approval is not None:
                    self.approval.spoken(item)
            trace(self, "speaker_got_item")
            try:
                pcm = item if isinstance(item, np.ndarray) else await synth(item)
                trace(self, "synth_done")
            except (
                TimeoutError
            ):  # the engine hangs: every further sentence would hold the turn for TTS_MAX_S again
                await self._emit(
                    ErrorEvent(code="tts_failed", message="Speech synthesis failed.", retryable=True)
                )
                if helps or self._active_utt != utt:
                    raise  # `_speak` ends the utterance; the answer stays on screen
                # end the utterance now. A crisis card later in this turn is still said, as an utterance of its own
                hung = True
                await self._sink.cancel(sink_id)
                await self._emit({"type": "tts_cancel", "utterance_id": sink_id})
                sink_id = self._sink_id = self._next_utt
                self._next_utt += 1
                began, filler_until = False, 0.0
                continue
            except Exception as e:
                log.warning(
                    "speech synthesis failed: %s: %s",
                    type(e).__name__,
                    str(e)[:200] if isinstance(e, OSError) else "",
                )
                await self._emit(
                    ErrorEvent(code="tts_failed", message="Speech synthesis failed.", retryable=True)
                )
                if trusted and self._readback_utt == utt:
                    raise  # part of an approval question is missing: it must not be finished, nor answered by voice
                continue
            if self._active_utt != utt:
                return
            if began and not is_filler and self._clock() < filler_until:
                # the answer arrived while a filler is still playing: cut it and start the answer as a new utterance
                await self._sink.cancel(sink_id)
                await self._emit({"type": "tts_cancel", "utterance_id": sink_id})
                sink_id = self._sink_id = self._next_utt
                self._next_utt += 1
                began = False
                filler_until = 0.0
            if is_filler:
                filler_until = self._clock() + float(pcm.shape[0]) / fmt.sample_rate
            elif isinstance(item, str) and not self._replay:
                mine.append(item)
                if not committed:
                    self._last_spoken, committed = mine, True
            if not began:
                began = True
                self.conversation.new_timeline()
                await self._emit(
                    {"type": "tts_begin", "utterance_id": sink_id, "sample_rate": fmt.sample_rate}
                )
                await self.conversation.set_state("speaking")
            if (
                isinstance(item, str) and not is_filler and item.rstrip()[-1:] in ".!?"
            ):  # not after a first chunk
                pcm = prosody.with_pause(pcm, fmt.sample_rate, self.conversation.settings.sentence_pause_ms)
            pcm = prosody.apply_gain(pcm, self.conversation.volume)
            self.conversation.timeline.add(
                item if isinstance(item, str) else "",
                float(pcm.shape[0]) / fmt.sample_rate,
                self._clock(),
                filler=is_filler or not isinstance(item, str),
            )
            trace(self, "sink_play")
            await self._sink.play(sink_id, pcm, fmt)
            if trusted and self.approval is not None:
                self.approval.sent(
                    sink_id
                )  # the window opens only when the client acks this utterance as played
        if began and self._active_utt == utt:
            await self._emit({"type": "tts_end", "utterance_id": sink_id})
