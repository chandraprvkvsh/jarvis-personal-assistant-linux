"""Voice-only approvals. The executor, never the model, creates, speaks and checks every challenge.

Flow for a proposed (CONFIRM) action that came from a voice turn:

1. `ApprovalManager.offer` decides whether a spoken approval is allowed at all: the tool must be in
   `policy.VOICE_CLASS` (class A "say yes", class B "confirm" plus a two-word code), voice approvals must be on, the
   kill switch off, no meeting, the screen unlocked, no other challenge active and fewer than 6 voice challenges
   in the last hour. Anything else is physical only (UI click, notification button, `pa approve`).
2. The read-back is templated by this module and returned as `TrustedText` so the speech normaliser keeps "confirm".
   The model never sees it and never sees the code. The code comes from the OS CSPRNG, only a salted hash is stored,
   and the live code exists only in memory (a restart therefore fails closed).
3. The server cannot hear when playback ends, so the window opens only on the client's `played{utterance_id}` ack:
   400 ms after the ack, for 20 s, measured on the monotonic clock in memory (the DB is audit only). A client that
   does not declare itself native and half-duplex (or on verified headphones) gets no voice challenge at all, because
   on a full-duplex path the echo of the read-back is itself a valid answer.
4. `heard` checks each utterance: meeting and lock state known and clear, no other app playing sound (asked afresh
   each time, when the answer began and when it is judged), kill switch off, captured entirely after
   ack + 400 ms, not an echo of our own speech (similarity < 0.7 against the last 10 s of TTS text), STT
   avg_logprob > -0.8, then the words. Two attempts, single use, bound to one action id and a hash of the arguments
   as stored in the action row at issue time and again at execution.
5. On a match the action goes through `ApprovalsImpl.approve`: a conditional UPDATE proposed->approved and the
   challenge open->approved in one transaction, so a click, a replay or a second window can never execute it twice.
Only actions proposed by the current voice turn, within the last 60 s, are offered a voice challenge; actions from
routines or the announcer never are. The code is not persisted (the live code exists only in memory, so a restart
fails closed); a 14-bit code gets no protection from hashing, so none is claimed. The hourly rate limit counts
challenge rows in the DB, so a reconnect does not reset it.

Replay hardening (voice-first pass): the read-back never contains the answer as one run of words ("say confirm,
followed by the code: X Y"), so a recording or an echo of any tail of it is not itself a valid answer; the read-back
stays in the echo memory for the whole life of its challenge (anchored to the challenge, not to when it was queued);
every code is fresh (never one of the last `RECENT_CODES` codes, kept only as salted hashes in memory); and a heard
answer that matches a recent old code is refused as a replay. There is no speaker identity: anyone who hears the
read-back (or sees the code on screen) inside the window can answer it. See SECURITY.md.

The `yes` mode (`pa voice set spoken-approval yes`): a plain "yes" instead of the code, also
for the tools in `policy.YES_MODE_TOOLS`. Only the newest waiting card can be approved: a later request takes the question
over, and a newer card that was not read out blocks the yes. What cannot be undone asks a second time and names the
action. A "yes" after the window reads the newest card out again (`renews`); it never approves by itself. Every other check
above stays: window, echo, meeting, lock, other sound, kill switch, private text.

The audit log gets `approval.challenge_issued`, `approval.attempt` and `approval.decided`: ids, counts and enums,
never the code, the transcript or audio. While a challenge is alive every utterance that looks like an answer
(or contains a code word) is swallowed here, so it never reaches the model.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import re
import secrets
import sqlite3
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal, NamedTuple
from uuid import UUID, uuid4

from pydantic import BaseModel

from personal_assistant.agent import clear_yes
from personal_assistant.agent.actions import ActionError
from personal_assistant.agent.approval_shown import OWN_READBACK, fully_shown
from personal_assistant.agent.policy import (
    OWNER_ORIGINS,
    OWNER_ORIGINS_BY_TOOL,
    VoiceClass,
    cannot_be_undone,
    takes_do_it,
    voice_class,
)
from personal_assistant.contracts.tools import ActionRecord, RiskTier
from personal_assistant.data.db import args_hash, audit
from personal_assistant.security import content_category
from personal_assistant.voice.approval_words import SOUND_ALIKE, WORDS
from personal_assistant.voice.speak.normalise import TrustedText, normalise_for_speech

SETTINGS_KEY = "approval"
WINDOW_S = 20.0
OPEN_DELAY_S = 0.4
# The window is for SAYING the answer. An answer begun inside it is still judged when recognition ends up to
# this long after it closed (a short answer that needs the second recogniser takes 8 to 10 s on a busy CPU). Nothing
# begun after the window is ever accepted, and no new challenge or speech starts meanwhile.
LATE_ANSWER_GRACE_S = 12.0
OUTPUT_LATENCY_S = (
    0.3  # extra margin for the output path (Bluetooth can add 100-300 ms); needs a live headset test
)
MAX_ATTEMPTS = 2
MAX_PER_HOUR = 6
MAX_PER_HOUR_YES = 40  # `yes` mode: spoken approvals are the user's usual way there
RENEW_WINDOW_S = (
    600  # `yes` mode: a "yes" said later than the window asks about the newest card again, this long
)
NEWER_WAITING = "Something newer is waiting too, so I approved nothing. Both are on your screen."
ISSUE_TIMEOUT_S = 60.0  # the client's played-ack must arrive by then, else the challenge lapses
MAX_PROPOSAL_AGE_S = 60  # only actions proposed this recently get a voice challenge
MIN_LOGPROB = -0.8
ECHO_MAX = 0.7
ECHO_WINDOW_S = 10.0
MAX_PREVIEW_CHARS = 90
RECENT_CODES = 64  # a new code is never one of these (salted hashes, in memory only)
LEFT_ON_SCREEN = "I've left it for you on screen."
NO_MATCH = "That didn't match; say it again or say cancel."
UNCLEAR = "I didn't catch that clearly; say it again or say cancel."
log = logging.getLogger(__name__)

# another process holds the microphone (PipeWire/Pulse capture stream). Said instead of the generic line;
# `{app}` is " The app is <name>." when the probe can name it with a plain name, else "".
MIC_BUSY_LINE = (
    "Another app is using the microphone, so I can't hear a spoken approval. Approve it on screen.{app}"
)
# another app is playing sound, so a "yes" may be the video's or the caller's and not the user's.
PLAYING_LINE = "Another app is playing sound, so I can't take a spoken approval. Approve it on screen.{app}"
_APP_NAME = re.compile(r"[A-Za-z][A-Za-z0-9 ._\-]{0,29}")
_CONFIRM_FORMS = frozenset({"confirm", "confirmed", "confirms"})


def inflection_map(words: Any) -> dict[str, str]:
    """Spoken inflections of the code words that Whisper writes for a clearly said word ("tiger" -> "tigers", "maple" ->
    "mapled"): form -> list word. Only the suffixes s, es, d, ed. A form is kept only when it maps to exactly one list
    word and is not itself a list word, so an inflection can never stand for a different code word (the shipped list keeps
    every pair of words 3 edits apart, so none of its forms collide; a custom list may, and then the form is dropped)."""
    base = {str(w).lower() for w in words if str(w).isalpha()}
    seen: dict[str, set[str]] = {}
    for w in base:
        for suf in ("s", "es", "d", "ed"):
            seen.setdefault(w + suf, set()).add(w)
    return {f: next(iter(ws)) for f, ws in seen.items() if len(ws) == 1 and f not in base}


class Desk(NamedTuple):
    """The desktop at one moment. None means it could not tell; a spoken approval needs every flag known and clear."""

    meeting: bool | None = None
    locked: bool | None = None
    mic: bool = False  # another app holds the microphone
    mic_app: str | None = None
    playing: bool | None = None  # another app is playing sound
    playing_app: str | None = None


def mic_busy_line(app: str | None, line: str = MIC_BUSY_LINE) -> str:
    """The spoken refusal. The holder's name is said only when it is a plain short name with no approval vocabulary."""
    name = (app or "").strip()
    ok = bool(_APP_NAME.fullmatch(name)) and not (
        set(_words(name)) & (_CONFIRM_FORMS | _YES | _CANCEL | _REJECT | {"say", "approve", "approved"})
    )
    return line.format(app=f" The app is {name}." if ok else "")


_DESK_LINES = {
    "state_unknown": "I can't tell if it's safe to approve by voice, so it stays on screen.",
    "meeting": "A call seems to be running, so I've left it for you on screen.",
    "locked": "The screen is locked, so it stays pending.",
}
CONVENIENCE_RISKS = (
    "Convenience mode lets a plain spoken 'yes' approve the class B actions (mark done, snooze, forget, capture "
    "note). Risks: anyone in earshot, or the television, can approve a pending action within its 20 second "
    "window, and speakers can feed the assistant's own voice back to the microphone. Health entries can never be "
    "approved by voice in either mode, and desktop control, mental health and accepting proposals still need a "
    "physical action in both modes."
)

# tools that store the user's free text as a note (the loop's CAPTURE_TOOLS): see `_private_text`
_TEXT_TOOLS = frozenset({"notes.quick_note", "memory.remember", "momentum.capture_note"})
Via = Literal["click", "voice_yes", "voice_code", "notification", "hotkey", "http"]
_FILLER = frozenset({"please", "okay", "ok", "yes", "thanks", "so"})
_YES = frozenset({"yes", "yeah", "yep", "confirm", "yes please", "yes confirm",
                  # what Whisper writes for a clearly said "confirm" / "approve" on a yes-or-no challenge
                  "confirmed", "approve", "approved", "yes approve"})  # fmt: skip
# the user's own words for it: whole answer only, and only for tasks and reminders (policy.takes_do_it)
_DO_IT = "yes do it"
JUST_YES = "For this one, say just yes or no."
_CANCEL = frozenset({"cancel", "stop", "never mind", "leave it", "not now", "later", "skip"})
_REJECT = frozenset({"no", "nope", "reject", "dont", "do not", "no thanks"})
# A Hinglish "no" in any reading (the safe direction: never approves anything), compared after the Roman
# spelling is folded (voice/hinglish_commands.py `_fold`: "nahin" -> "nahi", "chhodo" -> "chodo", "cancel" -> "kancel").
# The sets below hold the FOLDED spellings.
_REJECT_HINGLISH = frozenset({"nahi", "nahi karo", "mat karo", "mat kar", "nahi chahiye"})
_CANCEL_HINGLISH = frozenset({"rehne do", "rahne do", "chodo", "kancel kar do", "kancel karo", "jane do"})
# Natural ways to say yes. Used ONLY when the user switched `natural_yes` on (default off), ONLY for a yes-or-no
# challenge of class A (never a code, never class B in convenience mode; health and the like have no spoken approval
# at all), and ONLY as the whole utterance: "yes but ...", "go ahead and ..." are not answers.
NATURAL_YES = frozenset({"yes sir", "yeah go ahead", "yes go ahead", "go ahead"})
NATURAL_YES_HINGLISH = frozenset(
    {"han kar do", "ji han", "han ji"}
)  # folded: "haan kar do", "ji haan", "haan ji"


class ApprovalSettings(BaseModel):
    enabled: bool = True  # voice approvals at all (the UI click always works)
    mode: Literal["standard", "convenience", "yes"] = "standard"
    show_code_on_screen: bool = True
    # off by default: "yes sir" / "yeah go ahead" / "haan kar do"
    # also answer a class A yes-or-no challenge. See NATURAL_YES.
    natural_yes: bool = False


def load_settings(conn: sqlite3.Connection | None) -> ApprovalSettings:
    if conn is None:
        return ApprovalSettings()
    try:
        row = conn.execute("SELECT value_json FROM settings WHERE key=?", (SETTINGS_KEY,)).fetchone()
        return ApprovalSettings.model_validate_json(row[0]) if row else ApprovalSettings()
    except Exception:
        return ApprovalSettings()  # unreadable settings fall back to the strict default


def save_settings(conn: sqlite3.Connection, s: ApprovalSettings, ts: int) -> None:
    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (SETTINGS_KEY, s.model_dump_json(), ts),
    )


@dataclass
class Challenge:
    id: str
    action_id: str
    args_hash: str
    cls: VoiceClass
    session_key: int
    issued_at: float
    code: tuple[str, ...] | None  # in memory only, never persisted; None for "say yes" challenges
    mode: str
    attempts: int = 0
    utt: int | None = None  # the utterance that carried the read-back
    readback: str = ""  # what we said for this challenge: always in its echo memory while it lives
    playback_end: float | None = None
    window_open: float | None = None
    expires: float = 0.0
    state: str = "issued"  # issued open approved failed expired cancelled
    asked_again: bool = False  # short words nobody could read were asked for again (once)
    second: bool = False  # `yes` mode: this is the second question, for an action that cannot be undone


@dataclass(frozen=True)
class Offer:
    voice: bool
    say: str | None  # TrustedText when a challenge was issued
    reason: str = ""
    challenge_id: str | None = None


@dataclass(frozen=True)
class Heard:
    say: str | None  # None: swallow silently
    result: str
    decided: bool = False


class PhysicalRefused(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _fold_hinglish(words: list[str]) -> str:
    """The words with their Roman Hinglish spelling folded ("Haan kar do" -> "han kar do", "nahin" -> "nahi")."""
    from personal_assistant.voice.hinglish_commands import _fold

    return " ".join(_fold(w) for w in words)


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z' ]+", " ", text.lower().replace("’", "'")).replace("'", "").split()


def echo_similarity(transcript: str, recent_tts: str) -> float:
    a, b = _words(transcript), _words(recent_tts)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def draw_code(rng: Any = None, words: tuple[str, ...] = WORDS) -> tuple[str, str]:
    r = rng or secrets.SystemRandom()
    a = r.choice(words)
    b = r.choice([w for w in words if w != a])
    return a, b


def preview_whole(preview: str) -> bool:
    """True when the spoken read-back would carry the entire payload: nothing truncated, no code, link or markup
    replaced by a note, no approval words stripped. Otherwise the user could approve something never heard."""
    full = normalise_for_speech(preview, strip_approval=True)
    if "on screen" in full.lower() or re.search(r"<\s*/?\s*[a-z]", preview, re.IGNORECASE):
        return False
    if _words(normalise_for_speech(preview, strip_approval=False)) != _words(full):
        return False
    return len(re.sub(r"[:;]", ",", full).strip(" .,")) <= MAX_PREVIEW_CHARS


def repeats_tts(words: list[str], spoken: list[str], code: tuple[str, ...] | None, min_run: int) -> bool:
    """True when `words` contains a run of `min_run` words that we ourselves just said. The spoken code phrase
    ("confirm a b") is cut out of what we said first: saying it back is the legitimate answer."""
    pieces: list[list[str]] = []
    for s in spoken:
        w = _words(s)
        if code is not None:
            phrase = ["confirm", *code]
            n = len(phrase)
            cur: list[str] = []
            i = 0
            while i < len(w):
                if w[i : i + n] == phrase:
                    pieces.append(cur)
                    cur, i = [], i + n
                else:
                    cur.append(w[i])
                    i += 1
            pieces.append(cur)
        else:
            pieces.append(w)
    for i in range(len(words) - min_run + 1):
        run = words[i : i + min_run]
        for p in pieces:
            if any(p[j : j + min_run] == run for j in range(len(p) - min_run + 1)):
                return True
    return False


_NAME = frozenset({"jarvis"})


def without_name(words: list[str]) -> list[str]:
    """ "Yes, Jarvis" / "Hey Jarvis, yes" -> "yes": the name beside an answer changes nothing."""
    if words[:1] == ["hey"] and words[1:2] and words[1] in _NAME:
        words = words[1:]
    if len(words) > 1 and words[0] in _NAME:
        words = words[1:]
    return words[:-1] if len(words) > 1 and words[-1] in _NAME else words


def plain_yes(text: str) -> bool:
    return not clear_yes.is_question(text) and " ".join(without_name(_words(text))) in _YES


def _said_in_full(tool: str, args: Any) -> str | None:
    """`yes` mode: the question for a card whose preview is too long to be read out, or repeats a number the tool checks
    against the name. A bulk delete is counted, with its first names; the card shows every one, and it can be undone."""
    if not isinstance(args, dict):
        return None
    if tool == "momentum.drop_tasks":
        names = [safe_preview(str(t))[:40].rstrip(" ,") for t in args.get("titles") or []]
        if not names:
            return None
        n = len(names)
        more = f", and {n - 3} more" if n > 3 else ""
        return (
            f"Delete {'1 task' if n == 1 else f'{n} tasks'}: {', '.join(names[:3])}{more}. You can undo it."
        )
    if tool in ("momentum.stop_reminder", "momentum.move_reminder"):
        title = str(args.get("title") or "")
        if not title or not preview_whole(title):
            return None
        said = safe_preview(title)
        if tool == "momentum.stop_reminder":
            return f"Stop the reminder {said}."
        day, _, clock = str(args.get("when") or "").partition("T")
        return f"Move the reminder {said} to {day} at {clock}." if day and clock else None
    return None


def safe_preview(preview: str) -> str:
    """Untrusted action text (a task title, a note) made safe to read inside a trusted read-back: the approval
    vocabulary is stripped first, so injected text cannot say 'confirm ...' in the executor's voice."""
    out = normalise_for_speech(preview, strip_approval=True)
    out = re.sub(r"[:;]", ",", out).strip(" .,")
    return out[:MAX_PREVIEW_CHARS].rstrip(" ,") or "this action"


def newest_waiting(conn: sqlite3.Connection) -> str | None:
    """The id of the card proposed last among those that still wait."""
    row = conn.execute(
        "SELECT id FROM actions WHERE status='proposed' ORDER BY created_utc DESC, rowid DESC LIMIT 1"
    ).fetchone()
    return str(row[0]) if row is not None else None


class ApprovalManager:
    def __init__(
        self,
        conn: sqlite3.Connection,
        store: Any,  # ActionStore
        approvals: Any,  # ApprovalsImpl
        settings: Any,  # SettingsStore (kill switch)
        *,
        probe: Any = None,  # SystemProbe-like: .snapshot() -> SysState(.meeting, .locked)
        notifier: Any = None,  # notify.actions.ApprovalPrompt-like: .ask(title, body) -> "approve"|"reject"|None
        clock: Callable[[], float] = time.monotonic,  # windows live in memory on a monotonic clock
        wall: Callable[[], float] = time.time,  # audit and the hourly rate limit only
        rng: Any = None,
        words: tuple[str, ...] = WORDS,
        router: Callable[[str], Any] | None = None,
    ) -> None:
        self.on_match: Callable[[], None] | None = None  # set by the voice session for one heard() call
        self.conn, self.store, self.approvals, self.settings = conn, store, approvals, settings
        self.probe, self.notifier, self.clock, self.wall = probe, notifier, clock, wall
        self._rng = rng or secrets.SystemRandom()
        self._words = words
        self._router = router
        self.active: Challenge | None = None
        self._spoken: deque[tuple[float, str]] = deque()
        self._tasks: set[asyncio.Task[None]] = set()
        self._code_salt = secrets.token_bytes(16)
        self._recent_codes: deque[bytes] = deque(maxlen=RECENT_CODES)
        self._fail_closed_on_start()
        if getattr(approvals, "on_decided", None) is None:
            approvals.on_decided = self.action_decided

    # ------------------------------------------------------------------ settings
    def config(self) -> ApprovalSettings:
        return load_settings(self.conn)

    def update_config(self, patch: dict[str, Any]) -> ApprovalSettings:
        cur = self.config().model_dump()
        new = ApprovalSettings.model_validate({**cur, **patch})
        save_settings(self.conn, new, int(self.wall()))
        audit(self.conn, "user", "approval.settings_changed", outcome="ok", detail=new.model_dump())
        return new

    # ------------------------------------------------------------------ lifecycle
    def _fail_closed_on_start(self) -> None:
        rows = self.conn.execute(
            "SELECT id, action_id FROM approval_challenges WHERE state IN('issued','open')"
        ).fetchall()
        for r in rows:
            self.conn.execute("UPDATE approval_challenges SET state='expired' WHERE id=?", (r["id"],))
            audit(
                self.conn, "system", "approval.attempt", action_id=r["action_id"], outcome="timeout",
                detail={"challenge_id": r["id"], "result": "timeout"},
            )  # fmt: skip

    def _db_state(self, c: Challenge, state: str | None = None) -> None:
        """Audit copy only. A row that already reached a final state never changes again."""
        if state:
            c.state = state
        self.conn.execute(
            "UPDATE approval_challenges SET state=?, attempts=? WHERE id=? AND state IN('issued','open')",
            (c.state, c.attempts, c.id),
        )

    def _finish(self, c: Challenge, state: str) -> None:
        self._db_state(c, state)
        c.state = state
        if self.active is c:
            self.active = None

    def challenge_live(self) -> bool:
        return self._live() is not None

    def _live(self) -> Challenge | None:
        c = self.active
        if c is None:
            return None
        if c.state not in ("issued", "open"):
            return None
        # an open challenge stays for LATE_ANSWER_GRACE_S after its window, only so that an answer BEGUN inside the
        # window can still be judged when its recognition ends (`heard` refuses anything begun later)
        grace = LATE_ANSWER_GRACE_S if c.window_open is not None else 0.0
        if self.clock() >= c.expires + grace:
            self._attempt_audit(c, "timeout")
            self._finish(c, "expired")
            self._fallback(c)
            return None
        return c

    # ------------------------------------------------------------------ audit
    def _attempt_audit(
        self, c: Challenge, result: str, *, conf: float | None = None, sim: float | None = None
    ) -> None:
        detail: dict[str, Any] = {"challenge_id": c.id, "result": result, "attempt": c.attempts}
        if conf is not None:
            detail["stt_conf"] = round(conf, 2)
        if sim is not None:
            detail["echo_sim"] = round(sim, 2)
        audit(self.conn, "user", "approval.attempt", action_id=c.action_id, outcome=result, detail=detail)

    # ------------------------------------------------------------------ system state
    async def _sys(self) -> Desk:
        """The desktop now, asked every time: an answer from an earlier check is never reused."""
        if self.probe is None:
            return Desk()
        try:
            return await asyncio.to_thread(self._probe_sync)
        except Exception:
            return Desk()

    def _probe_sync(self) -> Desk:
        p = self.probe
        if hasattr(p, "fresh"):
            p = p.fresh()
        if hasattr(p, "locked") and hasattr(p, "mic_in_use") and hasattr(p, "camera_in_use"):
            locked, _ = p.locked()
            mic, _ = p.mic_in_use()
            cam, how = p.camera_in_use()
            unknown = mic is None or how == "unavailable"
            meeting = True if (mic or cam) else (None if unknown else False)
            holder = None
            if mic and hasattr(p, "mic_holder"):
                with contextlib.suppress(Exception):
                    holder = p.mic_holder()
            apps, _ = p.playing_apps() if hasattr(p, "playing_apps") else (None, "")
            return Desk(
                meeting, locked, mic is True, holder if isinstance(holder, str) else None,
                None if apps is None else bool(apps), next((a for a in apps or [] if a), None),
            )  # fmt: skip
        st = p.snapshot()
        return Desk(
            getattr(st, "meeting", None),
            getattr(st, "locked", None),
            playing=getattr(st, "other_speech", False),
        )

    def _desk_refusal(self, d: Desk) -> tuple[str, str | None] | None:
        """(reason, line to say or None) when the desktop rules a spoken approval out; None when all is known and clear.
        The line is plain text, so the normaliser still strips approval words from an app name."""
        if d.meeting is None or d.locked is None:
            return "state_unknown", None
        if d.meeting and not d.mic:
            return "meeting", None  # the camera only
        if not d.mic:
            if d.locked:
                return "locked", None
            if d.playing is None:
                return "state_unknown", None
            if not d.playing:
                return None
        reason, app, line = (
            ("mic_busy", d.mic_app, MIC_BUSY_LINE) if d.mic else ("other_audio", d.playing_app, PLAYING_LINE)
        )
        safe = app if app and _APP_NAME.fullmatch(app.strip()) else None
        log.info("approval.refused reason=%s app=%s", reason, safe or "unknown")
        return reason, mic_busy_line(app, line)

    def _kill(self) -> bool:
        return bool(self.settings.get_sync().kill_switch)

    # ------------------------------------------------------------------ speech echo memory
    def note_spoken(self, text: str) -> None:
        t = self.clock()
        self._spoken.append((t, text))
        while self._spoken and t - self._spoken[0][0] > ECHO_WINDOW_S * 3:
            self._spoken.popleft()

    def recent_tts(self, now: float | None = None) -> list[str]:
        """Each thing we said in the last 10 s (the echo check also looks at them joined)."""
        t = self.clock() if now is None else now
        return [s for ts, s in self._spoken if t - ts <= ECHO_WINDOW_S]

    def _echo_parts(self, c: Challenge | None = None) -> list[str]:
        parts = self.recent_tts()
        if c is not None and c.readback and c.readback not in parts:
            # anchored to the challenge: a long read-back never ages out of the check
            parts.append(c.readback)
        return parts

    def echo_sim(self, transcript: str, c: Challenge | None = None) -> float:
        parts = self._echo_parts(c)
        if not parts:
            return 0.0
        return max(
            echo_similarity(transcript, " ".join(parts)), *(echo_similarity(transcript, p) for p in parts)
        )

    # ------------------------------------------------------------------ issuing
    def _issued_last_hour(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM approval_challenges WHERE created_utc>=?", (int(self.wall()) - 3600,)
        ).fetchone()
        return int(row[0])

    def _private_text(self, rec: ActionRecord) -> bool:
        """A note, memory or capture whose text reads as health or relationship. Its tool is a general one (class A or
        B), but the text is filed private and kept from the model, so it is not read out or approved by voice either.
        Fails closed: text that cannot be read from the row counts as private."""
        if rec.tool not in _TEXT_TOOLS:
            return False
        try:
            row = self.conn.execute("SELECT args_json FROM actions WHERE id=?", (str(rec.id),)).fetchone()
            args = json.loads(row["args_json"]) if row is not None else None
            text = args.get("text") if isinstance(args, dict) else None
        except (sqlite3.Error, ValueError, TypeError):
            return True
        if not isinstance(text, str):
            return True
        return content_category.classify(text) is not None

    def _all_shown(self, rec: ActionRecord) -> bool:
        return fully_shown(self.store.registry.get(rec.tool), rec.args, rec.preview)

    def _stored_hash(self, action_id: str) -> str | None:
        """Hash of the arguments as stored in the action row. None when the row keeps only a hash of them (health):
        such an action has arguments that live in memory alone, so no spoken challenge can be bound to them."""
        row = self.conn.execute("SELECT args_json FROM actions WHERE id=?", (str(action_id),)).fetchone()
        if row is None:
            return None
        args = json.loads(row["args_json"])
        if isinstance(args, dict) and set(args) == {"sha256"}:
            return None
        return args_hash(args)

    async def offer(
        self, rec: ActionRecord, *, session_key: int = 0, user_text: str = "", turn_id: UUID | None = None
    ) -> Offer:
        """Decide how `rec` can be approved and, when by voice, create the challenge and its read-back."""
        spec = self.store.registry.get(rec.tool)
        cfg = self.config()
        if spec is None or rec.status != "proposed" or rec.tier != RiskTier.CONFIRM:
            return Offer(False, None, "not_proposed")
        yes_mode = cfg.mode == "yes"
        renewed = yes_mode and turn_id is not None and plain_yes(user_text) and self.renews(rec)
        if not renewed and (
            turn_id is None or rec.turn_id != turn_id or self.wall() - rec.created_utc > MAX_PROPOSAL_AGE_S
        ):
            return Offer(
                False, None, "not_this_turn"
            )  # routines and the announcer never get a voice challenge
        router_matched = self._router_matched(rec.tool, user_text)
        cls = voice_class(
            spec.spec, mode=cfg.mode, router_matched=router_matched, origin=self._origin(str(rec.id))
        )
        if cls == VoiceClass.PHYSICAL:
            return Offer(False, None, "physical_only")
        if self._private_text(rec):
            return Offer(False, None, "private_text")  # never read aloud, never saved by a spoken yes
        if not cfg.enabled:
            return Offer(False, None, "disabled")
        if self._kill():
            return Offer(False, None, "kill_switch")
        if self._stored_hash(str(rec.id)) is None:
            return Offer(False, None, "args_in_memory")
        in_full = _said_in_full(rec.tool, rec.args) if yes_mode else None
        if in_full is None and spec.spec.data_class.value != "health" and not preview_whole(rec.preview):
            return Offer(
                False, None, "preview_incomplete"
            )  # truncated or stripped: it must be read on screen
        if in_full is None and rec.tool not in OWN_READBACK and not self._all_shown(rec):
            return Offer(
                False, None, "preview_incomplete"
            )  # an argument the read-back would not say (audit F1)
        refused = self._desk_refusal(await self._sys())
        if refused is not None:
            return Offer(False, refused[1], refused[0])
        live = self._live()
        if live is not None and yes_mode and live.state in ("issued", "open") and self._newer_waiting(live):
            self._attempt_audit(
                live, "superseded"
            )  # a later request: the question is about the newest card only
            self._finish(live, "cancelled")
            live = None
        if live is not None:
            return Offer(False, None, "busy")
        if self._issued_last_hour() >= (MAX_PER_HOUR_YES if yes_mode else MAX_PER_HOUR):
            return Offer(False, None, "rate")
        return self._issue(rec, spec, cls, cfg, session_key, router_matched)

    def renews(self, rec: ActionRecord) -> bool:
        """`yes` mode: a "yes" said after the window may ask about this card again: the newest one waiting, from the
        user's own request, minutes old. Asking is all it does; the answer to that question decides."""
        if rec.turn_id is None or self.wall() - rec.created_utc > RENEW_WINDOW_S:
            return False
        owner = OWNER_ORIGINS | OWNER_ORIGINS_BY_TOOL.get(rec.tool, frozenset())
        return self._origin(str(rec.id)) in owner and newest_waiting(self.conn) == str(rec.id)

    def _newer_waiting(self, c: Challenge) -> bool:
        """A card from a later request waits too. Cards of the same request count as one: the question named its card."""
        newest = newest_waiting(self.conn)
        if newest is None or newest == c.action_id:
            return False
        turns = [
            r[0]
            for r in self.conn.execute("SELECT turn_id FROM actions WHERE id IN (?,?)", (newest, c.action_id))
        ]
        return len(turns) != 2 or turns[0] is None or turns[0] != turns[1]

    def _origin(self, action_id: str) -> str | None:
        """The path that proposed this action ("remind", "router", "planner", ...), from the loop's own propose audit row
        . None when there is no such row: voice_class then treats the proposal as not the user's."""
        row = self.conn.execute(
            "SELECT detail_json FROM audit_log WHERE event='propose' AND actor='assistant' AND action_id=? "
            "ORDER BY id DESC LIMIT 1",
            (action_id,),
        ).fetchone()
        try:
            origin = json.loads(row[0] or "{}").get("origin") if row is not None else None
        except (ValueError, AttributeError):
            return None
        return origin if isinstance(origin, str) else None

    def _router_matched(self, tool: str, user_text: str) -> bool:
        if self._router is None or not user_text:
            return False
        try:
            m = self._router(user_text)
        except Exception:
            return False
        return getattr(m, "tool", None) == tool

    def _issue(
        self, rec: ActionRecord, spec: Any, cls: VoiceClass, cfg: ApprovalSettings, session_key: int,
        router_matched: bool,
    ) -> Offer:  # fmt: skip
        now = self.clock()
        needs_code = cls == VoiceClass.B and cfg.mode == "standard"
        code = self._fresh_code() if needs_code else None
        c = Challenge(
            id=str(uuid4()),
            action_id=str(rec.id),
            args_hash=self._stored_hash(str(rec.id)) or "",
            cls=cls,
            session_key=session_key,
            issued_at=now,
            code=code,
            mode=cfg.mode,
            expires=now + ISSUE_TIMEOUT_S,
        )
        self.conn.execute(
            "INSERT INTO approval_challenges(id,action_id,args_hash,class,state,attempts,created_utc) "
            "VALUES(?,?,?,?,?,?,?)",
            (c.id, c.action_id, c.args_hash, cls.value, "issued", 0, int(self.wall())),
        )
        self.active = c
        audit(
            self.conn, "system", "approval.challenge_issued", tool=rec.tool, action_id=c.action_id,
            outcome="issued", detail={"challenge_id": c.id, "class": cls.value, "mode": cfg.mode},
        )  # fmt: skip
        say = self._readback(rec, spec, c, router_matched)
        c.readback = str(say)
        return Offer(True, say, "", c.id)  # the session notes it with `spoken()` when it is really played

    def _code_key(self, code: tuple[str, ...]) -> bytes:
        return hashlib.sha256(self._code_salt + " ".join(code).encode()).digest()

    def _fresh_code(self) -> tuple[str, str]:
        """A code from the CSPRNG that is none of the recent ones (so an old recording never fits a new challenge).
        With a degenerate RNG, the first unused pair in word order is taken instead."""
        for _ in range(32):
            code = draw_code(self._rng, self._words)
            if self._code_key(code) not in self._recent_codes:
                break
        else:
            code = next(
                (a, b)
                for a in self._words
                for b in self._words
                if a != b and self._code_key((a, b)) not in self._recent_codes
            )
        self._recent_codes.append(self._code_key(code))
        return code

    def _is_old_code(self, c: Challenge, words: list[str]) -> bool:
        core = [w for w in words if w not in _FILLER and w != "confirm"]
        if len(core) != 2 or (c.code is not None and tuple(core) == c.code):
            return False
        return self._code_key((core[0], core[1])) in self._recent_codes

    def _readback(self, rec: ActionRecord, spec: Any, c: Challenge, router_matched: bool) -> TrustedText:
        in_full = _said_in_full(rec.tool, rec.args) if c.mode == "yes" else None
        if in_full is not None:
            what = in_full
        elif spec.spec.data_class.value == "health":
            what = "Log the health entry you just described?"
        else:
            what = safe_preview(rec.preview).rstrip(".") + "."
        undoable = spec.spec.undo.value != "none"
        if c.code is not None:
            tail = "" if undoable else " This cannot be undone."
            # never "confirm X Y" in one run: a replayed tail of this read-back must not be the answer
            a, b = c.code
            return TrustedText(f"{what}{tail} To approve, say confirm, followed by the code: {a} {b}.")
        return TrustedText(f"{what} Yes or no.")

    # ------------------------------------------------------------------ playback
    def sent(self, challenge_id: str | None, utt: int) -> None:
        """The session has sent the read-back as utterance `utt`. The window does not open yet."""
        c = self.active
        if c is not None and c.state == "issued" and (challenge_id is None or c.id == challenge_id):
            c.utt = utt

    def acked(self, utt: int, session_key: int) -> None:
        """The client says utterance `utt` finished playing. The window opens 400 ms later (plus the output
        latency margin) and lasts 20 s. Only the session the challenge was issued to can open it."""
        c = self._live()
        if c is None or c.state != "issued" or c.utt is None or c.utt != utt or c.session_key != session_key:
            return
        now = self.clock()
        c.playback_end = now  # the ack reaches us after the audio ended, so this is never early
        c.window_open = now + OPEN_DELAY_S + OUTPUT_LATENCY_S
        c.expires = c.window_open + WINDOW_S
        self._db_state(c, "open")

    def playing_challenge(self) -> str | None:
        c = self.active
        return c.id if c is not None and c.state == "issued" else None

    # ------------------------------------------------------------------ the answer
    def _natural(self, c: Challenge) -> bool:
        """Natural yes forms count for this challenge: switched on by the user, class A, a yes-or-no question."""
        return bool(self.config().natural_yes) and c.cls == VoiceClass.A and c.code is None

    def _candidate(self, c: Challenge, words: list[str]) -> str | None:
        """What kind of answer this utterance looks like: 'answer', 'cancel', 'reject' or None (unrelated)."""
        t = " ".join(words)
        if t in _CANCEL:
            return "cancel"
        if t in _REJECT:
            return "reject"
        folded = _fold_hinglish(words)
        if folded in _CANCEL_HINGLISH:
            return "cancel"
        if folded in _REJECT_HINGLISH:
            return "reject"
        if "confirm" in words or t in _YES:
            return "answer"
        if t == _DO_IT and c.mode == "yes":
            return "answer"  # judged in `_matches`: it must never reach the model while a card asks yes or no
        if self._natural(c) and (t in NATURAL_YES or folded in NATURAL_YES_HINGLISH):
            return "answer"
        if c.code and any(w in c.code for w in words):
            return "answer"  # a code word on its own must still never reach the model
        return None

    def _fold(self, c: Challenge, words: list[str]) -> list[str]:
        """Code challenges only: "confirmed"/"confirms" -> "confirm", and an inflection of one of THIS code's words
        ("tigers") or its other spelling (approval_words.SOUND_ALIKE: "anker") -> that word. The comparison after this is still exact (constant-time) on the folded words; nothing
        folds onto a word outside the live code, and digits never reach here (`_words` keeps letters only)."""
        if c.code is None:
            return words
        infl = self._inflections()
        out = []
        for w in words:
            if w in _CONFIRM_FORMS:
                out.append("confirm")
            elif w not in c.code and infl.get(w) in c.code:
                out.append(infl[w])
            elif w not in c.code and w not in self._words and SOUND_ALIKE.get(w) in c.code:
                out.append(SOUND_ALIKE[w])  # the same sound in another spelling ("anker")
            elif w == "".join(c.code) and w not in self._words:
                # both words of THIS code written without the
                # space ("applefish"), in order. The same letters, so the exact comparison below is unchanged.
                out.extend(c.code)
            else:
                out.append(w)
        return out

    def _inflections(self) -> dict[str, str]:
        cached = getattr(self, "_infl_cache", None)
        if cached is None or cached[0] is not self._words:
            cached = (self._words, inflection_map(self._words))
            self._infl_cache = cached
        return cached[1]

    def _takes_do_it(self, c: Challenge) -> bool:
        """ "Yes, do it" counts for this card: `yes` mode, a task or reminder, never as the second yes to a warning."""
        if c.mode != "yes" or c.code is not None or c.second:
            return False
        spec = self.store.registry.get(self.store.get(c.action_id).tool)
        return spec is not None and takes_do_it(spec.spec)

    def _matches(self, c: Challenge, words: list[str]) -> bool:
        core = list(words)
        while core and core[0] in _FILLER and not (c.code is None and len(core) == 1):
            core = core[1:]
        while core and core[-1] in _FILLER and not (c.code is None and len(core) == 1):
            core = core[:-1]
        if c.code is not None:
            heard = " ".join(core).encode()
            return hmac.compare_digest(heard, " ".join(("confirm", *c.code)).encode())
        # `yes` mode: "yes please" too (the filler rule turns it into "please")
        if " ".join(core) in _YES or (c.mode == "yes" and " ".join(words) in _YES):
            return True
        if " ".join(words) == _DO_IT:
            return self._takes_do_it(c)
        # the whole utterance, never a part of it (the filler rule above would turn "yes sir" into "sir")
        return self._natural(c) and (
            " ".join(words) in NATURAL_YES or _fold_hinglish(words) in NATURAL_YES_HINGLISH
        )

    async def heard(
        self,
        text: str,
        *,
        avg_logprob: float | None,
        started_ago: float,
        session_key: int = 0,
        alts: Sequence[tuple[str, float | None]] = (),
        at_start: Desk | None = None,
    ) -> Heard | None:
        """Judge one transcribed utterance. None: nothing to do with a challenge (send it to the model as usual).

        `alts`: the second recogniser's readings of the same audio with their confidence. One is used only
        when the first reading is no answer at all, and only for a Hinglish answer: a "no" always, a yes under
        `_natural`. A code is never read from them."""
        c = self._live()
        if c is None:
            return None
        started = self.clock() - started_ago
        if c.window_open is not None and (
            started >= c.expires or self.clock() >= c.expires + LATE_ANSWER_GRACE_S
        ):
            # begun after the window closed: too late, whatever it says (the challenge only waited for a late reading)
            self._attempt_audit(c, "timeout")
            self._finish(c, "expired")
            self._fallback(c)
            return None
        words = self._fold(c, _words(text))
        if c.mode == "yes":
            words = without_name(words)
        kind = self._candidate(c, words)
        if kind is None:
            for alt_text, alt_lp in alts:
                alt_words = _words(alt_text or "")
                folded = _fold_hinglish(alt_words)
                hinglish_no = folded in _REJECT_HINGLISH or folded in _CANCEL_HINGLISH
                hinglish_yes = self._natural(c) and folded in NATURAL_YES_HINGLISH
                if hinglish_no or hinglish_yes:
                    words, kind, text, avg_logprob = (
                        alt_words,
                        self._candidate(c, alt_words),
                        alt_text,
                        alt_lp,
                    )
                    break
        if kind is None:
            return None
        if c.session_key != session_key:
            return Heard(None, "other_session")  # swallowed: another client never learns or answers the code
        if kind == "cancel":
            self._attempt_audit(c, "cancel")
            self._finish(c, "cancelled")
            return Heard("Okay. " + LEFT_ON_SCREEN, "cancel")
        if kind == "reject":  # the safe direction: needs no window and no checks
            self._attempt_audit(c, "reject")
            c.state = "rejecting"
            rec = await self.approvals.reject(UUID(c.action_id))
            self._finish(c, "cancelled")
            return Heard("Okay, rejected." if rec.status == "rejected" else LEFT_ON_SCREEN, "reject", True)
        if self._kill():
            return self._fail(c, "kill_switch", "I can't approve anything while the kill switch is on.")
        # as it was when the answer began (a clip that said "yes" may be over by now), and as it is now
        for desk in (*([at_start] if at_start is not None else []), await self._sys()):
            refused = self._desk_refusal(desk)
            if refused is not None:
                return self._fail(c, refused[0], refused[1] or _DESK_LINES[refused[0]])
        # answers are judged only after the client acked the read-back, 400 ms later: the whole capture must follow
        if c.window_open is None or c.playback_end is None or started < c.window_open:
            self._attempt_audit(c, "echo")  # begun before the window: our own voice, a TV, or too early
            return Heard(None, "early")
        sim = self.echo_sim(text, c)
        if sim >= ECHO_MAX or repeats_tts(words, self._echo_parts(c), c.code, 3 if c.code else 2):
            self._attempt_audit(c, "echo", sim=sim)
            return Heard(None, "echo")
        c.attempts += 1
        if avg_logprob is None or avg_logprob <= MIN_LOGPROB:
            self._attempt_audit(c, "low_conf", conf=avg_logprob, sim=sim)
            return self._miss(c, UNCLEAR, "low_conf")
        if self._is_old_code(c, words):
            self._attempt_audit(c, "replay", conf=avg_logprob, sim=sim)  # an earlier challenge's answer
            return self._miss(c, NO_MATCH, "replay")
        if clear_yes.is_question(text) or not self._matches(c, words):  # "yes?" is a question
            self._attempt_audit(c, "mismatch", conf=avg_logprob, sim=sim)
            return self._miss(c, JUST_YES if " ".join(words) == _DO_IT else NO_MATCH, "mismatch")
        if c.mode == "yes" and self._newer_waiting(c):
            self._attempt_audit(c, "newer", conf=avg_logprob, sim=sim)
            self._finish(c, "cancelled")
            return Heard(NEWER_WAITING, "newer")
        self._attempt_audit(c, "match", conf=avg_logprob, sim=sim)
        if c.mode == "yes" and not c.second and (again := self._second_question(c)) is not None:
            return Heard(again, "second")
        cb, self.on_match = (
            self.on_match,
            None,
        )  # one acknowledgement ("Okay.") before the action runs
        if cb is not None:
            try:
                cb()
            except Exception:  # noqa: BLE001, S110 - a sound, never a reason not to approve
                pass
        return await self._decide(c, "voice_code" if c.code is not None else "voice_yes")

    def _second_question(self, c: Challenge) -> TrustedText | None:
        """`yes` mode: the first yes to something that cannot be undone. The same challenge asks once more, by name; its
        window opens again only when this question has been played. None: the action can be undone."""
        rec = self.store.get(c.action_id)
        spec = self.store.registry.get(rec.tool)
        if spec is not None and not cannot_be_undone(spec.spec):
            return None
        what = _said_in_full(rec.tool, rec.args) or safe_preview(rec.preview).rstrip(".") + "."
        say = TrustedText(f"This cannot be undone: {what} Are you sure? Yes or no.")
        c.second, c.attempts, c.asked_again, c.utt, c.readback = True, 0, False, None, str(say)
        c.window_open = c.playback_end = None
        c.expires = self.clock() + ISSUE_TIMEOUT_S
        self._db_state(c, "issued")
        return say

    def ask_again(self, *, started_ago: float, session_key: int) -> str | None:
        """Short words that are no answer and no request, begun while the user was being asked "Yes or no": what
        to say instead of nothing, once per challenge. It approves nothing and counts as no attempt."""
        c = self._live()
        if c is None or c.session_key != session_key or c.window_open is None or c.asked_again:
            return None
        if not c.window_open <= self.clock() - started_ago < c.expires or self.clock() >= c.expires:
            return None
        c.asked_again = True
        return UNCLEAR

    def _miss(self, c: Challenge, say: str, result: str) -> Heard:
        if c.attempts >= MAX_ATTEMPTS:
            self._finish(c, "failed")
            self._fallback(c)
            return Heard(LEFT_ON_SCREEN, result)
        self._db_state(c)
        return Heard(say, result)

    def _fail(self, c: Challenge, result: str, say: str) -> Heard:
        self._attempt_audit(c, result)
        self._finish(c, "failed")
        if result != "kill_switch":
            self._fallback(c)
        return Heard(say, result)

    async def _decide(self, c: Challenge, via: Via) -> Heard:
        c.state = "approving"  # single use: nothing can re-enter this challenge from here on
        try:
            done = await self._approve_bound(c, via)
        except ActionError:
            self._finish(c, "cancelled")
            return Heard("That was already decided, so there's nothing to do.", "raced")
        except PhysicalRefused as exc:
            self._finish(c, "failed")
            return Heard(LEFT_ON_SCREEN, exc.reason)
        except Exception as exc:
            self._finish(c, "failed")
            return Heard(f"I couldn't do that: {type(exc).__name__}.", "error")
        ok = done.status == "succeeded"
        summary = (done.result.summary if done.result else "") if ok else ""
        return Heard(summary or ("Done." if ok else "That didn't go through."), "approved", True)

    async def _approve_bound(self, c: Challenge, via: Via) -> ActionRecord:
        """Approve exactly the action and arguments the challenge was issued for. The arguments are re-read from the
        stored row now; the conditional UPDATE proposed->approved and the challenge open->approved are one
        transaction in `ActionStore.mark_approved`, so a click racing this loses and nothing runs twice."""
        if self._stored_hash(c.action_id) != c.args_hash:
            raise PhysicalRefused("changed")
        done = await self.approvals.approve(UUID(c.action_id), via=via, challenge_id=c.id)
        c.state = "approved"
        if self.active is c:
            self.active = None
        return done  # type: ignore[no-any-return]

    # ------------------------------------------------------------------ physical channels
    async def _physical_gate(self) -> None:
        locked = (await self._sys()).locked
        if locked is True:
            raise PhysicalRefused("locked")
        if self._kill():
            raise PhysicalRefused("kill_switch")

    async def approve_active(self, via: Via = "hotkey") -> ActionRecord:
        """`pa approve`: approves only the action being challenged right now, only while its window is open and
        the screen is unlocked. Same-user trust boundary: any process of yours can call this (see SECURITY.md)."""
        c = self._live()
        if c is None or c.state != "open" or c.window_open is None or self.clock() < c.window_open:
            raise PhysicalRefused("nothing_pending")
        if self.clock() >= c.expires:
            raise PhysicalRefused(
                "nothing_pending"
            )  # the late-answer grace is for speech already begun, not for this
        await self._physical_gate()
        c.state = "approving"
        try:
            return await self._approve_bound(c, via)
        except ActionError as exc:
            self._finish(c, "cancelled")
            raise PhysicalRefused("not_pending") from exc
        except PhysicalRefused:
            self._finish(c, "failed")
            raise

    async def reject_active(self) -> ActionRecord:
        c = self._live()
        if c is None:
            raise PhysicalRefused("nothing_pending")
        await self._physical_gate()
        self._finish(c, "cancelled")
        rejected: ActionRecord = await self.approvals.reject(UUID(c.action_id))
        return rejected

    async def decide_action(self, action_id: str, approve: bool, via: Via = "notification") -> ActionRecord:
        """A notification button: refused while locked, the action must still be proposed."""
        await self._physical_gate()
        rec = self.store.get(action_id)
        if rec.status != "proposed":
            raise PhysicalRefused("not_pending")
        if approve and via == "notification" and not self._all_shown(rec):
            raise PhysicalRefused(
                "preview_incomplete"
            )  # the button's text left something out: the card decides
        decided: ActionRecord = (
            await self.approvals.approve(UUID(action_id), via=via)
            if approve
            else await self.approvals.reject(UUID(action_id))
        )
        return decided

    def action_decided(self, action_id: str) -> None:
        """Called by ApprovalsImpl after any approve or reject: a click ends a challenge for that action."""
        c = self.active
        if c is not None and c.action_id == str(action_id):
            self._finish(c, "cancelled")

    def withdraw(self, session_key: int) -> bool:
        """The user said "stop" or pressed Stop while this session's question was open: the question is over, so no later
        "yes" answers something that was cut off, and reminders are not held back for it. Nothing is decided: the card waits."""
        c = self._live()
        if c is None or c.session_key != session_key or c.state not in ("issued", "open"):
            return False
        self._attempt_audit(c, "cancel")
        self._finish(c, "cancelled")
        return True

    # ------------------------------------------------------------------ fallback
    def _fallback(self, c: Challenge) -> None:
        """After a failed or timed-out voice challenge: notification buttons. The action stays proposed."""
        if self.notifier is None:
            return
        try:
            rec = self.store.get(c.action_id)
        except Exception:
            return
        if rec.status != "proposed":
            return
        try:
            task = asyncio.get_running_loop().create_task(self._ask(rec))
        except RuntimeError:
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _ask(self, rec: ActionRecord) -> None:
        sensitive = rec.preview.startswith("(health")
        body = "A health entry is waiting for your approval." if sensitive else rec.preview
        if not self._all_shown(rec):  # Approve would be refused (`decide_action`), so say where it works
            body = "Something needs your approval. Open the Approvals page to see all of it and approve it there."
        try:
            choice = await asyncio.to_thread(self.notifier.ask, "Approval needed", body)
        except Exception:
            return
        if choice not in ("approve", "reject"):
            return
        with contextlib.suppress(Exception):
            await self.decide_action(str(rec.id), choice == "approve", "notification")

    # ------------------------------------------------------------------ UI
    def active_view(self, reveal_code: bool = False) -> dict[str, Any]:
        """For GET /api/v1/approvals/active. The code appears only while the window is open, only when the caller
        proved it is the UI (`reveal_code`), and only if the setting allows. Otherwise the UI shows buttons."""
        c = self._live()
        if c is None:
            return {"action_id": None, "code_visible_on_screen": False, "expires_utc": None, "buttons": False}
        show = bool(
            reveal_code
            and self.config().show_code_on_screen
            and c.code is not None
            and c.state == "open"
            and self.clock() < c.expires  # not during the late-answer grace
        )
        out: dict[str, Any] = {
            "action_id": c.action_id,
            "code_visible_on_screen": show,
            "expires_utc": int(self.wall() + max(0.0, c.expires - self.clock())),
            "buttons": True,  # Approve / Reject buttons are always safe to show: they are physical channels
        }
        if show and c.code is not None:
            out["code"] = " ".join(c.code)
        return out


@dataclass
class SessionApproval:
    """What one /ws/voice session talks to (`session.approval`). Thin: all decisions live in the manager."""

    manager: ApprovalManager
    session: Any
    _challenge_id: str | None = field(default=None, init=False)
    _began: asyncio.Task[Desk] | None = field(default=None, init=False)
    on_match: Callable[[], None] | None = field(default=None, init=False)  # see ApprovalManager.heard

    @property
    def key(self) -> int:
        return id(self.session)

    @property
    def allowed(self) -> bool:
        """Voice approval needs a client that cannot hear itself: a native half-duplex daemon, or verified
        headphones. A browser tab or any client that sent no capabilities gets physical approvals only."""
        caps = getattr(self.session, "client_caps", None) or {}
        return (
            caps.get("native") is True
            and (caps.get("half_duplex") is True or caps.get("headphones") is True)
            and caps.get("output_ok") is not False
            and getattr(self.session, "output_ok", True) is not False
        )

    async def readback(
        self, action: ActionRecord, user_text: str = "", turn_id: UUID | None = None
    ) -> str | None:
        if not self.allowed:
            return None
        offer = await self.manager.offer(action, session_key=self.key, user_text=user_text, turn_id=turn_id)
        self._challenge_id = offer.challenge_id
        if offer.reason in ("mic_busy", "other_audio"):
            return offer.say  # plain text: why no spoken approval is possible, and that it waits on screen
        return offer.say if offer.voice else None

    def spoken(self, text: str) -> None:
        self.manager.note_spoken(text)

    def challenge_open(self) -> bool:
        """A voice challenge is live: nothing else may speak, or it would talk over (or into) the read-back."""
        return self.manager.challenge_live()

    def speech_began(self) -> None:
        """Somebody started to speak while a challenge waits: look at the desktop now, not only when recognition ends."""
        self._began = asyncio.create_task(self.manager._sys()) if self.manager.challenge_live() else None

    def sent(self, utt: int) -> None:
        self.manager.sent(self._challenge_id, utt)

    def acked(self, utt: int) -> None:
        self.manager.acked(utt, self.key)

    def withdraw(self) -> bool:
        return self.manager.withdraw(self.key)

    def ask_again(self, *, started_ago: float) -> str | None:
        return self.manager.ask_again(started_ago=started_ago, session_key=self.key)

    async def heard(self, text: str, tr: Any, *, started_ago: float) -> Heard | None:
        alts = [
            (str(t), lp)
            for t, lp in (
                (getattr(tr, "alt_roman_text", None), getattr(tr, "alt_roman_avg_logprob", None)),
                (getattr(tr, "alt_text", None), getattr(tr, "alt_avg_logprob", None)),
            )
            if t
        ]
        began, self._began = self._began, None
        at_start = await began if began is not None else None
        self.manager.on_match = self.on_match
        try:
            return await self.manager.heard(
                text,
                avg_logprob=getattr(tr, "avg_logprob", None),
                started_ago=started_ago,
                session_key=self.key,
                alts=alts,
                at_start=at_start,
            )
        finally:
            self.manager.on_match = None


def attach(app_state: Any, session: Any) -> Callable[[], None]:
    """Called by /ws/voice for each connection; a no-op unless voice approvals are installed on the app."""
    mgr = getattr(app_state, "voice_approvals", None)
    if mgr is None:
        return lambda: None
    ap = SessionApproval(mgr, session)
    session.approval = ap
    orig = session.mark_played

    def mark_played(utt: int) -> None:  # the client's `played{utterance_id}` ack opens the answer window
        orig(utt)
        ap.acked(utt)

    session.mark_played = mark_played

    def detach() -> None:
        session.approval = None
        session.mark_played = orig

    return detach


def build(runtime: Any, notifier: Any = None, probe: Any = None, **kw: Any) -> ApprovalManager:
    from personal_assistant.agent import router
    from personal_assistant.announce.sysstate import SystemProbe

    return ApprovalManager(
        runtime.conn,
        runtime.store,
        runtime.services.approvals,
        runtime.settings,
        probe=probe if probe is not None else SystemProbe(),
        notifier=notifier,
        router=lambda text: router.route(text),
        **kw,
    )


def install(app: Any, runtime: Any, notifier: Any = None) -> ApprovalManager:
    """Create the manager, store it on `app.state.voice_approvals` and mount the API."""
    from personal_assistant.api.voice_approvals import router as api_router
    from personal_assistant.notify.actions import make_prompt

    mgr = build(runtime, notifier if notifier is not None else make_prompt())
    app.state.voice_approvals = mgr
    app.include_router(api_router)
    return mgr


def dumps_view(view: dict[str, Any]) -> str:  # for tests and logs: the code is never part of a log line
    return json.dumps({k: v for k, v in view.items() if k != "code"})
