"""A voice turn that waits on a slow tool (Project Wellbeing, a web search).

When the agent reports `Thinking(phase="slow")`, the session says the fixed acknowledgement, ends its own turn and hands
the rest of the agent's events to `SlowTurns`. From then on the microphone is free: a reminder or a task command is a
new turn of its own and is answered at once. This class

- shows every event on screen as it arrives (the whole answer is in the window);
- says the ONE "still with you" line only if nobody is talking and nothing else is being said at that moment;
- when the answer is ready, waits until the session is idle (no turn running, the user not mid-sentence, no spoken
  approval open) and then says it once: at most three sentences, then "More on screen.";
- stops talking when the user starts a new request (`hush`): the answer stays on screen;
- cancels the call on Stop (`cancel`). "never mind" is an ordinary turn that the agent answers (agent/slow.py).

With guests present (privacy mode) the acknowledgement is the neutral "One moment." and a health answer is not read out.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from personal_assistant.contracts.events import (
    ApprovalRequired,
    Crisis,
    ErrorEvent,
    TextDelta,
    Thinking,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
)
from personal_assistant.voice.conversation import prosody
from personal_assistant.voice.segmenter import SentenceSegmenter, strip_inline
from personal_assistant.voice.speak.crisis_line import crisis_sentences, split_help
from personal_assistant.voice.speak.normalise import HelpText, TrustedText, normalise_for_speech
from personal_assistant.voice.speak.plan import ADVICE_MAX_SENTENCES, ADVICE_MAX_WORDS, SpeakPlan
from personal_assistant.voice.speak.screen_only import ON_SCREEN_LINE, ScreenOnly, clean_spoken
from personal_assistant.voice.speak.stream import SecureStream

log = logging.getLogger(__name__)

# tools whose result summary is already the spoken form (at most three sentences, then "More on screen.")
SUMMARY_TOOLS = frozenset({"wellbeing.ask", "wellbeing.research", "web.research"})
IDLE_POLL_S = 0.05
IDLE_WAIT_S = 120.0  # an answer that could not be said within this long stays on screen only
CANCEL_WAIT_S = 3.0


@dataclass
class _Job:
    turn_id: UUID | None
    private: bool
    health: bool = False  # a health tool had already started before the hand-over
    task: asyncio.Task[None] | None = None
    own: bool = True  # the answer holds the user's own details, or that is not known
    cancelled: bool = False  # Stop: nothing more is said for this job
    hushed: bool = False  # the user started a new request while the answer was being said
    utt: int | None = None
    said: list[str] = field(default_factory=list)


class SlowTurns:
    def __init__(self, session: Any) -> None:
        self.s = session
        self._jobs: list[_Job] = []
        self._speaking = asyncio.Lock()  # one background line at a time

    @property
    def active(self) -> bool:
        """A slow call is still running (or its answer has not been said yet)."""
        return any(j.task is not None and not j.task.done() for j in self._jobs)

    @property
    def speaking(self) -> bool:
        return self._speaking.locked()

    def adopt(self, events: Any, turn_id: UUID | None, *, private: bool, health: bool = False) -> None:
        """Take over the rest of a turn's events (the voice session calls this right after the acknowledgement)."""
        job = _Job(turn_id=turn_id, private=private, health=health)
        self._jobs.append(job)
        job.task = asyncio.create_task(self._run(job, events))
        job.task.add_done_callback(lambda _t: self._forget(job))

    def _forget(self, job: _Job) -> None:
        if job in self._jobs:
            self._jobs.remove(job)

    async def cancel(self) -> bool:
        """Stop: cancel every slow call of this session (the agent closes the HTTP request) and say nothing more about
        them. True when there was one."""
        jobs = [j for j in self._jobs if j.task is not None and not j.task.done()]
        for j in jobs:
            j.cancelled = True
            await self._silence(j)
            if j.turn_id is not None:
                with contextlib.suppress(Exception):
                    await self.s.assistant.cancel(j.turn_id)
        tasks = [j.task for j in jobs if j.task is not None]
        if tasks:  # the agent ends the turn with a `cancelled` event; do not wait for it for ever
            _done, late = await asyncio.wait(tasks, timeout=CANCEL_WAIT_S)
            for t in late:
                t.cancel()
            await asyncio.gather(*late, return_exceptions=True)
        return bool(jobs)

    async def hush(self) -> None:
        """The user started a new request: stop saying a slow answer (it stays on screen). The call itself goes on."""
        for j in self._jobs:
            if j.utt is not None:
                j.hushed = True
                await self._silence(j)

    async def close(self) -> None:
        """The session ended: cancel the calls and the tasks."""
        for j in list(self._jobs):
            j.cancelled = True
            if j.turn_id is not None:
                with contextlib.suppress(Exception):
                    await self.s.assistant.cancel(j.turn_id)
            if j.task is not None:
                j.task.cancel()
        await asyncio.gather(
            *(j.task for j in list(self._jobs) if j.task is not None), return_exceptions=True
        )

    # ------------------------------------------------------------------ the rest of the turn
    async def _run(self, job: _Job, events: Any) -> None:
        from personal_assistant.voice import session as vs  # late: the session module imports this one

        s = self.s
        seg = SentenceSegmenter()
        plan = (
            SpeakPlan(
                min(s.speech.max_sentences, ADVICE_MAX_SENTENCES), min(s.speech.max_words, ADVICE_MAX_WORDS)
            )
            if s.speech.short_answers
            else None
        )
        secure = SecureStream(s._configured_wake)
        eyes = ScreenOnly()
        lines: list[str] = []
        helplines: list[str] = []  # fixed crisis and helpline sentences: always said, guests or not
        personal: bool | None = None  # the agent's own word on the finished answer (TurnDone.private)
        answered = False
        summary_ids: set[Any] = set()
        summarised = False
        health = job.health

        def say(sentence: str) -> None:
            sentence, left_out = clean_spoken(sentence)
            if left_out and plan is not None:
                plan.leave_on_screen()
            out = plan.feed(sentence) if plan is not None and sentence else sentence
            if out:
                lines.append(out)

        try:
            async for ev in events:
                await s._emit(ev)
                if isinstance(ev, Thinking) and ev.phase == "still":
                    if ev.note and not job.cancelled and not job.private:
                        await self._say(job, [ev.note], wait=False)
                elif isinstance(ev, ToolStarted):
                    health = health or ev.action.tool.startswith(vs.HEALTH_TOOL_PREFIXES)
                    if ev.action.tool in SUMMARY_TOOLS:
                        summary_ids.add(ev.action.id)
                elif isinstance(ev, ToolResultEvent) and ev.action_id in summary_ids and ev.ok:
                    summarised = (
                        True  # the tool's own spoken form; the full text that follows is for the screen
                    )
                    whole = SentenceSegmenter()
                    lines.extend(
                        x
                        for x in (clean_spoken(y)[0] for y in [*whole.feed(ev.summary), *whole.flush()])
                        if x
                    )
                elif isinstance(ev, TurnDone):
                    personal = ev.private
                elif isinstance(ev, TextDelta):
                    answered = True
                    if summarised or vs._TOOL_STATUS.match(ev.text):
                        continue
                    rest, found = split_help(ev.text)
                    helplines.extend(found)
                    for sentence in seg.feed(secure.feed(eyes.feed(rest))):
                        say(sentence)
                elif isinstance(
                    ev, Crisis
                ):  # cannot follow a slow acknowledgement today; never dropped if it does
                    s._card_at = s._clock()
                    helplines.extend(
                        crisis_sentences(strip_inline(ev.card.body), ev.card.lines, ev.card.title)
                    )
                elif isinstance(ev, ApprovalRequired):
                    lines.append(vs.APPROVAL_PHRASE)
                elif isinstance(ev, ErrorEvent):
                    if ev.code == "cancelled":
                        job.cancelled = True  # stopped: the turn that stopped it has already said so
                    else:
                        lines.append(strip_inline(vs.spoken_error(ev.code, ev.message)))
            if not summarised:
                for sentence in [*seg.feed(secure.feed(eyes.flush()) + secure.flush()), *seg.flush()]:
                    say(sentence)
                if eyes.dropped and plan is not None:
                    plan.leave_on_screen()
                on_screen = eyes.dropped or (plan is not None and plan.short.trimmed_note)
                if on_screen and not lines:
                    lines.append(ON_SCREEN_LINE)
                else:
                    lines.extend(plan.finish() if plan is not None else [])
            # an answer with no end of turn cannot be told apart: treated as the user's own
            own = health or bool(personal) or (personal is None and (answered or summarised))
            if own and (
                job.private or s._privacy_on()
            ):  # guests present, or here since: on screen, never read out
                lines = [vs.PRIVATE_PHRASE if health else vs.GUEST_PHRASE]
            lines.extend(helplines)
            if job.cancelled or not lines:
                return
            job.own = own
            await self._say(job, lines, wait=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the spoken line only names the failure
            log.warning("slow voice turn failed: %s", type(exc).__name__, exc_info=True)
            await s._emit(ErrorEvent(code="voice_error", message=f"Voice turn failed: {type(exc).__name__}"))
            if not job.cancelled:
                with contextlib.suppress(Exception):
                    await self._say(job, [vs.FAILED_PHRASE], wait=True)
        finally:
            closer = getattr(events, "aclose", None)
            if closer is not None:
                with contextlib.suppress(BaseException):
                    await closer()

    # ------------------------------------------------------------------ speech outside a turn
    def _idle(self) -> bool:
        s = self.s
        if s.busy or s._in_speech or s._ptt_active or s.stopped:
            return False
        fn = getattr(getattr(s, "approval", None), "challenge_open", None)
        try:
            return not (bool(fn()) if callable(fn) else False)
        except Exception:  # noqa: BLE001 - cannot tell whether a spoken approval is open: stay quiet
            return False

    async def _wait_idle(self) -> bool:
        waited = 0.0
        while not self._idle():
            if self.s.stopped or waited >= IDLE_WAIT_S:
                return False
            await asyncio.sleep(IDLE_POLL_S)
            waited += IDLE_POLL_S
        return True

    async def _silence(self, job: _Job) -> None:
        utt, job.utt = job.utt, None
        if utt is None or self.s._sink is None:
            return
        with contextlib.suppress(Exception):
            await self.s._sink.cancel(utt)
        await self.s._emit({"type": "tts_cancel", "utterance_id": utt})

    async def _say(self, job: _Job, lines: list[str], *, wait: bool) -> None:
        """Say `lines` as one utterance. `wait`: queue politely until the session is idle; otherwise say it only if it is
        idle right now (the "still with you" line is dropped rather than talked over anyone)."""
        s = self.s
        if s._sink is None:
            return
        async with self._speaking:
            if wait:
                if not await self._wait_idle():
                    return
            elif not self._idle():
                return
            fmt = s.tts.output_format
            utt = s._next_utt
            s._next_utt += 1
            began = False
            spoken: list[str] = []
            hung = False  # the engine hung on an ordinary sentence: only lines with the helplines are still tried
            for line in lines:
                if hung and not isinstance(line, HelpText):
                    continue
                trusted = isinstance(line, TrustedText)
                text = normalise_for_speech(
                    line,
                    headphones=s.headphones,
                    wake_phrase=s._configured_wake(),
                    strip_approval=not trusted,
                )
                if not any(c.isalnum() for c in text):
                    continue
                try:
                    pcm = await (s._synth_help(text) if isinstance(line, HelpText) else s._synth(text))
                except TimeoutError:  # the engine hangs: do not wait again for each further sentence
                    await s._emit(
                        ErrorEvent(code="tts_failed", message="Speech synthesis failed.", retryable=True)
                    )
                    if isinstance(line, HelpText):
                        break
                    hung = True
                    continue
                except Exception as e:  # noqa: BLE001
                    log.warning(
                        "speech synthesis failed: %s: %s",
                        type(e).__name__,
                        str(e)[:200] if isinstance(e, OSError) else "",
                    )
                    await s._emit(
                        ErrorEvent(code="tts_failed", message="Speech synthesis failed.", retryable=True)
                    )
                    continue
                if job.cancelled or job.hushed or s._ptt_active or s.stopped:
                    # stopped, or the user began a new request meanwhile (`hush`): the rest stays on screen. The VAD
                    # alone does not count here: with loudspeakers it also hears this answer's first sentence
                    break
                s.echo.note(text)
                if s.approval is not None:
                    with contextlib.suppress(Exception):
                        s.approval.spoken(text)
                if not began:
                    began = True
                    job.utt = utt
                    await s._emit({"type": "tts_begin", "utterance_id": utt, "sample_rate": fmt.sample_rate})
                # "louder" / "quieter" hold for an answer said outside a turn too
                await s._sink.play(utt, prosody.apply_gain(pcm, s.conversation.volume), fmt)
                spoken.append(text)
            if began and job.utt == utt:
                await s._emit({"type": "tts_end", "utterance_id": utt})
                job.utt = None
            if spoken and wait:
                job.said = spoken
                s._last_spoken = spoken  # "repeat that" says the answer again
                s._last_private = job.own
