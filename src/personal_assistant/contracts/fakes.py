"""Importable fakes for every contract. FROZEN. Owner: SCAFFOLD.

`fake_services` builds a `Services` bundle; `pa serve --fake` uses it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from typing import Literal
from uuid import UUID, uuid4

import numpy as np

from personal_assistant.contracts.events import (
    ApprovalRequired,
    ChatEvent,
    TextDelta,
    Thinking,
    ToolResultEvent,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.ops import OpsCard, OpsItem, OpsSnapshot
from personal_assistant.contracts.services import (
    DocSource,
    IngestStatus,
    MemoryItem,
    Services,
)
from personal_assistant.contracts.settings import AppSettings
from personal_assistant.contracts.tools import ActionRecord, RiskTier, ToolResult
from personal_assistant.contracts.voice import AudioFormat, Transcript


def _now() -> int:
    return int(time.time())


# --------------------------------------------------------------------------- assistant


class FakeAssistantService:
    """Plays scripted events. `delay_s` is slept before each event after the first, to imitate a slow model.

    `script` is a list of events, or a callable `(turn_id, text) -> events`. When it is None a default
    turn is produced: turn_started, thinking, text_delta (echo), turn_done. Events built with a
    placeholder turn_id are re-stamped with the real turn id.
    """

    def __init__(
        self,
        script: Sequence[ChatEvent] | Callable[[UUID, str], Iterable[ChatEvent]] | None = None,
        *,
        delay_s: float = 0.0,
        first_delay_s: float = 0.0,
    ) -> None:
        self.script = script
        self.delay_s = delay_s
        self.first_delay_s = first_delay_s
        self.calls: list[tuple[str, str, str]] = []
        self.cancelled: list[UUID] = []
        self._cancel_flags: dict[UUID, asyncio.Event] = {}

    def _events(self, turn_id: UUID, text: str) -> list[ChatEvent]:
        if callable(self.script):
            return list(self.script(turn_id, text))
        if self.script is not None:
            return list(self.script)
        return [
            TurnStarted(turn_id=turn_id),
            Thinking(turn_id=turn_id, elapsed_s=0.0, queued=False),
            TextDelta(turn_id=turn_id, text=f"You said: {text}"),
            TurnDone(turn_id=turn_id, message_id=1),
        ]

    async def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"], tts_recent: bool = False
    ) -> AsyncIterator[ChatEvent]:
        self.calls.append((conversation_id, text, source))
        turn_id = uuid4()
        cancel = asyncio.Event()
        self._cancel_flags[turn_id] = cancel
        try:
            for i, event in enumerate(self._events(turn_id, text)):
                wait = self.first_delay_s if i == 0 else self.delay_s
                if wait > 0:
                    try:
                        await asyncio.wait_for(cancel.wait(), timeout=wait)
                        return  # cancelled while waiting
                    except TimeoutError:
                        pass
                if cancel.is_set():
                    return
                yield event
        finally:
            self._cancel_flags.pop(turn_id, None)

    def recent_crisis(self) -> bool:
        return False

    async def cancel(self, turn_id: UUID) -> None:
        self.cancelled.append(turn_id)
        flag = self._cancel_flags.get(turn_id)
        if flag is not None:
            flag.set()


# --------------------------------------------------------------------------- approvals / actions


def sample_action(status: str = "proposed", tool: str = "momentum.mark_done") -> ActionRecord:
    return ActionRecord(
        id=uuid4(),
        turn_id=uuid4(),
        tool=tool,
        args={"task_id": 1},
        preview="Mark task 1 done",
        tier=RiskTier.CONFIRM,
        status=status,
        result=None,
        created_utc=_now(),
        decided_utc=None,
    )


class FakeApprovalService:
    def __init__(self, pending: list[ActionRecord] | None = None) -> None:
        self._actions: dict[UUID, ActionRecord] = {a.id: a for a in (pending or [sample_action()])}

    async def pending(self) -> list[ActionRecord]:
        return [a for a in self._actions.values() if a.status == "proposed"]

    async def approve(self, action_id: UUID) -> ActionRecord:
        a = self._actions[action_id]
        a = a.model_copy(
            update={
                "status": "succeeded",
                "decided_utc": _now(),
                "result": ToolResult(ok=True, summary="Done (fake)."),
            }
        )
        self._actions[action_id] = a
        return a

    async def reject(self, action_id: UUID) -> ActionRecord:
        a = self._actions[action_id].model_copy(update={"status": "rejected", "decided_utc": _now()})
        self._actions[action_id] = a
        return a


class FakeActionLog:
    def __init__(self, records: list[ActionRecord] | None = None) -> None:
        self._records = {r.id: r for r in (records or [sample_action("succeeded", "business_hub.add_task")])}

    async def recent(self, limit: int = 100) -> list[ActionRecord]:
        return list(self._records.values())[:limit]

    async def undo(self, action_id: UUID) -> ActionRecord:
        r = self._records[action_id].model_copy(update={"status": "undone", "decided_utc": _now()})
        self._records[action_id] = r
        return r


# --------------------------------------------------------------------------- ops / memory / ingest / settings


class FakeOpsService:
    """Fixed cards, including an unavailable one and a stale one."""

    async def snapshot(self, *, refresh: bool = False) -> OpsSnapshot:
        now = _now()
        return OpsSnapshot(
            generated_utc=now,
            cards=[
                OpsCard(
                    id="today",
                    title="Today",
                    state="ok",
                    items=[OpsItem(label="Write the investor update", value="due 17:00")],
                    link="http://127.0.0.1:8765/",
                    fetched_utc=now,
                ),
                OpsCard(
                    id="pipeline",
                    title="Pipeline",
                    state="stale",
                    reason="last refresh 12 min ago",
                    items=[OpsItem(label="Seed stage", value="3 deals")],
                    fetched_utc=now - 720,
                ),
                OpsCard(
                    id="focus",
                    title="Focus pace",
                    state="unavailable",
                    reason="focus-shield is not running on 127.0.0.1:8768",
                    fetched_utc=now,
                ),
            ],
        )


class FakeMemoryService:
    def __init__(self) -> None:
        now = _now()
        self._items: dict[int, MemoryItem] = {
            1: MemoryItem(
                id=1,
                text="Prefers short answers.",
                kind="preference",
                origin="user",
                pinned=True,
                created_utc=now,
                updated_utc=now,
            )
        }
        self._next = 2

    async def list_items(self, *, include_deleted: bool = False) -> list[MemoryItem]:
        return list(self._items.values())

    async def create(self, text: str, *, kind: Literal["fact", "preference"] = "fact") -> MemoryItem:
        now = _now()
        item = MemoryItem(
            id=self._next, text=text, kind=kind, origin="user", created_utc=now, updated_utc=now
        )
        self._items[item.id] = item
        self._next += 1
        return item

    async def update(
        self,
        memory_id: int,
        *,
        text: str | None = None,
        pinned: bool | None = None,
        share_with_llm: bool | None = None,
    ) -> MemoryItem:
        changes: dict[str, object] = {"updated_utc": _now()}
        if text is not None:
            changes["text"] = text
        if pinned is not None:
            changes["pinned"] = pinned
        if share_with_llm is not None:
            changes["share_with_llm"] = share_with_llm
        item = self._items[memory_id].model_copy(update=changes)
        self._items[memory_id] = item
        return item

    async def delete(self, memory_id: int) -> None:
        self._items.pop(memory_id, None)


class FakeIngestService:
    def __init__(self) -> None:
        self._sources: dict[int, DocSource] = {1: DocSource(id=1, path="/tmp/fake-notes")}
        self._next = 2

    async def list_sources(self) -> list[DocSource]:
        return list(self._sources.values())

    async def add_source(self, path: str, *, globs: str | None = None) -> DocSource:
        src = DocSource(id=self._next, path=path, **({"globs": globs} if globs else {}))
        self._sources[src.id] = src
        self._next += 1
        return src

    async def update_source(
        self, source_id: int, *, enabled: bool | None = None, share_with_llm: bool | None = None
    ) -> DocSource:
        changes: dict[str, object] = {}
        if enabled is not None:
            changes["enabled"] = enabled
        if share_with_llm is not None:
            changes["share_with_llm"] = share_with_llm
        src = self._sources[source_id].model_copy(update=changes)
        self._sources[source_id] = src
        return src

    async def scan(self, source_id: int) -> IngestStatus:
        self._sources[source_id] = self._sources[source_id].model_copy(update={"last_scan_utc": _now()})
        return IngestStatus(source_id=source_id, documents=3, chunks=12, last_scan_utc=_now())

    async def status(self) -> list[IngestStatus]:
        return [IngestStatus(source_id=s.id, last_scan_utc=s.last_scan_utc) for s in self._sources.values()]


class FakeSettingsService:
    def __init__(self, settings: AppSettings | None = None) -> None:
        self._settings = settings or AppSettings()

    async def get(self) -> AppSettings:
        return self._settings

    async def put(self, s: AppSettings) -> AppSettings:
        self._settings = s
        return s


def fake_services(assistant: FakeAssistantService | None = None) -> Services:
    return Services(
        assistant=assistant or FakeAssistantService(),
        approvals=FakeApprovalService(),
        actions=FakeActionLog(),
        ops=FakeOpsService(),
        memory=FakeMemoryService(),
        ingest=FakeIngestService(),
        settings=FakeSettingsService(),
    )


def approval_script(turn_id: UUID, text: str) -> list[ChatEvent]:
    """A scripted turn that asks for approval; handy for UI work."""
    action = sample_action()
    return [
        TurnStarted(turn_id=turn_id),
        TextDelta(turn_id=turn_id, text="I need your approval for that."),
        ApprovalRequired(action=action),
        ToolResultEvent(action_id=action.id, ok=True, summary="Pending approval", link=None),
        TurnDone(turn_id=turn_id, message_id=2),
    ]


# --------------------------------------------------------------------------- voice fakes


class FakeSTT:
    """Returns scripted texts in order (repeats the last one when exhausted)."""

    name = "fake-stt"
    input_format = AudioFormat(sample_rate=16000)

    def __init__(self, texts: Sequence[str] = ("hello assistant",)) -> None:
        self.texts = list(texts)
        self.loaded = False
        self.calls = 0

    def load(self) -> None:
        self.loaded = True

    def transcribe(
        self, audio: np.ndarray, *, language: str = "en", hotwords: list[str] | None = None
    ) -> Transcript:
        text = self.texts[min(self.calls, len(self.texts) - 1)] if self.texts else ""
        self.calls += 1
        return Transcript(text=text, confidence=1.0, duration_s=len(audio) / 16000, engine=self.name)


class FakeTTS:
    """Returns `ms_per_char` milliseconds of a 440 Hz sine per character."""

    name = "fake-tts"
    output_format = AudioFormat(sample_rate=24000)

    def __init__(self, ms_per_char: int = 10) -> None:
        self.ms_per_char = ms_per_char
        self.loaded = False
        self.sentences: list[str] = []

    def load(self) -> None:
        self.loaded = True

    def synthesize(self, sentence: str, *, voice: str, speed: float = 1.0) -> np.ndarray:
        self.sentences.append(sentence)
        n = int(self.output_format.sample_rate * self.ms_per_char * len(sentence) / 1000 / max(speed, 0.1))
        t = np.arange(n, dtype=np.float32) / self.output_format.sample_rate
        return (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


class FakeVAD:
    """Returns scripted probabilities per frame; repeats the last (or 0.0) when exhausted."""

    def __init__(self, probs: Sequence[float] = (), frame_samples: int = 512) -> None:
        self.frame_samples = frame_samples
        self.probs = list(probs)
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def prob(self, frame: np.ndarray) -> float:
        if not self.probs:
            return 0.0
        p = self.probs[min(self._i, len(self.probs) - 1)]
        self._i += 1
        return p


class FakeAudioSource:
    def __init__(self, frames: Sequence[np.ndarray] = ()) -> None:
        self._frames = list(frames)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        for f in self._frames:
            yield f


class FakeAudioSink:
    """Records calls as ('play', utterance_id, n_samples, sample_rate) and ('cancel', utterance_id)."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    async def play(self, utterance_id: int, pcm: np.ndarray, fmt: AudioFormat) -> None:
        self.calls.append(("play", utterance_id, int(pcm.shape[0]), fmt.sample_rate))

    async def cancel(self, utterance_id: int) -> None:
        self.calls.append(("cancel", utterance_id))


class FakeNotifier:
    def __init__(self, result: bool = True) -> None:
        self.result = result
        self.sent: list[tuple[str, str, str]] = []

    def notify(self, title: str, body: str, *, urgency: Literal["low", "normal"] = "normal") -> bool:
        self.sent.append((title, body, urgency))
        return self.result
