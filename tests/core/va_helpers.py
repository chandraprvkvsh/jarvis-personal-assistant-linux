"""Shared harness for the voice-approval tests (builder P)."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from personal_assistant.agent.voice_approval import ApprovalManager
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.tools.base import ToolEnv

from .helpers import make_runtime

# far apart: edit distance 4 between any two. No "m": the spoken answer passes through clean_transcript, whose filler
# stripper removes "mmmm" ("mm"), so codes containing it could never match (the old intermittent session failure).
WORDS = tuple(f"{c}{c}{c}{c}" for c in "bcdfghjklynpqrstvwxz")
LOGP = -0.2  # a confident transcript


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


class Probe:
    def __init__(self) -> None:
        self.meeting: bool | None = False  # what mic_in_use reports
        self.lock: bool | None = False
        self.camera = False
        self.holder: str | None = None  # the app holding the microphone, when known
        self.playing: list[str] | None = []  # other apps playing sound

    def locked(self) -> tuple[bool | None, str]:
        return self.lock, "fake"

    def mic_in_use(self, ignore_apps: Any = None) -> tuple[bool | None, str]:
        return self.meeting, "fake"

    def camera_in_use(self) -> tuple[bool, str]:
        return self.camera, "fake"

    def mic_holder(self, ignore_apps: Any = None) -> str | None:
        return self.holder

    def playing_apps(self) -> tuple[list[str] | None, str]:
        return self.playing, "fake"


class Notifier:
    def __init__(self, choice: str | None = None) -> None:
        self.asked: list[tuple[str, str]] = []
        self.choice = choice

    def ask(self, title: str, body: str) -> str | None:
        self.asked.append((title, body))
        return self.choice


class Mom:
    def __init__(self) -> None:
        self.done: list[int] = []

    async def mark_done(self, task_id: int, actual_min: Any = None) -> dict[str, Any]:
        self.done.append(task_id)
        return {"id": task_id}

    async def tasks(self, limit: int = 20) -> list[Any]:
        return []


class FH:
    def __init__(self) -> None:
        self.added: list[Any] = []

    async def add_task(self, body: Any, key: Any) -> dict[str, Any]:
        self.added.append(body)
        return {"id": 5, "write_id": 7, "undo_until_utc": 9999999999}


class Harness:
    def __init__(self, tmp_path: Any, **kw: Any) -> None:
        self.mom, self.fh = Mom(), FH()
        self.rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=self.mom, business_hub=self.fh))
        self.clock, self.probe, self.notifier = Clock(), Probe(), Notifier()
        self.mgr = ApprovalManager(
            self.rt.conn, self.rt.store, self.rt.services.approvals, self.rt.settings,
            probe=self.probe, notifier=self.notifier, clock=self.clock, words=WORDS, **kw,
        )  # fmt: skip
        self.turn = uuid4()
        self.utt = 0

    def propose(
        self, tool: str = "momentum.mark_done", args: Any = None, turn: Any = None, preview: str = ""
    ) -> Any:
        args = args if args is not None else {"task_id": 7}
        return self.rt.store.create(
            turn or self.turn, None, tool, args, preview or f"Do {tool} {args}", RiskTier.CONFIRM, "proposed"
        )

    async def challenge(self, rec: Any = None, *, ack: bool = True, session: int = 1) -> Any:
        rec = rec or self.propose()
        offer = await self.mgr.offer(rec, session_key=session, turn_id=rec.turn_id)
        if offer.voice:
            self.mgr.note_spoken(str(offer.say))  # what the session does when it plays the read-back
        if ack and offer.voice:
            self.utt += 1
            self.mgr.sent(None, self.utt)
            self.mgr.acked(self.utt, session)
            self.clock.advance(1.5)  # past the 400 ms tail and the output margin
        return rec, offer

    async def say(self, text: str, *, logp: float | None = LOGP, ago: float = 0.5, session: int = 1) -> Any:
        return await self.mgr.heard(text, avg_logprob=logp, started_ago=ago, session_key=session)

    @property
    def code(self) -> str:
        assert self.mgr.active is not None and self.mgr.active.code is not None
        return " ".join(self.mgr.active.code)

    def status(self, rec: Any) -> str:
        return str(self.rt.store.get(rec.id).status)

    def events(self, name: str) -> list[Any]:
        return list(self.rt.conn.execute("SELECT * FROM audit_log WHERE event=?", (name,)))
