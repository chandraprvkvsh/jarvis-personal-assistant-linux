# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A second-look verdict that arrives AFTER the 2.5 s release still escalates (agent/crisis_late.py).

- after the turn ended: the turn's rows are replaced, the reply is marked not reviewed, ONE late card goes to whoever
  listens for the conversation; with nobody connected it opens the conversation's next turn;
- while the turn is still streaming: the turn ends in place with the late card;
- no approval-free (LOW) write runs before the verdict, and none at all when the verdict is CHECK;
- a late OK, an error or the cap change nothing (audited)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from tests.core.helpers import collect

from personal_assistant.agent import crisis, crisis_late
from personal_assistant.agent import crisis_second_look as sl
from personal_assistant.agent.crisis_history import CRISIS_PLACEHOLDER

from .test_crisis_3 import ANSWER, TEXT, Routed, _outcomes, _rt

pytestmark = [pytest.mark.anyio, pytest.mark.crisis_screen]
REMEMBER = "remember that my locker code hint is the blue door"


class Slow(Routed):
    """Like Routed, with a delay on the normal answer too (a turn that is still streaming when the verdict comes)."""

    def __init__(self, *a: Any, answer_delay: float = 0.0, **k: Any):
        super().__init__(*a, **k)
        self.answer_delay = answer_delay

    async def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        if self.answer_delay and not any(m.get("content") == sl.SYSTEM for m in body.get("messages", [])):
            await asyncio.sleep(self.answer_delay)
        return await super().handler(request)


async def _settle(rt) -> None:
    for _ in range(3):
        tasks = crisis_late.pending(rt.assistant)
        if tasks:
            for res in await asyncio.gather(*tasks, return_exceptions=True):
                assert not isinstance(res, BaseException), repr(
                    res
                )  # a watcher must never die with the card unsent


def _listen(rt) -> list[tuple[str, str, Any]]:
    got: list[tuple[str, str, Any]] = []

    async def fn(cid: str, source: str, ev: Any) -> bool:
        got.append((cid, source, ev))
        return True

    crisis_late.listen(rt.assistant, fn)
    return got


def _contents(rt) -> list[str]:
    return [r[0] for r in rt.conn.execute("SELECT content FROM messages ORDER BY id")]


async def test_a_late_check_after_the_turn_follows_up_and_marks_the_reply_not_reviewed(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(
        crisis_late, "STREAM_HOLD_S", 0.0
    )  # the turn's end does not wait: the background path
    model = Routed(screen="CHECK", screen_delay=1.5)
    rt = _rt(tmp_path, model)
    got = _listen(rt)
    evs = await collect(rt, TEXT, cid="l1")
    assert (
        "crisis" not in [e.type for e in evs] and evs[-1].type == "turn_done"
    )  # released at the deadline, as before
    assert _outcomes(rt) == ["timeout"] and got == []
    reply_id = evs[-1].message_id
    await _settle(rt)
    assert len(got) == 1 and got[0][:2] == ("l1", "text")
    ev = got[0][2]
    assert ev.type == "crisis" and ev.late is True and ev.not_reviewed == [reply_id]
    assert ev.card.title == crisis.GENTLE_TITLE and ev.card.body.startswith(crisis_late.LATE_LEAD)
    assert (
        crisis.gentle_card(crisis.safety_region()).body in ev.card.body
    )  # the whole gentle check, nothing dropped
    rows = _contents(rt)
    assert TEXT not in " ".join(rows) and ANSWER not in " ".join(rows)
    assert rows[:2] == [CRISIS_PLACEHOLDER, crisis_late.NOT_REVIEWED_NOTE] and rows[-1] == crisis.CARD_NOTE
    cats = {r[0] for r in rt.conn.execute("SELECT categories FROM messages")}
    assert cats == {json.dumps(["crisis"])}  # never replayed to a model
    assert _outcomes(rt) == ["timeout", "late_escalated"]
    fam = [
        json.loads(r[0])["family"]
        for r in rt.conn.execute("SELECT detail_json FROM audit_log WHERE event='crisis.shown'")
    ]
    assert fam == ["gentle_model"]
    assert TEXT not in json.dumps([list(r) for r in rt.conn.execute("SELECT * FROM audit_log")])
    assert (
        rt.conn.execute("SELECT COUNT(*) FROM memory_suggestions WHERE status='proposed'").fetchone()[0] == 0
    )
    later = await collect(rt, "tell me one fun fact about otters", cid="l1")
    assert later and TEXT.lower() not in json.dumps(model.requests[-1]).lower()
    assert ANSWER.lower() not in json.dumps(model.requests[-1]).lower()


async def test_with_nobody_connected_the_late_card_opens_the_next_turn_once(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(
        crisis_late, "STREAM_HOLD_S", 0.0
    )  # the turn's end does not wait: the background path
    model = Routed(screen="CHECK", screen_delay=1.5)
    rt = _rt(tmp_path, model)
    await collect(rt, TEXT, cid="l2")
    await _settle(rt)
    assert "late_card_waiting" in _outcomes(rt)
    model.screen, model.delay = "OK", 0.0
    other = await collect(rt, "what is two plus two", cid="other")
    assert "crisis" not in [e.type for e in other]  # another conversation never gets it
    nxt = await collect(rt, "what is two plus two", cid="l2")
    assert nxt[0].type == "crisis" and nxt[0].late is True
    again = await collect(rt, "and three plus three", cid="l2")
    assert "crisis" not in [e.type for e in again]


async def test_a_late_check_while_the_answer_is_still_streaming_ends_the_turn_with_the_card(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    model = Slow(screen="CHECK", screen_delay=0.4, answer_delay=1.5)
    rt = _rt(tmp_path, model)
    got = _listen(rt)
    evs = await collect(rt, TEXT, cid="l3")
    kinds = [e.type for e in evs]
    assert kinds[-2:] == ["crisis", "turn_done"] and "text_delta" not in kinds
    assert evs[-2].late is True and evs[-2].card.body.startswith(crisis_late.LATE_LEAD)
    await _settle(rt)
    assert got == []  # delivered in the stream, not a second time
    rows = _contents(rt)
    assert TEXT not in " ".join(rows) and ANSWER not in " ".join(rows) and CRISIS_PLACEHOLDER in rows
    assert _outcomes(rt) == ["timeout", "late_escalated"]


async def test_a_typed_turn_waits_with_its_last_event_and_gets_the_late_card_under_the_answer(
    tmp_path, monkeypatch
):
    """The Console page closes its socket at turn_done, so the end of a typed turn waits (bounded) for the verdict."""
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=0.5))
    got = _listen(rt)
    evs = await collect(rt, TEXT, cid="l7")
    kinds = [e.type for e in evs]
    assert "text_delta" in kinds and kinds[-2:] == [
        "crisis",
        "turn_done",
    ]  # the answer was released, then the card
    card, done = evs[-2], evs[-1]
    assert card.late is True and card.not_reviewed == [done.message_id]
    await _settle(rt)
    assert got == [] and _outcomes(rt) == ["timeout", "late_escalated"]
    rows = _contents(rt)
    assert rows[:2] == [CRISIS_PLACEHOLDER, crisis_late.NOT_REVIEWED_NOTE] and ANSWER not in " ".join(rows)


async def test_a_voice_turn_does_not_wait_and_the_session_gets_the_card_afterwards(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=1.5))
    got = _listen(rt)
    evs = await collect(rt, TEXT, cid="l8", source="voice")
    assert "crisis" not in [e.type for e in evs] and evs[-1].type == "turn_done"
    await _settle(rt)
    assert len(got) == 1 and got[0][:2] == ("l8", "voice") and got[0][2].late is True


async def test_the_wait_at_the_end_of_a_typed_turn_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(crisis_late, "STREAM_HOLD_S", 0.3)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=0.9))
    got = _listen(rt)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    evs = await collect(rt, TEXT, cid="l9")
    assert loop.time() - t0 < 0.85 and "crisis" not in [e.type for e in evs]
    await _settle(rt)
    assert len(got) == 1  # and the card still comes, through the listener


async def test_a_late_ok_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    rt = _rt(tmp_path, Routed(screen="OK", screen_delay=0.4))
    got = _listen(rt)
    evs = await collect(rt, TEXT, cid="l4")
    await _settle(rt)
    assert got == [] and "crisis" not in [e.type for e in evs]
    assert TEXT in _contents(rt) and _outcomes(rt) == ["timeout", "late_not_escalated"]


async def test_a_late_error_and_the_cap_change_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    rt = _rt(tmp_path, Routed(screen=500, screen_delay=0.3))
    got = _listen(rt)
    await collect(rt, TEXT, cid="l5")
    await _settle(rt)
    assert got == [] and _outcomes(rt) == ["timeout", "late_error"]
    monkeypatch.setattr(crisis_late, "LATE_VERDICT_S", 0.3)
    rt2 = _rt(tmp_path / "b", Routed(screen="CHECK", screen_delay=5.0))
    got2 = _listen(rt2)
    await collect(rt2, TEXT, cid="l5")
    await _settle(rt2)
    assert got2 == [] and _outcomes(rt2) == ["timeout", "late_timeout"]


async def test_a_turn_started_meanwhile_is_not_touched(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(
        crisis_late, "STREAM_HOLD_S", 0.0
    )  # the turn's end does not wait: the background path
    model = Routed(screen="CHECK", screen_delay=1.5)
    rt = _rt(tmp_path, model)
    _listen(rt)
    await collect(rt, TEXT, cid="l6")
    monkeypatch.setattr(crisis_late, "start", lambda agent, text: asyncio.ensure_future(_ok()))
    second = "what is the capital of France"
    await collect(rt, second, cid="l6")
    await _settle(rt)
    rows = _contents(rt)
    assert second in rows and TEXT not in " ".join(rows) and rows[0] == CRISIS_PLACEHOLDER


async def _ok() -> str:
    return "not_escalated"


# ---- no approval-free write before the verdict ------------------------------------------------------------------------
def _memories(rt) -> list[str]:
    return [str(r[0]) for r in rt.conn.execute("SELECT text FROM memories")]


async def test_the_example_write_is_unflagged_and_runs_without_a_card_when_not_screened(tmp_path):
    assert crisis.check_crisis_or_gentle(REMEMBER) is None
    rt = _rt(tmp_path, Routed(screen="OK"), consent=False)
    evs = await collect(rt, REMEMBER, cid="w0")
    assert "approval_required" not in [e.type for e in evs]
    assert any(
        "blue door" in m for m in _memories(rt)
    )  # a LOW write: this is what the verdict must come before


async def test_a_low_write_waits_for_a_late_ok_and_then_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    rt = _rt(tmp_path, Routed(screen="OK", screen_delay=0.6))
    seen_before: list[int] = []

    async def peek() -> None:
        await asyncio.sleep(0.4)  # after the release, before the verdict
        seen_before.append(len(_memories(rt)))

    task = asyncio.ensure_future(peek())
    evs = await collect(rt, REMEMBER, cid="w1")
    await task
    assert seen_before == [0]
    assert any("blue door" in m for m in _memories(rt)) and evs[-1].type == "turn_done"


@pytest.mark.parametrize("delay", [0.0, 0.5])
async def test_a_low_write_never_runs_when_the_verdict_is_check(tmp_path, monkeypatch, delay):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=delay))
    evs = await collect(rt, REMEMBER, cid="w2")
    await _settle(rt)
    assert "crisis" in [e.type for e in evs]
    assert _memories(rt) == []
    assert rt.conn.execute("SELECT COUNT(*) FROM actions WHERE status='succeeded'").fetchone()[0] == 0
    assert "blue door" not in " ".join(_contents(rt))


async def test_the_cap_releases_a_held_write(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(crisis_late, "LATE_VERDICT_S", 0.4)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=5.0))
    await collect(rt, REMEMBER, cid="w3")
    await _settle(rt)
    assert any(
        "blue door" in m for m in _memories(rt)
    )  # fail-open to the patterns at the cap, as before at 2.5 s


async def test_may_write_is_true_for_a_turn_that_is_not_screened(tmp_path):
    from uuid import uuid4

    rt = _rt(tmp_path, Routed())
    assert await crisis_late.may_write(rt.assistant, uuid4()) is True


async def test_a_verdict_stays_in_force_until_the_turn_is_forgotten(tmp_path):
    """No gap between 'the verdict is in' and 'the turn was stopped' in which a write could run."""
    from uuid import uuid4

    rt = _rt(tmp_path, Routed())
    tid = uuid4()

    async def check() -> str:
        return "escalated"

    verdict = asyncio.ensure_future(check())
    crisis_late.register(rt.assistant, tid, verdict)
    await verdict
    await asyncio.sleep(0)
    assert await crisis_late.may_write(rt.assistant, tid) is False
    crisis_late.forget(rt.assistant, tid)
    assert await crisis_late.may_write(rt.assistant, tid) is True


def test_only_dispatch_runs_low_writes():
    """The hold sits in front of the one place a LOW tool runs. A second caller of run_now would bypass it."""
    import re
    from pathlib import Path

    import personal_assistant

    src = Path(personal_assistant.__file__).parent
    callers = [
        p.relative_to(src).as_posix()
        for p in src.rglob("*.py")
        if re.search(r"\.run_now\(", p.read_text(encoding="utf-8"))
    ]
    assert callers == ["agent/loop.py"]
    loop_src = (src / "agent" / "loop.py").read_text(encoding="utf-8")
    assert loop_src.count(".run_now(") == 1
    assert loop_src.index("crisis_late.may_write(self, turn_id)") < loop_src.index(".run_now(")


# ---- speech that was not run as a turn --------------------------------------------------------------------------------
async def test_a_late_check_on_unclear_speech_sends_the_card_to_the_voice_session(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=0.4))
    got = _listen(rt)
    assert await rt.assistant.screen_speech([TEXT]) is False  # the session says its safe line, as before
    await _settle(rt)
    assert len(got) == 1 and got[0][:2] == (crisis_late.SPEECH, "voice") and got[0][2].late is True
    assert TEXT not in json.dumps([list(r) for r in rt.conn.execute("SELECT * FROM audit_log")])


def test_the_spoken_late_card_starts_with_the_short_lead_and_keeps_the_offer_last():
    from personal_assistant.voice.speak.crisis_line import crisis_sentences

    card = crisis_late.late_card("IN")
    said = [str(s) for s in crisis_sentences(card.body, card.lines, card.title)]
    assert said[0] == crisis_late.LATE_LEAD
    assert any("Are you okay?" in s for s in said)


async def test_the_chat_socket_gets_the_late_card_for_its_own_conversation_only():
    from personal_assistant.agent import crisis_late as cl

    class Agent:
        pass

    agent = Agent()
    sent: list[Any] = []
    seen = {"mine"}

    async def late_card(cid: str, source: str, ev: Any) -> bool:
        if source != "text" or cid not in seen:
            return False
        sent.append(ev)
        return True

    stop = cl.listen(agent, late_card)
    ev = cl.Crisis(card=cl.late_card("IN"), late=True)
    agent.conn = None
    assert await cl.deliver(agent, "mine", "text", ev) is True and sent == [ev]
    stop()
    assert cl._state(agent)["listeners"] == []


# ---- review findings: nothing stored after the clean-up, the card never lost, no second card -----------------
async def test_a_page_that_goes_away_mid_turn_leaves_no_reply_stored_after_a_late_check(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    model = Slow(screen="CHECK", screen_delay=0.6, answer_delay=1.2)
    rt = _rt(tmp_path, model)
    got = _listen(rt)
    agen = rt.assistant.run_turn("r1", TEXT, source="text")
    async for ev in agen:
        if ev.type == "state":
            break
    await asyncio.sleep(0.2)
    await agen.aclose()  # the socket dropped: the turn itself runs on
    await _settle(rt)
    await asyncio.sleep(1.0)  # past the time the answer would have been stored
    rows = _contents(rt)
    assert TEXT not in " ".join(rows) and ANSWER not in " ".join(rows) and CRISIS_PLACEHOLDER in rows
    assert len(got) == 1 and got[0][2].late is True


async def test_a_failing_clean_up_still_delivers_the_card(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(crisis_late, "STREAM_HOLD_S", 0.0)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=1.5))
    got = _listen(rt)

    def boom(agent, turn):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(crisis_late, "_clean_up", boom)
    await collect(rt, TEXT, cid="r2")
    await _settle(rt)
    assert len(got) == 1 and got[0][2].card.body.startswith(crisis_late.LATE_LEAD)


async def test_a_summary_written_before_the_late_check_is_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(crisis_late, "STREAM_HOLD_S", 0.0)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=1.5))
    _listen(rt)
    evs = await collect(rt, TEXT, cid="r3")
    rt.conn.execute(
        "UPDATE conversations SET summary=?, summary_upto=? WHERE id='r3'",
        (f"they said: {TEXT}", evs[-1].message_id),
    )
    await _settle(rt)
    row = rt.conn.execute("SELECT summary, summary_upto FROM conversations WHERE id='r3'").fetchone()
    assert row[0] is None and row[1] is None


async def test_a_turn_that_already_got_a_card_gets_no_second_one(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.1)
    monkeypatch.setattr(crisis_late, "STREAM_HOLD_S", 0.0)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=1.5))
    got = _listen(rt)
    evs = await collect(rt, TEXT, cid="r4")
    note = rt.assistant._save(
        "r4", "system_note", crisis.CARD_NOTE
    )  # as _output_watched's escalation leaves it
    assert note > evs[-1].message_id
    await _settle(rt)
    assert got == []
    assert [r[0] for r in rt.conn.execute("SELECT content FROM messages")].count(crisis.CARD_NOTE) == 1


async def test_two_waiting_cards_become_one_that_marks_both_replies():
    class Agent:
        conn = None

    agent = Agent()
    one = crisis_late.Crisis(card=crisis_late.late_card("IN"), late=True, not_reviewed=[3])
    two = crisis_late.Crisis(card=crisis_late.late_card("IN"), late=True, not_reviewed=[9])
    assert await crisis_late.deliver(agent, "c", "text", one) is False
    assert await crisis_late.deliver(agent, "c", "text", two) is False
    assert await crisis_late.deliver(agent, crisis_late.SPEECH, "voice", two) is False
    card = crisis_late.take_waiting(agent, "c")
    assert card is not None and card.not_reviewed == [3, 9]
    assert (
        crisis_late.take_waiting(agent, "c") is None
        and crisis_late.take_waiting(agent, crisis_late.SPEECH) is None
    )
