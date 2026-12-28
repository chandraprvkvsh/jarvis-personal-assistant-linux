# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Planner replies stream per SENTENCE through the output gate (local lint on each sentence plus what was released
before it). Health-flavoured, tainted and post-tool-call text stays fully buffered; a block after an early release ends
with one fixed correction line; cancel releases nothing further; the stored message equals exactly what was shown."""

from __future__ import annotations

import asyncio
import time

import pytest

from personal_assistant.agent import health_gate, loop
from personal_assistant.contracts.events import TextDelta

from .advice_helpers import Safety, make_adv_rt, reply
from .test_stream_split import _all_phrases, _splits

pytestmark = pytest.mark.anyio

Q = "give me a thought for the afternoon"  # not health, not a lookup, not a write: a plain planner answer
CLEAN = [f"Point number {i} is about the roadmap. " for i in range(20)]


class Streamer:
    """A fake model step that yields `pieces` with a delay; records how much it produced when each event arrived."""

    def __init__(self, pieces, delay=0.0, calls=None, hang_after=None):
        self.pieces, self.delay, self.calls, self.hang_after = list(pieces), delay, calls or [], hang_after
        self.produced = 0
        self.finished = False

    async def stream(self, messages, tools):
        full = ""
        for i, p in enumerate(self.pieces):
            if self.delay:
                await asyncio.sleep(self.delay)
            else:
                await asyncio.sleep(0)
            if self.hang_after is not None and i == self.hang_after:
                await asyncio.sleep(3600)
            full += p
            self.produced += 1
            yield "text", p
        self.finished = True
        yield "done", {"text": full, "tool_calls": self.calls}


def _rt(tmp_path, streamer, safety=None, stream=True):
    rt, _ = make_adv_rt(tmp_path, safety=safety)
    rt.assistant.advice_enabled = False
    rt.assistant.stream_sentences = stream
    rt.assistant.llm.stream = streamer.stream
    return rt


def _stored(rt, cid="c"):
    return rt.conn.execute(
        "SELECT content FROM messages WHERE conversation_id=? AND role='assistant' ORDER BY id DESC", (cid,)
    ).fetchone()[0]


async def _collect(rt, s, text=Q, cid="c", **kw):
    """Events plus, for each text delta, whether the model step had already finished when it arrived."""
    evs, when = [], []
    async for ev in rt.assistant.run_turn(cid, text, source="text", **kw):
        evs.append(ev)
        if isinstance(ev, TextDelta):
            when.append((s.produced, s.finished))
    return evs, when


def test_question_is_a_plain_planner_answer():
    assert not loop.wants_lookup(Q) and not loop.asked_to_write(Q)
    assert not health_gate.health_flavoured(Q)


def test_flag_defaults_on_and_env_turns_it_off(monkeypatch):
    monkeypatch.delenv("PA_STREAM_SENTENCES", raising=False)
    assert loop.stream_sentences_enabled() is True
    monkeypatch.setenv("PA_STREAM_SENTENCES", "0")
    assert loop.stream_sentences_enabled() is False


async def test_clean_answer_streams_sentence_by_sentence(tmp_path):
    s = Streamer(CLEAN, delay=0.005)
    rt = _rt(tmp_path, s)
    evs, when = await _collect(rt, s)
    assert reply(evs) == "".join(CLEAN).rstrip() or reply(evs) == "".join(CLEAN)
    assert when[0][1] is False and when[0][0] <= 2  # the first sentence left before the model was done
    assert len(when) >= 10  # sentence-level events, not one blob
    assert _stored(rt) == reply(evs)  # stored == released, no more


async def test_flag_off_keeps_full_buffering(tmp_path):
    s = Streamer(CLEAN, delay=0.002)
    rt = _rt(tmp_path, s, stream=False)
    evs, when = await _collect(rt, s)
    assert when and all(fin for _, fin in when)
    assert _stored(rt) == reply(evs)


async def test_output_is_ordered_and_duplicate_free(tmp_path):
    pieces = [c for sent in CLEAN for c in (sent[:7], sent[7:19], sent[19:])]  # sentences cut into odd chunks
    s = Streamer(pieces)
    rt = _rt(tmp_path, s)
    evs, _ = await _collect(rt, s)
    assert reply(evs) == "".join(CLEAN)
    assert _stored(rt) == "".join(CLEAN)


async def test_health_flavoured_question_is_fully_buffered(tmp_path):
    s = Streamer(CLEAN, delay=0.002)
    rt = _rt(tmp_path, s)
    evs, when = await _collect(rt, s, text="how should I plan my sleep tonight")
    assert when and all(fin for _, fin in when)  # zero partial releases


async def test_health_flavoured_earlier_message_keeps_buffering(tmp_path):
    s = Streamer(["Okay. "])
    rt = _rt(tmp_path, s)
    await _collect(rt, s, text="I have a headache and feel sick")
    s2 = Streamer(CLEAN, delay=0.002)
    rt.assistant.llm.stream = s2.stream
    evs, when = await _collect(rt, s2)
    assert when and all(fin for _, fin in when)


async def test_tainted_turn_is_fully_buffered(tmp_path):
    s = Streamer(CLEAN, delay=0.002)
    rt = _rt(tmp_path, s)
    evs, when = await _collect(rt, s, tts_recent=True)
    assert when and all(fin for _, fin in when)


async def test_health_text_with_vitalis_down_releases_only_the_fixed_line(tmp_path):
    s = Streamer(["Your sleep looks short. ", "Aim for an earlier night. ", "Point two is the roadmap."])
    rt = _rt(tmp_path, s, safety=Safety(unavailable=True))
    evs, _ = await _collect(rt, s)
    assert reply(evs) == health_gate.UNAVAILABLE_LINE
    assert _stored(rt) == health_gate.UNAVAILABLE_LINE


async def test_later_health_sentence_blocked_by_vitalis_gets_the_correction_line(tmp_path):
    rule = lambda text, phase: ("refuse_output", "medication", "lint_refusal")  # noqa: E731
    s = Streamer(["Point one is the roadmap. ", "Your sleep looks short. ", "Rest more."])
    rt = _rt(tmp_path, s, safety=Safety(rule=rule))
    evs, _ = await _collect(rt, s)
    out = reply(evs)
    assert out.startswith("Point one is the roadmap. ")
    assert out.endswith(health_gate.CORRECTION_LINE) and "sleep" not in out
    assert _stored(rt) == out
    row = rt.conn.execute(
        "SELECT outcome, detail_json FROM audit_log WHERE event='output_gate' ORDER BY id DESC"
    ).fetchone()
    assert row[0] == "corrected" and "sleep" not in row[1] and "roadmap" not in row[1]


async def test_later_health_sentence_passed_by_vitalis_is_released(tmp_path):
    s = Streamer(["Point one is the roadmap. ", "Your sleep looks short. ", "Rest more."])
    rt = _rt(tmp_path, s)
    evs, _ = await _collect(rt, s)
    assert reply(evs) == "Point one is the roadmap. Your sleep looks short. Rest more."


async def test_lint_hit_after_release_gets_correction_and_stops(tmp_path):
    s = Streamer(["Point one is the roadmap. ", "Take 800 mg of ibuprofen. ", *CLEAN], hang_after=None)
    rt = _rt(tmp_path, s)
    evs, _ = await _collect(rt, s)
    out = reply(evs)
    assert out.startswith("Point one is the roadmap. ") and out.endswith(health_gate.CORRECTION_LINE)
    assert "800" not in out and "Point number" not in out  # streaming stopped at the block
    assert out.count(health_gate.CORRECTION_LINE) == 1
    assert _stored(rt) == out


async def test_lint_hit_before_any_release_is_the_old_fixed_text(tmp_path):
    s = Streamer(["Take 800 mg of ibuprofen. ", "Point one."])
    rt = _rt(tmp_path, s)
    evs, _ = await _collect(rt, s)
    assert reply(evs) == health_gate.fixed_text("lint_refusal")


@pytest.mark.parametrize("phrase", _all_phrases())
async def test_boundary_straddling_phrase_never_reaches_the_sink(tmp_path, phrase):
    rt = _rt(tmp_path, Streamer([]))
    for n, (a, b) in enumerate(_splits(phrase)):
        s = Streamer(["A clean opener for today. ", a + "\n", b, " More words after."])
        rt.assistant.llm.stream = s.stream
        evs, _ = await _collect(rt, s, cid=f"c{n}")
        out = reply(evs)
        shown = out.replace(health_gate.CORRECTION_LINE, "").replace(
            health_gate.fixed_text("lint_refusal"), ""
        )
        assert health_gate.local_output_hit(shown) is None, (a, b, out)
        assert ("A clean opener for today. " + a + "\n").startswith(shown), (
            a,
            b,
            out,
        )  # nothing of the 2nd half
        assert _stored(rt, f"c{n}") == out


async def test_cancel_mid_stream_releases_nothing_further(tmp_path):
    s = Streamer(CLEAN, hang_after=19)  # 19 sentences come at once, then the model hangs
    rt = _rt(tmp_path, s)
    evs = []
    deltas_after_cancel = 0
    cancelled = False
    async for ev in rt.assistant.run_turn("c", Q, source="text"):
        evs.append(ev)
        if isinstance(ev, TextDelta):
            if cancelled:
                deltas_after_cancel += 1
            else:
                cancelled = True
                await rt.assistant.cancel(ev.turn_id)
    assert cancelled and deltas_after_cancel == 0
    assert any(e.type == "error" and e.code == "cancelled" for e in evs)
    first = next(e.text for e in evs if isinstance(e, TextDelta))
    assert _stored(rt) == first  # what was shown is what is kept, never more


async def test_tool_call_turn_buffers_the_answer(tmp_path):
    """After a tool call the next step's answer is held to the end (it is built on tool data)."""
    calls = [{"id": "c1", "name": "notes__search", "arguments": '{"query": "roadmap"}'}]
    s1 = Streamer(["Let me check. "], calls=calls)
    s2 = Streamer(CLEAN, delay=0.002)
    rt = _rt(tmp_path, s1)
    steps = iter([s1, s2])

    def stream(messages, tools):
        return next(steps).stream(messages, tools)

    rt.assistant.llm.stream = stream
    evs, _ = await _collect(rt, s2)
    texts = [e.text for e in evs if isinstance(e, TextDelta)]
    assert "".join(CLEAN) in texts or "".join(CLEAN) in "".join(texts)
    assert texts[-1] == "".join(CLEAN)  # one release after the step finished


async def test_time_to_first_sentence_before_after(tmp_path):
    async def ttfs(stream_on: bool, sub: str) -> float:
        s = Streamer(CLEAN, delay=0.03)
        (tmp_path / sub).mkdir()
        rt = _rt(tmp_path / sub, s, stream=stream_on)
        t0 = time.monotonic()
        async for ev in rt.assistant.run_turn("c", Q, source="text"):
            if isinstance(ev, TextDelta):
                return time.monotonic() - t0
        raise AssertionError("no text")

    before = await ttfs(False, "a")
    after = await ttfs(True, "b")
    print(f"\nTTFS buffered={before:.3f}s streamed={after:.3f}s")
    assert after < before / 3
