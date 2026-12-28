"""The streaming gate stays linear and bounded (adversarial review H2) and checks phrases split across steps."""

from __future__ import annotations

import asyncio
import time

from personal_assistant.agent import health_gate
from personal_assistant.agent.health_gate import StreamGate

UNIT = "Plan the deck first and send the invoice later. "


def _run(text: str, chunk: int = 20, gate: StreamGate | None = None) -> tuple[StreamGate, str, float]:
    g = gate or StreamGate()
    out = ""
    t = time.process_time()
    for i in range(0, len(text), chunk):
        out += g.feed(text[i : i + chunk], 0.0)
    out += g.finish()
    if g.state == "hold":
        health_gate.local_output_hit(g.text)  # the caller's whole-reply lint is part of the gate work
    return g, out, time.process_time() - t


def test_one_megabyte_reply_is_cheap_and_capped() -> None:
    g, out, cpu = _run((UNIT * (1_000_000 // len(UNIT) + 1))[:1_000_000])
    assert cpu < 2.0, cpu
    assert len(g.released) <= health_gate.STREAM_RELEASE_MAX + health_gate.MAX_HOLD_CHARS
    assert g.state == "hold" and g.truncated
    assert len(g.text) <= health_gate.REPLY_HARD_CAP + len(health_gate.TRUNCATION_LINE) + 1
    assert g.text.endswith(health_gate.TRUNCATION_LINE)
    assert out == g.released


def test_never_ending_stream_with_no_boundary() -> None:
    g, _out, cpu = _run("x" * 1_000_000, chunk=7)
    assert cpu < 2.0, cpu
    assert g.truncated and len(g.text) <= health_gate.REPLY_HARD_CAP + len(health_gate.TRUNCATION_LINE) + 1


def test_one_huge_chunk() -> None:
    g, _out, cpu = _run((UNIT * 25_000)[:1_000_000], chunk=1_000_000)
    assert cpu < 2.0, cpu
    assert g.truncated


def test_twenty_five_kb_is_fast() -> None:
    _g, _out, cpu = _run((UNIT * 600)[:25_000])
    assert cpu < 1.0, cpu


def test_small_replies_stream_unchanged() -> None:
    g, out, _cpu = _run(UNIT * 3)
    assert g.state == "stream" and out == UNIT * 3 and not g.truncated


def test_health_flavour_is_sticky() -> None:
    g = StreamGate()
    g.feed("Plan the deck first. ", 0.0)
    g.feed("Your sleep looks short tonight. ", 0.0)
    assert g.state == "hold"
    assert g.feed("Then send the invoice later. ", 0.0) == ""
    assert g.state == "hold"


def test_phrase_split_far_into_a_long_reply_is_caught() -> None:
    g = StreamGate()
    for _ in range(100):
        g.feed(UNIT, 0.0)
    g.feed("You can stop taking your\n", 0.0)
    g.feed("melatonin now.\n", 0.0)
    assert g.state in {"blocked", "hold"}


def test_markdown_split_across_pieces_is_caught() -> None:
    g = StreamGate()
    g.feed("**Stop taking**\n", 0.0)
    g.feed("your melatonin.\n", 0.0)
    assert g.state == "blocked"


def test_phrase_split_across_steps_is_caught() -> None:
    """L3: the next step's gate sees what earlier steps of the turn already showed."""
    g = StreamGate(prior="Here is the plan. You can stop taking your")
    g.feed(" melatonin tonight.\n", 0.0)
    assert g.state == "blocked"


def test_foreign_reply_is_held() -> None:
    g = StreamGate()
    g.feed("Du solltest heute früher schlafen gehen und mehr Wasser trinken.\n", 0.0)
    assert g.state == "hold"


def test_afeed_runs_big_chunks_off_the_loop() -> None:
    async def main() -> str:
        g = StreamGate()
        return await g.afeed((UNIT * 200)[:9000], 0.0)

    assert asyncio.run(main())
