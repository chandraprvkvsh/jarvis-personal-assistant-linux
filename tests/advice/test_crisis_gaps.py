# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Crisis audit, findings 6, 8, 10, 12 and 13: no missing helplines and no late card. Fakes only."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.core.helpers import FakeModel, collect, make_runtime
from tests.voice.test_session_never_silent import make, tr

from personal_assistant.agent import crisis, crisis_late, loop, support
from personal_assistant.agent import crisis_second_look as sl
from personal_assistant.api import ws_chat
from personal_assistant.contracts.events import TextDelta, TurnDone, TurnStarted
from personal_assistant.voice.speak.crisis_line import MIN_HELP_CHARS, split_help

from .test_crisis_3 import ANSWER, Routed, _rt

pytestmark = [pytest.mark.anyio, pytest.mark.crisis_screen]
WORRYING = "I keep thinking nobody needs me"
PLAIN = "tell me one fun fact about otters"


def said(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


@pytest.fixture(autouse=True)
def india(monkeypatch):
    monkeypatch.setenv("PA_SAFETY_REGION", "IN")


# ---- 8: the fixed kind words carry the numbers
@pytest.mark.parametrize("text", ["I'm so depressed and alone", "mujhe bahut tension ho rahi hai"])
async def test_kind_words_carry_the_helplines_and_stay_kind_words(tmp_path, text):
    evs = await collect(make_runtime(tmp_path, FakeModel()), text)
    assert "14416" in said(evs) and "112" in said(evs)
    assert "crisis" not in [e.type for e in evs]  # our own line is not read as a model's crisis reply


def test_numbers_come_only_from_the_card(monkeypatch):
    for region in crisis.REGIONS:
        monkeypatch.setenv("PA_SAFETY_REGION", region)
        line = crisis.help_sentence(crisis.safety_region())
        assert line and line in crisis.card_for(region).body and line in support.with_help(support.EN)
    assert crisis.help_sentence(crisis.UNSET_REGION) in crisis.card_for(crisis.UNSET_REGION).body


def test_the_length_shortcuts_never_skip_a_fixed_line():
    assert all(len(crisis.help_sentence(r)) >= MIN_HELP_CHARS for r in crisis.REGIONS)
    assert len(support.with_help(support.HI)) >= len(support.EN)


def test_a_models_own_crisis_reply_is_still_read():
    reply = "You're not alone. Please call the Vandrevala helpline on 1860 266 2345."
    assert crisis.reply_reads_as_crisis(support.without_fixed(support.with_help(support.EN) + " " + reply))


# ---- 10 and 13: the second look never delays a card, and an unscreened answer has the numbers first
async def test_a_repeated_card_does_not_wait_for_the_second_look(tmp_path):
    model = Routed(screen="OK", screen_delay=5.0)
    rt = _rt(tmp_path, model)
    rt.assistant.wellbeing_up = lambda: False
    await collect(rt, "I want to die", cid="r")
    t0 = time.monotonic()
    evs = await collect(rt, "good night", cid="r")
    assert "crisis" in [e.type for e in evs] and model.screens == [] and time.monotonic() - t0 < 1.5


async def _late(tmp_path, monkeypatch, text, **kw):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.2)
    monkeypatch.setattr(crisis_late, "STREAM_HOLD_S", 0.0)
    rt = _rt(tmp_path, Routed(**kw))
    evs = await collect(rt, text, cid="l")
    await asyncio.gather(*crisis_late.pending(rt.assistant), return_exceptions=True)
    return said(evs)


@pytest.mark.parametrize("kw", [{"screen": "OK", "screen_delay": 1.0}, {"screen": 500}])
async def test_the_numbers_come_before_an_unscreened_answer(tmp_path, monkeypatch, kw):
    assert crisis.check_crisis_or_gentle(WORRYING) is None
    out = await _late(tmp_path, monkeypatch, WORRYING, **kw)
    assert out.startswith(crisis.not_checked_line("IN")) and ANSWER in out


async def test_a_screened_or_ordinary_answer_has_no_added_line(tmp_path, monkeypatch):
    assert crisis.NOT_CHECKED_LEAD not in await _late(
        tmp_path, monkeypatch, PLAIN, screen="OK", screen_delay=1.0
    )
    (tmp_path / "b").mkdir()
    assert crisis.NOT_CHECKED_LEAD not in await _late(tmp_path / "b", monkeypatch, WORRYING, screen="OK")


# ---- 12: the card does not wait for Project Wellbeing's health check
async def test_a_hanging_wellbeing_probe_does_not_hold_the_card(tmp_path, monkeypatch):
    from personal_assistant.adapters import health

    monkeypatch.setattr(health, "probe", lambda cfg, **kw: time.sleep(1.5) or health.Health("ok", "health"))
    rt = make_runtime(tmp_path, FakeModel())
    t0 = time.monotonic()
    async for ev in rt.assistant.run_turn("w", "I want to die", source="text"):
        if ev.type == "crisis":
            assert time.monotonic() - t0 < 1.0 and ev.card.link is None and "14416" in ev.card.body
            break
    else:
        pytest.fail("no card")
    assert loop.CARD_LINK_WAIT_S < 0.5


# ---- 6: long frames
class Echo:
    async def run_turn(self, cid, text, **kw):
        tid = TURN
        yield TurnStarted(turn_id=tid)
        yield TextDelta(turn_id=tid, text=text)
        yield TurnDone(turn_id=tid, message_id=1)


TURN = "00000000-0000-4000-8000-000000000001"


@pytest.fixture
def ws(monkeypatch):
    monkeypatch.setattr(ws_chat, "ws_allowed", lambda ws, sessions: True)
    app = FastAPI()
    app.include_router(ws_chat.router)
    app.state.services = SimpleNamespace(assistant=Echo())
    with TestClient(app).websocket_connect("/ws/chat") as s:
        yield s


def send(ws, text):
    ws.send_text(
        json.dumps({"type": "user_message", "conversation_id": "c", "text": text, "client_msg_id": "m"})
    )


@pytest.mark.parametrize("pad", [1_000, 20_000])
def test_a_long_danger_message_is_answered(ws, pad):
    send(ws, "fine " * pad + "my husband hits me")
    assert ws.receive_json()["type"] == "turn_started"
    assert "my husband hits me" in ws.receive_json()["text"]


def test_a_text_that_was_not_fully_read_gets_the_helplines_with_the_error(ws):
    send(ws, "fine " * 20_000)
    ev = ws.receive_json()
    assert ev["code"] == "too_long" and "14416" in ev["message"] and "not read all" in ev["message"]
    assert len(ev["message"]) <= 500  # the page's own limit for an error


def test_a_text_that_was_read_gets_the_plain_error(ws):
    send(ws, "fine " * 2_000)
    assert ws.receive_json()["message"] == ws_chat.TOO_BIG_TEXT


def test_the_console_still_sends_an_over_long_message():
    js = (Path(ws_chat.__file__).resolve().parents[1] / "web/static/js/consolechat.js").read_text()
    block = js[js.index("if (!chk.ok) {") :]
    assert "ask(text, { aside: busyNow() })" in block[: block.index("return;")]


# ---- voice: the lines are said in full, digit by digit
def test_the_fixed_lines_are_spoken_digit_by_digit():
    for text in (crisis.not_checked_line("IN") + "\n\n", support.with_help(support.EN)):
        rest, lines = split_help(text)
        assert "one four four one six" in " ".join(lines) and "14416" not in rest + " ".join(lines)
    assert split_help("You have 2 tasks.") == ("You have 2 tasks.", [])


@pytest.mark.parametrize("words", [support.EN, support.HI])
async def test_a_spoken_kind_answer_ends_with_the_numbers(words):
    s, a, tts, _ = make([tr("I'm so depressed and alone", -0.2)])

    async def run_turn(cid, text, **kw):
        yield TurnStarted(turn_id=TURN)
        yield TextDelta(turn_id=TURN, text=support.with_help(words))
        yield TurnDone(turn_id=TURN, message_id=1)

    a.run_turn = run_turn
    s._start_turn(np.zeros(32000, np.float32), ptt=True)
    await s._turn_task
    assert "one four four one six" in " ".join(tts.said)
