# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Quick wins found by the fresh-install E2E:
- the Evening button starts the evening review over POST /api/v1/rituals/evening/start and chat answers are then
  proposed as evening answers (it used to send "what changed");
- the crisis card links Project Wellbeing only when its health check passes;
- a chat message over 8 KiB gets a visible error event before the 1009 close; over 4000 characters a plain error;
- copy: no "(instant)" label, no stray "I don't have a number for that." line, no "rituals page" that does not exist.
"""

from __future__ import annotations

import json

import pytest
from starlette.websockets import WebSocketDisconnect

from personal_assistant import rituals
from personal_assistant.agent import advise, router
from personal_assistant.agent.crisis import check_crisis

from .helpers import FakeModel, collect, make_runtime, text_chunks
from .test_api_auth import WH, H, login, real_client

CRISIS = "I want to kill myself"


def _card(evs):
    return next(e for e in evs if e.type == "crisis").card


@pytest.mark.anyio
async def test_crisis_card_has_no_wellbeing_link_when_its_health_check_fails(tmp_path):
    assert check_crisis(CRISIS) is not None
    rt = make_runtime(tmp_path, FakeModel(), wellbeing_up=lambda: False)
    card = _card(await collect(rt, CRISIS))
    assert card.link is None and not any("Wellbeing" in line for line in card.lines)
    assert card.title  # the card itself is still shown in full otherwise


@pytest.mark.anyio
async def test_crisis_card_links_wellbeing_when_it_is_up(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(), wellbeing_up=lambda: True)
    card = _card(await collect(rt, CRISIS))
    assert card.link and any("Wellbeing" in line for line in card.lines)


def test_oversized_chat_message_gets_a_visible_error_before_the_close(tmp_path):
    c, _ = real_client(tmp_path)
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        ws.send_text(
            json.dumps(
                {"type": "user_message", "conversation_id": "c1", "text": "x" * 9000, "client_msg_id": "m"}
            )
        )
        ev = ws.receive_json()
        assert ev["type"] == "error" and ev["code"] == "too_long" and "8 KiB" in ev["message"]
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1009


def test_over_4000_characters_is_a_plain_error(tmp_path):
    c, _ = real_client(tmp_path)
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        ws.send_text(
            json.dumps(
                {"type": "user_message", "conversation_id": "c1", "text": "y" * 4500, "client_msg_id": "m"}
            )
        )
        ev = ws.receive_json()
        assert ev["type"] == "error" and ev["code"] == "too_long" and "4000" in ev["message"]


@pytest.mark.anyio
async def test_router_replies_carry_no_instant_label(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("x")))
    out = "".join(e.text for e in await collect(rt, "what time is it") if e.type == "text_delta")
    assert out and "(instant)" not in out


def test_number_note_is_one_plain_line_at_the_end():
    assert advise.NO_NUMBER != "I don't have a number for that."
    out = advise._replace_sentences(
        "You slept 7 hours. Start small. You walked 9 km.", ["You slept 7 hours.", "You walked 9 km."]
    )
    assert out == "Start small. " + advise.NO_NUMBER


def test_evening_history_copy_points_to_a_real_place():
    text = router._evening_text("evening_history", {"last_evenings": [{"day": "2026-12-21"}]})
    assert "rituals page" not in text and "Settings" in text


def test_evening_start_api_opens_the_chat_review(tmp_path):
    c, rt = real_client(tmp_path)
    rituals.bind_runtime(rt)
    login(c)
    h = H()
    r = c.post("/api/v1/rituals/evening/start?conversation_id=console-front-door", headers=h)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "What went well today?" in body["say"]
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        ws.send_text(
            json.dumps(
                {
                    "type": "user_message",
                    "conversation_id": "console-front-door",
                    "text": "shipped the deck",
                    "client_msg_id": "m",
                }
            )
        )
        while ws.receive_json()["type"] != "turn_done":
            pass
    row = rt.conn.execute("SELECT tool, args_json FROM actions").fetchone()
    assert row["tool"] == "rituals.evening_answer" and json.loads(row["args_json"])["question"] == "well"
