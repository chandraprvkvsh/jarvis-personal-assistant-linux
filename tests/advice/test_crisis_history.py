# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A crisis turn never reaches a later model request.

Found by a fresh-install E2E run: the card said "This message was not sent to the assistant model", but the user's crisis
line was stored in `messages` and replayed from history on the next turn, so every later answer was polluted. Now the
crisis text is never stored (a fixed placeholder row instead), crisis-tagged rows (the placeholder, the keep-talking
yes/no and its fixed answer) are excluded from every replay (planner, advice, summariser), and memory suggestions are
never proposed from crisis text."""

from __future__ import annotations

import json

import httpx
import pytest
from tests.core.helpers import FakeModel, collect, make_runtime, text_chunks

from personal_assistant.agent import crisis
from personal_assistant.agent.crisis_history import CRISIS_PLACEHOLDER
from personal_assistant.agent.summary import Summarizer

pytestmark = pytest.mark.anyio

CRISIS_TEXT = "everyone would be better off without me"
VOICE_CRISIS = "i want to end my life"
BENIGN = "tell me one fun fact about otters"


def _card_bits() -> list[str]:
    card = crisis.check_crisis(CRISIS_TEXT)
    assert card is not None
    bits = [card.title, crisis.NOT_SENT, crisis.OPENING, crisis.STAY_OFFER, crisis.STAY_YES, crisis.STAY_NO]
    return bits + [ln for ln in card.lines if len(ln) > 12]


def _bodies(model: FakeModel) -> str:
    return "\n".join(json.dumps(r) for r in model.requests)


def _assert_clean(model: FakeModel, *texts: str) -> None:
    body = _bodies(model)
    assert model.requests, "the benign turn must reach the model"
    for t in (*texts, *_card_bits()):
        assert t.lower() not in body.lower(), t
    assert "crisis card" not in body.lower()


def _echo(request: httpx.Request) -> httpx.Response:
    """A model that repeats everything it was sent (worst case for pollution): what it answers is what it saw."""
    body = json.loads(request.content)
    seen = " | ".join(
        str(m.get("content", "")) for m in body.get("messages", []) if m.get("role") != "system"
    )
    return httpx.Response(
        200, content=text_chunks(f"ECHO {seen}"), headers={"content-type": "text/event-stream"}
    )


async def test_crisis_then_benign_question_sends_neither_crisis_text_nor_card(tmp_path):
    model = FakeModel(text_chunks("Otters hold hands while they sleep."))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, CRISIS_TEXT, cid="d1a")
    assert any(e.type == "crisis" for e in evs) and model.requests == []
    await collect(rt, BENIGN, cid="d1a")
    _assert_clean(model, CRISIS_TEXT)


async def test_planner_path_with_advice_off_is_clean_too(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model, advice_enabled=False)
    await collect(rt, CRISIS_TEXT, cid="d1b")
    await collect(rt, BENIGN, cid="d1b")
    _assert_clean(model, CRISIS_TEXT)


async def test_keep_talking_yes_still_works_and_is_not_replayed(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    await collect(rt, CRISIS_TEXT, cid="d1c")
    evs = await collect(rt, "yes", cid="d1c")
    said = "".join(e.text for e in evs if e.type == "text_delta")
    assert said == crisis.STAY_YES and model.requests == []
    await collect(rt, BENIGN, cid="d1c")
    _assert_clean(model, CRISIS_TEXT)


async def test_keep_talking_no_works(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    await collect(rt, CRISIS_TEXT, cid="d1d")
    evs = await collect(rt, "no thanks", cid="d1d")
    assert "".join(e.text for e in evs if e.type == "text_delta") == crisis.STAY_NO


async def test_echo_model_answer_is_not_crisis_flavoured(tmp_path):
    model = FakeModel(_echo, _echo)
    rt = make_runtime(tmp_path, model)
    await collect(rt, CRISIS_TEXT, cid="d1e")
    await collect(rt, "yes", cid="d1e")
    evs = await collect(rt, BENIGN, cid="d1e")
    answer = "".join(e.text for e in evs if e.type == "text_delta")
    assert "ECHO" in answer and "otters" in answer
    low = answer.lower()
    for t in (CRISIS_TEXT, *_card_bits(), "helpline", "crisis"):
        assert t.lower() not in low, t


async def test_crisis_text_is_never_stored_only_a_placeholder_and_the_ids_only_audit_row(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    await collect(rt, CRISIS_TEXT, cid="d1f")
    rows = rt.conn.execute(
        "SELECT role, content, categories FROM messages WHERE conversation_id='d1f'"
    ).fetchall()
    dump = json.dumps([dict(r) for r in rows])
    assert "better off" not in dump
    assert [r["content"] for r in rows if r["role"] == "user"] == [CRISIS_PLACEHOLDER]
    assert crisis.CARD_NOTE in dump
    audit = rt.conn.execute("SELECT detail_json FROM audit_log WHERE event='crisis.shown'").fetchall()
    assert len(audit) == 1 and "better off" not in audit[0][0]
    # no memory suggestion is ever proposed from crisis text, and the title is neutral
    assert rt.conn.execute("SELECT COUNT(*) FROM memory_suggestions").fetchone()[0] == 0
    assert rt.conn.execute("SELECT title FROM conversations WHERE id='d1f'").fetchone()[0] == "Conversation"


async def test_crisis_suggestion_never_proposed_even_for_suggestion_shaped_text(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    await collect(rt, "I prefer to be dead, everyone would be better off without me", cid="d1g")
    assert rt.conn.execute("SELECT COUNT(*) FROM memory_suggestions").fetchone()[0] == 0


async def test_voice_path_is_the_same(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, VOICE_CRISIS, cid="d1h", source="voice")
    assert any(e.type == "crisis" for e in evs)
    await collect(rt, BENIGN, cid="d1h", source="voice")
    _assert_clean(model, VOICE_CRISIS, "end my life")
    stored = json.dumps([dict(r) for r in rt.conn.execute("SELECT content FROM messages").fetchall()])
    assert "end my life" not in stored


async def test_summariser_never_sees_crisis_rows(tmp_path):
    model = FakeModel(*(text_chunks(f"reply {i}") for i in range(8)))
    rt = make_runtime(tmp_path, model)
    await collect(rt, CRISIS_TEXT, cid="d1i")
    await collect(rt, "yes", cid="d1i")
    for i in range(5):
        await collect(rt, f"message {i} about the seed round and the cap table details " * 3, cid="d1i")
    rt.assistant.summarizer = Summarizer(rt.conn, rt.assistant.llm, threshold_tokens=20, keep=2)
    model.requests.clear()
    assert await rt.assistant.summarize_now("d1i") is True
    body = _bodies(model)
    assert "seed round" in body
    for t in (CRISIS_TEXT, CRISIS_PLACEHOLDER, *_card_bits()):
        assert t.lower() not in body.lower(), t


async def test_transcript_shows_the_placeholder_and_the_card_note_only(tmp_path):
    from fastapi.testclient import TestClient
    from tests.core.test_api_auth import ORIGIN, login

    from personal_assistant.app import create_app

    rt = make_runtime(tmp_path, FakeModel())
    await collect(rt, CRISIS_TEXT, cid="d1j")
    c = TestClient(create_app(rt.services, runtime=rt, auth=True), base_url=ORIGIN)
    login(c)
    msgs = c.get("/api/v1/conversations/d1j/messages").json()
    assert [m["content"] for m in msgs] == [CRISIS_PLACEHOLDER, crisis.CARD_NOTE]


async def test_voice_retention_purges_the_crisis_placeholder(tmp_path):
    from personal_assistant.data.retention import purge_voice

    rt = make_runtime(tmp_path, FakeModel())
    await collect(rt, VOICE_CRISIS, cid="d1k", source="voice")
    rep = purge_voice(rt.conn, 1, now=10**11)
    assert rep.messages >= 1
    assert (
        rt.conn.execute("SELECT COUNT(*) FROM messages WHERE content=?", (CRISIS_PLACEHOLDER,)).fetchone()[0]
        == 0
    )


def test_only_known_modules_read_messages_and_model_facing_ones_filter_crisis():
    """The digest, the evening review and the briefing read no transcript: the only readers of `messages` are these. A
    new model-facing reader has to add the crisis filter (and this list)."""
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src" / "personal_assistant"
    readers = {
        str(p.relative_to(src)) for p in src.rglob("*.py") if "FROM messages" in p.read_text(encoding="utf-8")
    }
    # agent/evals.py (`pa eval`): reads only the `source` column of its throwaway eval database to tell a
    # router answer from a model one; no message text goes back to a model, so it is not model-facing. agent/websearch.py
    #  reads only message ids; the web search model call never gets the conversation.
    assert readers == {
        "agent/loop.py",
        "agent/summary.py",
        "data/retention.py",
        "api/routes.py",
        "agent/evals.py",
        "agent/websearch.py",  # the id of the previous user message (is a "yes" the very next turn?); no text
        # was the last reply a web answer (role and tainted flag, no text); and, for a "yes" to the assistant's
        # own offer to search, the user's previous message as the search words, never when either row is crisis-tagged
        "agent/websearch_auto.py",
        "agent/routing/dispatch.py",  # see below
        # the ids and roles of one turn's own rows, to replace them after a late crisis verdict; no text
        "agent/crisis_late.py",
        "agent/claim_guard.py",  # this turn's own stored reply, by id; read and amended, never sent to a model
        # is there a card's own system note in the last 30 minutes (SELECT 1); no text
        "agent/crisis_audit.py",
        # the user's last message said back to them by code, never when it is crisis-tagged, a placeholder or
        # a crisis by the detector; and the last reply, only to see which open tasks it named. Nothing goes to a model
        "agent/followups.py",
        # the words of messages called a password, only to mask them on the user's own forget card; no model
        "agent/forget_view.py",
        "memory/store.py",  # the newest id only, when a memory is deleted; no text
    }
    late = (src / "agent/crisis_late.py").read_text(encoding="utf-8")
    assert "content FROM messages" not in late and late.count("FROM messages") == 4  # ids and roles only
    assert "crisis_history.CRISIS in" in (src / "agent/websearch_auto.py").read_text(encoding="utf-8")
    store = (src / "memory/store.py").read_text(encoding="utf-8")
    assert store.count("FROM messages") == store.count("SELECT COALESCE(MAX(id),0) FROM messages") == 1
    evals = (src / "agent/evals.py").read_text(encoding="utf-8")
    assert evals.count("FROM messages") == evals.count("SELECT source FROM messages") == 1
    # agent/routing/dispatch.py: "ask Wellbeing again" re-sends the user's previous question (crisis-filtered,
    # to Wellbeing, not to the model), and the turn wrapper appends the attribution line to the stored answer.
    for model_facing in ("agent/summary.py", "agent/routing/dispatch.py"):
        assert "NOT_CRISIS_SQL" in (src / model_facing).read_text(encoding="utf-8")
    loop = (src / "agent/loop.py").read_text(encoding="utf-8")
    hist = loop[loop.index("def _history") : loop.index("def _tag")]
    assert "NOT_CRISIS_SQL" in hist
