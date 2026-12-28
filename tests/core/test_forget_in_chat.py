# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "forget that my co-founder is called Asha", approved, then "who is my co-founder?"
answered "Asha" from the chat, and the next turn offered to save it again. What was said before a memory is deleted is
not sent to a model any more, in any conversation; the user's transcript keeps it."""

from __future__ import annotations

import json

import pytest
from tests.core.helpers import FakeModel, collect, make_runtime, text_chunks

from personal_assistant.agent.summary import Summarizer
from personal_assistant.memory.store import MemoryStore

pytestmark = pytest.mark.anyio


def _bodies(model: FakeModel) -> str:
    return "\n".join(json.dumps(r) for r in model.requests)


async def _remember(rt, text: str) -> tuple[MemoryStore, int]:
    store = MemoryStore(rt.conn)
    item = await store.create(kind="fact", text=text)
    return store, int(item.id)


async def test_a_forgotten_fact_is_not_replayed_to_the_model(tmp_path):
    model = FakeModel(text_chunks("Noted."))
    rt = make_runtime(tmp_path, model)
    store, mid = await _remember(rt, "my co-founder is called Ashanti")
    await collect(rt, "tell me one fun fact about the name Ashanti", cid="a")
    await collect(rt, "tell me another fun fact about the name Ashanti", cid="b")
    rt.conn.execute("UPDATE conversations SET summary='the co-founder is Ashanti' WHERE id='b'")
    model.requests.clear()
    await store.delete(mid)
    for cid in ("a", "b"):
        await collect(rt, "tell me one fun fact about otters", cid=cid)
    assert model.requests and "otters" in _bodies(model)
    assert "Ashanti" not in _bodies(model)
    assert Summarizer(rt.conn, None, keep=0)._pending("b")[0] == ""
    kept = rt.conn.execute("SELECT COUNT(*) FROM messages WHERE content LIKE '%Ashanti%'").fetchone()[0]
    assert kept >= 2  # the transcript is the user's and stays


async def test_the_chat_after_the_deletion_is_history_again(tmp_path):
    model = FakeModel(text_chunks("Otters hold hands."))
    rt = make_runtime(tmp_path, model)
    store, mid = await _remember(rt, "my co-founder is called Ashanti")
    await store.delete(mid)
    await collect(rt, "tell me one fun fact about otters", cid="a")
    model.requests.clear()
    await collect(rt, "and one fun fact about badgers", cid="a")
    assert "otters" in _bodies(model)
