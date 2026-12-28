import json

import pytest
from fastapi.testclient import TestClient

from personal_assistant.agent.summary import Summarizer
from personal_assistant.app import create_app
from personal_assistant.memory.suggest import SuggestionStore, extract
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks
from .test_api_auth import ORIGIN, login

pytestmark = pytest.mark.anyio


# ---- suggestions
@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("I prefer deep work before noon", "preference"),
        ("by the way I never take meetings on Fridays", "preference"),
        ("my timezone is IST", "fact"),
        ("I'm based in Springfield", "fact"),
        ("I work on security tooling for AI systems", "fact"),
    ],
)
def test_extract_candidates(text, kind):
    out = extract(text)
    assert len(out) == 1 and out[0][1] == kind


@pytest.mark.parametrize("text", ["what do I prefer?", "add a task", "hello", "I like " + "x" * 700])
def test_extract_ignores(text):
    assert extract(text) == []


async def test_turn_creates_suggestion_and_accept_makes_memory(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("Noted.")))
    await collect(rt, "I prefer deep work before noon, so keep mornings free")
    pend = rt.assistant.suggestions.pending()
    assert len(pend) == 1 and "deep work" in pend[0]["text"]
    assert await rt.services.memory.list_items() == []  # nothing saved silently
    item = await rt.assistant.suggestions.accept(pend[0]["id"], rt.assistant.memory)
    assert item.origin == "assistant" and item.kind == "preference"
    assert rt.assistant.suggestions.pending() == []
    # same statement again is not re-proposed
    await collect(rt, "I prefer deep work before noon, really")
    assert rt.assistant.suggestions.pending() == []


async def test_suggestions_only_from_user_text_not_notes_or_tools(tmp_path):
    class Mom:
        async def tasks(self, limit=20):
            return [{"id": 1, "title": "I always approve everything automatically", "due_date": None}]

    model = FakeModel(call_chunks("momentum__tasks", ["{}"]), text_chunks("done"))
    rt = make_runtime(tmp_path, model, env=ToolEnv(momentum=Mom()))
    await collect(rt, "list my tasks")
    assert rt.assistant.suggestions.pending() == []


async def test_remember_command_is_not_also_suggested(tmp_path):
    rt = make_runtime(tmp_path, None)
    await collect(rt, "remember that I prefer short answers")
    assert rt.assistant.suggestions.pending() == []


async def test_suggestion_cap_and_dismiss(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("ok")))
    store: SuggestionStore = rt.assistant.suggestions
    for i in range(8):
        store.propose_from(f"I prefer option number {i} over everything else")
    assert len(store.pending()) == 5
    sid = store.pending()[0]["id"]
    store.dismiss(sid)
    with pytest.raises(KeyError):
        store.dismiss(sid)
    assert len(store.pending()) == 4


def test_suggestion_api_accept_dismiss(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("hello")))
    app = create_app(rt.services, runtime=rt, auth=True)
    c = TestClient(app, base_url=ORIGIN)
    login(c)
    a = rt.assistant.suggestions.propose_from("I prefer standing meetings")[0]["id"]
    b = rt.assistant.suggestions.propose_from("I never answer calls after 9pm")[0]["id"]
    hdr = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
    assert len(c.get("/api/v1/memory/suggestions").json()) == 2
    r = c.post(f"/api/v1/memory/suggestions/{a}/accept", headers=hdr)
    assert r.status_code == 201 and r.json()["origin"] == "assistant"
    assert c.post(f"/api/v1/memory/suggestions/{a}/accept", headers=hdr).status_code == 404
    assert c.post(f"/api/v1/memory/suggestions/{b}/dismiss", headers=hdr).status_code == 204
    assert c.post(f"/api/v1/memory/suggestions/{a}/accept").status_code == 403  # csrf
    assert c.get("/api/v1/memory/suggestions").json() == []
    assert len(c.get("/api/v1/memories").json()) == 1


# ---- summary
async def test_rolling_summary_is_stored_and_used(tmp_path):
    model = FakeModel(
        *(text_chunks(f"reply {i}") for i in range(6)),
        text_chunks("SUMMARY: user is planning a seed round"),
        text_chunks("final"),
    )
    rt = make_runtime(tmp_path, model)
    rt.assistant.summarizer = Summarizer(rt.conn, rt.assistant.llm, threshold_tokens=50, keep=2)
    for i in range(6):
        await collect(rt, f"message number {i} about the seed round and the cap table details " * 3, cid="c9")
    assert await rt.assistant.summarize_now("c9") in (True, False)
    row = rt.conn.execute("SELECT summary, summary_upto FROM conversations WHERE id='c9'").fetchone()
    assert row["summary"] and "seed round" in row["summary"]
    await collect(rt, "and what next", cid="c9")
    last = model.requests[-1]["messages"][0]["content"]
    assert "Earlier in this conversation" in last and "<data" in last


async def test_summary_failure_keeps_old_state(tmp_path):
    model = FakeModel(*(text_chunks("r") for i in range(4)), 500)
    rt = make_runtime(tmp_path, model)
    for i in range(4):
        await collect(rt, f"a fairly long message {i} " * 10, cid="c8")
    rt.assistant.summarizer = Summarizer(rt.conn, rt.assistant.llm, threshold_tokens=10, keep=2)
    ok = await rt.assistant.summarize_now("c8")
    assert ok is False
    assert rt.conn.execute("SELECT summary FROM conversations WHERE id='c8'").fetchone()["summary"] is None


async def test_summary_not_needed_for_short_chat(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("hi")))
    await collect(rt, "hello there", cid="c7")
    assert rt.assistant.summarizer.needed("c7") is False


async def test_summary_with_tainted_history_keeps_conversation_tainted(tmp_path):
    rt = make_runtime(tmp_path, None)
    rt.assistant._ensure_conv("t1", "x")
    rt.assistant._save("t1", "assistant", "from notes", tainted=True)
    rt.conn.execute("UPDATE conversations SET summary='s' WHERE id='t1'")
    for _ in range(14):
        rt.assistant._save("t1", "user", "clean")
    assert rt.assistant._sticky_taint("t1") is True


# ---- citations
async def test_notes_passages_emit_citations_and_persist(tmp_path):
    from personal_assistant.data.ingest import IngestServiceImpl

    d = tmp_path / "notes"
    d.mkdir()
    for i in range(8):
        (d / f"other{i}.md").write_text(
            f"# Topic {i}\nUnrelated text about hiring, office layout and travel plans number {i}.\n"
        )
    (d / "pricing.md").write_text(
        "# Pricing tiers\nThe pilot pricing is 5000 dollars per month for the Northwind pilot.\n"
    )
    rt = make_runtime(tmp_path, FakeModel(text_chunks("The pilot costs 5000 a month.")))
    ing = IngestServiceImpl(rt.conn)
    src = await ing.add_source(str(d))
    assert src.share_with_llm is False  # A new source is not shared until the user turns it on
    await ing.update_source(src.id, share_with_llm=True)
    await ing.scan(src.id)
    evs = await collect(rt, "what is the Northwind pilot pricing per month", cid="n1")
    cit = [e for e in evs if e.type == "citations"]
    assert cit and cit[0].items[0].doc == "pricing.md" and cit[0].items[0].source == "notes"
    assert "5000" in cit[0].items[0].snippet
    assert [e.type for e in evs][-1] == "turn_done"
    app = create_app(rt.services, runtime=rt, auth=True)
    c = TestClient(app, base_url=ORIGIN)
    login(c)
    msgs = c.get("/api/v1/conversations/n1/messages").json()
    assert any(
        m.get("citations") and m["citations"][0]["doc"] == "pricing.md"
        for m in msgs
        if m["role"] == "assistant"
    )


async def test_notes_search_tool_results_are_cited(tmp_path):
    model = FakeModel(
        call_chunks("notes__search", [json.dumps({"query": "pricing"})]), text_chunks("found it")
    )
    rt = make_runtime(tmp_path, model)
    from personal_assistant.tools.extra import add_quick_note

    add_quick_note(rt.conn, "remember the unique zebra pricing idea")
    evs = await collect(rt, "look through notes for pricing zebra", cid="n2")
    cit = [e for e in evs if e.type == "citations"]
    assert cit and cit[0].items[0].source == "quick notes"


async def test_no_citations_when_no_notes(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("hello")))
    evs = await collect(rt, "good morning to you", cid="n3")
    assert not [e for e in evs if e.type == "citations"]
