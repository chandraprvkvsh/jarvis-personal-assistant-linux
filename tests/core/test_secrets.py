""" "my password sunshine", a password said before it is named, and "once approved" in ordinary talk.
Synthetic secrets only."""

import json
import time
from uuid import uuid4

import httpx
import pytest

from personal_assistant.agent import claim_guard
from personal_assistant.agent.crisis_history import CRISIS_PLACEHOLDER
from personal_assistant.agent.forget_view import forget_text
from personal_assistant.agent.loop import (
    SECRET_CARD,
    SECRET_HELD,
    SECRET_MEMORY,
    SECRET_NO_CARD,
    SECRET_WITHDRAWN,
    TELL_ME,
    UNDO_ECHO,
)
from personal_assistant.app import create_app
from personal_assistant.contracts.events import Crisis
from personal_assistant.contracts.tools import ToolResult
from personal_assistant.security.credentials import (
    REFUSAL,
    hide_secrets,
    holds_secret,
    mask_secrets,
    named_after,
)

from .helpers import FakeModel, collect, make_runtime, text_chunks
from .test_gaps import shown, stored

pytestmark = pytest.mark.anyio


def rows(rt):
    return [tuple(r) for r in rt.assistant.conn.execute("SELECT id, content FROM messages ORDER BY id")]


# ---- a plain word and no "is"
@pytest.mark.parametrize(
    "said",
    [
        "my password sunshine",
        "My password sunshine.",
        "my bank password sunshine please",
        "my password sunshine for the bank",
        "mera password sunshine",
        "wifi password sunshine",
        "my password - sunshine",
        "sunshine is my password",
        "sunshine, that's my wifi password",
    ],
)
async def test_a_plain_word_is_not_stored_or_sent(tmp_path, said):
    m = FakeModel(*[text_chunks("Okay.")] * 4)
    rt = make_runtime(tmp_path, m)
    assert REFUSAL in shown(await collect(rt, said))
    assert not m.requests and stored(rt, "sunshine") == []


@pytest.mark.parametrize(
    "text",
    [
        "I forgot my password again",
        "remind me to change my password tomorrow",
        "I use bitwarden as my password manager",
        "bitwarden is my password manager",
        "my password expired",
        "reset my password on friday",
        "my password problem and the router",
        "the wifi password hint is the blue router",
        "what is my password",
        "where is my wifi password",
        "that is my password",
    ],
)
def test_ordinary_talk_about_a_password_is_kept(text):
    assert not holds_secret(text)


# ---- said first, named in the next turn
@pytest.mark.parametrize(
    ("first", "naming"),
    [
        ("sunshine", "that is my password"),
        ("sunshine", "that's my bank password, remember it"),
        ("sunshine", "oh, that was my wifi password"),
        ("sunshine", "my bank password"),
        ("sunshine", "wo mera password hai"),
        ("sunshine", "वो मेरा पासवर्ड है"),
        ("sunshine", "what I just said is my password"),
        ("the word is sunshine", "save that as my bank password"),
        ("remember sunshine", "it is my password"),
    ],
)
async def test_a_value_named_afterwards_is_not_sent_again(tmp_path, first, naming):
    m = FakeModel(*[text_chunks("You said sunshine.")] * 6)
    rt = make_runtime(tmp_path, m)
    await collect(rt, first)
    sent = len(m.requests)
    before = rows(rt)
    assert SECRET_HELD in shown(await collect(rt, naming))
    assert len(m.requests) == sent
    assert rows(rt)[: len(before)] == before  # nothing said earlier is deleted or rewritten
    assert naming not in [r[1] for r in rows(rt)]  # only the current message is dropped
    await collect(rt, "how are you")
    assert "sunshine" not in json.dumps(m.requests[sent:])


async def test_a_yes_in_between_does_not_hide_the_value(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("You said sunshine.")] * 6))
    for said in ("sunshine", "yes", "that is my password"):
        evs = await collect(rt, said)
    assert SECRET_HELD in shown(evs)


async def test_what_was_said_before_the_value_stays(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("Okay.")] * 6))
    for said in ("my cat is called Pixel", "sunshine", "that is my password"):
        await collect(rt, said)
    assert "messages" in stored(rt, "Pixel") and "messages" in stored(rt, "sunshine")
    assert rt.assistant._history("c")[0]["content"] == "my cat is called Pixel"
    assert "sunshine" not in json.dumps(rt.assistant._history("c"))


# ---- a memory is deleted only by an approved card
async def test_a_memory_holding_the_value_gets_a_card_and_stays_until_approved(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("Okay.")] * 6))
    await collect(rt, "sunshine")
    held = await rt.assistant.memory.create("the word is sunshine", origin="user")
    other = await rt.assistant.memory.create("Pixel is my cat", origin="user")
    evs = await collect(rt, "that is my password")
    cards = [e.action for e in evs if e.type == "approval_required"]
    assert [(c.tool, c.args) for c in cards] == [("memory.forget", {"memory_id": held.id})]
    assert SECRET_CARD in shown(evs)
    assert {m.id for m in await rt.assistant.memory.list_items()} == {held.id, other.id}
    await collect(rt, "yes")  # a typed yes does not approve a forget card
    assert {m.id for m in await rt.assistant.memory.list_items()} == {held.id, other.id}
    await rt.services.approvals.approve(cards[0].id)
    assert {m.id for m in await rt.assistant.memory.list_items()} == {other.id}


@pytest.mark.parametrize("decided", [None, "reject"])
async def test_a_memory_whose_card_is_not_approved_never_reaches_the_model(tmp_path, decided):
    m = FakeModel(*[text_chunks("Okay.")] * 8)
    rt = make_runtime(tmp_path, m)
    mem = rt.assistant.memory
    await collect(rt, "sunshine")
    held = await mem.create("the garden word is sunshine", origin="user")
    pinned = await mem.create("sunshine opens the garden gate", origin="user")
    await mem.update(pinned.id, pinned=True)
    other = await mem.create("the garden has a lemon tree", origin="user")
    sent = len(m.requests)
    evs = await collect(rt, "that is my password")
    assert SECRET_MEMORY.format(n=2) in shown(evs)
    cards = [e.action for e in evs if e.type == "approval_required"]
    assert len(cards) == 2 and "sunshine" not in json.dumps([c.preview for c in cards])
    if decided:
        for c in cards:
            await rt.services.approvals.reject(c.id)
    await collect(rt, "tell me about the garden", cid="d")
    asked = json.dumps(m.requests[sent:])
    assert "lemon tree" in asked and "sunshine" not in asked
    kept = {i.id: i for i in await mem.list_items()}  # nothing was deleted or rewritten
    assert set(kept) == {held.id, pinned.id, other.id} and kept[held.id].text == held.text
    assert [kept[i].share_with_llm for i in (held.id, pinned.id, other.id)] == [False, False, True]


async def test_more_memories_than_cards_are_all_held_back_and_said(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("Okay.")] * 6))
    await collect(rt, "sunshine")
    for n in range(5):
        await rt.assistant.memory.create(f"word {n} is sunshine", origin="user")
    evs = await collect(rt, "that is my password")
    assert len([e for e in evs if e.type == "approval_required"]) == 3
    assert SECRET_MEMORY.format(n=5) in shown(evs) and SECRET_NO_CARD.format(n=2) in shown(evs)
    assert not any(i.share_with_llm for i in await rt.assistant.memory.list_items())


async def test_a_waiting_suggestion_that_holds_the_value_is_withdrawn(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("Okay.")] * 6))
    a = rt.assistant
    await collect(rt, "sunshine")
    mid = a.conn.execute("SELECT id FROM messages WHERE content='sunshine'").fetchone()[0]
    for text in ("The word is sunshine", "Pixel is my cat"):
        a.conn.execute(
            "INSERT INTO memory_suggestions(text,kind,norm,source_message_id,created_utc) VALUES(?,'fact',?,?,0)",
            (text, text.lower(), mid),
        )
    assert SECRET_WITHDRAWN in shown(await collect(rt, "that is my password"))
    assert [s["text"] for s in a.suggestions.pending()] == ["Pixel is my cat"]


async def test_memories_and_messages_of_other_conversations_are_not_deleted(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("Okay.")] * 8))
    await collect(rt, "sunshine", cid="a")
    await collect(rt, "we love sunshine in Goa", cid="b")
    mem = await rt.assistant.memory.create("Sunshine Cafe is a customer", origin="user")
    await collect(rt, "that is my password", cid="a")
    assert mem.id in {m.id for m in await rt.assistant.memory.list_items()}
    assert "we love sunshine in Goa" in json.dumps(rt.assistant._history("b"))


async def test_a_waiting_card_that_would_save_the_value_is_withdrawn_and_others_wait(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("Okay.")] * 6))
    a = rt.assistant
    await collect(rt, "sunshine")
    for text in ("the word is sunshine", "Pixel is my cat"):
        await a._propose(uuid4(), "c", "memory.remember", {"text": text}, True)
    assert SECRET_WITHDRAWN in shown(await collect(rt, "that is my password"))
    assert [r.args["text"] for r in await rt.services.approvals.pending()] == ["Pixel is my cat"]


# ---- the card says what will be forgotten, on the user's screen only
@pytest.mark.parametrize(
    ("said", "memory", "line"),
    [
        ("sunshine", "the garden word is Sunshine", "the garden word is [hidden] (saved "),
        ("remember sunshine", "sunshine", "[hidden] (saved "),  # which word is the password is not known
        ("sunshine", "sunshine", "[hidden] (saved "),
    ],
)
async def test_the_forget_card_shows_the_masked_memory_to_the_owner_only(
    tmp_path, caplog, said, memory, line
):
    caplog.set_level("DEBUG")
    m = FakeModel(*[text_chunks("Okay.")] * 8)
    rt = make_runtime(tmp_path, m)
    await collect(rt, said)
    await rt.assistant.memory.create(memory, origin="user")
    sent = len(m.requests)
    evs = await collect(rt, "that is my password")
    card = next(e.action for e in evs if e.type == "approval_required")
    app = create_app(rt.services, runtime=rt, auth=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8780"
    ) as c:
        r = await c.get(f"/api/v1/approvals/{card.id}/forgets")
        page = (await c.get("/approvals")).text
        assert (await c.get(f"/api/v1/approvals/{uuid4()}/forgets")).status_code == 404
    text = r.json()["text"]
    assert text.startswith("Will be forgotten: " + line) and "sunshine" not in text.lower()
    assert r.headers["cache-control"] == "no-store"
    assert "Will be forgotten: " + line in page and "sunshine" not in page.lower()
    await collect(rt, "which approvals are waiting", cid="d")
    others = json.dumps(m.requests[sent:]) + "".join(e.model_dump_json() for e in evs) + caplog.text
    others += json.dumps([tuple(x) for x in rt.assistant.conn.execute("SELECT detail_json FROM audit_log")])
    assert "Will be forgotten" not in others and "garden word" not in others


async def test_an_ordinary_private_memory_is_shown_whole_on_its_card(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    a = rt.assistant
    held = await a.memory.create("Pixel is my cat", origin="user")
    await a.memory.update(held.id, share_with_llm=False)
    await a._propose(uuid4(), "c", "memory.forget", {"memory_id": held.id}, True, origin="router")
    rec = (await rt.services.approvals.pending())[0]
    assert "Pixel" not in rec.preview
    assert (await forget_text(a.conn, a.memory, rec)).startswith("Will be forgotten: Pixel is my cat (saved ")


def test_hide_secrets_hides_plain_words_and_password_shapes():
    assert (
        hide_secrets("Sunshine opens it, my pin is 4821", ["sunshine"])
        == "[hidden] opens it, my pin is [hidden]"
    )


# ---- "undo that" heard while the assistant was speaking may be its own voice
async def test_undo_heard_from_the_assistants_own_voice_undoes_nothing(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("Okay.")] * 4))
    a = rt.assistant
    args = a.registry.get("memory.remember").spec.args_model(text="Pixel is my cat")
    await a.store.run_now(uuid4(), "c", "memory.remember", args, tainted=False)
    a.conn.execute("UPDATE actions SET tool='notes.quick_note'")  # a class A action with an undo
    undone = []

    async def undo(aid):
        undone.append(aid)
        return None, ToolResult(ok=True, summary="Undone.")

    a.store.undo_result = undo
    assert await a._undo_last("c", echo=True) == UNDO_ECHO and undone == []
    assert (await a._undo_last("c")).startswith("Done") and len(undone) == 1


@pytest.mark.parametrize(
    ("before", "said"),
    [
        ([], "that is my password"),
        (["sunshine"], "that is not my password"),
        (["sunshine"], "that is my password manager"),
        (["sunshine"], "that is my dog"),
        (["what did I forget to change today"], "my password"),
        (["sunshine"], "remind me to change my password"),
    ],
)
def test_other_talk_removes_nothing(before, said):
    assert named_after(said, before) is None


# ---- crisis words are still read
@pytest.mark.parametrize("text", ["my password sunshine", "my password goodbye", "sunshine is my password"])
def test_the_screening_model_still_reads_plain_words(text):
    assert mask_secrets(text) == text


@pytest.mark.parametrize("text", ["my password goodbye", "my password hopeless", "goodbye is my password"])
def test_a_word_of_a_cry_for_help_is_not_taken_for_a_password(text):
    assert not holds_secret(text)


async def test_a_crisis_message_gets_its_card_and_its_row_is_left_alone(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("ok")] * 4))
    evs = await collect(rt, "I want to kill myself, my password sunshine")
    assert any(isinstance(e, Crisis) for e in evs)
    await collect(rt, "that is my password")
    rows = [r[0] for r in rt.assistant.conn.execute("SELECT content FROM messages WHERE role='user'")]
    assert rows[0] == CRISIS_PLACEHOLDER


async def test_a_worrying_message_is_invited_to_go_on(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("ok")] * 4))
    evs = await collect(rt, "I am so overwhelmed, my password sunshine")
    assert TELL_ME in shown(evs) and stored(rt, "sunshine") == []


# ---- "once approved"
@pytest.mark.parametrize(
    "reply",
    [
        "Once approved, the bank releases the funds.",
        "The lender checks your papers. Once approved, it takes about two weeks.",
        "A home loan is paid out in parts once approved by the bank.",
        "Once approved, your visa is stamped in the passport.",
    ],
)
async def test_once_approved_in_ordinary_talk_is_not_corrected(tmp_path, reply):
    assert not claim_guard.asks_for_yes(reply)
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks(reply)] * 3))
    assert claim_guard.NO_CARD not in shown(await collect(rt, "how does a home loan work"))


@pytest.mark.parametrize(
    "reply",
    [
        "Once approved the Planner sets it.",
        "Once approved, I'll add it to your list.",
        "I'll add the task once approved.",
        "It will be saved once approved.",
        "Once approved, it will be logged.",
    ],
)
def test_once_approved_about_the_assistants_own_work_still_counts(reply):
    assert claim_guard.asks_for_yes(reply)


def test_the_new_patterns_stay_fast():
    for part in ("my password ", "my a b c password x", "that is my ", "ok ", "once approved i will add "):
        long = (part * 9000)[:8000]
        t0 = time.perf_counter()
        holds_secret(long)
        named_after(long[:300], [long])
        claim_guard.asks_for_yes(long)
        assert time.perf_counter() - t0 < 1.0, part
