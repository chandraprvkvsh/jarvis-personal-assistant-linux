# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A note, log or memory is filed by what it SAYS, not only by where it came from.

Found by a fresh-install E2E run: `note: ... blood pressure 150 over 95 ... started amlodipine` was saved as a GENERAL
quick note with no approval and its id showed up in a later turn's `general=[...]` model audit row while health consent
was denied. Now every new note / log / memory text passes `security.content_category.classify` before it is stored:
health or relationship text is filed private (never sent raw to a model, even with consent: counts only), the user
sees one line ("Saved as a private health note"), and "it is not health" moves it back (the user's explicit, audited
choice). Nothing is ever downgraded automatically.

Canary tokens below must never appear in any model request body, with the category denied OR granted."""

from __future__ import annotations

import json
from uuid import UUID

import pytest
from tests.core.helpers import FakeModel, call_chunks, collect, grant_bound, make_runtime, text_chunks

from personal_assistant.security import content_category as cc

pytestmark = pytest.mark.anyio

CANARY = "ZQXCANARY71"
HEALTH_NOTE = f"note: {CANARY} blood pressure 150 over 95 today, started amlodipine"
REL_NOTE = f"note: {CANARY} had a big fight with my girlfriend Priya about the move"
BENIGN = "tell me one fun fact about otters"


def _bodies(model) -> str:
    return "\n".join(json.dumps(r) for r in model.requests)


def _said(evs) -> str:
    return "".join(e.text for e in evs if e.type == "text_delta")


def _clean(model) -> None:
    assert model.requests, "a later turn must reach the model"
    body = _bodies(model)
    assert CANARY not in body
    assert (
        "amlodipine" not in body.lower() or "notes__search" in body
    )  # the model's own search query may name it


# ---------------------------------------------------------------------------------------------- chat note path
@pytest.mark.parametrize("grant", [False, True])
async def test_chat_note_with_health_text_is_private_and_never_reaches_the_model(tmp_path, grant):
    model = FakeModel(text_chunks("ok"), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    if grant:
        grant_bound(rt.conn, "health")
    evs = await collect(rt, HEALTH_NOTE, cid="n1")
    said = _said(evs)
    assert "Saved as a private health note" in said and CANARY not in said
    assert model.requests == []  # the router saved it: no model call
    await collect(rt, "what did I write in my notes about blood pressure today", cid="n1")
    await collect(rt, BENIGN, cid="n1")
    _clean(model)
    # model audit: the note was never listed as an included general item
    inc = " ".join(r[0] for r in rt.conn.execute("SELECT included_json FROM model_audit").fetchall())
    did = rt.conn.execute("SELECT id FROM documents").fetchone()[0]
    assert f"notes:{did}" not in inc and '"notes"' not in inc


async def test_relationship_note_is_private(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, REL_NOTE, cid="n2")
    assert "Saved as a private relationship note" in _said(evs)
    await collect(rt, "what did I write about Priya in my notes", cid="n2")
    _clean(model)


@pytest.mark.parametrize("grant", [False, True])
async def test_model_notes_search_never_returns_a_private_note(tmp_path, grant):
    model = FakeModel(
        call_chunks("notes__search", [json.dumps({"query": "amlodipine"})]), text_chunks("done")
    )
    rt = make_runtime(tmp_path, model)
    if grant:
        grant_bound(rt.conn, "health")
    from personal_assistant.tools.extra import add_quick_note

    add_quick_note(rt.conn, f"{CANARY} started amlodipine 5 mg for blood pressure")
    await collect(rt, "look through notes for amlodipine", cid="n3")  # (the planner's own search)
    assert len(model.requests) == 2
    assert CANARY not in json.dumps(model.requests[1])


async def test_general_note_still_works_and_is_shared(tmp_path):
    model = FakeModel(
        call_chunks("notes__search", [json.dumps({"query": "pricing zebra"})]), text_chunks("found")
    )
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, "note: the unique zebra pricing idea for the pilot", cid="n4")
    assert "private" not in _said(evs).lower()
    await collect(rt, "look through notes for pricing zebra", cid="n4")
    assert "zebra pricing idea" in json.dumps(model.requests[1])


# ---------------------------------------------------------------------------------------------- reclassify
async def test_it_is_not_health_moves_the_note_back_audited(tmp_path):
    model = FakeModel(call_chunks("notes__search", [json.dumps({"query": "blood"})]), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    await collect(rt, f"note: {CANARY} blood test of the new API passed", cid="n5")
    evs = await collect(rt, "it is not health", cid="n5")
    assert "general" in _said(evs).lower() and model.requests == []
    row = rt.conn.execute(
        "SELECT actor, detail_json FROM audit_log WHERE event='content.reclassify' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row is not None and row["actor"] == "user"
    d = json.loads(row["detail_json"])
    assert d["category"] == "general" and CANARY not in row["detail_json"]
    await collect(rt, "look through notes for blood", cid="n5")
    assert CANARY in json.dumps(model.requests[1])  # the user's explicit choice: now a general note


async def test_reclassify_with_nothing_private_says_so(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    evs = await collect(rt, "it is not health", cid="n6")
    assert "nothing" in _said(evs).lower()


# ---------------------------------------------------------------------------------------------- chat logging path
@pytest.mark.parametrize("grant", [False, True])
async def test_logged_note_pending_and_after_approval_stays_private(tmp_path, grant):
    model = FakeModel(text_chunks("ok"), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    if grant:
        grant_bound(rt.conn, "health")
    tool, args = "notes.quick_note", {"text": f"{CANARY} mom's sugar level was high, she takes metformin"}
    from personal_assistant.tools.definitions import build_registry  # noqa: F401 - the registry is built by the runtime

    spec = rt.assistant.registry.get(tool)
    evs, refusal, _dup = await rt.assistant._propose(
        UUID(int=1), "n7", tool, args, True
    )  # the logging path's own entry (agent/loop.py _log)
    assert refusal is None
    rt.assistant._ensure_conv("n7", "x")
    await collect(rt, BENIGN, cid="n7")  # the pending approval's args are listed for the model
    _clean(model)
    aid = rt.conn.execute("SELECT id FROM actions WHERE status='proposed'").fetchone()[0]
    await rt.services.approvals.approve(UUID(aid))
    await collect(rt, "search notes for metformin please, what does it say", cid="n7")
    _clean(model)
    assert spec is not None


# ---------------------------------------------------------------------------------------------- memories
@pytest.mark.parametrize("origin", ["user", "assistant"])
async def test_memory_with_health_text_is_filed_health(tmp_path, origin):
    rt = make_runtime(tmp_path, FakeModel())
    m = await rt.assistant.memory.create(f"{CANARY} I take sertraline every morning", origin=origin)
    cat = rt.conn.execute("SELECT category FROM memories WHERE id=?", (m.id,)).fetchone()[0]
    assert cat == "health"
    m2 = await rt.assistant.memory.create(f"{CANARY} my wife's birthday is in May", origin=origin)
    assert (
        rt.conn.execute("SELECT category FROM memories WHERE id=?", (m2.id,)).fetchone()[0] == "relationship"
    )
    m3 = await rt.assistant.memory.create("our seed round closes in March", origin=origin)
    assert rt.conn.execute("SELECT category FROM memories WHERE id=?", (m3.id,)).fetchone()[0] == "general"


async def test_memory_is_never_downgraded_by_an_edit(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    m = await rt.assistant.memory.create("panic attacks before demo days")
    await rt.assistant.memory.update(m.id, text="before demo days")
    assert rt.conn.execute("SELECT category FROM memories WHERE id=?", (m.id,)).fetchone()[0] == "health"
    g = await rt.assistant.memory.create("demo day is on Friday")
    await rt.assistant.memory.update(
        g.id, text="demo day is on Friday, I'm taking ibuprofen for the back pain"
    )
    assert rt.conn.execute("SELECT category FROM memories WHERE id=?", (g.id,)).fetchone()[0] == "health"


@pytest.mark.parametrize("grant", [False, True])
async def test_pinned_health_memory_and_remember_turn_never_reach_the_model_raw(tmp_path, grant):
    model = FakeModel(text_chunks("ok"), text_chunks("ok"), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    if grant:
        grant_bound(rt.conn, "health")
    m = await rt.assistant.memory.create(f"{CANARY} on metformin 500 mg twice a day")
    await rt.assistant.memory.update(m.id, pinned=True, share_with_llm=True)
    await collect(rt, f"remember that {CANARY} my therapist moved to Thursdays", cid="m1")
    await collect(rt, "what should I focus on this afternoon", cid="m1")
    await collect(rt, BENIGN, cid="m1")
    _clean(model)


# ---------------------------------------------------------------------------------------------- console quick note
async def test_quick_note_with_health_text_is_kept_private_and_not_sent_to_the_planner(tmp_path):
    from fastapi.testclient import TestClient
    from tests.core.test_api_auth import ORIGIN, login

    from personal_assistant.app import create_app

    sent: list[str] = []

    class Writes:
        async def capture_note(self, text):
            sent.append(text)
            return {"id": 7}

    model = FakeModel(call_chunks("notes__search", [json.dumps({"query": "insulin"})]), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    app = create_app(rt.services, runtime=rt, auth=True)
    app.state.quick_writes = Writes()
    c = TestClient(app, base_url=ORIGIN)
    login(c)
    good = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
    body = {"text": f"{CANARY} dad's insulin dose changed", "request_id": "r" * 16, "confirm": True}
    r = c.post("/api/v1/console/quick/note", json=body, headers=good)
    assert r.status_code == 200, r.text
    d = r.json()
    assert "Saved as a private health note" in d["message"] and CANARY not in json.dumps(d)
    assert sent == []  # not forwarded to the Planner (whose suggestions use a model)
    body2 = {"text": "draft the pricing page copy", "request_id": "s" * 16, "confirm": True}
    r2 = c.post("/api/v1/console/quick/note", json=body2, headers=good)
    assert r2.status_code == 200 and sent == ["draft the pricing page copy"]
    await collect(rt, "search my notes for insulin", cid="q1")
    assert CANARY not in _bodies(model)


# ---------------------------------------------------------------------------------------------- evening answers
async def test_evening_answer_with_relationship_text_is_private(tmp_path):
    from tests.advice.advice_helpers import say
    from tests.advice.test_evening_route import _actions, _rt

    rt, model = _rt(tmp_path)
    await say(rt, "start evening review")
    await say(rt, f"{CANARY} made up with my girlfriend after the fight")
    args = json.loads(_actions(rt)[-1]["args_json"])
    assert args["category"] == "relationship"
    await say(rt, "start evening review")
    await say(rt, f"{CANARY} the new sertraline dose feels better")
    args = json.loads(_actions(rt)[-1]["args_json"])
    assert args["category"] == "health"


# ---------------------------------------------------------------------------------------------- the classifier
POSITIVE = {
    "health": [
        "blood pressure 150 over 95 today",
        "BP was high again this morning",
        "started amlodipine 5 mg",
        "metformin after dinner",
        "took paracetamol for the fever",
        "ibuprofen for my back pain",
        "insulin dose changed",
        "doctor put me on atorvastatin",
        "statins make my legs ache",
        "HbA1c came back at 6.9",
        "fasting sugar 130",
        "resting heart rate is 88",
        "sleep apnea test next week",
        "lost weight, 2 kg down",
        "panic attack before the board meeting",
        "anxiety is bad this week",
        "feeling depressed since Sunday",
        "therapy on Thursday at 6",
        "she is pregnant, 12 weeks",
        "diagnosed with hypothyroidism",
        "migraine all afternoon",
        "on escitalopram now",
        "losartan instead of telmisartan",
        "dawai le li subah",
        "aaj bukhar hai",
        "sar dard ho raha hai",
        "BP ki goli kha li",
        "मेरा बीपी बढ़ा हुआ है",
        "दवा ले ली",
        "डॉक्टर ने कहा आराम करो",
    ],
    "relationship": [
        "fight with Riya last night",
        "my girlfriend is moving to Pune",
        "date night on Friday",
        "my wife wants a holiday",
        "husband's birthday next week",
        "we broke up",
        "breakup was hard",
        "my partner and I argued",
        "first date went well",
        "biwi se jhagda hua",
        "gf ke saath dinner",
        "पत्नी से झगड़ा हुआ",
        "शादी की सालगिरह",
    ],
}


@pytest.mark.parametrize(("cat", "text"), [(c, t) for c, ts in POSITIVE.items() for t in ts])
def test_classifier_positives(cat, text):
    assert cc.classify(text) == cat, text


def test_upgrade_never_downgrades():
    assert cc.upgrade("health", "the pricing page") == "health"
    assert cc.upgrade("relationship", "the pricing page") == "relationship"
    assert cc.upgrade("general", "took ibuprofen") == "health"
    assert cc.upgrade("startup", "took ibuprofen") == "health"
    assert cc.upgrade("startup", "ship the deck") == "startup"


# 60 benign notes a founder writes. AMBIGUOUS lists the ones the classifier files private on purpose (safety first:
# a false private costs one "it is not health"; a false general sends health text to the model).
BENIGN_NOTES = [
    "draft the investor update",
    "blood test of the new API passed",  # ambiguous: "blood test"
    "sugar-free options for the offsite menu",
    "heart emoji reactions on the launch tweet",
    "therapy session for the team offsite",  # ambiguous: "therapy"
    "call Sam about the pricing page",
    "ship the onboarding flow by Friday",
    "fix the flaky login test",
    "partner integration with Stripe is live",
    "business partner meeting at 4",
    "due date for the grant is the 30th",
    "update the start date in the contract",
    "model weights uploaded to the bucket",
    "weight decay 0.01 worked better",
    "stress test the queue with 10k jobs",
    "the doctor command in the CLI is broken",  # ambiguous: "doctor"
    "health check endpoint returns 503",
    "cold email to 20 leads",
    "pulse survey for the team",
    "periodic sync job runs every hour",
    "the reporting period ends Q4",
    "date picker bug on Safari",
    "relationship between users and orgs table",
    "customer relationship manager trial",
    "pilot with Northwind starts Monday",
    "hiring a backend engineer",
    "rent the office on 5th floor",
    "buy a new monitor",
    "the dashboard is slow",
    "rewrite the README",
    "pricing: 5000 per month",
    "send the NDA to Acme",
    "book flights to Bangalore",
    "pay the AWS bill",
    "renew the domain",
    "the demo crashed at the end",
    "sprint planning on Monday",
    "retro notes: fewer meetings",
    "investor asked about churn",
    "churn is 3 percent",
    "add dark mode",
    "kill the old cron job",
    "the bug is killing me",
    "headless browser tests",
    "pain points from user interviews",  # "pain" alone is not a symptom
    "fever pitch launch week",  # ambiguous: "fever"
    "sick of this flaky CI",
    "my co-founder wants to raise in March",
    "family offices list for the round",
    "mom's birthday gift ideas",
    "dinner with the team on Friday",
    "wedding of a friend in Goa, book train",
    "update the privacy policy",
    "a1 grade on the audit",
    "the scan of the repo found 3 secrets",
    "sugar rush of a launch",
    "heart of the product is search",
    "bp of the deck: problem, solution",  # ambiguous: "bp" token
    "patient zero for the outage was the cache",
    "dose of reality from the board",
]
AMBIGUOUS = {
    "blood test of the new API passed",
    "therapy session for the team offsite",
    "the doctor command in the CLI is broken",
    "bp of the deck: problem, solution",
    "fever pitch launch week",
}


def test_sixty_benign_notes_false_positives_are_exactly_the_ambiguous_ones():
    assert len(BENIGN_NOTES) == 60 and len(set(BENIGN_NOTES)) == 60
    flagged = {t for t in BENIGN_NOTES if cc.classify(t) is not None}
    assert flagged == AMBIGUOUS, sorted(flagged ^ AMBIGUOUS)
    rate = len(flagged) / len(BENIGN_NOTES)
    assert rate <= 0.1, rate


async def test_a_private_notes_source_can_never_be_shared(tmp_path):
    from personal_assistant.data.ingest import IngestServiceImpl
    from personal_assistant.memory import private_notes
    from personal_assistant.tools.extra import QUICK_SOURCE, add_quick_note

    assert QUICK_SOURCE == private_notes.GENERAL_SOURCE
    rt = make_runtime(tmp_path, FakeModel())
    add_quick_note(rt.conn, "my therapist says sleep more")
    row = rt.conn.execute("SELECT id, path, share_with_llm FROM doc_sources").fetchone()
    assert row["path"] == "assistant://quick-notes/private-health" and row["share_with_llm"] == 0
    with pytest.raises(ValueError):
        await IngestServiceImpl(rt.conn).update_source(row["id"], share_with_llm=True)
    assert rt.conn.execute("SELECT share_with_llm FROM doc_sources").fetchone()[0] == 0


async def test_voice_note_is_filed_private_too(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, HEALTH_NOTE, cid="v1", source="voice")
    assert "private health note" in _said(evs)
    await collect(rt, BENIGN, cid="v1", source="voice")
    _clean(model)
