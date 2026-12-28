"""Root causes found by the day-session eval (scripts/realistic_eval.py --day): a long conversation makes the model
claim writes it never made, answer data questions from imagination, spray memory writes and duplicate cards."""

import json

import pytest

from personal_assistant.agent.grounding import ungrounded
from personal_assistant.agent.loop import CLAIMS_ACTION, claims_action
from personal_assistant.agent.reasoning import strip_reasoning
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks, types

pytestmark = pytest.mark.anyio


def text_of(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


# ---- claims of an action that no tool call backs up
@pytest.mark.parametrize(
    "said",
    [
        "Logged 20 min distraction.",
        "Done. Reminder set for 9.",
        "Added the task.",
        "Saved.",
        "Marked it done.",
    ],
)
def test_bare_past_tense_claims_are_claims(said):
    assert CLAIMS_ACTION.search(said) and claims_action(said, True)


def test_a_recap_is_not_a_claim_unless_a_change_was_asked_for():
    assert not claims_action("Logged a meeting with Meera and set a follow-up.", False)
    assert claims_action("I've logged it.", False)  # explicit wording is a claim either way


@pytest.mark.parametrize(
    "said",
    [
        "You have three tasks due.",
        "Which task do you mean?",
        "I can't set an exact date.",
        "Nothing is waiting.",
    ],
)
def test_ordinary_answers_are_not_claims(said):
    assert not CLAIMS_ACTION.search(said)


async def test_bare_claim_without_a_call_is_pushed_back_once(tmp_path):
    m = FakeModel(
        text_chunks("Logged 20 min distraction."),
        text_chunks("I could not log that; how many minutes, and which category?"),
    )
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "no wait, it was 20 minutes")
    assert len(m.requests) == 2 and "No tool was called" in m.requests[1]["messages"][-1]["content"]
    assert "approval_required" not in types(evs)


# ---- memory.remember only when the user asked to remember
def test_memory_write_without_a_remember_cue_is_ungrounded():
    assert ungrounded(
        "memory.remember",
        {"text": "User prefers Friday evening"},
        "ok then remind me about it tomorrow at 9",
        [],
    )
    assert ungrounded(
        "memory.remember",
        {"text": "User is working on Fellowship"},
        "thanks, and how's the pipeline looking",
        [],
    )


@pytest.mark.parametrize(
    "said",
    [
        "remember I don't take calls before 11",
        "don't forget the board meeting is Tuesday",
        "note that Meera prefers email",
        "keep in mind I'm away in March",
        "yaad rakhna ki 11 se pehle call nahi",
        "from now on call me boss",
    ],
)
def test_memory_write_with_a_remember_cue_is_grounded(said):
    assert ungrounded("memory.remember", {"text": "x"}, said, []) == []


class Fh:
    async def tasks(self, **kw):
        return [{"id": 1, "title": "Follow up with Meera", "due_date": "2026-12-09"}]


async def test_one_memory_write_per_turn(tmp_path):
    m = FakeModel(
        call_chunks("memory__remember", ['{"text":"a"}']),
        call_chunks("memory__remember", ['{"text":"b"}'], cid="c2"),
        call_chunks("memory__remember", ['{"text":"c"}'], cid="c3"),
        text_chunks("Queued."),
    )
    rt = make_runtime(tmp_path, m)
    await collect(rt, "remember a, b and c")
    saved = rt.conn.execute("SELECT count(*) FROM memories").fetchone()[0]
    assert saved + len(await rt.services.approvals.pending()) == 1


async def test_identical_write_twice_in_a_turn_makes_one_card(tmp_path):
    two = b"".join(
        [
            call_chunks("momentum__mark_done", ['{"task_id": 3}'], cid="a"),
            call_chunks("momentum__mark_done", ['{"task_id": 3}'], cid="b"),
        ]
    )
    m = FakeModel(two, text_chunks("Waiting for your approval."))
    rt = make_runtime(tmp_path, m)
    await collect(rt, "mark task 3 done")
    assert len(await rt.services.approvals.pending()) <= 1


# ---- a data question answered with no lookup is sent back, and the invented answer is never shown
async def test_data_question_answered_without_a_lookup_is_held_and_redone(tmp_path):
    m = FakeModel(
        text_chunks("Follow up with Ankit Rao on 2026-12-15; Follow up with Priya Sharma on 2026-12-13."),
        call_chunks("business_hub__tasks", ["{}"]),
        text_chunks("You owe Meera a follow-up."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(business_hub=Fh()))
    evs = await collect(rt, "who do I owe a follow-up")
    said = text_of(evs)
    assert "Ankit" not in said and "Priya Sharma" not in said
    assert "tool_started" in types(evs) and "You owe Meera a follow-up." in said
    assert "without calling a tool" in m.requests[1]["messages"][-1]["content"]


async def test_data_question_with_a_lookup_is_not_touched(tmp_path):
    m = FakeModel(call_chunks("business_hub__tasks", ["{}"]), text_chunks("You owe Meera a follow-up."))
    rt = make_runtime(tmp_path, m, ToolEnv(business_hub=Fh()))
    evs = await collect(rt, "who do I owe a follow-up")
    # routing: the answer came from Business Hub, so it carries the "Asked:" line
    assert len(m.requests) == 2 and text_of(evs).startswith("You owe Meera a follow-up.")


async def test_a_clarifying_question_or_small_talk_is_not_sent_back(tmp_path):
    m = FakeModel(text_chunks("Which follow-up do you mean?"))
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "what about the follow-up")
    assert len(m.requests) == 1 and text_of(evs) == "Which follow-up do you mean?"
    m2 = FakeModel(text_chunks("Anytime."))
    (tmp_path / "b").mkdir()
    rt2 = make_runtime(tmp_path / "b", m2)
    evs2 = await collect(rt2, "thanks, that's everything")
    assert len(m2.requests) == 1 and text_of(evs2) == "Anytime."


async def test_a_model_that_insists_has_its_second_answer_shown(tmp_path):
    m = FakeModel(text_chunks("Nothing is overdue."), text_chunks("Still nothing overdue."))
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "what follow-ups are overdue")
    assert len(m.requests) == 2 and text_of(evs).strip().endswith("Still nothing overdue.")


# ---- what the model is told about approvals and earlier turns
async def test_context_says_when_nothing_is_pending_and_lists_other_conversations(tmp_path):
    m = FakeModel(text_chunks("Nothing is waiting."), text_chunks("Two things."))
    rt = make_runtime(tmp_path, m)
    await collect(rt, "hello there", cid="c1")
    assert "Pending approvals: none" in m.requests[0]["messages"][0]["content"]
    rt.store.create(
        __import__("uuid").uuid4(),
        "other",
        "momentum.mark_done",
        {"task_id": 5},
        "Mark 5 done",
        __import__("personal_assistant.contracts.tools", fromlist=["RiskTier"]).RiskTier.CONFIRM,
        "proposed",
    )
    await collect(rt, "hello again", cid="c1")
    assert "momentum.mark_done" in m.requests[1]["messages"][0]["content"]


async def test_planner_sees_the_last_seven_turns(tmp_path):
    m = FakeModel(*[text_chunks(f"reply {i}") for i in range(8)])
    rt = make_runtime(tmp_path, m)
    for i in range(8):
        await collect(rt, f"hello number {i}")
    sent = [x["content"] for x in m.requests[-1]["messages"] if x["role"] == "user"]
    assert "hello number 1" in sent  # seven turns back is still in the window


# ---- reasoning that narrates a missed tool call
def test_self_correction_narration_is_stripped():
    raw = "Waiting for your approval.\nI need to set up a reminder for tomorrow at 9 AM. But I'm realizing I never actually created the reminder you asked for earlier."
    assert strip_reasoning(raw) == "Waiting for your approval."


async def test_unrequested_memory_write_is_pushed_back_without_a_card(tmp_path):
    m = FakeModel(
        call_chunks("memory__remember", ['{"text":"User prefers Friday evening"}']),
        text_chunks("Which time do you want?"),
    )
    rt = make_runtime(tmp_path, m, advice_enabled=False)
    evs = await collect(rt, "ok then remind me about it tomorrow at 9")
    assert "approval_required" not in types(evs)
    assert rt.conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 0
    assert "memory=not asked for" in json.dumps(m.requests[1]["messages"])


@pytest.mark.parametrize(
    "said",
    [
        "who do I owe a follow-up",
        "which one is the most urgent",
        "thanks, and how's the pipeline looking",
        "what's due today",
        "any overdue tasks?",
        "which deal is furthest along",
    ],
)
def test_questions_about_the_users_data_want_a_lookup(said):
    from personal_assistant.agent.loop import wants_lookup

    assert wants_lookup(said)


@pytest.mark.parametrize(
    "said",
    [
        "thanks, that's everything",
        "push it to next Friday",
        "never mind",
        "ok then remind me about it tomorrow at 9",
        "log 30 minutes of social media",
        "do that again",
    ],
)
def test_other_requests_do_not(said):
    from personal_assistant.agent.loop import wants_lookup

    assert not wants_lookup(said)


@pytest.mark.parametrize(
    "said",
    [
        "good morning, what's my day look like",
        "and the application deadline for it",
        "how many days was that again",
        "what did I tell you about my calls",
    ],
)
def test_follow_up_forms_want_a_lookup(said):
    from personal_assistant.agent.loop import wants_lookup

    assert wants_lookup(said)


async def test_an_offer_to_look_is_sent_back_but_a_real_question_is_not(tmp_path):
    m = FakeModel(
        text_chunks("It's evening. Want me to pull up your day overview anyway?"),
        call_chunks("ops__snapshot", ["{}"]),
        text_chunks("Two tasks today."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv())
    evs = await collect(rt, "good morning, what's my day look like")
    assert "Want me to" not in text_of(evs) and "Two tasks today." in text_of(evs)


# ---- a correction replaces the pending card; a repeat of a pending write is not a second card
def _reminder(when, cid="c1"):
    return call_chunks("momentum__add_reminder", ['{"title":"Send deck","when":"' + when + '"}'], cid=cid)


async def test_correction_withdraws_the_pending_card_of_the_same_tool(tmp_path):
    m = FakeModel(
        _reminder("2026-12-12T09:00"),
        text_chunks("Waiting for your approval."),
        _reminder("2026-12-12T10:00", "c2"),
        text_chunks("Waiting for your approval."),
    )
    rt = make_runtime(tmp_path, m)
    await collect(rt, "put a timed reminder in for the deck, tomorrow 9")
    await collect(rt, "actually make that 10")
    pend = await rt.services.approvals.pending()
    assert len(pend) == 1 and pend[0].args["when"] == "2026-12-12T10:00"
    old = rt.conn.execute("SELECT status FROM actions WHERE args_json LIKE '%09:00%'").fetchone()
    assert old["status"] == "rejected"


async def test_a_second_request_without_correction_wording_keeps_both_cards(tmp_path):
    m = FakeModel(
        _reminder("2026-12-12T09:00"),
        text_chunks("Waiting for your approval."),
        _reminder("2026-12-12T10:00", "c2"),
        text_chunks("Waiting for your approval."),
    )
    rt = make_runtime(tmp_path, m)
    await collect(rt, "put a timed reminder in for the deck, tomorrow 9")
    await collect(rt, "and also put a timed reminder in for the deck at 10")
    assert len(await rt.services.approvals.pending()) == 2


async def test_proposing_what_is_already_pending_makes_no_second_card(tmp_path):
    # day eval: "which approvals are waiting" made the model propose the pending mark_done again
    from uuid import uuid4

    from personal_assistant.contracts.tools import RiskTier

    m = FakeModel(
        call_chunks("momentum__mark_done", ['{"task_id": 6}']), text_chunks("It is already waiting.")
    )
    rt = make_runtime(tmp_path, m)
    rt.store.create(
        uuid4(),
        "other",
        "momentum.mark_done",
        {"task_id": 6, "actual_min": None},
        "Mark 6 done",
        RiskTier.CONFIRM,
        "proposed",
    )
    evs = await collect(rt, "which approvals are waiting")
    assert len(await rt.services.approvals.pending()) == 1
    assert "approval_required" not in types(evs)


async def test_asking_again_in_another_chat_shows_the_waiting_card_there(tmp_path):
    """ "Approve it on the screen" and no card on that screen, because it was waiting in an older chat."""
    from uuid import uuid4

    from personal_assistant.contracts.tools import RiskTier

    rt = make_runtime(tmp_path, FakeModel())
    said = "remind me to send the invoice tomorrow at 9"
    first = next(e for e in await collect(rt, said) if e.type == "approval_required").action
    rt.conn.execute("DELETE FROM actions")
    old = rt.store.create(
        uuid4(), "older-chat", first.tool, first.args, first.preview, RiskTier.CONFIRM, "proposed"
    )
    evs = await collect(rt, said)
    shown = [e.action.id for e in evs if e.type == "approval_required"]
    assert shown == [old.id] and len(await rt.services.approvals.pending()) == 1
    assert "say yes" not in text_of(evs).lower()  # the yes of this chat does not cover a card of another one


async def test_a_false_claim_is_never_shown_and_a_repeat_is_replaced(tmp_path):
    m = FakeModel(
        text_chunks("Done - the reminder is queued for 10."),
        text_chunks("You're right, I've now queued it for 10."),
    )
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "actually make that 10")
    said = text_of(evs)
    assert "queued" not in said and "I have not done that yet" in said
    assert len(m.requests) == 2 and "do not apologise" in m.requests[1]["messages"][-1]["content"]


async def test_a_claim_with_the_write_call_is_shown(tmp_path):
    m = FakeModel(
        call_chunks("momentum__add_reminder", ['{"title":"x","when":"2026-12-12T10:00"}']),
        text_chunks("Queued for 10, waiting for your approval."),
    )
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "actually make that 10")
    assert "waiting for your approval" in text_of(evs) and "approval_required" in types(evs)


@pytest.mark.parametrize(
    "raw",
    [
        "I should actually look this up rather than repeat what I said.\nThree tasks are due.",
        "You're right - I didn't call the tool.\nThree tasks are due.",
    ],
)
def test_reasoning_that_answers_the_internal_note_is_stripped(raw):
    assert strip_reasoning(raw) == "Three tasks are due."


# ---- a command that follows small talk still reaches the fast path ("ok then remind me ..." went to the model, and failed)
@pytest.mark.parametrize(
    "said",
    [
        "ok then remind me to send the invoice tomorrow at 9",
        "alright, remind me to send the invoice tomorrow at 9",
        "great, now remind me to send the invoice tomorrow at 9",
        "thanks, also remind me to send the invoice tomorrow at 9",
        "okay then, remind me to send the invoice tomorrow at 9",
    ],
)
def test_small_talk_before_a_command_does_not_hide_it_from_the_router(said):
    from datetime import date

    from personal_assistant.agent import router

    m = router.route(said, today=date(2026, 12, 11))
    assert (
        isinstance(m, router.Match)
        and m.tool == "momentum.add_reminder"
        and m.args["when"] == "2026-12-12T09:00"
    )


async def test_a_correction_to_the_same_values_keeps_the_pending_card(tmp_path):
    m = FakeModel(
        _reminder("2026-12-12T09:00"),
        text_chunks("Waiting for your approval."),
        _reminder("2026-12-12T09:00", "c2"),
        text_chunks("It is already waiting."),
    )
    rt = make_runtime(tmp_path, m)
    await collect(rt, "put a timed reminder in for the deck, tomorrow 9")
    await collect(rt, "actually make that 9")
    assert len(await rt.services.approvals.pending()) == 1


# ---- "what's due tomorrow" is a Momentum task list for that date: ops.snapshot is today only (the model picked it 3 runs in 5)
@pytest.mark.parametrize(
    ("said", "day"),
    [
        ("what's due tomorrow", "2026-12-12"),
        ("what is due on monday", "2026-12-14"),
        ("what's on tomorrow", "2026-12-12"),
        ("anything due tomorrow?", "2026-12-12"),
    ],
)
def test_due_on_another_day_goes_to_the_task_list(said, day):
    from datetime import date

    from personal_assistant.agent import router
    from personal_assistant.contracts.tools import ToolResult

    m = router.route(said, today=date(2026, 12, 11))
    assert isinstance(m, router.Match) and m.tool == "momentum.tasks" and m.extra["day"] == day
    rows = [
        {"title": "call the lawyer", "due_date": day},
        {"title": "Finish Fellowship deck", "due_date": "2026-12-20"},
    ]
    out = router.render(m, ToolResult(ok=True, summary="2 tasks", data=rows), False)
    assert "call the lawyer" in out and "Fellowship deck" not in out
    assert "nothing" in router.render(m, ToolResult(ok=True, summary="0", data=[]), False).lower()


def test_whats_due_today_still_uses_the_snapshot():
    from datetime import date

    from personal_assistant.agent import router

    m = router.route("what's due today", today=date(2026, 12, 11))
    assert isinstance(m, router.Match) and m.tool == "ops.snapshot"


def test_task_list_route_arguments_are_valid_for_the_tool():
    from datetime import date

    from personal_assistant.agent import router
    from personal_assistant.tools.definitions import build_registry

    m = router.route("what's due tomorrow", today=date(2026, 12, 11))
    assert isinstance(m, router.Match)
    build_registry().get(m.tool).spec.args_model(**m.args)  # a bad limit crashed the first testing
