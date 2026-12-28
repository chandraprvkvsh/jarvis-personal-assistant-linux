# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Daily use (a simulated day on the live model). Live, with no card and no write:
  "chai with the new intern at half past four tomorrow, don't let me forget"  -> the whole reply was "Asked: Momentum"
  "actually that intern thing is at five, not half past four"  -> "Asked: Momentum: ... it's waiting on your approval."
The model copied the app label of earlier answers from the replayed history. Also: "ping me at 6 to leave for the
airport" -> "Okay, I will leave it as it is. Nothing was done."; "remind me day after at noon" -> "12:00 has already
passed today"; "... can you put that on my list" stayed in the task title."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import plain_tasks, router
from personal_assistant.agent.loop import asked_to_write, claims_action

from .helpers import FakeModel, collect, make_runtime, text_chunks

NOW = dt.datetime(2026, 12, 24, 17, 30, tzinfo=ZoneInfo("Asia/Kolkata"))


@pytest.mark.anyio
async def test_the_app_label_is_not_replayed_to_the_model(tmp_path):
    model = FakeModel(text_chunks("Sure."))
    rt = make_runtime(tmp_path, model)
    a = rt.assistant
    a._ensure_conv("c", "t")
    a._save("c", "user", "what is on my plate", source="text")
    a._save("c", "assistant", "Two things are due.\n\nAsked: Momentum · Vitalis", source="router")
    a._save("c", "user", "and the other one", source="text")
    a._save("c", "assistant", "Asked: Momentum — the deck.", source="text")
    said = [m["content"] for m in a._history("c") if m["role"] == "assistant"]
    assert said == ["Two things are due.", "the deck."]


def test_waiting_on_your_approval_with_no_card_is_a_claim():
    said = "Friday at 17:00. That replaces the 16:30 one; it's waiting on your approval."
    assert claims_action(said, asked_to_write("actually that intern thing is at five, not half past four"))


@pytest.mark.parametrize(
    "said, title",
    [
        ("ping me at 6 to leave for the airport", "leave for the airport"),
        ("poke me at 8pm to leave the office", "leave the office"),
        ("buzz me at 7 pm to call mum", "call mum"),
        ("give me a nudge in 20 minutes to stretch", "stretch"),
    ],
)
def test_ping_me_sets_a_reminder(said, title):
    m = router.route(said, NOW.date(), NOW)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_reminder", m
    assert m.args["title"] == title


@pytest.mark.parametrize(
    "said",
    ["remind me day after at noon about the board update", "remind me day after morning to call the CA"],
)
def test_day_after_means_the_day_after_tomorrow(said):
    m = router.route(said, NOW.date(), NOW)
    assert isinstance(m, router.Match), m
    assert str(m.args.get("when", m.args.get("due_date")))[:10] == "2026-12-26"


@pytest.mark.parametrize(
    "said, title",
    [
        (
            "I need to send the redlines to Priya by friday, can you put that on my list",
            "send the redlines to Priya",
        ),
        ("i have to send the invoice to Acme on monday, add that to my list", "send the invoice to Acme"),
        ("gotta renew the car insurance, please add it to my tasks", "renew the car insurance"),
        ("I need to call the CA tomorrow, can you note that down", "call the CA"),
    ],
)
def test_the_list_request_is_not_part_of_the_task(said, title):
    out = plain_tasks.todo_items(said, NOW.date(), NOW)
    assert out and [m.args["title"] for m in out] == [title]


def test_a_copied_card_prompt_with_no_card_is_a_claim():
    said = "Set a reminder for today at 8:00 pm: call the landlord? Say yes to approve it."
    assert claims_action(said, asked_to_write("try the landlord reminder again"))


@pytest.mark.anyio
async def test_scratch_the_last_one_undoes_it_and_saves_no_note(tmp_path):
    rt = make_runtime(tmp_path, None)
    await collect(rt, "add a task: call the landlord")
    evs = await collect(rt, "scratch the last one, I already called the landlord")
    said = "".join(getattr(e, "text", "") for e in evs)
    assert "note" not in said.lower(), said
    assert not rt.conn.execute("SELECT 1 FROM actions WHERE tool='notes.quick_note'").fetchone()


@pytest.mark.anyio
async def test_scratch_the_last_one_leaves_older_work_alone_while_a_card_waits(tmp_path):
    rt = make_runtime(tmp_path, None)
    await collect(rt, "add a task: book the venue")
    await collect(rt, "remind me at 11 pm to lock up")
    before = rt.conn.execute("SELECT status FROM actions WHERE tool='momentum.add_task'").fetchone()[0]
    await collect(rt, "scratch the last one")
    assert (
        rt.conn.execute("SELECT status FROM actions WHERE tool='momentum.add_task'").fetchone()[0] == before
    )


@pytest.mark.anyio
async def test_a_reminder_set_relative_to_an_event_reaches_the_model(tmp_path):
    model = FakeModel(text_chunks("Which Monday do you mean?"))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, "I've got the board call moved to monday 11, remind me an hour before")
    said = "".join(getattr(e, "text", "") for e in evs)
    assert "anything to log" not in said and model.requests, said


@pytest.mark.anyio
async def test_asking_what_i_said_reaches_the_model_not_the_balance_table(tmp_path):
    model = FakeModel(text_chunks("You asked whether to skip it."))
    rt = make_runtime(tmp_path, model)
    await collect(rt, "add a task: stretch")
    evs = await collect(rt, "what did I just say about the gym?")
    said = "".join(getattr(e, "text", "") for e in evs)
    assert "You asked whether" in said, said


@pytest.mark.anyio
async def test_the_unverified_line_does_not_deny_figures_already_shown(tmp_path):
    model = FakeModel(text_chunks("The GST registration limit for services is 20 lakh rupees a year."))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, "what is the GST registration limit for a services business?")
    said = "".join(getattr(e, "text", "") for e in evs)
    if "20 lakh" in said and "live source" in said:
        assert "won't quote figures" not in said, said


def test_asking_for_a_next_step_after_a_bad_afternoon_is_not_a_life_log():
    from personal_assistant.agent.daybook import route

    assert route.classify("I've had a rough afternoon, give me one small thing I can finish now.") is None
    assert route.classify("walked 3 km, give me a minute") is not None


@pytest.mark.parametrize(
    "said, title",
    [
        (
            "chai with the new intern at half past four tomorrow, don't let me forget",
            "chai with the new intern",
        ),
        ("standup at quarter to ten tomorrow, remind me", "standup"),
        ("oh and ping me at 9 tonight about the geyser", "the geyser"),
    ],
)
def test_the_reminder_request_at_the_end_or_after_oh_and(said, title):
    m = router.route(said, NOW.date(), NOW)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_reminder", m
    assert m.args["title"].lower() == title


def test_a_wish_with_no_time_is_not_made_a_reminder_by_its_ending():
    assert not isinstance(
        router.route("my sister's kindness, don't let me forget", NOW.date(), NOW), router.Match
    )


def test_whats_on_monday_now_reads_the_planner():
    m = router.route("what's on monday now?", NOW.date(), NOW)
    assert isinstance(m, router.Match) and m.tool == "momentum.tasks", m


@pytest.mark.parametrize("asked", ["so what is on monday then?", "anything on the weekend for me?"])
def test_a_question_about_a_day_needs_a_lookup(asked):
    from personal_assistant.agent.loop import wants_lookup

    assert wants_lookup(asked)


def test_a_promise_to_set_it_now_with_no_call_is_a_claim():
    said = "I'll set that reminder now: chai with the new intern tomorrow at 5:00 pm."
    assert claims_action(said, asked_to_write("did you change it?"))


def test_a_copied_reminder_question_with_no_card_is_a_claim():
    said = "Set a reminder for tomorrow at 2:00 pm: lunch with Kabir?"
    assert claims_action(said, asked_to_write("hmm make that two o'clock"))


@pytest.mark.parametrize(
    "said",
    [
        "nudge me at 10 tonight to set out the gym bag",
        "kal subah gym jaana hai, alarm ki tarah 6 baje yaad dila dena",
        "the investor moved our catch-up to wednesday 4, remind me 30 minutes before",
    ],
)
def test_a_reminder_request_is_never_a_life_log(said):
    from personal_assistant.agent.daybook import route

    assert route.classify(said) is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "said",
    [
        "the investor moved our catch-up to wednesday 4, remind me 30 minutes before",
        "kal subah gym jaana hai, alarm ki tarah 6 baje yaad dila dena",
        "what did I just ask you about the investor?",
        "did you add the landlord email?",
    ],
)
async def test_these_go_to_the_model_as_one_turn(tmp_path, monkeypatch, said):
    from personal_assistant.agent import health_gate

    async def allowed(*_a, **_k):  # Vitalis up and content with it
        return health_gate.Allowed()

    monkeypatch.setattr(health_gate, "check_input", allowed)
    model = FakeModel(text_chunks("Which one do you mean?"))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, said)
    got = "".join(getattr(e, "text", "") for e in evs)
    assert got == "Which one do you mean?", got
    assert len(model.requests) == 1, "no second 'look it up' round for a question about the conversation"
    assert not rt.conn.execute("SELECT 1 FROM actions").fetchone()


@pytest.mark.parametrize(
    "said",
    [
        "Remind me 30 minutes before the catch-up, that's 3:30 pm. Say yes to approve the reminder.",
        "Reminder set for tomorrow at 6:00 am: gym ke liye jaane ka time? Yes to approve.",
    ],
)
def test_more_copied_card_prompts_are_claims(said):
    assert claims_action(said, False)


def test_a_recap_is_not_a_request_to_change_anything():
    assert not asked_to_write("summarise everything we set up in this chat")


def test_the_lead_in_is_not_part_of_the_reminder():
    m = router.route(
        "oh and chai with the new intern at half past four tomorrow, don't let me forget", NOW.date(), NOW
    )
    assert isinstance(m, router.Match) and m.args["title"] == "chai with the new intern", m


@pytest.mark.anyio
async def test_a_task_quoted_from_the_planner_that_nothing_read_is_corrected(tmp_path):
    model = FakeModel(text_chunks('Your planner has a "Call bank about cash-flow forecast" due today.'))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, "give me one small thing I can finish now")
    said = "".join(getattr(e, "text", "") for e in evs)
    # since the record check holds such a sentence back, the invented task is never shown at all (it used to be shown and
    # then corrected with "did not read your planner")
    assert "Call bank" not in said and "cash-flow" not in said, said
    assert "I will not guess" in said, said


def test_a_copied_reminder_prompt_is_not_answered_as_an_unread_log():
    from personal_assistant.agent.loop import copies_readback

    assert not copies_readback(
        "Set a reminder for today at 8:00 pm: call the landlord? Say yes to approve it."
    )


@pytest.mark.anyio
async def test_the_whole_turn_path_never_skips_vitalis_fixed_refusal(tmp_path, monkeypatch):
    from personal_assistant.agent import health_gate

    async def blocked(*_a, **_k):
        return health_gate.Blocked(
            verdict="medchange", category=None, copy_key=None, text="FIXED SAFETY TEXT"
        )

    monkeypatch.setattr(health_gate, "check_input", blocked)
    model = FakeModel(text_chunks("Sure, halve the dose."))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, "should I halve my dose? remind me 30 minutes before")
    said = "".join(getattr(e, "text", "") for e in evs)
    assert "halve the dose" not in said, said
