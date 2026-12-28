# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs, disable-error-code="type-arg,no-any-return,attr-defined,arg-type"
"""What simulated days with Jarvis (founder, student, shift worker, parent; English + Hinglish) got wrong, run
against the REAL daybook: sentences that went to the chat model (which made up a read-back), list questions answered
from chat history instead of the log, a meal that could not be moved to another slot, and read-back wording."""

from __future__ import annotations

from datetime import datetime

import pytest
from tests.daybook.helpers import DAYBOOK_EVALS, TZ, click, make_rt, needs_daybook, reply, say

from personal_assistant.agent.daybook import readback, route

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]
# daybook's rules for these sentences came with its tests/test_day_with_jarvis.py
needs_pr7 = pytest.mark.skipif(
    not (DAYBOOK_EVALS.parent / "tests" / "test_day_with_jarvis.py").is_file(),
    reason="the daybook checkout is older than its day-with-Jarvis rules",
)
WED = datetime(2026, 12, 23, 21, 0, tzinfo=TZ)


def live(srv):
    return [(e["type"], e["date"], e["qty"]) for e in srv.live()]


@pytest.mark.parametrize(
    "text",
    [
        "spent 1200 on groceries",
        "doston ke saath do ghante cricket khela",
        "played badminton for an hour",
        "mummy se aadha ghanta baat ki phone pe",
        "no, that was lunch",
        "nahi, wo dinner tha",
        "actually that was breakfast",
        "paid 300 for the auto",
    ],
)
def test_these_are_for_the_logger_not_the_chat_model(text):
    assert route.classify(text) == "log", text


@pytest.mark.parametrize(
    "text",
    [
        "how much did I spend this week",
        "when did I last drink coffee",
        "what did I eat on Monday",
        "what did I eat today?",
        "aaj maine kya khaya",
        "what did I log yesterday",
        "how many coffees did I have today?",
    ],
)
def test_history_questions_are_asked_of_the_log(text):
    assert route.classify(text) in ("query", "ask"), text


@pytest.mark.parametrize(
    "text",
    [
        "what should I eat tonight?",
        "how do I sleep better",
        "should I run tomorrow?",
        "what is deep work",
        "how much does a gym membership cost",
        "what did Priya say about the deck",
        "no",
        "that was a great call",
    ],
)
def test_other_questions_and_remarks_stay_with_the_chat_paths(text):
    assert route.classify(text) is None, text


@pytest.mark.parametrize(
    "text",
    [
        "forget what I told you about my sleep",
        "delete the last one",
        "delete my food log for today",
        "remove the last entry",
        "erase everything I logged about drinks",
        "meri sleep ki entries hata do",
    ],
)
def test_requests_to_delete_log_entries_are_recognised(text):
    assert route.is_forget(text), text


@pytest.mark.parametrize(
    "text",
    [
        "forget it",
        "forget that",
        "delete the task about the gym",
        "remove the reminder to sleep early",
        "don't forget to log my run",
        "delete the last email draft",
        "I forgot to log my sleep",
    ],
)
def test_other_forgets_and_deletes_are_left_alone(text):
    assert not route.is_forget(text), text


def test_listing_reads_the_day_and_the_kind():
    assert route.listing("what did I eat on Monday", WED) == {
        "day": "2026-12-21",
        "kind": "food",
        "slot": None,
    }
    assert route.listing("what did I have for lunch yesterday?", WED) == {
        "day": "2026-12-22", "kind": "food", "slot": "lunch"}  # fmt: skip
    assert route.listing("what did I log today", WED) == {"day": "2026-12-23", "kind": "all", "slot": None}
    assert route.listing("aaj maine kya khaya", WED) == {"day": "2026-12-23", "kind": "food", "slot": None}
    assert route.listing("what did I drink yesterday", WED) == {
        "day": "2026-12-22",
        "kind": "drink",
        "slot": None,
    }
    assert route.listing("what should I eat on Monday", WED) is None
    assert route.listing("show me my log for yesterday", WED) == {
        "day": "2026-12-22",
        "kind": "all",
        "slot": None,
    }
    assert route.listing("what have I logged today?", WED) == {
        "day": "2026-12-23",
        "kind": "all",
        "slot": None,
    }
    assert route.listing("what's in my log for Tuesday", WED) == {
        "day": "2026-12-22",
        "kind": "all",
        "slot": None,
    }
    assert route.listing("aaj ka log dikhao", WED) == {"day": "2026-12-23", "kind": "all", "slot": None}
    assert route.listing("show me my tasks for today", WED) is None
    assert route.listing("show me the server log", WED) is None
    assert route.listing("what did I eat", WED) == {"day": "2026-12-23", "kind": "food", "slot": None}


def test_read_back_words():
    def e(t, q=None, u=None, **attrs):
        return {"type": t, "date": "2026-12-23", "qty": q, "unit": u, "attrs": attrs}

    assert readback.entry_words(e("drink.caffeine", 2, "cups", item="chai")) == "2 cups of chai"
    assert readback.entry_words(e("drink.caffeine", 1, "cups", item="chai")) == "1 cup of chai"
    assert readback.entry_words(e("drink.caffeine", 3, "cups", item="coffee")) == "3 coffees"
    assert readback.entry_words(e("exercise.walk", 4000, "steps")) == "walk 4000 steps"
    assert readback.entry_words(e("spend", 450, "inr", item="groceries")) == "spent 450 rupees (groceries)"
    assert readback.entry_words(e("spend", 450, "inr", item="groceries"), detail=False) == "spent 450 rupees"
    assert readback.entry_words(e("startup.action", kind="call", contact="Priya")) == "call with Priya"
    assert readback.entry_words(e("health.weight", 72.5, "kg")) == "weight 72.5 kg"
    assert readback.entry_words(e("health.weight", 72.5, "kg"), detail=False) == "weight"
    assert readback.entry_words(e("startup.action", kind="call", contact="Priya"), detail=False) == "call"


def test_answers_for_counts_and_money():
    q = {"metric": "sum", "type": "spend", "unit": "inr"}
    assert readback.answer(q, {"value": 1730, "unit": "inr", "logged_days": 2}) == "1730 rupees in all."
    q = {"metric": "sum", "type": "drink.caffeine", "unit": "cups"}
    assert readback.answer(q, {"value": 6, "unit": "cups", "logged_days": 2}) == "6 cups in all."
    assert (
        readback.answer(q, {"value": 0, "unit": "cups", "logged_days": 0})
        == "Nothing logged for that period."
    )
    q = {"metric": "last", "type": "drink.caffeine"}
    assert (
        readback.answer(q, {"date": "2026-12-23", "qty": 4, "unit": "cups"}) == "Last on Wed 23 Dec: 4 cups."
    )
    q = {"metric": "last", "type": "exercise.run"}
    assert readback.answer(q, {"date": "2026-12-23", "qty": 5, "unit": "km"}) == "Last on Wed 23 Dec: 5 km."


async def test_what_did_i_eat_is_answered_from_the_log_not_from_the_chat(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "on Monday I had two coffees")  # said in the chat, and approved
    await click(rt)
    await say(rt, "had khichdi for dinner")  # said in the chat, NOT approved: it is not in the log
    out = reply(await say(rt, "what did I eat on Monday"))
    assert "Monday 21 Dec" in out and "No food" in out, out
    out = reply(await say(rt, "what did I log on Monday?"))
    assert "2 coffees" in out and "khichdi" not in out, out
    out = reply(await say(rt, "what did I eat today"))
    assert "No food" in out and "khichdi" not in out, out
    assert model.other == [] and model.requests == []  # no model call for any of it


def spoken(evs) -> str:
    """What the voice session would say: it skips text deltas that are one "[tool.name: ...]" line (screen only)."""
    from personal_assistant.voice.session import _TOOL_STATUS

    return "".join(e.text for e in evs if e.type == "text_delta" and not _TOOL_STATUS.match(e.text))


async def test_a_listing_by_voice_keeps_health_entries_on_the_screen(tmp_path, srv):
    """The notice said "on your screen, not read aloud" and the same text delta then carried the entries, which the
    voice session speaks like any other text."""
    rt, _m, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "had two coffees")
    await click(rt)
    await say(rt, "slept 6 hours")
    await click(rt)
    evs = await say(rt, "what did I log today", source="voice")
    assert reply(evs).startswith("That answer holds health data, so it is on your screen, not read aloud."), (
        reply(evs)
    )
    assert "2 coffees" in reply(evs)  # on the screen
    assert spoken(evs).strip() == "That answer holds health data, so it is on your screen, not read aloud."
    evs = await say(rt, "how much did I sleep this week", source="voice")
    assert "6 h" in reply(evs) and "6 h" not in spoken(evs), reply(evs)
    typed = await say(rt, "how much did I sleep this week")
    assert "6 h" in spoken(typed)  # typed chat: one plain answer


@needs_pr7
async def test_no_that_was_lunch_moves_the_last_meal_after_one_tap(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "had poha for breakfast")
    await click(rt)
    await say(rt, "dinner with my partner, about two hours")
    await say(rt, "yes")
    await click(rt)
    out = reply(await say(rt, "no, that was lunch"))
    assert "lunch (was dinner)" in out and "one tap" in out, out
    await say(rt, "yes")  # a typed yes cannot change a health entry
    slots = sorted(str(e["attrs"].get("slot")) for e in await rt.assistant.env.daybook.entries("2026-12-23", "2026-12-23")
                   if e["type"] == "food.meal")  # fmt: skip
    assert slots == ["breakfast", "dinner"]
    rec = await click(rt)
    assert rec.status == "succeeded", rec
    slots = sorted(str(e["attrs"].get("slot")) for e in await rt.assistant.env.daybook.entries("2026-12-23", "2026-12-23")
                   if e["type"] == "food.meal")  # fmt: skip
    assert slots == ["breakfast", "lunch"]
    assert model.other == []


@needs_pr7
async def test_spend_and_coffee_questions_are_answered_by_daybook(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "how much did I spend this week")
    assert len(model.other) == 1  # nothing logged: not the logger's question, the chat path took it
    await say(rt, "spent 1200 on groceries")
    await say(rt, "yes")
    await say(rt, "had 3 coffees")
    await click(rt)
    assert reply(await say(rt, "how much did I spend this week")) == "1200 rupees in all."
    assert reply(await say(rt, "when did I last drink coffee")) == "Last on Wed 23 Dec: 3 cups."
    assert "3 cups" in reply(await say(rt, "how many coffees did I have today?"))
    assert model.requests == []


@needs_pr7
async def test_yes_to_the_loggers_own_question_logs_with_its_guess(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    out = reply(await say(rt, "night shift done, worked 10 to 6"))
    assert out == "8 hours of work?", out
    out = reply(await say(rt, "yes"))
    assert "8 h of work in all" in out and "Say yes" in out, out
    assert live(srv) == []  # the answer was to the question; the read-back still needs its own yes
    await say(rt, "yes")
    assert live(srv) == [("work.total", "2026-12-23", 480.0)]
    assert model.other == []


@needs_pr7
async def test_no_to_the_loggers_question_drops_it_and_a_later_yes_means_nothing(tmp_path, srv):
    rt, _m, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "worked 10 to 6")
    assert reply(await say(rt, "no")) == "Okay, nothing was logged."
    out = reply(await say(rt, "yes"))
    assert "8 h" not in out and live(srv) == []
    await say(rt, "worked 10 to 6")
    await say(rt, "what is the weather like")  # another turn in between: the question is dropped
    out = reply(await say(rt, "yes"))
    assert "8 h" not in out and live(srv) == []


@needs_pr7
async def test_four_coffees_not_three_replaces_the_newest_three(tmp_path, srv):
    rt, _m, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "on Monday I had 3 coffees")
    await click(rt)
    await say(rt, "had 3 coffees")
    await click(rt)
    out = reply(await say(rt, "correction, it was 4 coffees not 3"))
    assert "4 coffees (was 3 coffees)" in out, out
    await click(rt)
    assert sorted(live(srv)) == [("drink.caffeine", "2026-12-21", 3.0), ("drink.caffeine", "2026-12-23", 4.0)]


async def test_a_request_to_forget_log_entries_gets_the_plain_answer_and_changes_nothing(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "slept about seven hours")
    await click(rt)
    for said in ("forget what I told you about my sleep", "delete the last one"):
        out = reply(await say(rt, said))
        assert "undo that" in out and "Log page" in out and "Nothing was changed" in out, out
    assert live(srv) == [("sleep.duration", "2026-12-22", 420.0)]
    assert model.other == [] and model.requests == []
    await say(
        rt, "delete the last one", cid="another"
    )  # no log read-back in that conversation: not the logger's
    assert len(model.other) == 1


async def test_log_it_after_the_log_or_advice_question_still_logs_the_feeling(tmp_path, srv):
    """ "felt anxious before the board call" -> "Should I log that, or give you advice on it?" -> "log it". daybook asks
       "What should I log?" for a bare "log it"; the turn before already said what. (Since the first sentence may
    be routed elsewhere, so the question is put in the history directly.)"""
    from tests.daybook.helpers import proposals

    from personal_assistant.agent.intent import CLARIFY_QUESTION

    rt, _m, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "hello")  # opens the conversation
    rt.assistant._save("c", "user", "felt pretty anxious before the board call")
    rt.assistant._save("c", "assistant", CLARIFY_QUESTION)
    out = reply(await say(rt, "log it"))
    assert "What should I log" not in out, out
    assert [p["tool"] for p in proposals(rt)] == ["vitalis.quick_log"]


async def test_no_after_another_apps_proposal_is_not_claimed_by_an_older_log_read_back(tmp_path, srv):
    """ "meditated 20 minutes" / yes, then a mood proposal for Vitalis, then "nahi": the logger answered "nothing was
    logged" for its own, already saved, read-back and the mood proposal stayed pending."""
    from tests.daybook.helpers import proposals

    rt, _m, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "meditated 20 minutes")
    await say(rt, "yes")
    assert live(srv) == [("habit.meditation", "2026-12-23", 20.0)]
    await say(rt, "aaj mood thoda low hai, exam ka tension")
    assert [p["tool"] for p in proposals(rt)] == ["vitalis.quick_log"]
    out = reply(await say(rt, "nahi"))
    assert out == "Okay, I won't do that. Nothing was saved.", out
    assert proposals(rt) == []  # the proposal of the turn just before is withdrawn, not left waiting
    assert [p["tool"] for p in proposals(rt, status="rejected")] == ["vitalis.quick_log"]
    assert live(srv) == [("habit.meditation", "2026-12-23", 20.0)]


async def test_a_no_with_nothing_proposed_just_before_is_left_to_the_chat(tmp_path, srv):
    from tests.daybook.helpers import proposals

    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "aaj mood thoda low hai, exam ka tension")
    await say(rt, "what is deep work")  # another turn in between
    before = len(model.other)
    await say(rt, "no")
    # an older proposal is not touched by a bare no
    assert [p["tool"] for p in proposals(rt)] == ["vitalis.quick_log"]
    assert len(model.other) == before + 1  # the chat took the no


@needs_pr7
async def test_any_exercise_can_be_asked_about_without_the_model(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "gym for an hour")
    await say(rt, "yes")
    assert reply(await say(rt, "how many days did I exercise this week")) == "1 day: Wed 23 Dec."
    assert reply(await say(rt, "when did I last work out")) == "Last on Wed 23 Dec: 1 h."
    assert model.other == []


def test_did_at_the_start_is_a_statement_unless_it_asks():
    assert route.classify("did 30 min yoga") == "log"
    assert route.classify("did 30 min yoga, wait no make it 45") == "log"
    assert route.classify("did I do yoga this week") == "ask"
    assert route.classify("did you log my yoga") is None


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("aaj kitna kharch hua", "ask"),
        ("is hafte maine kitni coffee pi", "ask"),
        ("gym nahi gaya aaj", "log"),
        ("weight 72.5 kg this morning", "log"),
        ("aaj wajan 71 kilo tha", "log"),
        ("kitna time lagega deploy mein", None),
        ("my weight on this decision is low", None),
    ],
)
def test_more_live_sentences_reach_the_logger(text, kind):
    assert route.classify(text) == kind, text


def _bare_45(u):
    return {
        "entries": [{"type": "exercise.yoga", "date_ref": "today", "qty_text": "45"}],
        "not_a_log": False,
        "needs_clarification": None,
    }


async def test_a_model_entry_the_log_refuses_does_not_end_the_turn_in_silence(tmp_path, srv, monkeypatch):
    """Live (consent on): "did 30 min yoga, wait no make it 45" -> the model's entry came back from normalise in a
    shape POST /batches refused (400) -> the exception ended the turn with no reply at all (the client waited 150 s)."""
    from tests.daybook.helpers import StructModel, proposals

    from personal_assistant.adapters.base import SourceUnavailable

    rt, _m, srv, _ = make_rt(tmp_path, srv, model=StructModel(_bare_45), now=WED)
    ll = rt.assistant.env.daybook
    real = ll.create_batch

    async def picky(drafts, **kw):  # what an older daybook does with the model's draft
        if any(d.get("source") == "model" for d in drafts):
            raise SourceUnavailable("app returned 400 invalid")
        return await real(drafts, **kw)

    async def with_model_draft(text, now, tz, cands):
        return {"drafts": [{"type": "exercise.yoga", "date": "2026-12-23", "qty": 45, "unit": "count", "attrs": {},
                            "source": "model"}], "rejected": []}  # fmt: skip

    monkeypatch.setattr(ll, "create_batch", picky)
    monkeypatch.setattr(ll, "normalise", with_model_draft)
    out = reply(await say(rt, "did 30 min yoga, then some chess with the neighbour"))
    assert "yoga 30 min" in out and "could not read 1 part" in out, out
    assert "daybook.log" in [p["tool"] for p in proposals(rt)]


async def test_a_log_the_app_refuses_whole_gets_a_plain_answer(tmp_path, srv, monkeypatch):
    from tests.daybook.helpers import proposals

    from personal_assistant.adapters.base import SourceUnavailable

    rt, _m, srv, _ = make_rt(tmp_path, srv, now=WED)

    async def refuse(drafts, **kw):
        raise SourceUnavailable("app returned 400 invalid")

    monkeypatch.setattr(rt.assistant.env.daybook, "create_batch", refuse)
    out = reply(await say(rt, "meditated 20 minutes"))
    assert (
        out == "The life log did not accept that, so nothing was saved. Please say it again in plain words."
    ), out
    assert proposals(rt) == []


def test_the_private_query_line_does_not_send_the_owner_back_to_the_chat_they_are_in():
    from personal_assistant.tools import daybook as tool

    assert "ask in chat" not in tool.PRIVATE_QUERY and "Log page" in tool.PRIVATE_QUERY
    assert route.classify("how much did I sleep this week") in (
        "ask",
        "query",
    )  # the question it suggests works


async def test_with_the_life_logger_up_a_health_read_back_question_is_answered_from_its_log(tmp_path, srv):
    """Gives "what did I eat today?" one fixed line (health entries are not read back). With daybook up the
    user's own log answers on screen, as it did before; without it (or with no answer there) the fixed line stays."""
    from personal_assistant.agent import health_readback

    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    assert health_readback.reply("what did I eat today") is not None
    await say(rt, "had khichdi for dinner")
    await click(rt)
    out = reply(await say(rt, "what did I eat today"))
    assert "khichdi" in out and out != health_readback.READBACK, out
    assert "khichdi" not in spoken(await say(rt, "what did I eat today", source="voice"))
    rt.assistant.env.daybook = None
    assert reply(await say(rt, "what did I eat today")) == health_readback.READBACK
    assert model.other == [] and model.requests == []


@pytest.mark.parametrize("said", ["my scorecard this week", "show my scorecard"])
async def test_a_scorecard_with_no_rules_says_so_and_never_asks_the_model(tmp_path, srv, said):
    """the reply was a full made-up scorecard ("deep work 885 of 1500 min, ...") for a log with no rules."""
    rt, *_ = make_rt(tmp_path, srv)
    assert "No rules are set yet." in reply(await say(rt, said))
