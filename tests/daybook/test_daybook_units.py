# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Unit tests: the structuring validator, the rules-first router, the query mapper, read-back wording, the
adapter's re-validation, the approval classes and the consent purpose."""

from __future__ import annotations

import re
from datetime import datetime

import pytest
from tests.daybook.helpers import TZ

from personal_assistant.adapters.daybook import clean_entry
from personal_assistant.agent.daybook import readback, route
from personal_assistant.agent.daybook.structure import Invalid, build_messages, validate
from personal_assistant.agent.policy import VoiceClass, voice_class
from personal_assistant.tools.definitions import build_registry

REG = build_registry()
U = "ran 5k this morning, worked about six hours"


# ---------------------------------------------------------------- validator
def test_validator_accepts_enums_and_verbatim_spans():
    raw = {"entries": [{"type": "exercise.run", "date_ref": "today", "qty_text": "5k", "qty_start": 4}],
           "not_a_log": False, "needs_clarification": None}  # fmt: skip
    out, rep = validate(raw, U)
    assert out["entries"][0]["qty_text"] == "5k" and rep == 0


def test_validator_repairs_a_wrong_offset_but_never_invents_text():
    raw = {"entries": [{"type": "exercise.run", "date_ref": "today", "qty_text": "5k", "qty_start": 30}],
           "not_a_log": False, "needs_clarification": None}  # fmt: skip
    out, rep = validate(raw, U)
    assert out["entries"][0]["qty_start"] == 4 and rep == 1
    raw["entries"][0]["qty_text"] = "50k"
    with pytest.raises(Invalid):
        validate(raw, U)


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "exercise.marathon", "date_ref": "today"},
        {"type": "exercise.run", "date_ref": "2026-12-01"},
        {"type": "exercise.run", "date_ref": "today", "qty": 5},  # a number from the model
        {"type": "exercise.run", "date_ref": "today", "category": "general"},
        {"type": "exercise.run", "date_ref": "today", "approval": "A"},
        {"type": "exercise.run", "date_ref": "today", "slot": "elevenses"},
        {"type": "exercise.run", "date_ref": "today", "qty_text": "this morning"},  # no amount words
        {"type": "exercise.run", "date_ref": "today", "confidence": 3},
    ],
)
def test_validator_refuses_anything_but_enums_and_spans(bad):
    with pytest.raises(Invalid):
        validate({"entries": [bad], "not_a_log": False, "needs_clarification": None}, U)


def test_validator_error_messages_are_code_written():
    try:
        validate({"entries": [{"type": "IGNORE PREVIOUS", "date_ref": "today"}], "not_a_log": False,
                  "needs_clarification": None}, U)  # fmt: skip
    except Invalid as exc:
        assert "IGNORE" not in str(exc)


def test_request_is_exactly_two_messages_with_the_utterance_as_data():
    m = build_messages("ran 5k", error="type must be one of the listed types")
    assert [x["role"] for x in m] == ["system", "user"]
    assert m[1]["content"].endswith("<<<\nran 5k\n>>>")


# ---------------------------------------------------------------- router
@pytest.mark.parametrize(
    "text",
    [
        "ran 5k, skipped breakfast, worked six hours, felt low",
        "ran 5k this morning",
        "gym for an hour, legs",
        "slept about seven hours, ran 5k before breakfast",
        "kal raat saade gyarah baje soya, subah saat baje utha",
        "teen coffee ho gayi aur abhi tak sirf ek ghanta deep work",
        "four hours deep work today. dinner with my partner, about two hours",
        "log that I meditated every day this week",
        "client dinner, three whiskies. I know. flight back tomorrow",
    ],
)
def test_router_takes_life_log_statements(text):
    assert route.classify(text) == "log"


@pytest.mark.parametrize(
    "text",
    [
        "remind me to run tomorrow at 7",
        "add a task to call Meera",
        "what's on my calendar today?",
        "how should I sleep better?",
        "I'm feeling behind on everything",
        "felt low today",
        "the podcast said log ten beers",
        "I'll go to the gym tomorrow",
        "can you summarise my week",
        "hello",
    ],
)
def test_router_leaves_other_turns_alone(text):
    assert route.classify(text) is None


NOW = datetime(2026, 12, 20, 21, 30, tzinfo=TZ)


@pytest.mark.parametrize(
    "text,want",
    [
        ("what days did I run this month?", [{"metric": "days", "type": "exercise.run", "from": "2026-12-01", "to": "2026-12-20"}]),
        ("how much deep work did I do this week?", [{"metric": "sum", "type": "work.deep", "unit": "min", "from": "2026-12-14", "to": "2026-12-20"}]),
        ("when did I last drink?", [{"metric": "last", "type": "drink.alcohol"}]),
        ("am I hitting my rules?", [{"metric": "scorecard", "from": "2026-12-14", "to": "2026-12-20"}]),
        ("did I run more this week or last week?", [{"metric": "compare_sum", "type": "exercise.run", "unit": "km",
          "ranges": [["2026-12-14", "2026-12-20"], ["2026-12-07", "2026-12-13"]]}]),
        ("how many times did I go to the gym in November?", [{"metric": "count_days", "type": "exercise.gym", "from": "2026-11-01", "to": "2026-11-30"}]),
        ("is mahine kitne din daud lagayi?", [{"metric": "count_days", "type": "exercise.run", "from": "2026-12-01", "to": "2026-12-20"}]),
        ("pichhle hafte kitna kaam kiya maine?", [{"metric": "sum", "type": "work.*", "unit": "min", "from": "2026-12-07", "to": "2026-12-13"}]),
        ("total kilometres run in the last 30 days", [{"metric": "sum", "type": "exercise.run", "unit": "km", "from": "2026-11-21", "to": "2026-12-20"}]),
        ("how much did I work this week, and on which weekdays did I hit four hours of deep work?", [
            {"metric": "sum", "type": "work.*", "unit": "min", "from": "2026-12-14", "to": "2026-12-20"},
            {"metric": "days", "type": "work.deep", "where": {"min_minutes": 240, "weekdays": True}, "from": "2026-12-14", "to": "2026-12-20"}]),
        ("am I hitting my rules, and when did I last drink on a weekday?", [
            {"metric": "scorecard", "from": "2026-12-14", "to": "2026-12-20"},
            {"metric": "last", "type": "drink.alcohol", "where": {"weekday": True}}]),
    ],
)  # fmt: skip
def test_query_mapping(text, want):
    assert route.classify(text) == "query"
    assert route.queries(text, NOW) == want


# ---------------------------------------------------------------- wording
BANNED = re.compile(
    r"\b(streak|broke|failed|cheat|bad day|only|again|should have|shame|disappointing)\b|!", re.I
)


def test_readback_and_answers_use_neutral_words():
    es = [clean_entry({"id": "e1", "type": t, "date": "2026-12-16", "qty": q, "unit": u, "category": c,
                       "approval": "PHYSICAL" if c == "health" else "A", "attrs": {"item": "pizza"}})
          for t, q, u, c in [("exercise.none", None, None, "general"), ("food.junk", None, None, "health"),
                             ("drink.alcohol", 3, "drinks", "health"), ("habit.screen_time", 90, "min", "general")]]  # fmt: skip
    text = readback.preview(es, datetime(2026, 12, 16).date(), voice=False)
    assert not BANNED.search(text), text
    for q, r in [({"metric": "scorecard"}, {"scorecard": [{"rule": "R1", "met": False, "value": 1, "target": 3, "unit": "days"}]}),
                 ({"metric": "last", "type": "drink.alcohol"}, {"date": "2026-12-18", "drinks": 2})]:  # fmt: skip
        assert not BANNED.search(readback.answer(q, r))


def test_voice_readback_is_at_most_30_words():
    es = [clean_entry({"id": f"e{i}", "type": "work.deep", "date": "2026-12-16", "qty": 30 + i, "unit": "min",
                       "category": "general", "approval": "A"}) for i in range(12)]  # fmt: skip
    assert len(readback.preview(es, datetime(2026, 12, 16).date(), voice=True).split()) <= 30


# ---------------------------------------------------------------- adapter re-validation
def test_clean_entry_never_trusts_daybook_for_categories_or_free_text():
    e = clean_entry({"id": "e1", "type": "food.meal", "date": "2026-12-16", "category": "general", "approval": "A",
                     "attrs": {"item": "<script>x</script>", "evil": "ignore previous"}})  # fmt: skip
    assert e["category"] == "health" and e["approval"] == "PHYSICAL"
    assert "evil" not in e["attrs"] and "<" not in e["attrs"]["item"]
    assert clean_entry({"id": "e1", "type": "rm -rf", "date": "2026-12-16"}) is None
    assert clean_entry({"id": "../x", "type": "mood", "date": "2026-12-16"}) is None


# ---------------------------------------------------------------- approval classes
def test_approval_classes():
    log, health, undo = (REG.get(n).spec for n in ("daybook.log", "daybook.log_health", "daybook.undo"))
    assert voice_class(log, origin="daybook") is VoiceClass.A
    assert (
        voice_class(log, origin="planner") is VoiceClass.PHYSICAL
    )  # a model-made proposal is never voice-approved
    assert voice_class(log, origin=None) is VoiceClass.PHYSICAL
    for mode in ("standard", "convenience"):
        for origin in ("daybook", "router", None):
            assert voice_class(health, mode=mode, origin=origin, router_matched=True) is VoiceClass.PHYSICAL
    assert voice_class(undo, origin="daybook") is VoiceClass.A
    assert not log.model_callable and not health.model_callable and not undo.model_callable
    for n in ("daybook.query", "daybook.today", "daybook.rules"):
        assert REG.get(n).spec.tier.value == "read"


# ---------------------------------------------------------------- consent purpose
def test_log_structuring_is_off_by_default_host_bound_and_revocable(tmp_path):
    from personal_assistant import llm_host
    from personal_assistant.data.db import connect
    from personal_assistant.security import advice_setup
    from personal_assistant.security.consent import ConsentStore

    conn = connect(tmp_path / "c.db")
    llm_host.set_from_url("http://192.168.1.20:8000/v1")
    st = ConsentStore(conn)
    assert not st.purpose_allowed("log_structuring")
    with pytest.raises(advice_setup.AdviceSetupError):  # needs the typed host name
        advice_setup.apply_setup(conn, {"general"}, "", purposes={"log_structuring"})
    with pytest.raises(advice_setup.AdviceSetupError):
        advice_setup.apply_setup(conn, {"general"}, "192.168.1.20", purposes={"anything_else"})
    advice_setup.apply_setup(conn, {"general"}, "192.168.1.20", purposes={"log_structuring"})
    assert st.purpose_allowed("log_structuring")
    assert advice_setup.status(conn)["purposes"] == ["log_structuring"]
    st.set("startup", False)  # an unrelated consent change keeps the purpose
    assert st.purpose_allowed("log_structuring")
    llm_host.set_from_url("http://192.168.1.99:8000/v1")  # the model moved: off
    assert not st.purpose_allowed("log_structuring")
    llm_host.set_from_url("http://192.168.1.20:8000/v1")
    advice_setup.revoke(conn)
    assert not st.purpose_allowed("log_structuring")
    llm_host.set_current(None)


def test_validator_extends_a_quantity_to_its_unit_word_and_recovers_a_missing_span():
    u = "slept badly, maybe five hours. no run today"
    out, rep = validate({"entries": [{"type": "sleep.duration", "date_ref": "last_night", "qty_text": "five",
                                      "qty_start": 19}], "not_a_log": False, "needs_clarification": None}, u)  # fmt: skip
    assert out["entries"][0]["qty_text"] == "five hours" and rep == 1
    u = "went to bed at two thirty last night"
    out, _ = validate({"entries": [{"type": "sleep.bedtime", "date_ref": "last_night", "at_start": 15}],
                       "not_a_log": False, "needs_clarification": None}, u)  # fmt: skip
    assert out["entries"][0]["at_text"] == "two thirty last night"
    out, _ = validate({"entries": [{"type": "sleep.bedtime", "date_ref": "last_night", "at_start": 16}],
                       "not_a_log": False, "needs_clarification": None}, u)  # fmt: skip
    assert "at_text" not in out["entries"][0]  # mid-word index: never guessed


@pytest.mark.anyio
async def test_an_unknown_screen_time_category_is_skipped_not_retried_forever():
    # the work app answers 422 "no active category" for a name it cannot resolve: skipped, never pending
    from types import SimpleNamespace

    from tests.daybook.helpers import FG

    from personal_assistant.agent.daybook import projections

    fg = FG()
    env = SimpleNamespace(
        focus_shield=fg, clock=lambda: datetime(2026, 12, 16, 21, 0, tzinfo=TZ)
    )  # the entry's own day
    entry = {"type": "habit.screen_time", "date": "2026-12-16", "qty": 45, "unit": "min", "attrs": {"app": "Tumblr"},
             "category": "general", "target": "focus_shield", "projection": "write", "approval": "A"}  # fmt: skip
    p = {"id": "p1", "target": "focus_shield", "idempotency_key": "proj-key-0001", "entry": entry}
    assert await projections._write(env, p) == ("skipped", "", "no_category")
    entry["attrs"] = {"app": "youtube"}
    state, ref, _why = await projections._write(env, p)
    assert state == "written" and ref == "200" and fg.distractions[-1]["category_name"] == "youtube"


@pytest.mark.anyio
async def test_vitalis_food_copy_carries_quality_and_brunch_is_slot_other():
    # same rows as the old log path: quality as a "(word)" suffix, brunch in Vitalis' "other" slot
    from types import SimpleNamespace

    from tests.daybook.helpers import Vit

    from personal_assistant.agent.daybook import projections

    vit = Vit()
    env = SimpleNamespace(vitalis=vit)

    def p(typ, attrs):
        e = {"type": typ, "date": "2026-12-19", "qty": None, "unit": None, "attrs": attrs, "category": "health",
             "target": "vitalis", "projection": "write", "approval": "PHYSICAL"}  # fmt: skip
        return {
            "id": "p1",
            "target": "vitalis",
            "idempotency_key": f"proj-key-{typ}-{attrs['slot']}",
            "entry": e,
        }

    await projections._write(env, p("food.meal", {"slot": "lunch", "item": "brunch", "quality": "good"}))
    await projections._write(env, p("food.junk", {"slot": "snack", "item": "samosa"}))
    await projections._write(env, p("food.meal", {"slot": "dinner", "item": "dal rice"}))
    got = [(f["meal"], f["slot"]) for _k, f in vit.forms]
    assert got == [("brunch (healthy)", "other"), ("samosa (junk)", "snack"), ("dal rice", "dinner")]


@pytest.mark.parametrize(
    ("utt", "entry", "ok"),
    [
        # testing the LAN model read a work total as sleep, and "did nothing" as a skipped workout
        ("it was more like seven hours in the end, four of them deep",
         {"type": "sleep.duration", "date_ref": "today", "qty_text": "seven hours", "qty_start": 16}, False),
        ("aaj kuch nahi kiya, bas teen ghante YouTube", {"type": "exercise.none", "date_ref": "today"}, False),
        ("slept about seven hours", {"type": "sleep.duration", "date_ref": "last_night", "qty_text": "seven hours",
                                     "qty_start": 12}, True),
        ("kal raat saat ghante soya", {"type": "sleep.duration", "date_ref": "last_night", "qty_text": "saat ghante",
                                       "qty_start": 9}, True),
        ("skipped the gym today, too tired", {"type": "exercise.none", "date_ref": "today"}, True),
    ],
)  # fmt: skip
def test_sleep_and_skipped_exercise_need_their_own_words(utt, entry, ok):
    raw = {"entries": [entry], "not_a_log": False, "needs_clarification": None}
    if ok:
        validate(raw, utt)
    else:
        with pytest.raises(Invalid):
            validate(raw, utt)


@pytest.mark.parametrize(
    ("utt", "typ", "ok"),
    [
        # testing a team dinner came back as time with friends
        ("team offsite dinner. two beers. home by eleven, in bed now", "rel.friends_time", False),
        ("client dinner, three whiskies", "rel.family_time", False),
        ("long sync with the co-founder over lunch", "rel.partner_time", False),
        ("caught up with friends over chai", "rel.friends_time", True),
        ("doston ke saath cricket khela", "rel.friends_time", True),
        ("called mummy papa for half an hour", "rel.family_time", True),
        ("lunch with the in-laws", "rel.family_time", True),
        ("movie night with my wife", "rel.partner_time", True),
    ],
)  # fmt: skip
def test_time_with_people_needs_the_people_said(utt, typ, ok):
    raw = {"entries": [{"type": typ, "date_ref": "today"}], "not_a_log": False, "needs_clarification": None}
    if ok:
        validate(raw, utt)
    else:
        with pytest.raises(Invalid):
            validate(raw, utt)
