# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Intents (EN + Hinglish), the change parsers, the persona rules and the quiet nudges, as units."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import pytest

from personal_assistant.agent.assist import changes as ch
from personal_assistant.agent.assist import intents as it
from personal_assistant.agent.assist import nudges, persona
from personal_assistant.agent.assist.world import Task, World
from personal_assistant.agent.policy import VoiceClass, voice_class
from personal_assistant.config import user_tz
from personal_assistant.tools.definitions import build_registry

TZ = user_tz()
TODAY = date(2026, 12, 22)  # Tuesday


@pytest.mark.parametrize(
    ("text", "kind", "day"),
    [
        ("plan my day", "plan_day", 0), ("Can you plan my day please?", "plan_day", 0), ("what should I do today", "plan_day", 0),
        ("aaj ka plan batao", "plan_day", 0), ("aaj kya karu", "plan_day", 0), ("plan tomorrow", "plan_day", 1),
        ("kal ka plan banao", "plan_day", 1), ("what should I do next?", "next", 0), ("ab kya karu", "next", 0),
        ("what's next", "next", 0), ("where do I start", "next", 0), ("plan my week", "week", 0),
        ("is hafte ka plan banao", "week", 0), ("I'm overwhelmed", "overwhelm", 0), ("too much on my plate", "overwhelm", 0),
        ("bahut zyada kaam hai yaar", "overwhelm", 0), ("what can you do?", "capabilities", 0),
        ("tum kya kar sakte ho", "capabilities", 0),
    ],
)  # fmt: skip
def test_intents(text, kind, day):
    got = it.detect(text, followups=False)
    assert got is not None and got.kind == kind and got.day == day


@pytest.mark.parametrize(
    "text",
    ["what's due tomorrow", "add task buy milk", "remind me to call mom at 5", "log 2 hours deep work", "how was my week",
     "evening review", "I feel sad", "plan b is a good name", "start the planner", "what's my day look like"],
)  # fmt: skip
def test_existing_phrases_are_not_taken(text):
    assert it.detect(text, followups=False) is None
    assert not ch.looks_like_change(text)


def test_followups_only_when_asked():
    assert it.detect("why?", followups=False) is None
    assert it.detect("why?", followups=True).topic == "why"
    assert it.detect("the second one", followups=True).n == 2
    assert it.detect("and tomorrow?", followups=True).topic == "tomorrow"
    assert it.detect("kyun", followups=True).topic == "why"


@pytest.mark.parametrize(
    ("text", "topic", "kind"),
    [("stop nudging me about overdue tasks", "overdue", "nudge_off"), ("stop the focus block alerts", "focus", "nudge_off"),
     ("turn off the morning briefing", "briefing", "nudge_off"), ("don't keep reminding me about the gym", "gym", "nudge_off"),
     ("turn on the overdue check-ins", "overdue", "nudge_on")],
)  # fmt: skip
def test_nudge_topics(text, topic, kind):
    got = it.detect(text, followups=False)
    assert got is not None and (got.kind, got.topic) == (kind, topic)


def test_rules_parser_shapes():
    ops = ch.parse_rules("push the investor update to Friday and remind me Thursday", TODAY).ops
    assert [(o.op, o.task, o.date) for o in ops][0] == ("move_task", "investor update", "2026-12-25")
    assert ops[1].op == "remind" and ops[1].date == "2026-12-24" and ops[1].title == "investor update"
    ops = ch.parse_rules("sab kuch kal pe shift karo", TODAY).ops
    assert ops[0].op == "move_due" and ops[0].from_date == "2026-12-22" and ops[0].date == "2026-12-23"
    ops = ch.parse_rules("cancel my reminders for tomorrow", TODAY).ops
    assert ops[0].op == "cancel_reminders" and ops[0].date == "2026-12-23"
    ops = ch.parse_rules("pitch deck ko friday pe shift karo", TODAY).ops
    assert ops[0].op == "move_task" and ops[0].task == "pitch deck"


def test_resolve_reminder_with_no_time_picks_one_and_says_so():
    w = World(now=datetime(2026, 12, 22, 9, 0, tzinfo=TZ), tasks=[Task(1, "Investor update", TODAY)])
    res = ch.resolve(
        [ch.Op(op="remind", title="investor update", date="2026-12-24")], w, default_time="10:00"
    )
    assert res.changes[0].args["when"] == "2026-12-24T10:00" and "I picked the time" in res.changes[0].say


def test_resolve_refuses_past_and_unknown():
    w = World(now=datetime(2026, 12, 22, 9, 0, tzinfo=TZ), tasks=[Task(1, "Investor update", TODAY)])
    res = ch.resolve(
        [
            ch.Op(op="move_task", task="investor update", date="2026-12-01"),
            ch.Op(op="move_task", task="gym bag", date="2026-12-23"),
        ],
        w,
    )
    assert not res.changes and "past" in res.notes[0] and "couldn't find" in res.notes[1]


class _LLM:
    def __init__(self, calls):
        self.calls = calls
        self.seen = []

    async def stream(self, msgs, tools, params=None):
        self.seen.append((msgs, tools, params))
        yield "done", {"text": "", "tool_calls": self.calls}


@pytest.mark.anyio
async def test_llm_parser_validates_and_drops_garbage():
    good = _LLM(
        [
            {
                "name": "plan_changes",
                "arguments": json.dumps(
                    {"ops": [{"op": "move_due", "from_date": "2026-12-22", "date": "2026-12-23"}]}
                ),
            }
        ]
    )
    ops = await ch.parse_llm(good, "move everything", datetime(2026, 12, 22, 9, tzinfo=TZ))
    assert ops is not None and ops.ops[0].op == "move_due"
    assert good.seen[0][2]["max_tokens"] >= 800
    bad = _LLM([{"name": "plan_changes", "arguments": json.dumps({"ops": [{"op": "delete_everything"}]})}])
    assert await ch.parse_llm(bad, "x", datetime(2026, 12, 22, 9, tzinfo=TZ)) is None
    other = _LLM([{"name": "vitalis__quick_log", "arguments": "{}"}])
    assert await ch.parse_llm(other, "x", datetime(2026, 12, 22, 9, tzinfo=TZ)) is None


def test_persona_tidy():
    out = persona.tidy("Great question! Here is your plan \U0001f600. I hope this helps.", 50)
    assert "Great question" not in out and "hope this helps" not in out and "\U0001f600" not in out
    long = " ".join(["word"] * 50) + ". Tail."
    assert len(persona.tidy(long, 20).split()) <= 20


def test_capabilities_cannot_drift():
    reg = build_registry()
    text = persona.capabilities(reg)
    for name, phrase in persona.PHRASES.items():
        if reg.get(name) is None:
            assert phrase not in text, name
    assert "send" not in " ".join(n for n in reg.names() if n.endswith(".send"))


def test_policy_set_task_date_is_class_a_only_from_the_assist_path():
    spec = build_registry().get("momentum.set_task_date").spec
    assert voice_class(spec, origin="assist") is VoiceClass.A
    assert voice_class(spec, origin="planner") is VoiceClass.PHYSICAL
    assert voice_class(spec, origin="router") is VoiceClass.PHYSICAL
    assert voice_class(spec, origin=None) is VoiceClass.PHYSICAL


class _Mom:
    def __init__(self, tasks=(), blocks=()):
        self._t, self._b = list(tasks), list(blocks)

    async def tasks(self, limit=20):
        return self._t

    async def time_blocks_today(self):
        return self._b


class _Env:
    def __init__(self, mom):
        self.momentum = mom


@pytest.mark.anyio
async def test_overdue_checkin_once_per_task_in_work_hours():
    local = datetime(2026, 12, 22, 11, 0, tzinfo=TZ)
    mom = _Mom([
        {"id": 1, "title": "Investor update", "due_date": "2026-12-20", "priority": 1},
        {"id": 2, "title": "Low thing", "due_date": "2026-12-10", "priority": 3},
        {"id": 3, "title": "Fresh", "due_date": "2026-12-21", "priority": 1},
    ])  # fmt: skip
    out = await nudges.overdue(_Env(mom), None, local.timestamp(), local, ("09:00", "18:00"))
    assert [c.key for c in out] == ["assist.overdue:1:2026-12-20"]
    assert "Gentle check-in" in out[0].line and len(out[0].line.split()) <= 20
    early = local.replace(hour=9, minute=30)
    assert await nudges.overdue(_Env(mom), None, early.timestamp(), early, ("09:00", "18:00")) == []


@pytest.mark.anyio
async def test_focus_block_five_minutes_before():
    blocks = [{"id": 5, "title": "Deep work: deck", "start_local": "2026-12-22 15:00", "kind": "focus"},
              {"id": 6, "title": "Lunch", "start_local": "2026-12-22 15:00", "kind": "other"}]  # fmt: skip
    at = datetime(2026, 12, 22, 14, 55, tzinfo=TZ)
    out = await nudges.focus_soon(_Env(_Mom(blocks=blocks)), at.timestamp(), at)
    assert [c.line for c in out] == ["Your 3 pm focus block starts in 5 minutes: Deep work: deck."]
    late = at + timedelta(minutes=3)
    assert await nudges.focus_soon(_Env(_Mom(blocks=blocks)), late.timestamp(), late) == []


def test_new_kinds_are_known_with_priorities():
    from personal_assistant.announce.models import KINDS, SOURCE_OF
    from personal_assistant.proactive.policy import Priority, priority_of_kind

    for k in (nudges.OVERDUE_KIND, nudges.FOCUS_KIND):
        assert KINDS[k][1] is True and SOURCE_OF[k] == "momentum"
    assert priority_of_kind(nudges.FOCUS_KIND) is Priority.P1
    assert priority_of_kind(nudges.OVERDUE_KIND) is Priority.P2


def test_rules_reminder_morning_and_it():
    ops = ch.parse_rules(
        "move the landing page copy to tomorrow, and remind me at 9 tomorrow morning to start it", TODAY
    ).ops
    assert ops[1].op == "remind" and ops[1].time == "09:00" and ops[1].date == "2026-12-23"
    assert ops[1].title == "start landing page copy"
    ops = ch.parse_rules("add a task to call mom and remind me at 6 this evening", TODAY).ops
    assert ops[1].time == "18:00"


@pytest.mark.parametrize(
    "text",
    [
        "can you help me figure out how to structure today?",
        "help me structure my day",
        "how should I structure today",
        "help me figure out my day",
        "how do I organise today?",
    ],
)
def test_structure_today_is_a_day_plan(text):
    got = it.detect(text, followups=False)
    assert got is not None and got.kind == "plan_day" and got.day == 0


@pytest.mark.parametrize(
    "text",
    [
        "ok so what do I tackle first right now?",
        "what should I do first",
        "what do I start with right now",
        "so what do i work on first?",
    ],
)
def test_tackle_first_is_next_action(text):
    got = it.detect(text, followups=False)
    assert got is not None and got.kind == "next"
