"""The evening questions are answered from tool results,
and a spoken "good night" is answered with good night. Nothing is written."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import small_turns
from personal_assistant.agent.quality import render as R
from personal_assistant.agent.quality.data_answers import compose
from personal_assistant.agent.quality.data_intents import detect, evening
from personal_assistant.security.consent import PLACEHOLDER
from personal_assistant.tools.base import ToolEnv
from personal_assistant.voice.conversation import phrases
from personal_assistant.voice.conversation.controller import Conversation
from personal_assistant.voice.conversation.settings import ConversationSettings

from .helpers import FakeModel, collect, make_runtime

TODAY = date(2026, 12, 25)
TOMORROW = date(2026, 12, 26)
NOW = datetime(2026, 12, 25, 21, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


@pytest.mark.parametrize(
    ("said", "parts", "day"),
    [
        ("how was my day", ("done", "left", "log", "focus"), TODAY),
        ("What did I get done today?", ("done", "log"), TODAY),
        ("what's still pending", ("open_tasks",), None),
        ("what's on for tomorrow", ("due_day", "reminders"), TOMORROW),
    ],
)
def test_the_evening_questions(said, parts, day):
    ask = detect(said, TODAY)
    assert ask is not None and ask == evening(said, TODAY)
    assert (ask.parts, ask.day) == (parts, day)


@pytest.mark.parametrize(
    "said",
    [
        "how was my day with Priya, I want to talk about it",
        "what did I get done today and add a task to call Sam",
        "what's still pending with the visa",
        "remind me what's on for tomorrow at 7",
        "move what's still pending to tomorrow",
    ],
)
def test_anything_more_is_not_an_evening_question(said):
    assert evening(said, TODAY) is None


def test_done_today_names_the_finished_tasks_and_the_log():
    f = R.Facts(today=TODAY, now=NOW)
    f.done = [{"title": "send the recap"}]
    f.log = "Today: ran 3 km. Plus 1 private entry (shown on screen only)."
    f.ok = {"momentum.tasks": True, "daybook.today": True}
    out = compose(evening("what did I get done today", TODAY), f)
    assert (
        out.count("Done today: 1 task: send the recap.") == 1
    )  # two merged branches each added the sentence
    assert "Logged today: ran 3 km." in out and "on screen" not in out


def test_done_that_could_not_be_read_is_not_called_nothing():
    f = R.Facts(today=TODAY, now=NOW)
    assert "couldn't read" in R.s_done(f)
    f.done = []
    assert R.s_done(f) == "No task is marked done today in your planner."


@pytest.mark.parametrize(("hour", "day", "shown"), [(22, 25, True), (0, 26, False)])
def test_focus_numbers_are_left_out_after_midnight(hour, day, shown):
    f = R.Facts(today=TODAY, now=datetime(2026, 12, day, hour, 30, tzinfo=NOW.tzinfo))
    f.focus = {"distraction": {"total_min": 42}}
    f.ok = {"momentum.tasks": True, "focus_shield.status": True}
    assert ("42 minutes" in compose(evening("how was my day", TODAY), f)) is shown


def test_a_full_page_of_open_tasks_is_not_given_as_the_total():
    f = R.Facts(today=TODAY, now=NOW)
    f.tasks = [{"title": f"t{i}"} for i in range(R.TASK_LIMIT)]
    assert R.s_open(f).startswith("At least 50 open tasks: ")


def test_tomorrow_includes_tasks_and_reminders():
    f = R.Facts(today=TODAY, now=NOW)
    f.tasks = [{"title": "call the plumber", "due_date": "2026-12-26"}]
    f.reminders = [{"title": "pay rent", "due_local": "2026-12-26 09:00"}]
    f.ok = {"momentum.tasks": True, "momentum.reminders": True}
    out = compose(evening("what's on for tomorrow", TODAY), f)
    assert "call the plumber" in out and "pay rent at 9 am" in out


@pytest.mark.parametrize("said", ["Good night.", "good night jarvis", "okay, good night"])
def test_a_spoken_good_night_is_answered_with_good_night(said):
    act = Conversation(ConversationSettings(), clock=lambda: 0.0).local(said, base_speed=1.0, speaking=False)
    assert act is not None and act.end_session and act.say == [small_turns.GOOD_NIGHT]
    assert small_turns.GOOD_NIGHT in phrases.CONVERSATION_PHRASES


def test_other_closings_keep_the_sign_off():
    act = Conversation(ConversationSettings(), clock=lambda: 0.0).local("bye", base_speed=1.0, speaking=False)
    assert act is not None and act.say[0] in phrases.SIGN_OFFS


# ------------------------------------------------------------------------------------------------ whole turns
class _Planner:
    def __init__(self, tasks=()):
        self.rows, self.windows = list(tasks), []

    async def tasks(self, limit=20):
        return [dict(t) for t in self.rows][:limit]

    async def reminders(self, now=None):
        return []

    async def completed_between(self, a, b):
        self.windows.append((a, b))
        return [{"id": 9, "title": "send the recap"}]


class _Log:
    async def entries(self, start, end):
        return [{"type": "work.deep", "qty": 95, "unit": "min", "attrs": {}}]


def _said(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


def _rt(tmp_path, now, tasks=()):
    model = FakeModel()
    mom = _Planner(tasks)
    rt = make_runtime(tmp_path, model, ToolEnv(momentum=mom, daybook=_Log()), clock=lambda: now)
    return rt, mom, model


@pytest.mark.anyio
@pytest.mark.parametrize("ask", ["how was my day", "what did I get done today"])
async def test_a_turn_reads_only_and_the_log_never_reaches_the_model(tmp_path, ask):
    rt, _, model = _rt(tmp_path, NOW)
    evs = await collect(rt, ask)
    said = _said(evs)
    assert "send the recap" in said and "1 h 35 min of deep work" in said
    assert model.requests == [] and not [e for e in evs if e.type == "approval_required"]
    assert (
        rt.assistant.conn.execute("SELECT COUNT(*) FROM actions WHERE status='proposed'").fetchone()[0] == 0
    )
    replayed = [m["content"] for m in rt.assistant._history("c") if m["role"] == "assistant"]
    assert replayed == [PLACEHOLDER]
    await collect(rt, "write a haiku about rivers")
    assert "1 h 35 min" not in str(model.requests)


@pytest.mark.anyio
async def test_after_midnight_every_question_means_the_day_being_closed(tmp_path):
    now = datetime(2026, 12, 26, 0, 30, tzinfo=NOW.tzinfo)
    tasks = [
        {"id": 1, "title": "file the form", "due_date": TODAY.isoformat()},
        {"id": 2, "title": "call the plumber", "due_date": TOMORROW.isoformat()},
    ]
    rt, mom, _ = _rt(tmp_path, now, tasks)
    said = _said(await collect(rt, "how was my day"))
    start = datetime(2026, 12, 25, tzinfo=NOW.tzinfo)
    assert mom.windows == [(int(start.timestamp()), int(now.timestamp()) + 1)]
    assert "Still open from today or earlier: file the form." in said and "plumber" not in said
    said = _said(await collect(rt, "what's on for tomorrow"))
    assert "Due tomorrow: call the plumber." in said and "block an hour today" not in said


@pytest.mark.anyio
async def test_from_four_in_the_morning_it_is_the_new_day(tmp_path):
    now = datetime(2026, 12, 26, 0, 0, tzinfo=NOW.tzinfo) + timedelta(hours=4)
    rt, mom, _ = _rt(tmp_path, now)
    await collect(rt, "what did I get done today")
    assert mom.windows[0][0] == int(datetime(2026, 12, 26, tzinfo=NOW.tzinfo).timestamp())
