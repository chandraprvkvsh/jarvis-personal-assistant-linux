import asyncio
from datetime import date

import pytest

from personal_assistant.agent import fuzzy, router
from personal_assistant.contracts.tools import ToolResult
from personal_assistant.tools.base import ToolEnv

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio
T = date(2026, 12, 10)


@pytest.mark.parametrize(
    ("text", "tool", "args"),
    [
        ("what's due", "ops.snapshot", {}),
        ("how many days until the Fellowship deadline", "ops.snapshot", {}),
        ("days until 2027-01-20", "ops.days_until", {"target": "2027-01-20"}),
        ("how many days left until my launch goal?", "ops.days_until", {"target": "launch goal"}),
        ("what changed", "ops.what_changed", {}),
        ("what's new?", "ops.what_changed", {}),
        ("next reminder", "momentum.reminders", {}),
        ("when is my next reminder?", "momentum.reminders", {}),
        ("show pipeline", "business_hub.summary", {}),
        ("pipeline status", "business_hub.summary", {}),
        ("remember that I prefer mornings", "memory.remember", {"text": "I prefer mornings", "kind": "fact"}),
        (
            "note to self: check the SAFE cap",
            "memory.remember",
            {"text": "check the SAFE cap", "kind": "fact"},
        ),
        ("note: call back the lawyer", "notes.quick_note", {"text": "call back the lawyer"}),
        ("quick note buy a sim", "notes.quick_note", {"text": "buy a sim"}),
        (
            "add task: send deck by friday",
            "momentum.add_task",
            {"title": "send deck", "due_date": "2026-12-11"},
        ),
        (
            "please add a task to email Sam by 2026-12-15",
            "momentum.add_task",
            {"title": "email Sam", "due_date": "2026-12-15"},
        ),
        ("todo: file taxes", "momentum.add_task", {"title": "file taxes"}),
        ("add buy milk to my todo list", "momentum.add_task", {"title": "buy milk"}),
        (
            "remind me to call Priya tomorrow",
            "momentum.add_task",
            {"title": "call Priya", "due_date": "2026-12-11"},
        ),
        (
            "remind me to call the accountant tomorrow at 4",
            "momentum.add_reminder",
            {"title": "call the accountant", "when": "2026-12-11T16:00"},
        ),
        (
            "add a follow-up task to email Sam by 2026-12-15",
            "business_hub.add_task",
            {"title": "email Sam", "kind": "follow_up", "due_date": "2026-12-15"},
        ),
        ("gym 45 min", "focus_shield.log_life", {"kind": "gym", "minutes": 45}),
        ("log gym for 1 hour", "focus_shield.log_life", {"kind": "gym", "minutes": 60}),
        ("went to the gym for 1.5 hours", "focus_shield.log_life", {"kind": "gym", "minutes": 90}),
        (
            "spent 90 minutes with my girlfriend",
            "focus_shield.log_life",
            {"kind": "relationship_time", "minutes": 90},
        ),
        ("girlfriend time 2h", "focus_shield.log_life", {"kind": "relationship_time", "minutes": 120}),
        (
            "I wasted 40 minutes on twitter",
            "focus_shield.log_distraction",
            {"category_name": "twitter", "minutes": 40},
        ),
        ("log 30 min youtube", "focus_shield.log_distraction", {"category_name": "youtube", "minutes": 30}),
        (
            "lost half an hour on reddit",
            "focus_shield.log_distraction",
            {"category_name": "reddit", "minutes": 30},
        ),
        ("mark the invoice task done", "momentum.mark_done", {}),
        ("I finished the investor update", "momentum.mark_done", {}),
        ("complete the invoice task", "momentum.mark_done", {}),
        ("snooze my next reminder for an hour", "momentum.snooze_reminder", {"option": "1h"}),
        ("snooze", "momentum.snooze_reminder", {"option": "10m"}),
        ("snooze it until tomorrow", "momentum.snooze_reminder", {"option": "tomorrow"}),
        ("snooze tonight", "momentum.snooze_reminder", {"option": "evening"}),
    ],
)
def test_routes(text, tool, args):
    m = router.route(text, T)
    assert isinstance(m, router.Match), text
    assert m.tool == tool
    for k, v in args.items():
        assert m.args[k] == v, (text, m.args)


@pytest.mark.parametrize(
    "text",
    [
        "mark it done",
        "mark that done",
        "move it to Friday",
        "log it",
        "add a task",
        "remind me",
        "what's the weather in Pune",
        "tell me a joke",
        "how are you",
        "gym",
        "snoozed",
        "remember",
        "explain days until christmas in detail please and why it matters to everyone",
    ],
)
def test_not_routed_or_asks(text):
    m = router.route(text, T)
    assert m is None or isinstance(m, router.Reply) or m.tool == "ops.days_until"


def test_snooze_without_duration_asks():
    assert isinstance(router.route("snooze for a bit", T), router.Reply)


def test_durations():
    d = router.parse_duration
    assert (
        d("45 min"),
        d("1h"),
        d("1.5 hours"),
        d("an hour"),
        d("half an hour"),
        d("1 hour 30 minutes"),
        d("soon"),
    ) == (45, 60, 90, 60, 30, 90, None)


def test_fuzzy_unique_and_ambiguous():
    ts = ["Send invoice to Acme", "Send deck to Sam", "Review Q3 investor update"]
    assert fuzzy.pick("acme invoice", ts, lambda x: x)[0] == "Send invoice to Acme"
    assert fuzzy.pick("send", ts, lambda x: x)[0] is None
    assert fuzzy.pick("gym", ts, lambda x: x)[0] is None


class Mom:
    def __init__(self):
        self.snoozed = []

    async def tasks(self, limit=20):
        return [
            {"id": 11, "title": "Send invoice to Acme", "due_date": None},
            {"id": 12, "title": "Send deck to Sam", "due_date": None},
            {"id": 13, "title": "Review Q3 investor update", "due_date": None},
        ]

    async def reminders(self):
        return [
            {"id": 31, "title": "Standup", "due_utc": 1796900000, "status": "pending"},
            {"id": 32, "title": "Call Priya", "due_utc": 1796903600, "status": "pending"},
        ]

    async def snooze(self, instance_id, option):
        self.snoozed.append((instance_id, option))
        return {"id": instance_id}


async def test_mark_done_resolves_and_needs_approval(tmp_path):
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Mom()))
    evs = await collect(rt, "mark the acme invoice task done")
    ar = [e for e in evs if e.type == "approval_required"]
    assert ar and ar[0].action.tool == "momentum.mark_done" and ar[0].action.args["task_id"] == 11
    assert ar[0].action.tier == "confirm"


async def test_mark_done_ambiguous_asks(tmp_path):
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Mom()))
    evs = await collect(rt, "mark send task done")
    text = "".join(e.text for e in evs if e.type == "text_delta")
    assert "Which one" in text and "invoice" in text and not [e for e in evs if e.type == "approval_required"]


async def test_mark_done_no_match(tmp_path):
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Mom()))
    text = "".join(e.text for e in await collect(rt, "mark the gym task done") if e.type == "text_delta")
    assert "no active task" in text or "Which one" in text


async def test_snooze_next_runs_low_tier(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=mom))
    evs = await collect(rt, "snooze my next reminder for an hour")
    assert mom.snoozed == [(31, "1h")]
    assert not [e for e in evs if e.type == "approval_required"]


async def test_snooze_by_title(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=mom))
    await collect(rt, "snooze the priya reminder tomorrow")
    assert mom.snoozed == [(32, "tomorrow")]


async def test_adapter_down_gives_plain_reply(tmp_path):
    class Down:
        async def tasks(self, limit=20):
            raise ConnectionError("down")

    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Down()))
    text = "".join(e.text for e in await collect(rt, "mark the invoice done") if e.type == "text_delta")
    assert "could not read your tasks" in text


async def test_quick_note_saved_searchable_and_undoable(tmp_path):
    rt = make_runtime(tmp_path, None)
    evs = await collect(rt, "note: the lawyer wants the SAFE cap table by Monday")
    assert any(e.type == "tool_result" and e.ok for e in evs)
    hits = await rt.env.notes.search("lawyer SAFE", limit=3)
    assert hits and "SAFE" in hits[0]["text"]
    rec = rt.store.recent(5)[0]
    assert rec.tool == "notes.quick_note"
    await rt.store.undo(rec.id)
    assert await rt.env.notes.search("lawyer SAFE", limit=3) == []


async def test_days_until_iso_and_countdown(tmp_path):
    rt = make_runtime(tmp_path, None)
    text = "".join(e.text for e in await collect(rt, "days until 2999-01-01") if e.type == "text_delta")
    assert "days left" in text
    s = rt.settings.get_sync()
    from personal_assistant.contracts.settings import Countdown

    s.countdowns = [Countdown(label="Fellowship Winter deadline", date="2999-02-01")]
    await rt.settings.put(s)
    text = "".join(
        e.text for e in await collect(rt, "days until the winter deadline") if e.type == "text_delta"
    )
    assert "Fellowship Winter deadline" in text


async def test_what_changed_tracks_baseline(tmp_path):
    from personal_assistant.adapters.ops import OpsServiceImpl

    class M(Mom):
        def __init__(self):
            super().__init__()
            self.rows = [{"title": "A", "due_date": None, "next_action": None}]

        async def tasks(self, limit=8):
            return self.rows

        async def time_blocks_today(self):
            return []

        async def proposals(self):
            return []

        async def goals(self):
            return []

    mom = M()
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=mom))
    rt.env.ops = OpsServiceImpl(rt.env, rt.conn, rt.settings, cache_ttl_s=0)
    first = "".join(e.text for e in await collect(rt, "what changed") if e.type == "text_delta")
    assert "track changes" in first
    assert (
        "can't say what changed yet" in first and "Right now:" in first and "A" in first
    )  # where things stand
    mom.rows = [
        {"title": "A", "due_date": None, "next_action": None},
        {"title": "B new", "due_date": None, "next_action": None},
    ]
    second = "".join(e.text for e in await collect(rt, "what changed") if e.type == "text_delta")
    assert "B new" in second


async def test_error_answers_have_no_instant_label_and_are_short(tmp_path):
    from personal_assistant.adapters.base import SourceUnavailable

    class Down:
        async def add_task(self, *a, **k):
            raise SourceUnavailable("the app is not reachable")

        async def tasks(self, limit=20):
            raise SourceUnavailable("the app is not reachable")

    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Down()))
    text = "".join(
        e.text for e in await collect(rt, "add a task to call the accountant") if e.type == "text_delta"
    )
    assert text and not text.startswith("(instant)") and len(text) < 80, text


TODAY = date(2026, 12, 10)  # a Thursday


@pytest.mark.parametrize(
    "text,title,due,when",
    [
        ("call the accountant tomorrow", "call the accountant", "2026-12-11", None),
        ("send the invoice on Friday", "send the invoice", "2026-12-11", None),
        ("review the deck next Monday", "review the deck", "2026-12-14", None),
        ("call Bob by 5 pm", "call Bob", "2026-12-10", "by 5 pm"),
        ("call Bob tomorrow by 5pm", "call Bob", "2026-12-11", "by 5pm"),
        ("email Sam in two days", "email Sam", "2026-12-12", None),
        ("ping Priya in 2 weeks", "ping Priya", "2026-12-24", None),
        ("kal ke liye report likhna", "report likhna", "2026-12-11", None),
        ("report likhna kal tak", "report likhna", "2026-12-11", None),
        ("pay rent on 2027-01-05", "pay rent", "2027-01-05", None),
        ("buy milk", "buy milk", None, None),
    ],
)
def test_split_when(text, title, due, when):
    assert router.split_when(text, TODAY) == (title, due, when)


def test_add_task_by_voice_strips_the_date_and_sets_due_date():
    m = router.route("add a task to call the accountant tomorrow", TODAY)
    assert m.tool == "momentum.add_task" and m.args == {
        "title": "call the accountant",
        "due_date": "2026-12-11",
    }
    m = router.route("remind me to send the deck by 5 pm", TODAY)
    assert m.tool == "momentum.add_reminder"
    assert m.args == {"title": "send the deck", "when": "2026-12-10T17:00"}


@pytest.mark.parametrize(
    "phrase,clock",
    [
        ("at 4", "16:00"),
        ("at 10", "10:00"),
        ("by 5 pm", "17:00"),
        ("at 9:30 am", "09:30"),
        ("at 12", "12:00"),
        ("by evening", "18:00"),
        ("at 25", None),
        ("at 13 pm", None),
    ],
)
def test_parse_clock(phrase, clock):
    assert router.parse_clock(phrase) == clock


@pytest.mark.parametrize(
    "said,want",
    [
        (
            "um so like, can you, uh, add a task, to book the flights by Wednesday",
            ("momentum.add_task", {"title": "book the flights", "due_date": "2026-12-16"}),
        ),
        (
            "uh remind me to call Sam tomorrow at 10",
            ("momentum.add_reminder", {"title": "call Sam", "when": "2026-12-11T10:00"}),
        ),
    ],
)
def test_spoken_fillers_do_not_block_the_fast_path(said, want):
    m = router.route(said, TODAY)
    assert (m.tool, m.args) == want


def test_just_finished_something_that_is_not_a_task_goes_to_the_planner():
    from types import SimpleNamespace

    class Mom:
        async def tasks(self, limit=50):
            return [{"id": 1, "title": "Book dentist"}, {"id": 2, "title": "Send invoice to Acme"}]

    env = SimpleNamespace(momentum=Mom())
    m = router.route("just finished at the gym, about an hour", TODAY)
    assert m.tool == "momentum.mark_done" and m.extra.get("soft")
    assert asyncio.run(router.resolve(m, env)) is None
    explicit = router.route("mark the gym done", TODAY)
    assert isinstance(asyncio.run(router.resolve(explicit, env)), router.Reply)
    ok = router.route("I finished the invoice", TODAY)
    assert asyncio.run(router.resolve(ok, env)).args == {"task_id": 2}


def test_user_timezone_decides_tomorrow_at_the_utc_ist_boundary(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    monkeypatch.setenv("PA_TIMEZONE", "Asia/Kolkata")
    late_utc = datetime(2026, 12, 10, 19, 0, tzinfo=ZoneInfo("UTC"))  # already 00:30 on the 11th in IST
    ist_today = late_utc.astimezone(router.user_tz()).date()
    assert router.route("add task: ring Bob tomorrow", ist_today).args["due_date"] == "2026-12-12"


@pytest.mark.parametrize(
    "heard,query",
    [
        ("Marks and deck done.", "and deck"),
        ("Mart invoice done", "invoice"),
        ("Market the deck done", "the deck"),
    ],
)
def test_stt_variants_of_mark_still_reach_mark_done(heard, query):
    m = router.route(heard, TODAY)
    assert isinstance(m, router.Match) and m.tool == "momentum.mark_done" and m.extra["heard_as"]


def test_market_done_asks_which_task_and_normal_sentences_are_left_alone():
    assert isinstance(router.route("Market done", TODAY), router.Reply)
    for text in ("the market is done", "marketing plan done", "I read the market done"):
        assert router.route(text, TODAY) is None


def test_repaired_verb_asks_did_you_mean_through_the_approval(tmp_path):
    m = router.route("Marks and deck done", TODAY)
    out = router.render(m, ToolResult(ok=True, summary="Mark 'Send deck' done"), True)
    assert out.startswith("Did you mean this?")


def test_crisis_card_text_that_is_spoken_has_the_helpline_number():
    from personal_assistant.agent.crisis import CARD

    assert "14416" in CARD.body and any("Tele-MANAS" in ln for ln in CARD.lines)


def test_remind_at_a_time_that_has_passed_today_asks_which_day(monkeypatch):
    from datetime import datetime

    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 10, 18, 0, tzinfo=tz)

    monkeypatch.setattr(router, "datetime", Fixed)
    r = router.route("remind me to call Sam at 10", None)
    assert isinstance(r, router.Reply) and "passed" in r.text


def test_prompt_has_a_calendar_and_limits():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from personal_assistant.agent.prompt import system_prompt

    p = system_prompt(datetime(2026, 12, 10, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata")))
    assert "Wed 2026-12-16" in p and "tomorrow = 2026-12-11" in p
    assert "cannot delete tasks" in p and "momentum.add_reminder" in p
