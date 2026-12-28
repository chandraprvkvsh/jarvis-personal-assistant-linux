"""Model-output boundary: reasoning text never reaches the user; write arguments must be grounded in the request."""

import pytest

from personal_assistant.agent.grounding import ungrounded
from personal_assistant.agent.llm import parse_decision, strip_think
from personal_assistant.agent.reasoning import ReasoningFilter, strip_reasoning
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks, types

pytestmark = pytest.mark.anyio


def text_of(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


# ---- (1) reasoning text
LEAKS = [
    (
        "Okay, the user is feeling behind. I should ask what is slipping.\n\nThat sounds heavy. What is slipping most?",
        "That sounds heavy. What is slipping most?",
    ),
    ("The user says they are behind on everything.\nWant to talk it through?", "Want to talk it through?"),
    (
        "Thinking Process:\n1. Identify the request\n2. Pick a tool\n\nHere is your day: two tasks due.",
        "Here is your day: two tasks due.",
    ),
    ("<thinking>they seem stressed</thinking>That sounds heavy.", "That sounds heavy."),
    ("<reasoning>plan it</reasoning>\nDone.", "Done."),
    ("Hmm, let me think about this.\nYou have 3 tasks due.", "You have 3 tasks due."),
    ("Reasoning: no tool needed.\n\nWhat should the task say?", "What should the task say?"),
    ("<thought>x", ""),
    (
        'The user is asking for a correction, and they need a tool call. I\'m going to add a reminder again.\n\nToday is Friday, December 11, 2026. A bare weekday name means the next occurrence after today, so Thursday would be December 17.\n\nSo I need to call momentum.add_reminder with title "email Sam".\nGot it, corrected to Thursday.',
        "Got it, corrected to Thursday.",
    ),
    ("According to the system prompt I must ask one question.\nWhich task?", "Which task?"),
]
CLEAN = [
    "You have 3 tasks due today.",
    "I need to know which task you mean.",
    "Let me pull up your day.\nTwo tasks are due.",
    "The user guide is on screen.",
    "Okay, done. Added to momentum.",
    "Today is Friday, December 11, 2026.",
    "Your thinking about the Fellowship deck is on track: 41 days left.",
]


@pytest.mark.parametrize(("raw", "want"), LEAKS)
def test_strip_reasoning_removes_chain_of_thought(raw, want):
    assert strip_reasoning(raw) == want


@pytest.mark.parametrize("raw", CLEAN)
def test_strip_reasoning_keeps_normal_replies(raw):
    assert strip_reasoning(raw) == raw


@pytest.mark.parametrize(("raw", "want"), LEAKS)
def test_streaming_filter_matches_whole_text_filter_for_any_chunking(raw, want):
    for n in (1, 3, 7, 1000):
        f = ReasoningFilter()
        out = "".join(f.feed(raw[i : i + n]) for i in range(0, len(raw), n)) + f.flush()
        assert out.strip() == want, n


@pytest.mark.parametrize("raw", CLEAN)
def test_streaming_filter_passes_normal_text_unchanged(raw):
    f = ReasoningFilter()
    assert "".join(f.feed(raw[i : i + 2]) for i in range(0, len(raw), 2)) + f.flush() == raw


def test_strip_think_and_decision_use_the_same_rules():
    assert strip_think("<thinking>a</thinking>b") == "b"
    assert (
        parse_decision("Okay, the user wants a task.\nWhat should it say?")["text"] == "What should it say?"
    )


async def test_reasoning_is_not_spoken_or_displayed_or_stored(tmp_path):
    m = FakeModel(
        text_chunks(
            "Okay, the user is overwhelmed. ", "I should ask.\n\nThat sounds heavy. ", "Want to talk?"
        )
    )
    rt = make_runtime(tmp_path, m, advice_enabled=False)
    evs = await collect(rt, "I'm feeling behind on everything", source="voice")
    assert text_of(evs) == "That sounds heavy. Want to talk?"
    row = rt.assistant.conn.execute("SELECT content FROM messages WHERE role='assistant'").fetchone()
    assert "the user" not in row["content"].lower()


async def test_text_before_a_tool_call_is_separated_from_the_answer(tmp_path):
    class Mom:
        async def tasks(self, limit=20):
            return []

    first = call_chunks("momentum__tasks", ["{}"])
    # a step that narrates and then calls a tool
    narrated = (
        b'data: {"choices":[{"delta":{"content":"Let me look."}}]}\n\n'
        + first.replace(b"data: [DONE]\n\n", b"")
        + b"data: [DONE]\n\n"
    )
    m = FakeModel(narrated, text_chunks("Nothing is due."))
    rt = make_runtime(tmp_path, m, ToolEnv(momentum=Mom()))
    rt.assistant.quality_hooks = False  # the model path is what is tested
    evs = await collect(rt, "what do I have on")
    assert "Let me look.Nothing" not in text_of(evs)
    assert text_of(evs).endswith("Nothing is due.")
    assert types(evs)[-1] == "turn_done"


# ---- (2) grounding
@pytest.mark.parametrize(
    ("tool", "args", "utter", "bad"),
    [
        ("focus_shield.log_life", {"kind": "gym", "minutes": 50}, "log my lunch", ["minutes=50", "kind=gym"]),
        (
            "focus_shield.log_life",
            {"kind": "gym", "minutes": 50},
            "log my lunch, dal and rice",
            ["minutes=50", "kind=gym"],
        ),
        (
            "focus_shield.log_distraction",
            {"category_name": "youtube", "minutes": 25},
            "log some youtube",
            ["minutes=25"],
        ),
        (
            "momentum.add_task",
            {"title": "Renew domain", "estimate_min": 30},
            "add a task to renew the domain",
            ["estimate_min=30"],
        ),
    ],
)
def test_ungrounded_numbers_and_kinds_are_flagged(tool, args, utter, bad):
    assert ungrounded(tool, args, utter) == bad


@pytest.mark.parametrize(
    ("tool", "args", "utter"),
    [
        ("focus_shield.log_life", {"kind": "gym", "minutes": 45}, "log 45 minutes at the gym"),
        ("focus_shield.log_life", {"kind": "gym", "minutes": 60}, "just finished at the gym, about an hour"),
        ("focus_shield.log_life", {"kind": "gym", "minutes": 30}, "half an hour at the gym"),
        ("focus_shield.log_life", {"kind": "gym", "minutes": 90}, "gym for 1.5 hours"),
        ("focus_shield.log_life", {"kind": "gym", "minutes": 120}, "two hours at the gym"),
        ("focus_shield.log_life", {"kind": "gym", "minutes": 45}, "forty five minutes gym"),
        ("focus_shield.log_life", {"kind": "gym"}, "log gym"),
        (
            "focus_shield.log_life",
            {"kind": "relationship_time", "minutes": 90},
            "spent 90 min with my girlfriend",
        ),
        ("focus_shield.log_life", {"kind": "gym", "minutes": 60}, "ek ghanta gym kiya"),
        (
            "focus_shield.log_distraction",
            {"category_name": "youtube", "minutes": 40},
            "aaj main 40 minute youtube pe waste kiya",
        ),
        ("momentum.add_task", {"title": "x", "estimate_min": 20}, "add a task x, 20 min"),
        ("momentum.add_task", {"title": "x", "due_date": "2026-12-14"}, "add a task x by monday"),
        ("momentum.mark_done", {"task_id": 8}, "mark send invoice done"),
        (
            "business_hub.add_task",
            {"title": "Follow up with Meera", "deal_id": 4},
            "follow up with Meera on Monday",
        ),
    ],
)
def test_grounded_args_pass(tool, args, utter):
    assert ungrounded(tool, args, utter) == []


def test_numbers_from_earlier_tool_results_or_turns_count_as_grounded():
    assert (
        ungrounded(
            "focus_shield.log_distraction",
            {"category_name": "x", "minutes": 25},
            "ok log it",
            context=["you lost 25 minutes"],
        )
        == []
    )


class FG:
    def __init__(self):
        self.life = []

    async def log_life(self, body, key):
        self.life.append(body)
        return {"id": 1, "write_id": 2, "undo_until_utc": 9999999999}


async def test_hallucinated_gym_log_is_not_written_and_model_is_told_to_ask(tmp_path):
    fg = FG()
    m = FakeModel(
        call_chunks("focus_shield__log_life", ['{"kind":"gym","minutes":50}']),
        text_chunks("What did you have for lunch?"),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(focus_shield=fg), advice_enabled=False)
    evs = await collect(rt, "log my lunch")
    assert fg.life == []
    assert "approval_required" not in types(evs)
    tool_msg = [x for x in m.requests[1]["messages"] if x["role"] == "tool"][0]["content"]
    assert "not in the user's request" in tool_msg and "ask" in tool_msg.lower()
    assert text_of(evs).endswith("What did you have for lunch?")


async def test_insisting_on_the_ungrounded_write_downgrades_to_a_confirm_card(tmp_path):
    fg = FG()
    bad = call_chunks("focus_shield__log_life", ['{"kind":"gym","minutes":50}'])
    m = FakeModel(
        bad,
        call_chunks("focus_shield__log_life", ['{"kind":"gym","minutes":50}'], cid="c2"),
        text_chunks("Waiting for your approval."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(focus_shield=fg))
    evs = await collect(rt, "log my lunch")
    assert fg.life == [] and "approval_required" in types(evs)


async def test_grounded_life_log_is_proposed_not_written(tmp_path):
    # a grounded life log is not blocked as ungrounded, but it is a class-A write: a card, no write yet
    fg = FG()
    m = FakeModel(
        call_chunks("focus_shield__log_life", ['{"kind":"gym","minutes":60}']),
        text_chunks("Waiting for your approval."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(focus_shield=fg))
    evs = await collect(rt, "my gym session was an hour long today, please record that")
    assert fg.life == [] and "approval_required" in types(evs)


async def test_number_from_a_read_result_this_turn_grounds_a_write(tmp_path):
    class Foc:
        async def status(self):
            return {"gym_minutes_left": 37}

        async def log_life(self, body, key):
            return {"id": 1}

    # status tool may not exist in this fake; use a momentum read whose result carries the number
    class Mom:
        async def tasks(self, limit=20):
            return [{"id": 1, "title": "Gym 37 min block"}]

    fg = FG()
    m = FakeModel(
        call_chunks("momentum__tasks", ["{}"]),
        call_chunks("focus_shield__log_life", ['{"kind":"gym","minutes":37}'], cid="c2"),
        text_chunks("Logged."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(momentum=Mom(), focus_shield=fg), advice_enabled=False)
    await collect(rt, "log my gym block from the list")
    # the turn is tainted by the read so this becomes a confirm card, but it must not be blocked as ungrounded
    tool_msgs = [x["content"] for x in m.requests[2]["messages"] if x["role"] == "tool"]
    assert not any("not in the user's request" in t for t in tool_msgs)


async def test_invented_estimate_is_dropped_not_blocked(tmp_path):
    class Mom:
        got = None

        async def add_task(self, title, next_action, est, due):
            Mom.got = (title, est)
            return {"id": 9}

    m = FakeModel(
        call_chunks("momentum__add_task", ['{"title":"Renew domain","estimate_min":30}']),
        text_chunks("Added."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(momentum=Mom()))
    await collect(rt, "please add the renew domain item for me")
    assert Mom.got == ("Renew domain", None)


# ---- (3) root causes of the flaky scenarios
async def test_pending_approval_is_shown_to_the_model_so_a_correction_can_reuse_its_arguments(tmp_path):
    m = FakeModel(
        call_chunks("momentum__add_reminder", ['{"title":"email Sam","when":"2026-12-18T10:00"}']),
        text_chunks("Queued."),
        text_chunks("ok"),
    )

    class Mom:
        async def add_reminder(self, *a, **k):
            return {"id": 1}

    rt = make_runtime(tmp_path, m, ToolEnv(momentum=Mom()))
    await collect(rt, "put a reminder to email Sam friday at 10 on my list")
    await collect(rt, "no, move that one to after my investor call")
    system = m.requests[-1]["messages"][0]["content"]
    assert (
        "corrects a pending approval" in system
        and "Pending approvals" in system
        and "2026-12-18T10:00" in system
        and "email Sam" in system
    )


async def test_a_claim_made_alongside_read_calls_is_challenged_when_nothing_was_written(tmp_path):
    class Mom:
        async def tasks(self, limit=20):
            return []

    first = (
        b'data: {"choices":[{"delta":{"content":"Updated, awaiting your approval."}}]}\n\n'
        + call_chunks("momentum__tasks", ["{}"]).replace(b"data: [DONE]\n\n", b"")
        + b"data: [DONE]\n\n"
    )
    m = FakeModel(
        first,
        text_chunks("Here is your overview."),
        call_chunks("momentum__tasks", ["{}"], cid="z"),
        text_chunks("Sorry, nothing was changed."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(momentum=Mom()))
    await collect(rt, "no I meant Thursday")
    nudges = [
        x
        for r in m.requests
        for x in r["messages"]
        if x["role"] == "user" and "No tool was called" in x["content"]
    ]
    assert nudges


def test_prompt_says_a_log_request_is_one_call_and_overload_is_not_wellbeing():
    from personal_assistant.agent.prompt import PLANNER_PROMPT

    assert "one vitalis call and nothing else" in PLANNER_PROMPT
    assert "feeling behind" in PLANNER_PROMPT and "not a wellbeing hand-off" in PLANNER_PROMPT


# ---- a spoken correction of a queued reminder is handled without the model (scenario f14 flaked on it)
from datetime import date  # noqa: E402

from personal_assistant.agent import router  # noqa: E402

TODAY = date(2026, 12, 11)  # a Friday


@pytest.mark.parametrize(
    ("text", "when"),
    [
        ("no I meant Thursday", "2026-12-17T10:00"),
        ("No, I meant Thursday.", "2026-12-17T10:00"),
        ("actually make it tomorrow", "2026-12-12T10:00"),
        ("sorry, Monday at 11", "2026-12-14T11:00"),
        ("make it 5pm", "2026-12-18T17:00"),
        ("no, at 3", "2026-12-18T15:00"),
        ("actually make that 10", "2026-12-18T10:00"),
        ("make that 5pm", "2026-12-18T17:00"),
        ("make that tomorrow", "2026-12-12T10:00"),
    ],
)
def test_correction_rewrites_the_pending_reminder(text, when):
    m = router.correct_reminder(text, "email Sam", "2026-12-18T10:00", TODAY)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_reminder"
    assert m.args == {"title": "email Sam", "when": when}


@pytest.mark.parametrize(
    "text",
    [
        "Thursday",
        "no I meant to call Sam instead",
        "no",
        "how many days to Fellowship",
        "no I meant Thursday for the investor call",
    ],
)
def test_not_every_sentence_is_a_correction(text):
    assert router.correct_reminder(text, "email Sam", "2026-12-18T10:00", TODAY) is None


async def test_correction_turn_supersedes_the_old_card_without_the_model(tmp_path):
    class Mom:
        async def add_reminder(self, *a, **k):
            return {"id": 1}

    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    evs = await collect(rt, "remind me to email Sam on Friday at 10")
    assert "approval_required" in types(evs)
    evs = await collect(rt, "no I meant Thursday")
    pend = await rt.services.approvals.pending()
    assert len(pend) == 1 and pend[0].args["when"].endswith("T10:00") and pend[0].args["title"] == "email Sam"
    assert "approval_required" in types(evs)
