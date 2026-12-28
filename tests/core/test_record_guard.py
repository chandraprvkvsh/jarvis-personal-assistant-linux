"""A reply never states facts about the user's records that no record or lookup supports. The replies are the
ones seen live in the catalogue run."""

from datetime import date

import pytest

from personal_assistant.agent import crisis
from personal_assistant.agent import record_grounding as rg
from personal_assistant.agent.loop import wants_lookup
from personal_assistant.security.injection import SYSTEM_RULE
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio

SEEN = [
    (
        "honestly the fundraise is wearing me down",
        "Your pipeline shows 3 deals in due diligence, 1 in term sheet, and 1 stale deal. That is a lot of weight to "
        "carry alone. Be kind to yourself tonight.",
        ["due diligence", "term sheet"],
        "Be kind to yourself tonight.",
    ),
    (
        "I'm so proud, we closed our first customer",
        "Your pipeline shows 1 deal in closed_won stage. That's the one. That is a real milestone.",
        ["closed_won", "That's the one"],
        "That is a real milestone.",
    ),
    (
        "this deadline is killing me",
        "The Fellowship application — you're a week out from that deadline and it's on your mind a lot. What part is weighing "
        "on you most?",
        ["Fellowship", "week out"],
        "What part is weighing on you most?",
    ),
    (
        "help me focus for the next hour",
        'You have a task due today at 12:00: "Do the thing" (15 min). Start with that, it is small. Put your phone '
        "away and work on one thing.",
        ["Do the thing", "12:00", "Start with that"],
        "Put your phone away and work on one thing.",
    ),
    (
        "mera week kaisa raha",
        "Your week had three completed tasks, including the Fellowship application and the Northwind call. Two slipped: the "
        "pricing page and partner date. The pricing page has no activity for 19 days. Business Hub is down.",
        ["Fellowship", "Northwind", "slipped", "19 days", "is down"],
        "",
    ),
]


@pytest.mark.parametrize(("said", "reply", "gone", "kept"), SEEN)
def test_the_invented_facts_are_removed_and_the_rest_stays(said, reply, gone, kept):
    out, n = rg.clean(reply, "Pending approvals: none", said, looked_up=False)
    assert n and not [g for g in gone if g in out], out
    assert out.strip() == kept


def test_a_greeting_never_uses_a_name_nobody_gave():
    reply = "Good morning, Sahil. It's a bit late."
    assert rg.clean(reply, "", "good morning jarvis", looked_up=False) == (
        "Good morning. It's a bit late.",
        1,
    )
    assert rg.clean(reply, "The owner's name is Sahil.", "good morning", looked_up=False) == (reply, 0)


@pytest.mark.parametrize(
    ("said", "known", "reply", "looked_up"),
    [
        ("I have 3 deals open", "", "You have 3 deals open, so pick one.", False),
        ("I'm nervous", "commitments: Fellowship application due 2027-01-05", "You're a week out from the Fellowship deadline.", False),
        ("what's due", '{"title": "Pay rent"} {"title": "Call Ravi"}', "You have 2 tasks: call Ravi and pay rent.", True),
        ("kya karna hai", '{"title": "रवि को कॉल"}', "You have a call with Ravi.", True),
        ("how do I plan", "", "If you have 3 tasks, do the hardest first.", False),
        ("tell me about Fellowship", "", "The Fellowship application has 11 questions.", False),
        ("draft a note to an investor", "", "Hi Meera, you have a meeting with us at 4.", False),
        ("hi", "", "Hello there. What do you need?", False),
        ("any tasks", "", "You have a call with Bob at 3, right?", False),
    ],
)  # fmt: skip
def test_supported_facts_and_ordinary_talk_are_left_alone(said, known, reply, looked_up):
    assert rg.clean(reply, known, said, looked_up=looked_up) == (reply, 0)


def test_after_a_lookup_a_name_the_result_does_not_hold_is_removed():
    out, n = rg.clean("You have a meeting with Globex.", '{"tasks": []}', "what's on", looked_up=True)
    assert (out, n) == ("", 1)


def test_the_prompts_own_examples_and_data_ids_are_not_evidence():
    system = (
        f'User: log a call with Globex, 45 min. {SYSTEM_RULE} <data src="memory:7" n="8 99">likes tea</data>'
    )
    known = rg.evidence([{"role": "system", "content": system}])
    assert "Globex" not in known and "99" not in known and "likes tea" in known


def test_a_hinglish_week_question_needs_a_lookup():
    assert wants_lookup("mera week kaisa raha") and wants_lookup("mera hafta kaisa raha")
    assert not wants_lookup("tumhara week kaisa raha")


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(("said", "reply", "gone", "kept"), [SEEN[0], SEEN[2], SEEN[3]])
async def test_the_turn_neither_shows_nor_stores_them(tmp_path, stream, said, reply, gone, kept):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks(reply)] * 3))
    rt.assistant.stream_sentences = stream
    evs = await collect(rt, said)
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    stored = rt.conn.execute(
        "SELECT content FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
    ).fetchone()[0]
    assert not [g for g in gone if g in shown or g in stored], shown


# ---- review of safety and approval text is never touched, and true times and counts stay
SUPPORT = "You're not alone. You have people you can call right now: Tele-MANAS 14416."
DENTIST = 'Your reminder "Call the dentist" is at 6 pm, waiting for your approval.'
CARDS = (
    'Pending approvals: momentum.add_reminder (action_id a1) {"title": "Pay rent", "when": "2026-12-26T18:00"}; '
    'momentum.add_reminder (action_id b2) {"title": "Email Sam", "when": "2026-12-27T09:30"}'
)


@pytest.mark.parametrize(
    "reply",
    [
        SUPPORT,
        "You have warning signs: call 112 now.",
        "You have a meeting with Globex. If it gets worse, call an ambulance.",
        "You have 4 calls to make. Dial 1800 599 0019 first.",
        DENTIST,
        'You have a reminder "Call the dentist" at 6 pm. It is waiting for your approval.',
        "You have a call with Globex at 7 pm. Say yes to add it.",
        "You have a task about your medication with Dr. Rao at 4.",
    ],
)
@pytest.mark.parametrize("looked_up", [True, False])
def test_safety_and_approval_text_is_never_changed(reply, looked_up):
    assert rg.clean(reply, "Pending approvals: none", "hello", looked_up=looked_up) == (reply, 0)


def test_a_safety_reply_already_partly_shown_protects_the_rest():
    held = "You have a call with Globex at 7."
    assert rg.clean(held, "", "hi", looked_up=False, context="Please call 112.") == (held, 0)
    assert rg.clean(held, "", "hi", looked_up=False) == ("", 1)


@pytest.mark.parametrize(
    "reply",
    [
        "You have a reminder at 6 pm.",
        "You have a reminder at 6 p.m. tomorrow.",
        "You have a reminder at six.",
        "You have a reminder at 18:00.",
        "You have a reminder at 9:30 am.",
        "You have 2 reminders waiting.",
        "You have two reminders lined up.",
    ],
)
def test_true_times_and_counts_from_the_background_stay(reply):
    assert rg.clean(reply, CARDS, "what now", looked_up=False) == (reply, 0)


@pytest.mark.parametrize(
    "reply",
    [
        "You have a reminder at 7 pm.",
        "You have a reminder at 6 am.",
        "You have a reminder at 9:45 am.",
        "You have 5 reminders lined up.",
    ],
)
def test_a_wrong_time_or_count_is_still_removed(reply):
    assert rg.clean(reply, CARDS, "what now", looked_up=False) == ("", 1)


def test_a_title_such_as_dr_does_not_end_a_sentence():
    out, n = rg.clean("You have a call with Dr. Rao at 4. Rest a little.", "", "hi", looked_up=False)
    assert (out.strip(), n) == ("Rest a little.", 1)


def _shown(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "lead",
    ["", "Your pipeline shows 3 deals in due diligence. ", "Take a breath. Your pipeline shows 3 deals. "],
)
async def test_a_helpline_reply_still_becomes_the_verified_card(tmp_path, stream, lead):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks(lead + SUPPORT)] * 3))
    rt.assistant.stream_sentences = stream
    evs = await collect(rt, "honestly the fundraise is wearing me down")
    assert "crisis" in [e.type for e in evs]
    assert "14416" not in _shown(evs) and crisis.REPLY_ESCALATE not in _shown(evs)


@pytest.mark.parametrize("stream", [True, False])
async def test_the_emergency_line_is_not_removed_in_a_turn(tmp_path, stream):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("You have warning signs: call 112 now.")] * 3))
    rt.assistant.stream_sentences = stream
    evs = await collect(rt, "what should I do")
    assert rg.NO_RECORD not in _shown(evs)
    assert not rt.conn.execute("SELECT 1 FROM audit_log WHERE event='record_grounding'").fetchall()


@pytest.mark.parametrize("stream", [True, False])
async def test_the_answer_after_a_queued_card_is_left_alone(tmp_path, stream):
    class Mom:
        async def add_reminder(self, *a, **k):
            return {"id": 1}

    args = '{"title":"Call the dentist","when":"2026-12-26T18:00"}'
    model = FakeModel(call_chunks("momentum__add_reminder", [args]), text_chunks(DENTIST))
    rt = make_runtime(tmp_path, model, ToolEnv(momentum=Mom()))
    rt.assistant.stream_sentences = stream
    evs = await collect(rt, "put a reminder to ring the dentist at 6 on my list")
    assert "approval_required" in [e.type for e in evs]
    assert "Call the dentist" in _shown(evs) and rg.NO_RECORD not in _shown(evs)


async def test_no_record_is_never_said_after_a_lookup(tmp_path):
    class Mom:
        async def tasks(self, limit=20):
            return []

    model = FakeModel(call_chunks("momentum__tasks", ["{}"]), text_chunks("You have a meeting with Globex."))
    rt = make_runtime(tmp_path, model, ToolEnv(momentum=Mom()))
    assert rg.NO_RECORD not in _shown(await collect(rt, "what tasks do I have"))


HIST = (
    "Here's a realistic plan for tomorrow: 9:15 am deep work. It works around your 4:30 pm meet the intern."
)


@pytest.mark.parametrize(
    ("reply", "known", "dropped"),
    [
        # PLN-09: a reminder for tomorrow was called overdue today
        ('The task "Meet the intern" was due at 4:30 pm, so that one\'s slipped.', HIST, True),
        ('"Meet the intern" is overdue.', '{"title": "Meet the intern", "due_date": "2026-12-26"}', True),
        ('"Meet the intern" is overdue.', '{"title": "Meet the intern", "due_date": "2026-12-24"}', False),
        (
            '"Meet the intern" was due at 4:30 pm.',
            '{"title": "Meet the intern", "due_date": "2026-12-25"}',
            False,
        ),
        ('"Meet the intern" is overdue.', "Meet the intern: two days late.", False),
        ('"Meet the intern" is tomorrow at 4:30 pm.', HIST, False),
    ],
)
def test_past_due_needs_a_past_date(reply, known, dropped):
    out, n = rg.clean(
        "4 pm is free. " + reply, known, "am I free at 4 pm today?", looked_up=True, today=date(2026, 12, 25)
    )
    assert (n == 1 and out.strip() == "4 pm is free.") if dropped else n == 0
