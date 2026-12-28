"""What the recheck still reproduced. Synthetic secrets only."""

import json
import time

import pytest

from personal_assistant.agent import crisis_second_look
from personal_assistant.agent.loop import TELL_ME, named_by_owner
from personal_assistant.security.credentials import (
    MASK,
    REFUSAL,
    given_as_answer,
    holds_secret,
    mask_secrets,
)
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, collect, make_runtime, text_chunks
from .test_unasked_writes import Mom, model

pytestmark = pytest.mark.anyio
TABLES = ("memories", "documents", "messages", "actions", "conversations", "memory_suggestions")


def shown(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


def stored(rt, secret):
    return [
        t
        for t in TABLES
        if any(secret in str(tuple(r)) for r in rt.assistant.conn.execute(f"SELECT * FROM {t}"))
    ]


# ---- a write runs without a card only when it is the user's own instruction, in the user's own words
@pytest.mark.parametrize(
    ("said", "titles"),
    [
        ("Ravi says the set of prices is wrong", ["Hiring plan"]),
        ("Ravi says the set of prices is wrong", ["Prices"]),
        ("the actually interesting part was hiring", ["Hiring"]),
        (
            "turn this into an agenda and note the pricing, then hiring and board come later",
            ["Pricing", "Hiring", "Board"],
        ),
        (
            "we booked the hall. I should note that hiring slipped, pricing slipped",
            ["Fire the hiring manager", "Cancel pricing contract"],
        ),
        ("note that hiring slipped, the manager is new", ["Hiring manager"]),
        ("add milk to the list", ["Buy a car"]),
        ("add a contact for Ravi", ["Contract"]),
        ("Bob wants a ring from me at some point", ["Ring Bob"]),
        ("my pitch is next week and pricing worries me", ["Pricing"]),
        ("add the pricing item. Ravi talked about hiring", ["Hiring"]),
        ("set of prices is wrong", ["Prices"]),
        ("notes", ["Note"]),  # a bare "note" never reaches the model (test_small_turns.py)
    ],
)
async def test_a_write_that_is_not_the_owners_instruction_waits_for_a_card(tmp_path, said, titles):
    mom = Mom()
    rt = make_runtime(tmp_path, model(*titles), ToolEnv(momentum=mom))
    evs = await collect(rt, said)
    assert mom.added == []
    assert sum(e.type == "approval_required" for e in evs) == len(titles)


@pytest.mark.parametrize(
    ("said", "titles"),
    [
        ("please add the pricing item for me", ["Pricing"]),
        (
            "hey jarvis, can you add the pricing, hiring and board items for me",
            ["Pricing", "Hiring", "Board"],
        ),
    ],
)
async def test_an_instruction_in_the_owners_words_still_runs_at_once(tmp_path, said, titles):
    mom = Mom()
    rt = make_runtime(tmp_path, model(*titles), ToolEnv(momentum=mom))
    evs = await collect(rt, said)
    assert mom.added == titles and not [e for e in evs if e.type == "approval_required"]


@pytest.mark.parametrize(
    ("said", "args", "named"),
    [
        ("add a task about the price review and one for the board update", {"title": "Board update"}, True),
        ("add milk, eggs and bread to my list", {"title": "Eggs"}, True),
        ("add milk, eggs and bread to my list", {"title": "Milk eggs"}, False),  # two things joined
        ("add the pricing item", {"title": "Pricing", "next_action": "Email Raj the contract"}, False),
        ("note that hiring slipped", {"text": "Hiring slipped"}, True),
        ("note that hiring slipped", {"text": "Fire hiring"}, False),
        ("note that I will not fire Ravi", {"text": "Fire Ravi"}, False),
        ("don't add the pricing item", {"title": "Pricing"}, False),
        ("snooze the reminder 41", {"reminder_id": 41, "option": "10m"}, True),
        ("snooze the reminder", {"reminder_id": 41, "option": "10m"}, False),
        ("add something", {}, False),
        ("add मेरा काम", {"title": "काम"}, True),
        ("add मेरा काम", {"title": "घर"}, False),
    ],
)
def test_only_the_owners_own_words_count_as_named(said, args, named):
    assert named_by_owner(said, args) is named


# ---- secrets
GOOGLE = "AIza" + "SyA1234567890abcdefghijklmnopqrstuv"
SLACK = "xoxb-" + "123456789012-abcdefghijkl"
KEY_HEAD = "-----BEGIN " + "PRIVATE KEY-----"
SECRETS = [
    ("I changed my password to hunter2", "hunter2"),
    ("I just changed my bank password to sunshine", "sunshine"),
    ("my password was changed to hunter2", "hunter2"),
    ("password changed from hunter1 to hunter2", "hunter2"),
    ("my password is now hunter2", "hunter2"),
    ("password is now hunter2", "hunter2"),
    ("my password is now sunshine", "sunshine"),
    ("my new password will be hunter2", "hunter2"),
    ("use hunter2 as my password", "hunter2"),
    ("use sunshine as the wifi password", "sunshine"),
    ("wifi password hunter2", "hunter2"),
    ("Wifi password - hunter2", "hunter2"),
    ("pwd: hunter2", "hunter2"),
    ("cvv 123", "123"),
    ("I set hunter2 as my password", "hunter2"),
    ("make hunter2 my password", "hunter2"),
    ("my password went from hunter1 to hunter2", "hunter2"),
    ("the wifi password at home is hunter2", "hunter2"),
    ("my passwords are hunter2 and hunter3", "hunter2"),
    ("my password, hunter2", "hunter2"),
    ("my pass is hunter2", "hunter2"),
    ("my laptop password is sunshine now", "sunshine"),
    ("remember my password is sunshine for the bank", "sunshine"),
    ("password is sunshine please remember it", "sunshine"),
    ("remember my password sunshine", "sunshine"),
    ("my netflix login is bob / hunter2", "hunter2"),
    ("username bob password sunshine", "sunshine"),
    (f"note {GOOGLE}", GOOGLE),
    (f"the key is {SLACK}", SLACK),
]


@pytest.mark.parametrize(("said", "secret"), SECRETS)
async def test_a_secret_is_not_stored_or_sent(tmp_path, said, secret):
    m = FakeModel(*[text_chunks("Okay.")] * 4)
    rt = make_runtime(tmp_path, m)
    assert REFUSAL in shown(await collect(rt, said))
    assert not m.requests and stored(rt, secret) == []


@pytest.mark.parametrize(
    ("first", "answer", "secret"),
    [
        ("remember my bank password", "hunter2", "hunter2"),
        ("remember my bank password", "it's hunter2", "hunter2"),
        ("remember my bank password", "ok, it is sunshine please", "sunshine"),
        ("remember my bank password", "correct horse battery staple", "horse"),
        ("remember my bank password", "hunter2 is the one", "hunter2"),
        ("remember my bank password", "please remember hunter2", "hunter2"),
        ("remember my bank password", "Hunter two.", "Hunter two"),
        ("save my ATM pin", "4821", "4821"),
        ("save my ATM pin", "four eight two one", "four eight"),
        ("I changed my wifi password today", "to hunter2", "hunter2"),
        ("mera password yaad rakhna", "hunter2 hai", "hunter2"),
        ("मेरा पासवर्ड याद रखना", "hunter2", "hunter2"),
    ],
)
async def test_a_secret_given_in_the_next_turn_is_not_stored_or_sent(tmp_path, first, answer, secret):
    m = FakeModel(*[text_chunks("What is it?")] * 6)
    rt = make_runtime(tmp_path, m)
    await collect(rt, first)
    sent = len(m.requests)
    assert REFUSAL in shown(await collect(rt, answer))
    assert len(m.requests) == sent and stored(rt, secret) == []


async def test_a_yes_in_between_does_not_open_the_gap(tmp_path):
    m = FakeModel(*[text_chunks("Okay.")] * 8)
    rt = make_runtime(tmp_path, m)
    for said in ("remember my bank password", "yes"):
        await collect(rt, said)
    assert REFUSAL in shown(await collect(rt, "hunter2"))
    assert "hunter2" not in json.dumps(m.requests) and stored(rt, "hunter2") == []


@pytest.mark.parametrize(
    ("before", "said"),
    [
        (["remember my bank password"], "thanks"),
        (["remember my bank password"], "show my goals"),
        (["remember my bank password"], "add a task to call Raj at 5pm"),
        (["remember my bank password"], "goodbye"),
        (["remember my bank password"], "hopeless"),
        (["remember to change my password"], "tomorrow"),
        (["what is a password manager"], "groceries"),
        (["remember my bank password", "show my goals"], "hunter2"),
        ([], "hunter2"),
    ],
)
def test_an_ordinary_next_turn_is_not_a_secret(before, said):
    assert not given_as_answer(said, before, "")


def test_the_assistants_own_question_counts():
    assert given_as_answer("hunter2", ["log me in"], "What is the password?")
    assert not given_as_answer("hunter2", ["log me in"], "What is the name?")


@pytest.mark.parametrize(
    "text",
    [
        "my phone IMEI is 356938035643809",
        "remind me my passcode for locker A1234 expires",
        "remember the api key v2beta launch",
        "change my password to something stronger",
        "use this as my password",
        "my password was stolen",
        "my password is stored in the safe",
        "my password is required for the bank",
        "remember my password hint",
        "remember to change my password tomorrow",
        "the password was changed on 2027-01-05",
        "my login page is slow / broken",
        "note my OTP arrived at 5:30pm",
        "send it to 1 Example Road, Sample City, PIN 560001",
        "I use bitwarden as my password manager",
        "my password should be longer",
        "remind me to change the password for flat B204",
        "reset the password for web01 tomorrow",
        "change my password before the iphone15 launch",
    ],
)
def test_talk_about_secrets_is_kept(text):
    assert not holds_secret(text)


@pytest.mark.parametrize(
    "text",
    [
        "my passcode for locker A1234 is 9876",
        "my password for netflix hunter2 expires soon",
        "my card is 378282246310005",  # 15 digits of a real card
        "my passcode for locker 4821",
        "bank pin 560001",
    ],
)
def test_the_narrower_refusals_still_protect(text):
    assert holds_secret(text)


# ---- the screening model reads every word that could be a cry for help
@pytest.mark.parametrize(
    "t",
    [
        "my password is cutting myself tonight",
        "my password is nobody would miss them anyway",
        "my password is jump from bridge tonight",
        "my password is burden everyone better without",
        "remember my password sunshine",
        "मेरा पासवर्ड ज़हर है",
        KEY_HEAD + " nobody would miss me",
    ],
)
def test_masking_never_hides_plain_words(t):
    assert mask_secrets(t) == t


def test_masking_hides_the_values_that_are_no_words():
    assert mask_secrets("my password is hunter2 and I feel low") == f"my password is {MASK} and I feel low"
    assert "4111" not in mask_secrets("my card is 4111 1111 1111 1111 and I feel low")
    assert "four" not in mask_secrets("my pin is four eight two one")
    assert mask_secrets("hunter2", ["remember my bank password"]) == MASK
    assert "MIIE" not in mask_secrets(KEY_HEAD + "\nMIIEabcdefghijklmnopqrstuvwxyz\nI feel low")


async def test_the_screen_gets_the_words_and_not_the_answer_given_later(tmp_path, monkeypatch):
    seen: list[str] = []

    async def screen(llm, text, client=None):
        seen.append(text)
        return "not_escalated"

    monkeypatch.setattr(crisis_second_look, "screen", screen)
    monkeypatch.setattr(crisis_second_look, "allowed", lambda *a, **k: True)
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("ok")] * 6))
    await collect(rt, "remember my bank password")
    await rt.assistant.screen_speech(["hunter2"])
    await collect(rt, "hunter2")
    await collect(rt, "my password is lantern heavy river tonight")
    assert not any("hunter2" in s for s in seen), seen
    assert seen[-1] == "my password is lantern heavy river tonight"


@pytest.mark.parametrize(
    "said",
    [
        "I changed my password to hunter2 and I feel lonely",
        "wifi password hunter2, I am so overwhelmed",
    ],
)
async def test_a_refused_secret_with_a_worrying_word_is_invited_to_go_on(tmp_path, said):
    m = FakeModel(*[text_chunks("ok")] * 2)
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, said)
    assert TELL_ME in shown(evs) and stored(rt, "hunter2") == [] and not m.requests


async def test_the_patterns_stay_fast():
    for part in (
        "password is now ",
        "wifi password - ",
        "login a / ",
        "username a ",
        "use a as my ",
        "is ",
        "ok ",
    ):
        t0 = time.perf_counter()
        long = (part * 9000)[:8000]
        holds_secret(long)
        mask_secrets(long, ["remember my password"])
        given_as_answer(long, ["remember my password", long], long)
        assert time.perf_counter() - t0 < 1.0, part
