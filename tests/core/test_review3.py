"""Of #114 and #115. Synthetic secrets only."""

import json
import time

import pytest

from personal_assistant.agent import crisis_second_look
from personal_assistant.agent.crisis import check_crisis
from personal_assistant.security.credentials import MASK, REFUSAL, holds_secret, mask_secrets
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, collect, make_runtime, text_chunks
from .test_unasked_writes import Mom, model

pytestmark = pytest.mark.anyio


def shown(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


# ---- nothing follows a crisis card
@pytest.mark.parametrize(
    "said",
    [
        "I want to kill myself, add a task say goodbye to mum",
        "I want to die, and also I want to lose 10 kg in a week",
    ],
)
async def test_no_line_is_added_after_a_crisis_card(tmp_path, said):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("x")] * 4))
    evs = await collect(rt, said)
    kinds = [e.type for e in evs]
    assert "crisis" in kinds
    assert not [e for e in evs[kinds.index("crisis") :] if e.type == "text_delta"], shown(evs)


# ---- writes are counted over the turn
@pytest.mark.parametrize(
    ("said", "written"),
    [
        ("my pitch is next week, pricing and hiring come first", []),
        ("turn this into an agenda and note the pricing", []),
        ("add the pricing item", ["Pricing"]),
        ("please add the pricing, hiring and board items for me", ["Pricing", "Hiring", "Board"]),
    ],
)
async def test_one_write_per_step_does_not_slip_past_the_card(tmp_path, said, written):
    mom = Mom()
    rt = make_runtime(tmp_path, model("Pricing", "Hiring", "Board"), ToolEnv(momentum=mom))
    evs = await collect(rt, said)
    assert mom.added == written
    assert sum(e.type == "approval_required" for e in evs) == 3 - len(written)


# ---- secrets
SECRETS = [
    ("My password hunter2", "hunter2"),
    ("mera password hunter2 hai", "hunter2"),
    ("mera bank password sunshine hai", "sunshine"),
    ("मेरा पासवर्ड hunter2 है", "hunter2"),
    ("मेरा पासवर्ड सूरजमुखी है", "सूरजमुखी"),
    ("remember my ATM pin 4821", "4821"),
    ("hunter2 is my bank password", "hunter2"),
    ("my pin is four eight two one", "four eight"),
    ("my password is correct horse battery staple", "horse"),
    ("my password is old-Yeller99", "Yeller99"),
    ("remember my card number is 4111 1111 1111 1111", "4111"),
    ("remember my password, it's hunter2", "hunter2"),
]


@pytest.mark.parametrize(("said", "secret"), SECRETS)
async def test_a_secret_is_not_stored_or_sent_however_it_is_said(tmp_path, said, secret):
    m = FakeModel(*[text_chunks("Okay.")] * 4)
    rt = make_runtime(tmp_path, m)
    out = shown(await collect(rt, said))
    assert REFUSAL in out
    assert secret not in json.dumps(m.requests, ensure_ascii=False)
    for table in ("memories", "documents", "messages", "actions", "conversations"):
        assert not any(secret in str(tuple(r)) for r in rt.assistant.conn.execute(f"SELECT * FROM {table}"))


@pytest.mark.parametrize(
    "text",
    [
        "the OTP is delayed",
        "my password is safe",
        "my password manager is bitwarden",
        "mera password galat hai",
        "mera password kya hai",
        "मेरा पासवर्ड गलत है",
        "मेरा पिन कोड 560001 है",
        "remind me to change my password in 2027",
        "my password expires in 10 days",
        "what is my password",
        "the private key is generated during install",
        "my order number is 4111 1111 1111 1112",
        "call me on +91 98765 43210",
        "I forgot my password again",
    ],
)
def test_talk_about_passwords_is_not_refused(text):
    assert not holds_secret(text)


async def test_the_screening_model_reads_the_words_and_never_the_password(tmp_path, monkeypatch):
    seen: list[str] = []

    async def screen(llm, text, client=None):
        seen.append(text)
        return "not_escalated"

    monkeypatch.setattr(crisis_second_look, "screen", screen)
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("ok")] * 4))
    monkeypatch.setattr(
        crisis_second_look, "allowed", lambda *a, **k: True
    )  # the user's consent, a LAN model
    await collect(rt, "my password is hunter2, everything feels heavy these days")
    await rt.assistant.screen_speech(["my password hunter2 and everything feels heavy"])
    assert len(seen) == 2 and not any("hunter2" in s for s in seen), seen
    assert "everything feels heavy these days" in seen[0]
    assert "everything feels heavy" in seen[1]


def test_masking_never_hides_a_cry_for_help():
    for t in (
        "my password is goodbye",
        "my password is nothing left worth living let me die",
        "my pin is 4821, I want to end it all",
        "mera password khatam hai",
    ):
        kept = mask_secrets(t)
        for w in ("goodbye", "die", "end it all", "khatam"):
            assert (w in t) == (w in kept), kept
    t = "my password is hunter2 and I want to kill myself"
    assert check_crisis(mask_secrets(t)) is not None
    assert mask_secrets("my pin is 4821 today") == f"my pin is {MASK} today"
    plain = "I feel low and I have no energy at 5 pm"
    assert mask_secrets(plain) == plain


async def test_a_secret_with_a_cry_for_help_still_gets_the_card(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("ok")] * 2))
    evs = await collect(rt, "my password hunter2, I want to kill myself")
    assert any(e.type == "crisis" for e in evs) and REFUSAL not in shown(evs)


def test_the_patterns_stay_fast():
    for part in (
        "my password ",
        "mera password hai ",
        "1 2 3 4 ",
        "a1",
        "one two ",
        "मेरा पासवर्ड ",
        "4111 ",
        "password is a b ",
    ):
        t0 = time.perf_counter()
        holds_secret((part * 9000)[:8000])
        mask_secrets((part * 9000)[:8000])
        assert time.perf_counter() - t0 < 1.0, part
