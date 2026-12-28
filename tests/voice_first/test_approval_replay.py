"""Item 6: spoken-approval hardening. Reproduces the VOICE-ASSESSMENT replay finding (the tail of the read-back,
"confirm X Y", fed back after the window opened, approved the action), then checks the fixes: the read-back never
contains the answer as one run of words, a replay of any read-back tail never approves, each challenge gets a fresh
code (never one used recently), and an old challenge's answer never approves a new one. Health stays physical."""

from __future__ import annotations

import random
import re

import pytest
from tests.core.va_helpers import WORDS, Harness  # canonical `tests.` name (mypy explicit_package_bases)

from personal_assistant.agent.voice_approval import _words

pytestmark = pytest.mark.anyio


def _answer(h: Harness) -> list[str]:
    return ["confirm", *h.code.split()]


async def test_readback_never_contains_the_answer_as_one_run(tmp_path):
    h = Harness(tmp_path)
    _, offer = await h.challenge()
    spoken = _words(str(offer.say))
    ans = _answer(h)
    runs = [spoken[i : i + len(ans)] for i in range(len(spoken) - len(ans) + 1)]
    assert ans not in runs
    assert all(w in spoken for w in h.code.split())  # the code is still read out


@pytest.mark.parametrize("n_tail", [2, 3, 4, 5, 6])
async def test_replay_of_any_readback_tail_never_approves(tmp_path, n_tail):
    """The assessment's worst case: the last words of the read-back reach the mic after the window opened, and the
    text echo window (10 s from queue time) has already lapsed because the read-back itself took ~10 s."""
    h = Harness(tmp_path)
    rec, offer = await h.challenge()
    h.clock.advance(10.5)  # the echo memory window has expired by the time the tail is transcribed
    tail = " ".join(_words(str(offer.say))[-n_tail:])
    r = await h.say(tail)
    assert r is None or r.result != "approved"
    assert h.mom.done == [] and h.status(rec) == "proposed"


class SameCode(random.Random):
    """A worst-case RNG that would hand out the same code every time."""

    def choice(self, seq):  # type: ignore[override]
        return seq[0] if seq[0] in seq else seq[1]


async def test_replay_of_an_old_challenge_answer_never_approves_a_new_one(tmp_path):
    h = Harness(tmp_path, rng=SameCode())
    rec1, _ = await h.challenge()
    old = h.code
    assert (await h.say(f"confirm {old}")).result == "approved"
    rec2 = h.propose(args={"task_id": 8})
    _, offer2 = await h.challenge(rec2)
    assert offer2.voice
    assert h.code != old  # fresh code: never one of the recent ones, whatever the RNG does
    r = await h.say(f"confirm {old}")  # a recording of the first answer, played back now
    assert r is not None and r.result != "approved"
    assert h.mom.done == [7] and h.status(rec2) == "proposed"


async def test_answer_still_works_and_code_stays_out_of_storage(tmp_path):
    h = Harness(tmp_path)
    rec, offer = await h.challenge()
    code = h.code
    h.clock.advance(10.5)
    r = await h.say(f"Confirm, {code}.")
    assert r.result == "approved" and h.mom.done == [7]
    dump = " ".join(
        str(tuple(row))
        for t in ("audit_log", "approval_challenges", "actions", "messages")
        for row in h.rt.conn.execute(f"SELECT * FROM {t}")  # noqa: S608
    )
    assert code not in dump


async def test_code_words_are_swallowed_never_sent_to_the_model(tmp_path):
    for i, make in enumerate((lambda c: c, lambda c: f"what does {c.split()[0]} mean", lambda c: "confirm")):
        h = Harness(tmp_path / str(i))
        await h.challenge()
        assert await h.say(make(h.code)) is not None  # None would mean: pass the words on to the model


async def test_code_is_drawn_from_the_os_csprng_by_default(tmp_path):
    h = Harness(tmp_path)
    import secrets

    assert isinstance(h.mgr._rng, secrets.SystemRandom)
    assert re.fullmatch(r"[a-z]+ [a-z]+", " ".join(WORDS[:2]))


async def test_health_is_never_offered_a_voice_challenge(tmp_path):
    h = Harness(tmp_path)
    rec = h.propose("vitalis.log_entry", {"sha256": "x" * 64}, preview="(health entry)")
    _, offer = await h.challenge(rec)
    assert not offer.voice
