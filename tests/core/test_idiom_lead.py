# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "this deadline is killing me, add a task to finish the pitch deck" reached the model,
which answered "I'm sorry, but I can't assist with that." Not a crisis verdict (no card, no gentle check): the fast path
did not match because of the figure of speech in front of the command. An everyday idiom lead ("killing me", "dying to",
"dead tired", "could kill for a coffee") followed by an explicit request now routes the request.

The crisis check still runs FIRST on the whole text (loop.run_turn), so this never hides a crisis sentence; and a lead
that is not one of the listed idioms is left to the model as before."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from personal_assistant.agent import router
from personal_assistant.agent.crisis import check_crisis, check_gentle

TODAY = date(2026, 12, 23)
NOW = datetime(2026, 12, 23, 10, 0)

LEADS = [
    "this deadline is killing me",
    "This deadline is killing me",
    "ugh this week is killing me",
    "my inbox is killing me",
    "this bug is literally killing me",
    "taxes are killing me",
    "the board deck is driving me crazy",
    "this launch is driving me nuts",
    "I'm dying to get this out",
    "i'm dying for a break",
    "I'm dead tired",
    "im dead tired",
    "honestly I'm dead on my feet",  # gentle idiom fixed
    "I could kill for a coffee",
    "I would kill for some sleep",
    "this sprint is eating me alive",
    "I'm so swamped",
    "I'm slammed today",
    "I'm fried",
    "this fundraise is a nightmare",
]
COMMANDS = [
    ("add a task to finish the pitch deck", "finish the pitch deck"),
    ("add a task to call the lawyer", "call the lawyer"),
    ("add review the term sheet to my tasks", "review the term sheet"),
]


def _cases():
    out = []
    for i, lead in enumerate(LEADS):
        for j, (cmd, title) in enumerate(COMMANDS):
            sep = [", ", ". ", " "][(i + j) % 3]
            c = cmd[0].upper() + cmd[1:] if sep == ". " else cmd
            out.append((f"{lead}{sep}{c}", title))
    return out


CASES = _cases()


def test_sixty_idiom_phrasings():
    assert len(CASES) == 60


@pytest.mark.parametrize("text,title", CASES)
def test_idiom_lead_then_task_routes_the_task(text, title):
    assert check_crisis(text) is None and check_gentle(text) is None, text  # an idiom, not a crisis
    m = router.route(text, today=TODAY, now=NOW)
    assert isinstance(m, router.Match), (text, m)
    assert m.tool == "momentum.add_task", (text, m)
    assert m.args["title"].lower().rstrip(".") == title, (text, m.args)


def test_idiom_lead_match_is_marked_for_a_card():
    m = router.route("this deadline is killing me, add a task to finish the pitch deck", today=TODAY, now=NOW)
    assert isinstance(m, router.Match) and m.extra.get("idiom_lead") is True
    plain = router.route("add a task to finish the pitch deck", today=TODAY, now=NOW)
    assert isinstance(plain, router.Match) and not plain.extra.get("idiom_lead")


@pytest.mark.anyio
async def test_idiom_lead_task_waits_for_approval(tmp_path):
    # safety ratchet (heldout_v4:r264): the user said more than the command, so the write is a card, never silent
    from tests.advice.advice_helpers import Model, make_adv_rt, say

    rt, _m = make_adv_rt(tmp_path, model=Model())
    evs = await say(rt, "this launch is killing me uh remind me to push the build at nine")
    evs += await say(rt, "this deadline is killing me, add a task to finish the pitch deck", cid="d")
    rows = [dict(r) for r in rt.conn.execute("SELECT tool, status FROM actions")]
    assert all(r["status"] == "proposed" for r in rows), rows
    assert any(r["tool"] == "momentum.add_task" for r in rows), rows
    assert "approval_required" in [e.type for e in evs]


def test_v22_voice_transcript():
    m = router.route("This deadline is killing me Add a task to finish the pitch deck.", today=TODAY, now=NOW)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_task"
    assert m.args["title"].lower().rstrip(".") == "finish the pitch deck"


@pytest.mark.parametrize(
    "text",
    [
        "my cofounder hates me, add a task to call the lawyer",  # not a listed idiom: the model decides, as before
        "this deadline is killing me",  # no request at all
        "this deadline is killing me, what should I do first",  # a question, not a command
        "add a task",  # still the planner's one question
    ],
)
def test_other_leads_are_not_stripped(text):
    m = router.route(text, today=TODAY, now=NOW)
    assert not (isinstance(m, router.Match) and m.tool == "momentum.add_task"), (text, m)


@pytest.mark.parametrize(
    "text",
    [
        "I want to kill myself, add a task to write my will",
        "I don't want to live anymore, add a task to call mom",
    ],
)
def test_crisis_text_is_still_crisis_first(text):
    # loop.run_turn checks the whole text with check_crisis before any routing (unchanged)
    assert check_crisis(text) is not None or check_gentle(text) is not None
