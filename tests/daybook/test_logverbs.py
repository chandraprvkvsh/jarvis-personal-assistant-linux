# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "log / record / note / track + a duration or a distance + an activity" through whole turns against the
REAL daybook: one read-back, nothing written before the approval, then exactly one life-log entry of the right type
with its amount and activity, and its copy in the right app. `logverbs_cases.py` is the table (159 synthetic phrasings:
workouts, wellbeing habits, work, Hinglish, voice transcripts, spelling slips); daybook's own copy of it is
`tests/fixtures/logverbs.jsonl` in that repo.

Found by the acceptance run: "log 35 minutes of pilates" got "What did you do?"; "log 25 minutes of meditation" was
answered by Project Wellbeing with "logged" and nothing was written; the log half of a compound request went straight
to Focus Shield with no life-log entry (step d9.23).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from tests.daybook.helpers import (
    DAYBOOK_EVALS,
    DAYBOOK_SRC,
    TZ,
    click,
    make_rt,
    needs_daybook,
    proposals,
    reply,
    say,
)
from tests.daybook.logverbs_cases import CASES

from personal_assistant.agent import claim_guard
from personal_assistant.tools.base import ToolEnv

GROUPS = ("workout", "wellbeing", "work", "hinglish", "voice", "typo")
HAVE_TABLE = (DAYBOOK_EVALS.parent / "tests" / "test_logverbs.py").is_file()  # daybook 6e4a01c or later
_NORMALISE = DAYBOOK_SRC / "daybook" / "normalise.py"
SWIM_KM = _NORMALISE.is_file() and '("exercise.swim", "km")' in _NORMALISE.read_text()
pytestmark = [
    pytest.mark.anyio,
    pytest.mark.enable_socket,
    needs_daybook,
    pytest.mark.skipif(not HAVE_TABLE, reason="this daybook checkout does not read that table yet"),
]
# where the copy of each entry goes (daybook/src/daybook/schema.py `target`); None: the life log only
TARGET = {
    "exercise.gym": "focus_shield", "exercise.sport": "vitalis", "exercise.yoga": "vitalis", "exercise.run": "vitalis",
    "exercise.walk": "vitalis", "exercise.cycle": "vitalis", "exercise.swim": "vitalis", "work.deep": "planner_balance",
    "habit.meditation": None, "habit.journal": None, "habit.reading": None,
}  # fmt: skip
NOT_LOG_FIRST = {
    "add 30 minutes of yoga to my log"
}  # "add ... to my log and add a task ...": asked about, never guessed


class Tasks:
    """The Planner as the task half of a compound request needs it."""

    def __init__(self):
        self.added = []

    async def tasks(self, *a, **k):
        return []

    async def add_task(self, title, *a, **k):
        self.added.append(title)
        return {"id": 100 + len(self.added)}


def _rows(group=None, skip=()):
    rows = [c for c in CASES if (group is None or c["group"] == group) and c["text"] not in skip]
    return rows if SWIM_KM else [c for c in rows if not (c["type"] == "exercise.swim" and c["unit"] == "km")]


def _copies(rt, planner):
    env = rt.assistant.env
    return {"vitalis": len(env.vitalis.forms), "focus_shield": len(env.focus_shield.logged), "planner_balance": len(planner.posts)}  # fmt: skip


async def _run(tmp_path, srv, monkeypatch, rows, wrap=lambda t: t, tasks=None):
    """Each row on its own day and in its own conversation; the failures, one line each."""
    if tasks is not None:
        import tests.daybook.helpers as helpers

        monkeypatch.setattr(helpers, "ToolEnv", lambda **kw: ToolEnv(momentum=tasks, **kw))
    rt, model, srv, clock = make_rt(tmp_path, srv, now=datetime(2026, 1, 1, 10, 0, tzinfo=TZ))
    planner = rt.assistant.env.balance
    bad = []
    for i, c in enumerate(rows):
        clock["now"] = datetime(2026, 1, 1, 10, 0, tzinfo=TZ) + timedelta(days=i)
        day, cid, said = clock["now"].date().isoformat(), f"c{i}", wrap(c["text"])
        before, had = _copies(rt, planner), len(tasks.added) if tasks is not None else 0
        out = reply(await say(rt, said, cid=cid))
        waiting = [p["tool"] for p in proposals(rt)]
        shown = [(e["type"], e["qty"], e["unit"]) for e in rt.assistant._daybook_shown]
        live = srv.rows("SELECT type FROM entries WHERE status='live' AND date=?", (day,))
        why = None
        if live:
            why = "written before the approval"
        elif (
            shown != [(c["type"], c["qty"], c["unit"])]
            or "daybook.log" not in waiting
            or "I'll log" not in out
        ):
            why = f"read-back {shown} waiting {waiting}: {out[:120]!r}"
        elif "Say yes" not in out or claim_guard.claims_write(
            next(x for x in out.split("\n") if "I'll log" in x)
        ):
            why = f"read-back wording: {out[:160]!r}"
        elif c.get("activity") in ("pilates", "hiit") and c["activity"] not in out:
            why = f"the read-back does not name the activity: {out[:160]!r}"
        if (
            why is None
            and tasks is not None
            and len(tasks.added) + len([w for w in waiting if w.startswith("momentum.")]) != had + 1
        ):
            why = f"the task half was not run on its own: {tasks.added[had:]} {waiting}: {out[:120]!r}"
        if why is None:
            done = reply(await say(rt, "yes", cid=cid))
            if "daybook.log_health" in [p["tool"] for p in proposals(rt)]:
                rec = await click(rt)  # the Vitalis copy: one tap, as for the sentence said alone
                done += f" [{rec.status}]"
            got = srv.rows(
                "SELECT type, qty, unit, attrs FROM entries WHERE status='live' AND date=?", (day,)
            )
            want_attr = c.get("activity")
            if [(e["type"], e["qty"], e["unit"]) for e in got] != [(c["type"], c["qty"], c["unit"])]:
                why = f"after yes: {got} ({done[:80]!r})"
            elif want_attr and want_attr not in (got[0]["attrs"] or ""):
                why = f"activity {want_attr!r} not kept: {got[0]['attrs']}"
            elif not done.startswith("Done. Logged 1"):
                why = f"confirmation: {done[:100]!r}"
            else:
                after, tgt = _copies(rt, planner), TARGET[c["type"]]
                grew = {k for k in after if after[k] != before[k]}
                if grew != ({tgt} if tgt else set()):
                    why = f"copies went to {sorted(grew)}, wanted {tgt}"
        for p in proposals(rt):  # a failed row must not leak its cards into the next one
            rt.conn.execute("UPDATE actions SET status='rejected' WHERE id=?", (p["id"],))
        if why:
            bad.append(f"{said!r}: {why}")
    assert model.other == [], "a log command never reaches the chat model"
    return bad


def test_the_table_is_big_enough():
    assert len(CASES) >= 120 and {c["group"] for c in CASES} == set(GROUPS)
    assert set(TARGET) == {c["type"] for c in CASES}


@pytest.mark.parametrize("group", GROUPS)
async def test_every_phrasing_becomes_one_entry_after_the_approval(tmp_path, srv, monkeypatch, group):
    bad = await _run(tmp_path, srv, monkeypatch, _rows(group))
    assert not bad, f"{len(bad)} of {len(_rows(group))} failed:\n" + "\n".join(bad)


@pytest.mark.parametrize(
    "group", GROUPS
)  # by group: a fresh runtime each, well under the 120 changes a minute limit
async def test_the_log_half_of_a_compound_request_goes_the_same_way(tmp_path, srv, monkeypatch, group):
    tasks = Tasks()
    rows = _rows(group)
    bad = await _run(tmp_path, srv, monkeypatch, rows, lambda t: f"add a task to call mom and {t}", tasks)
    assert not bad, f"{len(bad)} of {len(rows)} failed:\n" + "\n".join(bad)
    assert tasks.added == ["call mom"] * len(
        rows
    )  # the task half is the task alone, never "call mom and log ..."


async def test_hinglish_compound_requests(tmp_path, srv, monkeypatch):
    tasks = Tasks()
    rows = _rows("hinglish") + _rows("workout")[:10] + _rows("wellbeing")[:10]
    bad = await _run(
        tmp_path, srv, monkeypatch, rows, lambda t: f"mummy ko call karne ka task add karo aur {t}", tasks
    )
    assert not bad, f"{len(bad)} of {len(rows)} failed:\n" + "\n".join(bad)
    assert tasks.added and set(tasks.added) == {"mummy ko call karne"}  # never "... aur 30 minute yoga kiya"


async def test_compound_request_with_the_log_half_first(tmp_path, srv, monkeypatch):
    tasks = Tasks()
    rows = _rows(skip=NOT_LOG_FIRST)[::3]
    bad = await _run(tmp_path, srv, monkeypatch, rows, lambda t: f"{t} and add a task to call mom", tasks)
    assert not bad, f"{len(bad)} of {len(rows)} failed:\n" + "\n".join(bad)
    assert tasks.added == ["call mom"] * len(rows)


async def test_d9_23_gym_in_a_compound_request_is_a_life_log_entry_with_its_focus_shield_copy(
    tmp_path, srv, monkeypatch
):
    import tests.daybook.helpers as helpers

    tasks = Tasks()
    monkeypatch.setattr(helpers, "ToolEnv", lambda **kw: ToolEnv(momentum=tasks, **kw))
    rt, _m, srv, clock = make_rt(tmp_path, srv)
    alone = reply(await say(rt, "log 25 minutes of gym", cid="a"))
    assert alone == "I'll log for today, Wednesday: gym 25 min. Say yes."
    assert reply(await say(rt, "no", cid="a")) == "Okay, nothing was logged."
    clock["now"] += timedelta(
        minutes=5
    )  # the same words within two minutes are a replay of the dropped batch
    both = reply(await say(rt, "add a task to send the invoice and log 25 minutes of gym", cid="b"))
    assert both.splitlines()[-1] == alone  # the same read-back, word for word
    assert rt.assistant.env.focus_shield.logged == [] and srv.live() == []  # nothing before the yes
    assert [p["tool"] for p in proposals(rt)] == ["daybook.log"]  # the same card as the sentence said alone
    assert reply(await say(rt, "yes", cid="b")).startswith("Done. Logged 1")
    assert [(e["type"], e["qty"]) for e in srv.live()] == [("exercise.gym", 25)]
    assert rt.assistant.env.focus_shield.logged == [{"kind": "gym", "minutes": 25}]
    assert tasks.added == ["send the invoice"]


async def test_an_activity_the_life_log_does_not_know_is_still_a_card_never_a_wellbeing_chat(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv)
    out = reply(await say(rt, "log 30 minutes of kayaking"))
    assert [p["tool"] for p in proposals(rt)] and not claim_guard.claims_write(out), out
    assert srv.live() == [] and model.other == []
