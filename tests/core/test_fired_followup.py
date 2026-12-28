# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""What people say back to a reminder Jarvis just announced, without the words "snooze" or "done".

Five of six personas answered a spoken reminder in their own words and nothing happened: "not now, tell me again in ten
minutes" got the routing question, "give me 10 more minutes" a claim that was then withdrawn, "remind me after 10
minutes" got "When should I remind you?", "10 minute baad phir se yaad dilana" set a NEW reminder called "phir se";
"ok the geyser is off now", "bottles are done", "I have taken it", "done, started it" and "ho gaya, gas band kar di"
left the reminder open (one was offered as a health log).

Only when a reminder fired in the last half hour (or Jarvis just announced it): the same snooze and done tools, the same
tiers. With no such reminder every sentence goes where it went before.
"""

from __future__ import annotations

import time

import pytest

from personal_assistant.agent import router

pytestmark = pytest.mark.anyio


class Env:
    def __init__(self, rows, announced=None):
        class Mom:
            async def reminders(self_inner):
                return [dict(r) for r in rows]

        self.momentum = Mom()
        if announced is not None:
            self.announced_reminders = lambda: list(announced)


def fired(title, ago=60, rid=3):
    return [{"id": None, "reminder_id": rid, "title": title, "due_utc": int(time.time() - ago),
             "status": "not_delivered"}]  # fmt: skip


SNOOZE = [
    ("not now, tell me again in ten minutes", "10m"),
    ("give me 10 more minutes", "10m"),
    ("remind me after 10 minutes", "10m"),
    ("remind me again in 10 minutes", "10m"),
    ("10 minute baad phir se yaad dilana", "10m"),
    ("das minute baad dobara yaad dila dena", "10m"),
    ("later, ping me in an hour", "1h"),
    ("Remind me again after ten minutes please.", "10m"),
    ("another 10 minutes", "10m"),
]


@pytest.mark.parametrize(("text", "opt"), SNOOZE)
async def test_asking_again_later_snoozes_the_reminder_that_just_fired(text, opt):
    res = await router.fired_done(text, Env(fired("switch off the geyser")))
    assert isinstance(res, router.Match), text
    assert res.tool == "momentum.snooze_reminder" and res.args == {"option": opt, "reminder_id": 3}
    assert res.extra["title"] == "switch off the geyser"


DONE = [
    ("ok the geyser is off now", "switch off the geyser"),
    ("done, started it", "start the mock test"),
    ("bottles are done", "sterilise the bottles"),
    ("I have taken it", "take the after-lunch tablet"),
    ("ho gaya, gas band kar di", "gas band karne"),
    ("I've done it", "call the distributor"),
    ("yes I took it", "take my blood pressure tablet"),
    ("kar diya", "gas band karne"),
    ("the tablet is taken", "take the after-lunch tablet"),
]


@pytest.mark.parametrize(("text", "title"), DONE)
async def test_saying_it_is_done_in_other_words_acknowledges_the_reminder_that_just_fired(text, title):
    res = await router.fired_done(text, Env(fired(title)))
    assert isinstance(res, router.Match), text
    assert res.tool == "momentum.ack_reminder" and res.args == {"reminder_id": 3}
    assert res.extra["title"] == title


@pytest.mark.parametrize("text", [t for t, _ in SNOOZE] + [t for t, _ in DONE])
async def test_with_no_reminder_just_fired_nothing_changes(text):
    assert await router.fired_done(text, Env([])) is None
    old = fired("switch off the geyser", ago=3 * 3600)  # fired hours ago: not "just now"
    assert await router.fired_done(text, Env(old)) is None
    later = [{"id": 5, "reminder_id": 5, "title": "switch off the geyser", "due_utc": int(time.time() + 3600),
              "status": "pending"}]  # fmt: skip
    assert await router.fired_done(text, Env(later)) is None


async def test_a_reminder_jarvis_just_announced_counts_even_when_the_wall_clock_is_behind():
    now = time.time()
    rows = [{"id": 12, "reminder_id": 3, "title": "sterilise the bottles", "due_utc": int(now + 400),
             "status": "pending"}]  # fmt: skip
    said = [{"instance_id": 12, "reminder_id": 3, "due_utc": int(now + 400)}]
    res = await router.fired_done("give me 10 more minutes", Env(rows, said))
    assert isinstance(res, router.Match) and res.args == {"option": "10m", "instance_id": 12}
    res = await router.fired_done("bottles are done", Env(rows, said))
    assert isinstance(res, router.Match) and res.tool == "momentum.ack_reminder"


@pytest.mark.parametrize(
    "text",
    [
        "remind me in 10 minutes to call the bank",  # a new reminder with its own subject
        "remind me after lunch to call mom",
        "done with the invoice task",  # a task, not the reminder
        "I finished the pitch deck",
        "is the geyser off?",  # a question
        "turn off the geyser reminder",  # a command
        "the meeting is done, what's next?",
        "I have taken a loan of 10 lakh, what should I do",
        "give me 10 more ideas for the launch",
        "tell me again what the plan is",
        "the lights are off in the office",  # a statement about something else
        "I am done for today",
        "ho gaya kaam, ab kya karun?",
        "give me 5 minutes of deep work music",
    ],
)
async def test_other_sentences_are_left_alone_even_right_after_a_reminder(text):
    assert await router.fired_done(text, Env(fired("switch off the geyser"))) is None, text


async def test_the_old_form_still_works_and_still_needs_the_title_to_match():
    res = await router.fired_done("done, I drank the water", Env(fired("take a water break")))
    assert isinstance(res, router.Match) and res.tool == "momentum.ack_reminder"
    assert await router.fired_done("done, I drank the water", Env(fired("call the bank"))) is None


@pytest.mark.parametrize(
    "text",
    [
        "the tablet strip is finished, order more",  # run out, and a new request: not "I took it"
        "the tablets are finished",
        "the tablet is not taken",
        "tablet not taken yet",
        "I haven't taken the tablet",
        "tablet nahi li",
        "the tablet is taken care of by my daughter, ask her",
        "I took the tablet twice by mistake",  # must reach the health path, not be closed as done
    ],
)
async def test_a_medicine_reminder_is_not_closed_by_a_sentence_that_does_not_say_it_was_taken(text):
    assert await router.fired_done(text, Env(fired("take the after-lunch tablet"))) is None, text


@pytest.mark.parametrize(
    "text", ["I took the tablet", "tablet taken", "took the tablet just now", "tablet le li"]
)
async def test_a_medicine_reminder_is_still_closed_by_saying_it_was_taken(text):
    res = await router.fired_done(text, Env(fired("take the after-lunch tablet")))
    assert isinstance(res, router.Match) and res.tool == "momentum.ack_reminder", text
