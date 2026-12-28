"""Words lost, filed wrongly or denied (TSK-07, MUL-11, NOT-09, MOOD-05, MEM-07/08)."""

import pytest

from personal_assistant.agent import claim_guard
from personal_assistant.agent.daybook import route

from .helpers import FakeModel, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio


def shown(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


async def test_a_call_written_as_text_is_not_shown_as_the_answer(tmp_path):
    raw = 'momentum__add_task(title="Review the pitch deck", priority=3).'
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks(raw)] * 4))
    out = shown(await collect(rt, "add review the pitch deck as high priority"))
    assert "add_task(" not in out, out


async def test_a_task_dropped_from_a_compound_ask_is_said(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("12 times 12 times 2 is 288.")] * 4))
    # "12 times 12 and add a task ..." is now done (test_two_parts.py); this one still goes to the model
    out = shown(await collect(rt, "tell me 12 times 12 times 2 and add a task call dad"))
    assert 'I did not add the task "call dad"' in out, out


def test_no_line_when_jarvis_asked_about_it():
    assert claim_guard.dropped_task("hi and add a task call dad", "Should I add it for today?") is None
    assert claim_guard.dropped_task("add a task call dad", "Done.") is None


@pytest.mark.parametrize(
    "text",
    [
        "save a note that the server bill was 4200 rupees",
        "I had a fight with my partner",
        "kal mummy se jhagda hua 2 ghante",
    ],
)
def test_not_a_life_log(text):
    assert route.classify(text) is None


def test_time_with_a_partner_is_still_a_log():
    assert route.classify("spent 2 hours with my partner") == "log"


@pytest.mark.parametrize("asked", ["what am I allergic to", "suggest a snack"])
async def test_a_private_allergy_note_is_not_denied(tmp_path, asked):
    rt = make_runtime(
        tmp_path, FakeModel(*[text_chunks("I don't have any allergy information. Try some nuts.")] * 4)
    )
    await collect(rt, "remember that I am allergic to peanuts")
    out = shown(await collect(rt, asked))
    # answered by code from the user's own note (own_facts.py), so the denial and the nuts never appear
    assert "I don't have any" not in out and "nuts" not in out.replace("peanuts", ""), out
    assert ("peanuts" in out) == (asked == "what am I allergic to"), out


async def test_no_allergy_line_without_such_a_note(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks("Try some fruit.")] * 4))
    assert claim_guard.ALLERGY_NOTE not in shown(await collect(rt, "suggest a snack"))
