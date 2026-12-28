""" "turn this into an agenda, pricing, hiring and the board update" made
the model add three tasks, run at once with no approval card. A write the user did not ask for waits for a yes."""

import pytest

from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio


class Mom:
    def __init__(self):
        self.added: list[str] = []

    async def add_task(self, title, next_action, est, due):
        self.added.append(title)
        return {"id": len(self.added)}


def model(*titles):
    return FakeModel(
        *[
            call_chunks("momentum__add_task", [f'{{"title":"{t}"}}'], cid=f"c{i}")
            for i, t in enumerate(titles)
        ],
        text_chunks("I created the tasks."),
    )


async def test_tasks_nobody_asked_for_are_not_written_without_a_card(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, model("Agenda", "Pricing", "Hiring"), ToolEnv(momentum=mom))
    evs = await collect(rt, "turn this into an agenda, pricing, hiring and the board update")
    assert mom.added == []
    assert [e for e in evs if e.type == "approval_required"]


async def test_a_task_that_was_asked_for_is_still_added_at_once(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, model("Pricing"), ToolEnv(momentum=mom))
    await collect(rt, "please add the pricing item for me")
    assert mom.added == ["Pricing"]


async def test_several_tasks_in_one_step_that_nobody_asked_for_wait_for_a_card(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, model("Agenda"), ToolEnv(momentum=mom))
    await collect(rt, "help me get ready, pricing and hiring are on my mind")
    assert mom.added == []


async def test_the_owners_own_errand_waits_for_a_card(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, model("Ring Bob"), ToolEnv(momentum=mom))
    evs = await collect(rt, "Bob wants a ring from me at some point")  # a statement is no instruction
    assert mom.added == [] and [e for e in evs if e.type == "approval_required"]
