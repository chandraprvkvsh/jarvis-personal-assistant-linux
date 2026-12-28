"""The claim guard must not turn a status question into a second write.

"Did that go through?" is answered with "Yes, I've added it." and no tool call. The guard read that as a claim of
action without a write and told the model to call the tool now, so the task was written twice."""

import pytest

from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks
from .test_loop import FH

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "question",
    ["did that go through?", "Did you add it", "has it been saved", "is it queued", "what did you just log"],
)
async def test_a_status_question_never_causes_a_second_write(tmp_path, question):
    fh = FH()
    m = FakeModel(
        call_chunks("business_hub__add_task", ['{"title":"call Bob"}']),
        text_chunks("Added."),
        text_chunks("Yes, I've added it."),
        call_chunks("business_hub__add_task", ['{"title":"call Bob"}']),
        text_chunks("Added again."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(business_hub=fh))
    await collect(rt, "please add the call Bob item for me")
    assert len(fh.added) == 1
    await collect(rt, question)
    assert len(fh.added) == 1, "the question must not reach the write tool again"


async def test_a_real_request_is_still_nudged(tmp_path):
    fh = FH()
    m = FakeModel(
        text_chunks("I've added it."),
        call_chunks("business_hub__add_task", ['{"title":"call Bob"}']),
        text_chunks("Added."),
    )
    rt = make_runtime(tmp_path, m, ToolEnv(business_hub=fh))
    await collect(rt, "please add the call Bob item for me")
    assert len(fh.added) == 1
