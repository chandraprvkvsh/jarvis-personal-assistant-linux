# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "correction: the run was 40 minutes, not 32" was answered "I will leave it as it is".
It corrects the one run it is about, after one physical tap, and changes Vitalis's row instead of adding a second."""

from __future__ import annotations

import pytest
from tests.daybook.helpers import Vit, click, make_rt, needs_daybook, reply, say

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.agent.daybook import route

FIX = "correction: the run was 40 minutes, not 32"


class VitFix(Vit):
    def __init__(self, broken=False):
        super().__init__()
        self.broken, self.changed = broken, []

    async def set_activity_minutes(self, row_id, minutes):
        if self.broken:
            raise SourceUnavailable("not reachable")
        self.changed.append((row_id, minutes))


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (FIX, ("exercise.run", 40, 32)),
        ("the walk was 25 minutes, not 20", ("exercise.walk", 25, 20)),
        ("Actually, my gym session took 50 mins.", ("exercise.gym", 50, None)),
    ],
)
def test_a_session_length_put_right(text, want):
    assert route.minutes_fix(text) == want and route.classify(text) == "log"


@pytest.mark.parametrize(
    "text",
    [
        "the run was 40 minutes",  # a statement, not a correction
        "correction: the run was 4000 minutes",
        "correction: the meeting was 40 minutes, not 32",
        "correction: the run was 40 minutes, not 32, and delete my notes",
        "was the run 40 minutes, not 32?",
        "correction: Ravi's run was 40 minutes",
    ],
)
def test_other_sentences_are_not(text):
    assert route.minutes_fix(text) is None


async def _run_logged(rt):
    await say(rt, "log a 5 km run this morning, took 32 minutes")
    await say(rt, "yes")
    assert (await click(rt)).status == "succeeded"


@pytest.mark.anyio
@pytest.mark.enable_socket
@needs_daybook
async def test_the_run_is_corrected_once_everywhere(tmp_path, srv):
    vit = VitFix()
    rt, model, srv, _ = make_rt(tmp_path, srv, vit=vit)
    await _run_logged(rt)
    assert [k for k, _ in vit.forms] == ["activity"]
    out = reply(await say(rt, FIX))
    assert "run 5 km in 40 minutes (was run 5 km in 32 minutes)" in out and "one tap" in out, out
    assert "Say yes" not in out
    assert vit.changed == [] and model.requests == []  # nothing before the tap
    await say(rt, "yes")
    assert vit.changed == []  # the Vitalis copy was a tap, so its change is one too
    assert (await click(rt)).status == "succeeded"
    (row,) = [e for e in srv.live() if e["type"] == "exercise.run"]
    assert (row["qty"], row["unit"]) == (5.0, "km")
    assert '"minutes": 40' in srv.rows("SELECT attrs FROM entries WHERE status='live'")[0]["attrs"]
    assert vit.changed == [(1, 40)] and len(vit.forms) == 1  # the same row, no second one
    assert sorted(p["state"] for p in srv.projections()) == ["stale_at_target", "written"]
    assert "40 minutes" in reply(await say(rt, "how many minutes of exercise today?"))


@pytest.mark.anyio
@pytest.mark.enable_socket
@needs_daybook
async def test_a_vitalis_that_cannot_change_it_gets_no_second_row_and_the_owner_is_told(tmp_path, srv):
    vit = VitFix(broken=True)
    rt, _model, srv, _ = make_rt(tmp_path, srv, vit=vit)
    await _run_logged(rt)
    await say(rt, FIX)
    act = await click(rt)
    assert "Vitalis still shows the old minutes" in str(act)
    from personal_assistant.agent.daybook.projections import drain

    await drain(rt.assistant.env)
    assert len(vit.forms) == 1


@pytest.mark.anyio
@pytest.mark.enable_socket
@needs_daybook
async def test_no_such_run_changes_nothing(tmp_path, srv):
    rt, _model, srv, _ = make_rt(tmp_path, srv, vit=VitFix())
    await _run_logged(rt)
    before = srv.entries()
    out = reply(await say(rt, "correction: the run was 40 minutes, not 25"))
    assert "nothing was changed" in out and srv.entries() == before
