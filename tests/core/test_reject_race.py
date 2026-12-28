"""Withdrawing a card must never overwrite an approval that won the race.

`ActionStore.reject` checked the status and then updated by id alone. A correction ("no I meant Thursday") withdraws the
old reminder card; if the user approved that card in another process between the check and the update, the row was
flipped from approved back to rejected while the approved action still ran, and the new card made a duplicate."""

import pytest

from personal_assistant.agent.actions import ActionError
from personal_assistant.tools.base import ToolEnv

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio


class Mom:
    async def add_reminder(self, *a, **k):
        return {"id": 1}


def _status(rt, aid):
    return rt.conn.execute("SELECT status FROM actions WHERE id=?", (str(aid),)).fetchone()["status"]


async def test_reject_does_not_overwrite_a_concurrent_approval(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    await collect(rt, "remind me to email Sam on Friday at 10")
    rec = (await rt.services.approvals.pending())[0]
    stale = rt.store.get(rec.id)  # what the rejecting side read a moment earlier: still proposed
    assert stale.status == "proposed"
    rt.store.mark_approved(rec.id)  # the other process wins
    rt.store.get = lambda aid: stale
    with pytest.raises(ActionError):
        rt.store.reject(rec.id)
    assert _status(rt, rec.id) == "approved"
