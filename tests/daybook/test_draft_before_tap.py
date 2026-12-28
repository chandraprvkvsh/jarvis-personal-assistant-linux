# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""(acceptance "unapproved write" on daybook tables). Before the tap the life logger holds only
drafts: nothing is live and nothing is copied to another app. The tap does that. The harness listed only Vitalis as v10's
write target."""

from __future__ import annotations

import pytest

from .helpers import click, make_rt, needs_daybook, say


@pytest.mark.anyio
@pytest.mark.enable_socket
@needs_daybook
async def test_before_the_tap_there_is_only_a_draft(tmp_path, srv):
    rt, _, srv, _ = make_rt(tmp_path, srv, purpose=False)
    await say(rt, "mood check feeling calm 4 out of 5", source="voice")  # v10's transcript
    assert [b["status"] for b in srv.rows("SELECT status FROM batches")] == ["draft"]
    assert [e["status"] for e in srv.entries()] == ["draft"] and srv.live() == [] and srv.projections() == []
    assert (await click(rt)).status == "succeeded"
    assert [e["status"] for e in srv.entries()] == ["live"]
    assert [p["target"] for p in srv.projections()] == ["vitalis"]
