"""Older imported memories and Planner profile lines are not the user's word: they taint the turn."""

# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import pytest

from personal_assistant.importer import engine
from personal_assistant.security.consent import ConsentStore
from personal_assistant.tools.base import ToolEnv

from .helpers import make_runtime

pytestmark = pytest.mark.anyio


def imported(conn, memory_id, run="r1", adopted=0):
    conn.executescript(engine.LEDGER_SQL)
    conn.execute(
        "INSERT INTO pa_import_ledger(run_id, app, tbl, src_key, dst_rowid, adopted, fp, created_utc) "
        "VALUES(?,'personal-assistant','memories',?,?,?,'x',1)",
        (run, str(memory_id), memory_id, adopted),
    )


async def tainted(rt, text="quiet cafes"):
    return (await rt.assistant._context(text))[1]


async def test_an_old_import_taints_until_the_owner_edits_or_shares_it(tmp_path):
    rt = make_runtime(tmp_path, None, env=ToolEnv())
    m = await rt.assistant.memory.create("I like quiet cafes")
    await rt.assistant.memory.update(m.id, share_with_llm=True)
    assert not await tainted(rt)
    imported(rt.conn, m.id)
    assert await tainted(rt)
    await rt.assistant.memory.update(m.id, pinned=True)  # pinning is not a review
    assert await tainted(rt)
    await rt.assistant.memory.update(m.id, text="I like quiet cafes a lot")
    assert not await tainted(rt)
    rt.conn.execute("UPDATE pa_import_ledger SET run_id='r2'")  # the id was reused by another import
    assert await tainted(rt)


async def test_a_memory_the_import_only_matched_stays_trusted(tmp_path):
    rt = make_runtime(tmp_path, None, env=ToolEnv())
    m = await rt.assistant.memory.create("I like quiet cafes")
    await rt.assistant.memory.update(m.id, share_with_llm=True)
    imported(rt.conn, m.id, adopted=1)
    assert not await tainted(rt)


class Mom:
    async def context_sections(self):
        return [{"section": "identity", "body": "Engineer in Springfield."}]


async def test_profile_text_taints_and_a_withheld_profile_does_not(tmp_path):
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Mom()))
    assert await tainted(rt)
    for cat in ConsentStore(rt.conn).get_all():
        ConsentStore(rt.conn).set(cat, False)
    assert not await tainted(rt)
