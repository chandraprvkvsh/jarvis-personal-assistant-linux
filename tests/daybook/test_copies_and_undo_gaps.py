# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Life-log gaps: the 24-hour undo, corrections that can be taken back, copies on the right day and never twice, a sentence
said again after a "no", and replies that say what was really saved."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from uuid import uuid4

import httpx
import pytest
from tests.core.helpers import make_runtime
from tests.daybook.helpers import FG, TZ, Vit, click, make_rt, needs_daybook, proposals, reply, say

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.breaker import guard
from personal_assistant.adapters.vitalis import OutcomeUnknown, VitalisAdapter
from personal_assistant.adapters.web_form import WriteError
from personal_assistant.agent.daybook.ledger import VitalisLedger
from personal_assistant.agent.daybook.projections import REPOST_GRACE_S, drain
from personal_assistant.contracts.tools import RiskTier, ToolResult, UndoToken
from personal_assistant.tools.base import Ctx, FnTool, ToolEnv, ToolRegistry
from personal_assistant.tools.daybook import (
    LOST_FIX,
    NOT_BACK,
    NOTHING_LEFT,
    UNDO_REST,
    Commit,
    build_daybook,
)

real = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]
DAY = datetime(2026, 12, 16, 12, 0, tzinfo=TZ)


class Outbox:
    """daybook's outbox with one pending copy; `lose_acks` acknowledgements never arrive."""

    def __init__(self, target, entry, lose_acks=0):
        self.item = {
            "id": "p1",
            "entry_id": "e1",
            "target": target,
            "idempotency_key": "key-1",
            "entry": entry,
        }
        self.state, self.reason, self.lose_acks = "pending", None, lose_acks

    async def outbox(self, state, target=None, limit=50):
        await asyncio.sleep(0)
        return [self.item] if state == self.state else []

    async def ack(self, pid, state, key, target_ref=None, reason=None):
        if self.lose_acks:
            self.lose_acks -= 1
            raise SourceUnavailable("lost")
        self.state, self.reason = state, reason


class VitDb(Vit):
    """Vitalis with row ids: `lose` replies are lost, after the row was saved or (saved=False) before."""

    def __init__(self, lose=0, saved=True, **kw):
        super().__init__(**kw)
        self.lose, self.saved = lose, saved

    async def newest_row(self, kind):
        return len(self.forms)

    async def log_form(self, kind, fields):
        await asyncio.sleep(0)
        if self.lose:
            self.lose -= 1
            if self.saved:
                self.forms.append((kind, fields))
            raise OutcomeUnknown("no answer in time")
        return await super().log_form(kind, fields)


RUN = {"type": "exercise.run", "date": "2026-12-16", "qty": 5, "unit": "km", "category": "general"}
GYM = {"type": "exercise.gym", "date": "2026-12-16", "qty": 45, "unit": "min", "category": "general"}
MOOD = {"type": "mood", "date": "2026-12-16", "qty": 2, "unit": "rating", "category": "health"}


def env_for(tmp_path, ll, now=DAY, **kw):
    return ToolEnv(daybook=ll, vitalis_ledger=VitalisLedger(tmp_path / "v.json"), clock=lambda: now, **kw)


def age(env, seconds=REPOST_GRACE_S + 1):
    """The recorded attempt was made that long ago."""
    data = env.vitalis_ledger._load()
    for rec in data.values():
        rec["ts"] -= seconds
    env.vitalis_ledger._save(data)


# ---- copies: the right day


@pytest.mark.anyio
@pytest.mark.parametrize(("target", "entry"), [("focus_shield", GYM), ("vitalis", MOOD)])
async def test_a_copy_delivered_a_day_late_is_not_stamped_on_the_wrong_day(tmp_path, target, entry):
    ll, fg, vit = Outbox(target, entry), FG(), VitDb()
    env = env_for(tmp_path, ll, now=DAY.replace(day=17), focus_shield=fg, vitalis=vit)
    assert await drain(env) == {"skipped": 1}
    assert ll.reason == "skip_no_backdate" and fg.logged == [] and vit.forms == []


@pytest.mark.anyio
@pytest.mark.parametrize(("target", "entry"), [("focus_shield", GYM), ("vitalis", MOOD)])
async def test_the_same_copy_is_written_on_its_own_day(tmp_path, target, entry):
    fg, vit = FG(), VitDb()
    env = env_for(tmp_path, Outbox(target, entry), focus_shield=fg, vitalis=vit)
    assert await drain(env) == {"written": 1}
    assert len(fg.logged) + len(vit.forms) == 1


# ---- copies: never twice


@pytest.mark.anyio
async def test_overlapping_drains_write_one_copy(tmp_path):
    vit = VitDb()
    env = env_for(tmp_path, Outbox("vitalis", RUN), vitalis=vit)
    a, b = await asyncio.gather(drain(env), drain(env))
    assert len(vit.forms) == 1 and sorted([a, b], key=len) == [{}, {"written": 1}]


@pytest.mark.anyio
async def test_a_lost_vitalis_reply_is_not_posted_twice(tmp_path):
    ll, vit = Outbox("vitalis", RUN), VitDb(lose=1)
    env = env_for(tmp_path, ll, vitalis=vit)
    assert await drain(env) == {"pending": 1}
    assert await drain(env) == {"skipped": 1}
    assert len(vit.forms) == 1 and ll.reason == "unclear_check_vitalis"


@pytest.mark.anyio
async def test_a_form_that_was_not_saved_is_posted_again(tmp_path):
    vit = VitDb(lose=1, saved=False)
    env = env_for(tmp_path, Outbox("vitalis", RUN), vitalis=vit)
    assert await drain(env) == {"pending": 1}
    assert await drain(env) == {"pending": 1} and vit.forms == []  # too early: that form may still be saved
    age(env)
    assert await drain(env) == {"written": 1}
    assert len(vit.forms) == 1


class LateVit(VitDb):
    """The first form gets no answer; its row lands only when `land` is called."""

    def __init__(self):
        super().__init__()
        self.sent = []

    async def log_form(self, kind, fields):
        self.sent.append((kind, fields))
        raise OutcomeUnknown("the app did not answer in time")

    def land(self):
        self.forms.append(self.sent[0])


@pytest.mark.anyio
async def test_a_row_that_lands_late_is_not_followed_by_a_second_one(tmp_path):
    ll, vit = Outbox("vitalis", RUN), LateVit()
    env = env_for(tmp_path, ll, vitalis=guard(vit, "vitalis"))
    assert await drain(env) == {"pending": 1}
    assert await drain(env) == {"pending": 1}
    assert len(vit.sent) == 1
    vit.land()
    age(env)
    assert await drain(env) == {"skipped": 1}
    assert len(vit.sent) == 1 and ll.reason == "unclear_check_vitalis"


@pytest.mark.anyio
async def test_a_refusal_by_the_breaker_keeps_the_record_of_the_unclear_post(tmp_path):
    ll, vit = Outbox("vitalis", RUN), LateVit()
    env = env_for(tmp_path, ll, vitalis=guard(vit, "vitalis"))
    assert await drain(env) == {"pending": 1}
    age(env)
    assert await drain(env) == {"pending": 1}  # the breaker refuses the identical write
    assert len(vit.sent) == 1 and env.vitalis_ledger.get("key-1")["state"] == "posting"
    vit.land()
    assert await drain(env) == {"skipped": 1}
    assert len(vit.sent) == 1


@pytest.mark.anyio
async def test_a_vitalis_that_was_down_gets_the_copy_later(tmp_path):
    vit = VitDb(down=True)
    env = env_for(tmp_path, Outbox("vitalis", RUN), vitalis=vit)
    assert await drain(env) == {"pending": 1}
    vit.down = False
    vit.forms.append(("food", {}))  # another row in between does not matter: nothing had been sent
    assert await drain(env) == {"written": 1}


@pytest.mark.anyio
async def test_a_lost_acknowledgement_does_not_repeat_the_form_and_keeps_the_safety_card(tmp_path):
    ll, vit = Outbox("vitalis", RUN, lose_acks=1), VitDb(safety=True)
    env = env_for(tmp_path, ll, vitalis=vit)
    assert await drain(env) == {"held_by_target": 1}
    assert await drain(env) == {"held_by_target": 1}
    assert len(vit.forms) == 1 and ll.state == "held_by_target"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("cause", "unknown"),
    [(httpx.ReadTimeout("x"), True), (httpx.ConnectError("x"), False), (None, False)],
)
async def test_the_adapter_tells_not_sent_from_unknown(monkeypatch, cause, unknown):
    vit = VitalisAdapter()

    class Form:
        async def post_form_ex(self, path, data):
            raise WriteError("no answer") from cause

    monkeypatch.setattr(vit, "_max_id", lambda table: 1)
    monkeypatch.setattr(vit, "_form", lambda: Form())
    with pytest.raises(SourceUnavailable) as e:
        await vit.log_form("activity", {"activity": "run"})
    assert isinstance(e.value, OutcomeUnknown) is unknown


# ---- corrections and undo, at the tool


class FixLog:
    """A daybook with one logged run (its Vitalis row is 1). `fail`: how many of the next calls of a method get no answer."""

    def __init__(self, **fail):
        self.fail, self.keys, self.pending, self.live = fail, [], [], {"old"}

    def _lost(self, name):
        if self.fail.get(name, 0) > 0:
            self.fail[name] -= 1
            raise SourceUnavailable("the app did not answer in time")

    async def outbox(self, state, target=None, limit=50):
        await asyncio.sleep(0)
        if state == "written":
            return [{"id": "p0", "entry_id": "old", "target_ref": "1", "entry": RUN}]
        return list(self.pending) if state == "pending" else []

    async def ack(self, pid, state, key, target_ref=None, reason=None):
        self.pending = [p for p in self.pending if p["id"] != pid]

    async def supersede(self, entry_id, changes, channel, key):
        self.keys.append(key)
        self._lost("supersede")
        entry = {**RUN, "attrs": {"minutes": 40}}
        self.pending = [
            {"id": "p2", "entry_id": "new", "target": "vitalis", "idempotency_key": "key-2", "entry": entry}
        ]
        await asyncio.sleep(0)
        return {"id": f"fix-{entry_id}", "entries": [{"id": "new", "date": RUN["date"]}]}

    async def undo(self, batch_id, key):
        self.keys.append(key)
        self._lost(batch_id)
        return {"entries": [{"id": "new", "date": RUN["date"], "status": "deleted"}]}

    async def entries(self, frm, to, types=None):
        return [{"id": i} for i in self.live] if frm <= RUN["date"] <= to else []


class FixVit(VitDb):
    def __init__(self):
        super().__init__()
        self.changed = []

    async def set_activity_minutes(self, row_id, minutes):
        await asyncio.sleep(0.01)
        self.changed.append((row_id, minutes))


def tool_ctx(env):
    reg = ToolRegistry()
    build_daybook(reg)
    ctx = Ctx(turn_id=uuid4(), idempotency_key="commit-key", tainted=False, env=env)
    return reg.get("daybook.log_health"), ctx


def fix(entry_id):
    return {"entry_id": entry_id, "changes": {"attrs": {"minutes": 40}}}


def fix_token(*olds, batch=None):
    fixes = [{"batch": f"fix-{o}", "old": o, "new": "", "date": RUN["date"]} for o in olds]
    payload = {"fixes": fixes, **({"batch_id": batch} if batch else {})}
    return UndoToken(tool="daybook.log", payload=payload, expires_utc=4102444800)


@pytest.mark.anyio
async def test_a_drain_during_a_correction_adds_no_second_vitalis_row(tmp_path):
    vit = FixVit()
    env = env_for(tmp_path, FixLog(), vitalis=vit)
    tool, ctx = tool_ctx(env)

    async def drains():
        for _ in range(20):
            await drain(env)
            await asyncio.sleep(0.001)

    await asyncio.gather(tool.run(Commit(corrections=[fix("old")]), ctx), drains())
    assert vit.changed == [(1, 40)] and vit.forms == []


@pytest.mark.anyio
async def test_a_correction_without_an_answer_is_asked_again_with_the_same_key(tmp_path):
    ll = FixLog(supersede=1)
    tool, ctx = tool_ctx(env_for(tmp_path, ll, vitalis=FixVit()))
    res = await tool.run(Commit(corrections=[fix("old")]), ctx)
    assert ll.keys == ["commit-key-fix0"] * 2
    assert [f["old"] for f in res.undo.payload["fixes"]] == ["old"]


@pytest.mark.anyio
async def test_a_correction_that_stays_unclear_may_have_been_saved(tmp_path):
    ll = FixLog()
    tool, ctx = tool_ctx(env_for(tmp_path, ll, vitalis=FixVit()))
    first = ll.supersede

    async def supersede(entry_id, *a):
        if entry_id == "old2":
            raise SourceUnavailable("the app did not answer in time")
        return await first(entry_id, *a)

    ll.supersede = supersede
    res = await tool.run(Commit(corrections=[fix("old"), fix("old2")]), ctx)
    assert LOST_FIX.strip() in res.summary and "may not have been saved" in LOST_FIX


@pytest.mark.anyio
async def test_an_undo_that_restored_nothing_is_not_ok(tmp_path):
    ll = FixLog()
    ll.live = set()
    tool, ctx = tool_ctx(env_for(tmp_path, ll))
    res = await tool.undo(fix_token("old"), ctx)
    assert not res.ok and res.summary == NOT_BACK


@pytest.mark.anyio
async def test_a_batch_undo_that_removed_nothing_is_not_ok(tmp_path):
    ll = FixLog()

    async def undo(batch_id, key):
        return {"entries": []}

    ll.undo = undo
    tool, ctx = tool_ctx(env_for(tmp_path, ll))
    res = await tool.undo(fix_token(batch="b1"), ctx)
    assert not res.ok and res.summary == NOTHING_LEFT


@pytest.mark.anyio
async def test_a_half_done_undo_says_so_and_keeps_only_the_rest(tmp_path):
    ll = FixLog(b1=1)
    tool, ctx = tool_ctx(env_for(tmp_path, ll))
    res = await tool.undo(fix_token("old", batch="b1"), ctx)
    assert not res.ok and res.summary == f"Took back 1 correction. {UNDO_REST}"
    assert res.undo.payload == {"batch_id": "b1"} and res.undo.expires_utc == 4102444800
    again = await tool.undo(res.undo, ctx)
    assert again.ok and "Undone: 1 entry." in again.summary
    assert ll.keys == ["undo-fix-old", "undo-b1", "undo-b1"]


@pytest.mark.anyio
async def test_a_failed_second_correction_undo_keeps_that_one(tmp_path):
    ll = FixLog(**{"fix-old": 1})
    ll.live = {"old", "old2"}
    tool, ctx = tool_ctx(env_for(tmp_path, ll))
    res = await tool.undo(fix_token("old", "old2", batch="b1"), ctx)
    assert not res.ok and res.summary.startswith("Took back 1 correction.")
    assert [f["old"] for f in res.undo.payload["fixes"]] == ["old"] and res.undo.payload["batch_id"] == "b1"


@pytest.mark.anyio
async def test_a_late_copy_is_named_in_the_next_receipt(tmp_path):
    ll = Outbox("focus_shield", GYM)
    env = env_for(tmp_path, ll, now=DAY.replace(day=17), focus_shield=FG())
    tool, ctx = tool_ctx(env)
    assert "1 older copy was not made" in (await tool.run(Commit(), ctx)).summary
    assert "older cop" not in (await tool.run(Commit(), ctx)).summary


# ---- what "undo that" answers


REST = UndoToken(tool="daybook.log", payload={"batch_id": "b1"}, expires_utc=4102444800)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("res", "want", "status"),
    [
        (ToolResult(ok=True, summary="Undone: 1 entry.", data={"undone": 1, "left": 0}),
         "Done. I undid the last entry. Undone: 1 entry.", "undone"),
        (ToolResult(ok=True, summary="Took back 1 correction. Vitalis still shows it.", data={"left": 1}),
         "I undid only a part of that. Took back 1 correction. Vitalis still shows it.", "undone"),
        (ToolResult(ok=True, summary="That was already undone.", data={"already": True}),
         "That was already undone.", "undone"),
        (ToolResult(ok=False, summary=NOT_BACK), f"I couldn't undo that: {NOT_BACK}", "succeeded"),
        (ToolResult(ok=False, summary="Took back 1 correction. The rest is left.", undo=REST),
         "Took back 1 correction. The rest is left.", "succeeded"),
    ],
)  # fmt: skip
async def test_undo_that_says_what_the_tool_really_did(tmp_path, res, want, status):
    from personal_assistant.agent.actions import ActionError

    rt = make_runtime(tmp_path, None)
    store = rt.store

    async def undo(token, ctx):
        return res

    base = store.registry.get("daybook.log")
    store.registry._tools["daybook.log"] = FnTool(base.spec, base._run, base._preview, undo)

    def saved(cid):
        rec = store.create(uuid4(), cid, "daybook.log", {}, "p", RiskTier.CONFIRM, "succeeded")
        store._update(
            rec.id, undo_json=fix_token("old", batch="b1").model_dump_json(), executed_utc=int(time.time())
        )
        return rec.id

    aid = saved("c")
    assert await rt.assistant._undo_last("c") == want
    row = rt.conn.execute("SELECT status, undo_json FROM actions WHERE id=?", (str(aid),)).fetchone()
    assert row["status"] == status
    if res.undo is not None:
        assert json.loads(row["undo_json"])["payload"] == {"batch_id": "b1"}
    if not res.ok:  # the API and the Actions page do not report it as undone either
        with pytest.raises(ActionError):
            await store.undo(saved("d"))


# ---- turns, against the real daybook


def _age(rt, seconds):
    rt.conn.execute("UPDATE actions SET executed_utc=executed_utc-? WHERE status='succeeded'", (seconds,))


class TestTurns:
    pytestmark = real

    async def test_undo_that_works_for_the_promised_24_hours(self, tmp_path, srv):
        rt, _m, srv, _ = make_rt(tmp_path, srv)
        await say(rt, "hit the gym, 45 minutes")
        await say(rt, "yes")
        _age(rt, 3 * 3600)
        assert "undid" in reply(await say(rt, "undo that"))
        assert srv.live() == []

    async def test_after_24_hours_nothing_is_undone(self, tmp_path, srv):
        rt, _m, srv, _ = make_rt(tmp_path, srv)
        await say(rt, "hit the gym, 45 minutes")
        await say(rt, "yes")
        _age(rt, 24 * 3600 + 60)
        assert reply(await say(rt, "undo that")) == "There is nothing recent to undo."
        assert len(srv.live()) == 1

    async def test_a_correction_is_taken_back(self, tmp_path, srv):
        rt, _m, srv, _ = make_rt(tmp_path, srv)
        await say(rt, "hit the gym, 45 minutes")
        await say(rt, "yes")
        await say(rt, "correction: the gym was 50 minutes, not 45")
        await say(rt, "yes")
        assert [e["qty"] for e in srv.live()] == [50]
        assert "undid" in reply(await say(rt, "undo that"))
        assert [e["qty"] for e in srv.live()] == [45]

    async def test_an_old_value_that_did_not_come_back_is_not_called_done(self, tmp_path, srv, monkeypatch):
        rt, _m, srv, _ = make_rt(tmp_path, srv)
        await say(rt, "hit the gym, 45 minutes")
        await say(rt, "yes")
        await say(rt, "correction: the gym was 50 minutes, not 45")
        await say(rt, "yes")

        async def nothing(*a, **k):
            return []

        monkeypatch.setattr(rt.assistant.env.daybook, "entries", nothing)
        out = reply(await say(rt, "undo that"))
        assert "Done" not in out and NOT_BACK in out, out

    async def test_undoing_a_tapped_correction_restores_the_entry_and_adds_no_vitalis_row(
        self, tmp_path, srv
    ):
        from uuid import UUID

        class VitFix(Vit):
            async def set_activity_minutes(self, row_id, minutes):
                return None

        vit = VitFix()
        rt, _m, srv, _ = make_rt(tmp_path, srv, vit=vit)
        await say(rt, "log a 5 km run this morning, took 32 minutes")
        await say(rt, "yes")
        await click(rt)
        await say(rt, "correction: the run was 40 minutes, not 32")
        rec = await click(rt)
        await rt.assistant.store.undo(UUID(str(rec.id)))
        assert '"minutes": 32' in srv.rows("SELECT attrs FROM entries WHERE status='live'")[0]["attrs"]
        assert len(vit.forms) == 1  # never a second row for the same run

    async def test_a_failed_save_after_a_correction_says_so_and_stays_undoable(
        self, tmp_path, srv, monkeypatch
    ):
        from uuid import uuid4

        from personal_assistant.tools.base import Ctx
        from personal_assistant.tools.daybook import LOST_NEW, Commit

        rt, _m, srv, _ = make_rt(tmp_path, srv)
        await say(rt, "hit the gym, 45 minutes")
        await say(rt, "yes")
        (old,) = srv.live()

        async def down(*a, **k):
            raise SourceUnavailable("not reachable")

        monkeypatch.setattr(rt.assistant.env.daybook, "commit", down)
        tool = rt.assistant.registry.get("daybook.log")
        args = Commit(
            batch_id="b1", entry_ids=["x1"], corrections=[{"entry_id": old["id"], "changes": {"qty": 50}}]
        )
        ctx = Ctx(turn_id=uuid4(), idempotency_key="commit-key-1", tainted=False, env=rt.assistant.env)
        res = await tool.run(args, ctx)
        assert LOST_NEW.strip() in res.summary and [e["qty"] for e in srv.live()] == [50]
        assert res.undo.payload["fixes"][0]["old"] == old["id"]

    async def test_the_same_sentence_after_no_can_be_logged(self, tmp_path, srv):
        rt, _m, srv, _ = make_rt(tmp_path, srv)
        await say(rt, "hit the gym, 45 minutes")
        assert reply(await say(rt, "no")) == "Okay, nothing was logged."
        await say(rt, "hit the gym, 45 minutes")
        await say(rt, "yes")
        assert [e["qty"] for e in srv.live()] == [45]

    async def test_a_repeat_with_the_same_values_is_not_a_silent_zero(self, tmp_path, srv):
        rt, _m, srv, _ = make_rt(tmp_path, srv)
        await say(rt, "hit the gym, 45 minutes")
        await say(rt, "yes")
        out = reply(await say(rt, "hit the gym, 45 minutes"))
        assert "already logged" in out and proposals(rt) == [], (
            out
        )  # said at once: there is no card to approve
        assert len(srv.live()) == 1

    async def test_no_after_a_part_was_approved_says_what_stays(self, tmp_path, srv):
        rt, _m, srv, _ = make_rt(tmp_path, srv)
        await say(rt, "ran 5k this morning, skipped breakfast")
        await say(rt, "yes")
        out = reply(await say(rt, "no"))
        assert "already approved stays" in out and "nothing was logged" not in out, out
        assert [e["type"] for e in srv.live()] == ["exercise.run"]


@pytest.mark.anyio
@pytest.mark.enable_socket
@needs_daybook
async def test_a_clause_beside_a_correction_is_reported_as_unread(tmp_path, srv, monkeypatch):
    rt, _m, srv, _ = make_rt(tmp_path, srv)
    await say(rt, "hit the gym, 45 minutes")
    await say(rt, "yes")
    (old,) = srv.live()
    text = "no it was 50 minutes at the gym, not 45, sorted the garage"

    async def extract(*a, **k):  # daybook's answer for `behaviour: correct`: residue, and needs_model False
        new = {
            "type": "exercise.gym",
            "date": old["date"],
            "qty": 50,
            "unit": "min",
            "attrs": {},
            "category": "general",
        }
        return {"behaviour": "correct", "drafts": [], "needs_model": False, "residue": ["sorted the garage"],
                "ops": [{"op": "supersede", "prior_index": 0, "entry": new}]}  # fmt: skip

    monkeypatch.setattr(rt.assistant.env.daybook, "extract", extract)
    out = reply(await say(rt, text))
    assert "could not read 1 part" in out, out
