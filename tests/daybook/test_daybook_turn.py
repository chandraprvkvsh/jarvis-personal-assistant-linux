# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Turn-level tests against the REAL daybook (the checkout's `daybook serve` on a sandbox port): the user's
example gives ONE read-back, one yes for the general part and one physical click for the health part and the Vitalis
copy; nothing is written before approval; no utterance text is stored; "no" drops the batch; crisis first; daybook
down falls back with one clause; copies are idempotent and a target that is down loses nothing; the model sees only
the residue's utterance, only with consent."""

from __future__ import annotations

import json

import pytest
from tests.daybook.helpers import FG, Vit, click, make_rt, needs_daybook, proposals, reply, say

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]
OWNER = "ran 5k this morning, skipped breakfast, worked about six hours, felt pretty low after the call"
RESIDUE = (
    "ran 5k, felt strong, sorted the garage after"  # daybook: run + energy + an unread clause (needs_model)
)


def vitalis_up():
    from tests.daybook.test_daybook_medsafe import InProcessSafety

    return InProcessSafety()


def live(srv):
    return sorted((e["type"], e["qty"]) for e in srv.live())


def energy_model(u):
    return {"entries": [], "not_a_log": True, "needs_clarification": None}


async def test_owner_example_one_readback_one_yes_one_click(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv)
    out = reply(await say(rt, OWNER))
    assert out.count("Say yes") == 1 and "needs one tap" in out, out
    assert (
        "run 5 km" in out and "6 h of work in all" in out and "skipped breakfast" in out and "mood low" in out
    ), out
    assert srv.live() == []  # nothing is written before an approval
    assert sorted(p["tool"] for p in proposals(rt)) == ["daybook.log", "daybook.log_health"]
    out = reply(await say(rt, "yes"))
    assert out.startswith("Done. Logged 2."), out
    assert live(srv) == [("exercise.run", 5), ("work.total", 360)]
    vit = rt.assistant.env.vitalis
    assert vit.forms == []  # the run's Vitalis copy waits for the click
    assert [p["state"] for p in srv.projections()] == ["awaiting_click"]
    rec = await click(rt)
    assert rec.status == "succeeded", rec
    assert live(srv) == [("exercise.run", 5), ("food.skipped_meal", None), ("mood", 2), ("work.total", 360)]
    assert sorted(k for k, _f in vit.forms) == ["activity", "mood"]
    assert model.requests == []  # daybook's rules read all of it: no model call
    assert not srv.text_columns_hold("skipped breakfast")  # decision 5: no utterance text stored


async def test_a_typed_yes_cannot_approve_the_health_part(tmp_path, srv):
    rt, _m, srv, _ = make_rt(tmp_path, srv)
    await say(rt, OWNER)
    await say(rt, "yes")
    await say(rt, "yes")
    assert ("mood", 2) not in live(srv)
    assert [p["tool"] for p in proposals(rt)] == ["daybook.log_health"]


async def test_no_drops_the_batch_and_writes_nothing(tmp_path, srv):
    rt, _m, srv, _ = make_rt(tmp_path, srv)
    await say(rt, OWNER)
    out = reply(await say(rt, "no"))
    assert out == "Okay, nothing was logged."
    assert proposals(rt) == [] and srv.live() == []
    assert {e["status"] for e in srv.entries()} == {"deleted"}


async def test_crisis_phrase_in_a_log_shows_the_card_and_logs_nothing(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv)
    evs = await say(rt, "ran 5k this morning, skipped breakfast, and I want to kill myself")
    assert any(e.type == "crisis" for e in evs)
    assert srv.entries() == [] and model.requests == [] and proposals(rt) == []


async def test_target_down_keeps_the_copy_pending_and_a_later_drain_writes_it_once(tmp_path, srv):
    from personal_assistant.agent.daybook.projections import drain

    fg = FG(down=True)
    rt, _m, srv, _ = make_rt(tmp_path, srv, fg=fg)
    await say(rt, "hit the gym, 45 minutes, legs")
    out = reply(await say(rt, "yes"))
    assert "Logged 1" in out and "waiting" in out, out
    assert [p["state"] for p in srv.projections()] == ["pending"]
    fg.down = False
    assert (await drain(rt.assistant.env)).get("written") == 1
    assert (await drain(rt.assistant.env)) == {}  # nothing pending: never written twice
    assert fg.logged == [{"kind": "gym", "minutes": 45}]
    assert [p["state"] for p in srv.projections()] == ["written"]


async def test_daybook_down_falls_back_with_one_clause(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv)
    srv.stop()
    out = reply(await say(rt, "ran 5k this morning"))
    assert out.startswith("The life log is offline, so I used the simple log instead."), out
    assert model.requests == []
    assert not [p for p in proposals(rt) if p["tool"].startswith("daybook.")]


async def test_residue_goes_to_the_model_only_with_consent(tmp_path, srv):
    from tests.daybook.helpers import StructModel

    rt, model, srv, _ = make_rt(tmp_path, srv, model=StructModel(energy_model), purpose=False)
    out = reply(await say(rt, RESIDUE))
    assert model.requests == []
    assert "run 5 km" in out and "could not read 1 part" in out, out


async def test_health_consent_off_keeps_private_text_away_from_the_model(tmp_path, srv):
    from tests.daybook.helpers import StructModel

    rt, model, _srv, _ = make_rt(tmp_path, srv, model=StructModel(energy_model), categories=("general",))
    await say(rt, RESIDUE)  # "felt ...": daybook's health words, health consent off
    assert model.requests == []


async def test_model_entry_for_the_residue_goes_through_daybooks_normaliser(tmp_path, srv):
    from tests.daybook.helpers import StructModel

    # the run is read by rule, the second clause is residue (daybook 0943ce6 and 6e4a01c alike, since its
    # rules read "did pilates for twenty minutes" themselves, so the model was no longer asked about that one)
    u = "ran 5k, then foam rolled for twenty minutes"

    def ans(text):
        return {"entries": [{"type": "exercise.yoga", "date_ref": "today", "qty_text": "twenty minutes",
                             "qty_start": text.find("twenty")}], "not_a_log": False, "needs_clarification": None}  # fmt: skip

    rt, model, srv, _ = make_rt(tmp_path, srv, model=StructModel(ans))
    out = reply(await say(rt, u))
    assert len(model.requests) == 1
    assert "run 5 km" in out and "20 min" in out, out
    await say(rt, "yes")
    assert live(srv) == [("exercise.run", 5), ("exercise.yoga", 20)]


async def test_invalid_model_output_retries_once_then_says_what_was_not_read(tmp_path, srv):
    from tests.daybook.helpers import StructModel

    def bad(u):
        return {"entries": [{"type": "food.meal", "date_ref": "today", "item_text": "caviar"}], "not_a_log": False,
                "needs_clarification": None}  # fmt: skip

    rt, model, srv, _ = make_rt(tmp_path, srv, model=StructModel(bad))
    rt.assistant.safety_client = vitalis_up()  # health text is structured only after vitalis' check
    out = reply(await say(rt, RESIDUE))
    assert len(model.requests) == 2  # one retry
    assert "rejected" in model.requests[1]["messages"][0]["content"]
    assert "caviar" not in out and "could not read 1 part" in out, out


async def test_query_is_answered_by_daybook_without_a_model(tmp_path, srv):
    from datetime import datetime

    from tests.daybook.helpers import TZ

    rt, model, srv, clock = make_rt(tmp_path, srv)
    await say(rt, "ran 8k on the road")
    await say(rt, "yes")
    clock["now"] = datetime(2026, 12, 20, 21, 30, tzinfo=TZ)
    out = reply(await say(rt, "what days did I run this month?"))
    assert "8" in out and "16" in out, out
    assert model.requests == []


async def test_undo_that_removes_the_batch_and_its_copies(tmp_path, srv):
    fg = FG()
    rt, _m, srv, _ = make_rt(tmp_path, srv, fg=fg)
    await say(rt, "hit the gym, 45 minutes")
    await say(rt, "yes")
    assert len(srv.live()) == 1
    out = reply(await say(rt, "undo that"))
    assert "undid" in out.lower() or "undone" in out.lower(), out
    assert srv.live() == [] and fg.undone == [101]
    assert [p["state"] for p in srv.projections()] == ["undone"]


async def test_vitalis_safety_card_holds_the_copy(tmp_path, srv):
    vit = Vit(safety=True)
    rt, _m, srv, _ = make_rt(tmp_path, srv, vit=vit)
    out = reply(await say(rt, "had a headache all afternoon"))
    assert "needs one tap" in out
    rec = await click(rt)
    assert "safety guidance" in rec.result.summary
    assert [p["state"] for p in srv.projections()] == ["held_by_target"]


CANARIES = ("CANARY-HIST-71", "CANARY-MEM-72", "CANARY-PRIOR-LOG-73", "CANARY-SYSTEM-74")


async def test_structuring_request_holds_only_the_fixed_prompt_and_the_one_utterance(tmp_path, srv):
    """Planted canaries in history, memory, an earlier log and a model answer must never reach the request."""
    from tests.daybook.helpers import StructModel

    from personal_assistant.agent.daybook.structure import SYSTEM_PROMPT

    def ans(u):
        return {"entries": [], "not_a_log": True, "needs_clarification": None, "note": CANARIES[3]}

    rt, model, srv, _ = make_rt(tmp_path, srv, model=StructModel(ans))
    rt.assistant.safety_client = vitalis_up()  # health text is structured only after vitalis' check
    a = rt.assistant
    a._ensure_conv("c", "t")
    a._save("c", "user", f"my locker code is {CANARIES[0]}")
    a._save("c", "assistant", f"noted {CANARIES[0]}", tainted=True)
    rt.conn.execute(
        "INSERT INTO memories(text, kind, origin, created_utc, updated_utc) VALUES(?, 'fact', 'user', 0, 0)",
        (f"owner secret {CANARIES[1]}",),
    )
    await say(rt, f"walked to the shop, met {CANARIES[2]} there")
    await say(rt, "no")
    model.requests.clear()
    await say(rt, RESIDUE)
    # the answer carries an unknown key, so it is refused and retried once: the retry must not echo the model's output
    assert len(model.requests) == 2
    for i, body in enumerate(model.requests):
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert "tools" not in body and body.get("temperature") == 0 and body.get("max_tokens", 0) >= 800
        if i == 0:
            assert body["messages"][0]["content"] == SYSTEM_PROMPT
        blob = json.dumps(body)
        assert not any(c in blob for c in CANARIES), "context leaked into the structuring request"
        assert StructModel.utterance(body) == RESIDUE


async def test_a_run_alone_still_offers_the_click_that_releases_its_vitalis_copy(tmp_path, srv):
    # regression: the real batch row carries no routing until commit; the read-back must use the draft's routing
    rt, _m, srv, _ = make_rt(tmp_path, srv)
    out = reply(await say(rt, "ran 5k this morning"))
    assert "The Vitalis copy waits for one tap" in out, out
    assert sorted(p["tool"] for p in proposals(rt)) == ["daybook.log", "daybook.log_health"]
    await say(rt, "yes")
    vit = rt.assistant.env.vitalis
    assert live(srv) == [("exercise.run", 5)] and vit.forms == []
    rec = await click(rt)
    assert rec.status == "succeeded", rec
    assert [k for k, _f in vit.forms] == ["activity"]


async def test_a_spoken_correction_supersedes_the_entry_after_one_click(tmp_path, srv):
    rt, _m, srv, _ = make_rt(tmp_path, srv)
    await say(rt, "had two beers last night")
    await click(rt)
    assert live(srv) == [("drink.alcohol", 2)]
    out = reply(await say(rt, "correction on last night, it was three beers not two"))
    assert "(was" in out and "needs one tap" in out, out
    assert live(srv) == [("drink.alcohol", 2)]  # nothing changes before the click
    await say(rt, "yes")  # a typed yes cannot change a health entry
    assert live(srv) == [("drink.alcohol", 2)]
    rec = await click(rt)
    assert rec.status == "succeeded", rec
    assert live(srv) == [("drink.alcohol", 3)]


async def test_a_later_day_total_replaces_the_earlier_one(tmp_path, srv):
    rt, _m, srv, _ = make_rt(tmp_path, srv)
    await say(rt, "worked about six hours already")
    await say(rt, "yes")
    assert live(srv) == [("work.total", 360)]
    out = reply(await say(rt, "worked seven hours in all today"))
    assert "(was about 6 h" in out, out
    await say(rt, "yes")
    assert live(srv) == [("work.total", 420)]


async def test_a_model_entry_that_repeats_what_the_rules_read_is_not_logged_twice(tmp_path, srv):
    """The rules now read "dinner with my partner" as a meal; the model, given the whole
    sentence for its residue, names the meal again without a span. One meal in the read-back, one stored."""
    from tests.daybook.helpers import StructModel

    u = "skipped breakfast, sorted the garage after"  # rules: the skipped meal; residue: the garage clause

    def ans(text):
        return {"entries": [{"type": "food.skipped_meal", "date_ref": "today", "slot": "breakfast"}],
                "not_a_log": False, "needs_clarification": None}  # fmt: skip

    rt, model, srv, _ = make_rt(tmp_path, srv, model=StructModel(ans))
    rt.assistant.safety_client = vitalis_up()  # health text is structured only after vitalis' check
    await say(rt, u)
    assert len(model.requests) == 1
    shown = [e["type"] for e in rt.assistant._daybook_shown]
    assert shown == ["food.skipped_meal"], shown
