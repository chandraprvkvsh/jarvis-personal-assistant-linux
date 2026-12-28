# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Ritual prompts are used up only when the digest that carries them is actually delivered.

Before: composing the digest marked birthday/health prompts as shown, and the digest then dropped the private ones,
so they were consumed and never delivered (also for an on-demand or a never-spoken digest). Now composition never
marks; private prompts are delivered as their generic, name-free line; the announcer marks after delivery."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

import personal_assistant.rituals as rituals_pkg
from personal_assistant.proactive.digest import build_digest
from personal_assistant.proactive.sources import gather
from personal_assistant.rituals.service import RitualsService

from .world import World, at

pytestmark = pytest.mark.anyio


def _bind(w):
    from tests.announce.fakes import IST

    svc = RitualsService(w.rt.conn, clock=lambda: datetime.fromtimestamp(w.clock(), IST), tz=IST)
    svc.settings.update({"weekly_review_enabled": False})
    svc.rel.add_date("Asha", "birthday", 12, 10)
    w.rt.conn.commit()
    rituals_pkg.bind(svc)
    return svc, IST


def _due(svc, w, tz):
    return [p.kind for p in svc.due_today(datetime.fromtimestamp(w.clock(), tz), mark=False)]


async def test_composing_twice_without_delivery_uses_nothing_up(tmp_path):
    w = World(tmp_path, at(8, 0))
    svc, tz = _bind(w)
    for _ in range(2):
        src = await gather(SimpleNamespace(), at(10, 0), tz, mark=True)
        build_digest(at(10, 0), src)
    assert _due(svc, w, tz) == ["relationship.digest"]


async def test_private_prompt_is_delivered_as_a_generic_line_without_names(tmp_path):
    w = World(tmp_path, at(10, 0))
    svc, tz = _bind(w)
    src = await gather(SimpleNamespace(), at(10, 0), tz, mark=True)
    d = build_digest(at(10, 0), src)
    assert "You have 1 reminder for people you care about today" in d.text
    assert "Asha" not in d.text and "Asha" not in d.generic_text
    assert d.ritual_ids == ("rel:digest:2026-12-10",)


async def test_scheduled_digest_marks_only_after_it_was_spoken(tmp_path):
    w = World(tmp_path, at(8, 0))
    w.configure(digest_enabled=True, digest_time="08:30")
    svc, tz = _bind(w)
    w.client.busy = True  # composed at 08:31 but the user is mid-conversation: not delivered
    await w.tick(at(8, 31))
    assert w.said == []
    assert _due(svc, w, tz) == ["relationship.digest"]
    w.client.busy = False
    await w.tick(at(8, 33))
    assert len(w.said) == 1 and "people you care about" in w.said[0] and "Asha" not in w.said[0]
    assert _due(svc, w, tz) == []


async def test_on_demand_digest_uses_nothing_up(tmp_path):
    w = World(tmp_path, at(10, 0))
    w.configure(digest_enabled=True)
    svc, tz = _bind(w)
    full, _plain = await w.svc.digest_now()
    assert "people you care about" in full
    assert _due(svc, w, tz) == ["relationship.digest"]


async def test_a_digest_that_is_never_delivered_leaves_the_prompt_due(tmp_path):
    w = World(
        tmp_path, at(8, 0), with_client=False
    )  # no speaker and no notifier result: nothing is delivered
    w.configure(digest_enabled=True, digest_time="08:30")
    svc, tz = _bind(w)
    w.notifier.ok = False
    for m in (31, 40, 50):
        await w.tick(at(8, m))
    assert _due(svc, w, tz) == ["relationship.digest"]


async def test_preview_still_uses_nothing_up(tmp_path):
    w = World(tmp_path, at(10, 0))
    svc, tz = _bind(w)
    await gather(SimpleNamespace(), at(10, 0), tz, mark=False)
    assert _due(svc, w, tz) == ["relationship.digest"]
