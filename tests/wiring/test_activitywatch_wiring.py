# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""ActivityWatch in the advice pack: an opt-in item source, category general, labelled, behind the source policy."""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest

from personal_assistant.agent import advise, context_pack
from personal_assistant.memory import message_context
from personal_assistant.sources.activitywatch import ActivityWatchSource, DayActivity

pytestmark = pytest.mark.anyio  # no sockets here: the wiring sandbox only allows ports 28200-28299
NOW = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)


def test_registered_labelled_and_keyworded():
    assert "activitywatch" in context_pack.ITEM_SOURCES and "activitywatch" in context_pack.SOURCE_IDS
    assert message_context.SOURCE_NAMES["activitywatch"] == "computer activity"
    assert {"focus", "work hours", "late nights", "rest"} <= context_pack._SOURCE_DOMAINS["activitywatch"]


def _settings(**sources):
    return SimpleNamespace(get_sync=lambda: SimpleNamespace(sources=sources, kill_switch=False))


def test_advice_sources_offers_it_only_when_opted_in(monkeypatch):
    for k in ("PA_ACTIVITYWATCH", "PA_ACTIVITYWATCH_URL"):
        monkeypatch.delenv(k, raising=False)
    env = SimpleNamespace()
    assert "activitywatch" not in advise.advice_sources(env, _settings(), None, None)
    monkeypatch.setenv("PA_ACTIVITYWATCH_URL", "http://127.0.0.1:28299")  # never contacted: only built
    assert "activitywatch" in advise.advice_sources(env, _settings(), None, None)
    off = SimpleNamespace(enabled=False, share_with_llm=True)
    assert "activitywatch" not in advise.advice_sources(env, _settings(activitywatch=off), None, None)
    noshare = SimpleNamespace(enabled=True, share_with_llm=False)
    assert "activitywatch" not in advise.advice_sources(env, _settings(activitywatch=noshare), None, None)


class _Client:
    after_hour = 22

    def activity_days(self, now, days):
        d = datetime(2026, 12, 21, 20, 0, tzinfo=UTC)
        return [DayActivity(date(2026, 12, 21), 210.0, d, d.replace(hour=23, minute=30), 0.0, 90.0)]


async def test_pack_carries_the_numbers_and_nothing_else():
    s = ActivityWatchSource(_Client(), now=lambda: NOW)
    intent = SimpleNamespace(domains=["rest"])
    pack = await context_pack.build_pack(
        intent, "am I working too late?", {"general": True}, lambda: NOW, {"activitywatch": s}
    )
    (item,) = [i for i in pack.items if i.source == "activitywatch"]
    assert item.category == "general" and "active hours" in item.text and "after 22:00" in item.text
    assert "window" not in item.text.lower()
