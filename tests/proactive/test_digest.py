# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""The daily digest: deterministic text from plain data, consent for private areas, defensive sources, no model."""

from __future__ import annotations

import ast
import re
import sys
import types
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.proactive.digest import BalanceItem, Digest, DigestSources, build_digest

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 22, 8, 30, tzinfo=IST).timestamp()
PKG = Path(__file__).resolve().parents[2] / "src" / "personal_assistant" / "proactive"


def full_sources(**kw):
    base = dict(
        tz=IST,
        tasks=[
            {"title": "Send the investor update", "priority": 1},
            {"title": "Review pull requests", "priority": 2},
            {"title": "Book flights", "priority": 3},
            {"title": "Tidy the garage", "priority": 4},
        ],
        reminders=[{"title": "Call the accountant", "due_utc": int(NOW + 3 * 3600)}],
        blocks=[{"title": "Deep work", "start_local": "2026-12-22 10:00"}],
        balance=[BalanceItem("Deep work blocks", 2, 4, "startup", True)],
        pipeline=["3 open deals (1 lead, 2 with a proposal)"],
        rituals=[
            types.SimpleNamespace(kind="weekly", text="Plan the week", priority=1, category="general", id="w")
        ],
        finished_yesterday=2,
        held_labels={"focus limit": 2},
    )
    base.update(kw)
    return DigestSources(**base)


def test_full_digest_is_spoken_plain_sentences_under_the_cap():
    d = build_digest(NOW, full_sources())
    assert isinstance(d, Digest) and d.speak_text == d.text
    assert d.word_count == len(d.text.split()) <= 120
    assert d.text.startswith("Good morning.")
    assert "Send the investor update, Review pull requests and Book flights" in d.text
    assert "Tidy the garage" not in d.text  # top three only
    assert "Call the accountant at 11:30 am" in d.text
    assert "Deep work at 10 am" in d.text
    assert "deep work blocks 2 of 4" in d.text.lower()
    assert "3 open deals" in d.text and "Plan the week" in d.text
    assert "finished 2" in d.text and "2 focus limits" in d.text
    assert not re.search(r"[*#`\[\]{}<>|]", d.text)  # nothing a speaker would read out as markup


def test_text_never_exceeds_cap_even_with_huge_inputs():
    big = full_sources(
        tasks=[{"title": "word " * 30, "priority": i} for i in range(9)],
        reminders=[{"title": "long " * 30, "due_utc": int(NOW + i * 600)} for i in range(9)],
        blocks=[{"title": "block " * 30, "start_local": "10:00"} for _ in range(9)],
        rituals=[
            types.SimpleNamespace(kind="k", text="ritual " * 30, priority=i, category="general", id=str(i))
            for i in range(9)
        ],
    )
    assert build_digest(NOW, big).word_count <= 120


def test_empty_day_is_one_calm_sentence():
    d = build_digest(NOW, DigestSources(tz=IST))
    assert d.empty and d.text == "Good morning, your day looks clear." and d.word_count == 6
    assert build_digest(
        NOW,
        full_sources(
            tasks=[],
            reminders=[],
            blocks=[],
            balance=[],
            pipeline=[],
            rituals=[],
            finished_yesterday=0,
            held_labels={},
        ),
    ).empty


def test_missing_sources_are_skipped_without_apology():
    d = build_digest(
        NOW, DigestSources(tz=IST, reminders=[{"title": "Call mum", "due_utc": int(NOW + 7200)}])
    )
    assert d.text.startswith("Good morning.") and "Call mum" in d.text
    for word in ("unavailable", "not reachable", "sorry", "could not", "missing", "no data"):
        assert word not in d.text.lower()
    assert [s for s, _ in d.sections] == ["reminders"]


def test_on_demand_digest_later_in_the_day_uses_a_neutral_greeting():
    afternoon = datetime(2026, 12, 22, 15, 0, tzinfo=IST).timestamp()
    assert build_digest(afternoon, DigestSources(tz=IST, finished_yesterday=1)).text.startswith(
        "Here is your digest."
    )


def test_health_and_relationship_counts_need_the_owner_s_private_switch():
    bal = [
        BalanceItem("Exercise sessions", 1, 3, "health", True),
        BalanceItem("Relationship time", 2, 2, "relationship", True),
        BalanceItem("Deep work blocks", 2, 4, "startup", True),
    ]
    off = build_digest(NOW, full_sources(balance=bal, speak_private=False))
    assert (
        "exercise" not in off.text.lower() and "relationship" not in off.text.lower() and not off.has_private
    )
    only_health = build_digest(NOW, full_sources(balance=bal[:1], speak_private=False))
    assert "balance" not in only_health.text.lower()  # nothing allowed: the section is simply absent
    on = build_digest(NOW, full_sources(balance=bal[:1], speak_private=True))
    assert "exercise sessions 1 of 3" in on.text.lower() and on.has_private
    assert "exercise" not in on.generic_text.lower()  # guests / speakers: never private


def test_private_ritual_prompts_follow_the_same_rule():
    r = [
        types.SimpleNamespace(
            kind="date",
            text="Plan something for your anniversary",
            priority=1,
            category="relationship",
            id="a",
        ),
        types.SimpleNamespace(kind="weekly", text="Plan the week", priority=2, category="general", id="b"),
    ]
    off = build_digest(NOW, full_sources(rituals=r, speak_private=False))
    assert "anniversary" not in off.text and "Plan the week" in off.text
    assert "anniversary" in build_digest(NOW, full_sources(rituals=r, speak_private=True)).text


def test_generic_text_has_counts_and_no_titles():
    d = build_digest(NOW, full_sources())
    assert d.has_names and "investor" not in d.generic_text and "accountant" not in d.generic_text
    assert re.search(r"3 tasks", d.generic_text) and "1 reminder" in d.generic_text


def test_anxious_dynamic_lines_are_dropped():
    r = [
        types.SimpleNamespace(
            kind="k", text="You are behind on your streak", priority=1, category="general", id="x"
        )
    ]
    d = build_digest(NOW, full_sources(rituals=r, pipeline=["2 follow-ups: 2 overdue"]))
    for bad in ("behind", "streak", "overdue"):
        assert bad not in d.text.lower()


@dataclass
class _P:
    kind: str
    text: str
    priority: int
    category: str
    id: str


@pytest.mark.anyio
async def test_gather_survives_a_missing_rituals_module_and_every_failing_source(monkeypatch):
    from personal_assistant.proactive import sources

    class Boom:
        def __getattr__(self, name):
            async def f(*a, **k):
                raise RuntimeError("down")

            return f

    monkeypatch.setitem(sys.modules, "personal_assistant.rituals", None)  # import raises ImportError
    env = types.SimpleNamespace(momentum=Boom(), business_hub=Boom(), balance=Boom())
    s = await sources.gather(env, NOW, IST)
    assert s.tasks is None and s.reminders is None and s.rituals is None and s.balance is None
    assert build_digest(NOW, s).empty
    s2 = await sources.gather(None, NOW, IST)  # no environment at all
    assert build_digest(NOW, s2).empty


@pytest.mark.anyio
async def test_gather_uses_the_bound_rituals_service_with_a_datetime(monkeypatch):
    import personal_assistant.rituals as rituals_pkg
    from personal_assistant.proactive import sources

    seen = []

    class Svc:
        def select_today(self, now=None, **kw):
            seen.append((now, kw))
            return [_P("weekly", "Plan the week", 1, "general", "w")]

    monkeypatch.setattr(rituals_pkg, "_default", Svc())
    s = await sources.gather(None, NOW, IST)
    assert [p.text for p in s.rituals] == ["Plan the week"]
    ((now, kw),) = seen
    assert (
        isinstance(now, datetime) and now.tzinfo is not None and now.timestamp() == NOW
    )  # D-E5-6: never a float
    assert kw == {}  # composition selects; the announcer marks only after delivery


def test_digest_modules_import_no_model_client():
    banned = (
        "anthropic",
        "openai",
        "httpx",
        "personal_assistant.llm",
        "personal_assistant.agent",
        "personal_assistant.adapters",
    )
    for name in ("digest.py", "templates.py", "wording.py", "policy.py", "gate.py", "settings.py"):
        tree = ast.parse((PKG / name).read_text())
        for node in ast.walk(tree):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            for m in mods:
                assert not m.startswith(banned), f"{name} imports {m}"


def test_digest_is_deterministic():
    assert build_digest(NOW, full_sources()).text == build_digest(NOW, full_sources()).text
