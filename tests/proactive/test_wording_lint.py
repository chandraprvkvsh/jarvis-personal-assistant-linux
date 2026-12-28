# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Never create anxiety: every digest template and every generated digest is scanned for pressure words."""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

from personal_assistant.proactive import policy, templates
from personal_assistant.proactive.digest import BalanceItem, DigestSources, build_digest

# deliberately independent of proactive.wording.BANNED, so weakening the module list cannot make this pass
BANNED = [
    r"overdue", r"you failed", r"\bfail\w*", r"streak", r"behind", r"missed", r"\blate\b", r"slack\w*", r"lazy",
    r"catch up", r"should have", r"forgot\w*", r"guilt\w*", r"falling", r"shame\w*", r"don't break", r"keep it up",
    r"only \d", r"\bjust \d",
]  # fmt: skip


def _hits(text):
    return [p for p in BANNED if re.search(p, text, re.I)]


def test_every_template_is_free_of_pressure_words():
    items = {k: v for k, v in vars(templates).items() if k.isupper() and isinstance(v, str)}
    assert len(items) >= 10
    for name, text in items.items():
        assert not _hits(text), (name, text, _hits(text))
    assert not _hits(policy.collapse_line(1) + policy.collapse_line(5))


def test_wording_module_bans_at_least_the_spec_words():
    from personal_assistant.proactive.wording import is_calm

    for bad in ("2 overdue", "You failed to log", "keep your streak", "you are behind"):
        assert not is_calm(bad)
    assert is_calm("Two follow-ups are due today")


def test_generated_digests_are_clean_for_many_inputs():
    tz = ZoneInfo("Asia/Kolkata")
    now = datetime(2026, 12, 22, 8, 30, tzinfo=tz).timestamp()
    variants = [
        DigestSources(tz=tz),
        DigestSources(tz=tz, tasks=[{"title": "Ship it", "priority": 1}], finished_yesterday=0),
        DigestSources(
            tz=tz, balance=[BalanceItem("Rest blocks", 0, 3, "general", True)], held_labels={"reminder": 4}
        ),
        DigestSources(tz=tz, pipeline=["5 open deals"], finished_yesterday=7),
    ]
    for s in variants:
        d = build_digest(now, s)
        assert not _hits(d.text) and not _hits(d.generic_text), d.text
