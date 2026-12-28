# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls
"""While Jarvis is paused a due reminder is a silent notification, at once, never speech."""

from __future__ import annotations

from dataclasses import replace

from personal_assistant.announce.models import Action
from personal_assistant.announce.policy import decide

from .helpers import cand, facts


def test_reminder_notifies_instead_of_speaking():
    c, f = cand(importance=3), facts()
    assert decide(c, f).action == Action.SPEAK
    d = decide(c, replace(f, voice_paused=True))
    assert d.action == Action.NOTIFY and d.reason == "Jarvis is paused"
    assert decide(c, replace(f, voice_paused=True, turn_active=True)).action == Action.NOTIFY


def test_suggestions_wait():
    d = decide(replace(cand(), suggestion=True), replace(facts(), voice_paused=True))
    assert d.action == Action.WAIT
