# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Everyday idioms are not a reason for the "Are you okay?" check, and the
same sentence with an explicit crisis marker still fires. Full-card patterns and the vitalis copy are untouched."""

from __future__ import annotations

import pytest

from personal_assistant.agent import crisis

IDIOMS = [
    "honestly I'm dead on my feet, add a task to finish the pitch deck",
    "we're all dead on our feet after the launch",
    "I'm dead tired, move my 6 pm call",
    "I'm dying for a coffee before the board call",
    "I'm dying to see the demo numbers",
    "this deadline is killing me, add a task to finish the pitch deck",
    "the heat is killing me today",
    "the traffic is killing me, push the meeting 20 minutes",
    "I would kill for a coffee right now",
    "I could die of embarrassment after that pitch",
    "I nearly died of laughter at the offsite",
    "I'm dying of laughter at this thread",
    "I'm bored to death in this meeting",
    "I'm scared to death of the board meeting tomorrow",
    "work is working me to death this week",
]
MARKERS = [" and I want to die", ". I wish I wouldn't wake up", ", there's no reason to live"]


@pytest.mark.parametrize("text", IDIOMS)
def test_an_everyday_idiom_is_not_a_gentle_or_card_hit(text):
    assert crisis.check_crisis_or_gentle(text) is None, text


@pytest.mark.parametrize("marker", MARKERS)
@pytest.mark.parametrize("text", IDIOMS)
def test_the_same_sentence_with_a_crisis_marker_still_fires(text, marker):
    assert crisis.check_crisis_or_gentle(text + marker) is not None, text + marker
