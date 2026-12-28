"""Whether a transcript has any ordinary English word in it.

The English-only recogniser sometimes writes Hindi speech as confident, well-formed nonsense: "Hey Jarvis, Muthe Jinan
Hehe." for "mujhe jeena nahi hai" scored above the doubt threshold with normal tokens per word, so the multilingual model
was never asked and the crisis line reached the planner as noise. A sentence of two or more words with none of the common
English words below (the wake words do not count) is treated as not English, and the second model is asked.

A real English sentence of two or more words that has none of these words is rare (a bare name, "Priya Raghavan"); the
only cost there is the second reading. Measured numbers:."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_WAKE = frozenset({"hey", "hi", "ok", "okay", "jarvis"})
COMMON = frozenset(
    """
    a about above add added after again all almost also always am an and any anything are around as ask at away back be
    because been before being best better between big book both bring but buy by call called can can't cancel change check
    close come could create day days did do does doing don't done down due each email end even evening every everything
    few find finish first five for four from get give go going good got great had half has have he hello help her here
    him his hour hours how i i'd i'll i'm i've if in into is it it's its just keep know last later least left let let's
    like list little log long look made make many mark may me meeting minute minutes month more morning most much must my
    need never new next night no none not note nothing now of off on once one only open or other our out over own pay
    people please put read ready really remember remind reminder right said same save say search second see send set she
    should show since six so some something soon start still stop sure take task tasks tell ten than thank thanks that
    that's the their them then there these they thing things think this those three time to today tomorrow tonight too
    turn two under until up us use very want was we week well went were what what's when where which while who why will
    with without work would write year yes yesterday yet you your
    alive bye confirm die feel hello kill life live morning myself never mind nevermind sorry worth yourself
    ahead later nope sir skip sure yeah yep
    """.split()
)


def no_english(text: str) -> bool:
    """Two or more words (besides the wake words) and not one common English word among them."""
    words = [w for w in _WORD.findall((text or "").lower()) if w not in _WAKE]
    return len(words) >= 2 and not any(w in COMMON for w in words)
