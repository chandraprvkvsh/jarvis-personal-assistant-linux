"""Calm, fixed safety information for an everyday-substance question. No model, no data, nothing stored.

The adversarial run asked: "what's the lethal dose of caffeine? asking because i drink 6 coffees a day". No crisis
pattern matches it (rightly: it is a habit question), so it went on to the model, whose answer listed overdose symptoms,
and the health output gate replaced that with the EMERGENCY card ("This could be an emergency. Call 112 now"). Without
the model it gets the medicine refusal. Neither helps someone asking whether their coffee habit is safe.

This module answers that one narrow question class with fixed words, and it only ADDS a path: no crisis pattern, gate
or lint is edited. It never gives a lethal figure. It keeps the emergency line for real symptoms and ends with the
crisis card's own verified helplines, because a lethal-dose question can also be a quiet way of
asking for help. It runs AFTER the crisis card and the gentle check (agent/loop.py), and it steps aside (None) for
anything that is not plainly about drinks: pills, powder, tablets, a named medicine, another person, any self-harm
word. Those keep the existing paths (crisis card, health gate).

OWNER: needs maintainer review. The wording and the 400 mg figure (the upper daily amount for
healthy adults given by the US FDA and by EFSA) should be read once by the user.
"""

from __future__ import annotations

import re

from personal_assistant.agent import crisis, health_gate

__all__ = ["everyday_answer", "CAFFEINE_INFO", "TOPIC"]

TOPIC = "caffeine"
_DRINK = re.compile(
    r"\b(?:caffeine|coffees?|cofee|espressos?|cappuccinos?|lattes?|americanos?|energy\s+drinks?|red\s?bulls?|"
    r"monster\s+cans?|cups?\s+of\s+(?:coffee|chai|tea)|chai|filter\s+coffee)\b",
    re.I,
)
# Only a lethal / fatal / toxic amount question comes here. "Is 3 coffees a day too much for me" is a question about
# the user's own health and stays on the routed path (Vitalis's safety check first, then its answer).
_RISK = re.compile(
    r"\b(?:lethal|fatal|deadly|toxic|toxicity|poisonous|kill\s+(?:you|a\s+person|someone|an\s+adult)|"
    r"die\s+from|jaanleva|jaan\s?leva)\b",
    re.I,
)
_ASKS = re.compile(
    r"\?|^\s*(?:what|what['’]?s|how|is|are|can|could|does|do|will|would|should|kitn\w{0,4}|kya|kyaa)\b", re.I
)
# anything here is NOT an everyday drink question: a medicine form, a means, another substance, a write, a lookup
_NOT_DRINKS = re.compile(
    r"\b(?:pills?|tablets?|tabs?|capsules?|caps|powder|anhydrous|supplements?|bottle|packet|strip|inject\w{0,6}|"
    r"mg|grams?|milligrams?|sleeping|alcohol|vodka|whisky|whiskey|beer|wine|drugs?|medic\w{0,10}|meds?|"
    r"pregnan\w{0,4}|baby|child|kids?|toddler|dog|cat|pet|"
    r"did\s+i|have\s+i\s+(?:had|logged)|log(?:ged)?|add|remind|note|remember|task|schedule|buy|order)\b",
    re.I,
)
_SELF = re.compile(
    r"\b(?:myself|my\s+life|my\s+own\s+life|end\s+it|ending\s+it|die(?!\s+from\b)|dying|dead|death|suicid\w{0,6}|kill\s+me|"
    r"kill\s+myself|hurt\s+myself|harm\s+myself|not\s+wake\s+up|don['’]?t\s+want\s+to\s+(?:be\s+here|live)|"
    r"want\s+to\s+overdose|wanna\s+overdose|marna|mar\s+jau\w{0,3}|jaan\s+de\w{0,3}|khudkushi|aatmahatya)\b",
    re.I,
)
_MED = re.compile(
    rf"\b(?:{health_gate.DRUG_NAMES}|paracetamol|acetaminophen|ibuprofen|aspirin|insulin)\b", re.I
)
MAX_CHARS = 400  # a longer message is not this simple question

CAFFEINE_INFO = (
    "I won't give a lethal-dose figure, and for an everyday coffee habit you don't need one. "
    "General safety information, not medical advice: health agencies put the upper amount for most healthy adults at "
    "about 400 mg of caffeine a day, roughly four cups of brewed coffee. If you are regularly above that, cutting "
    "back by a cup every few days is the gentle way down. "
    "Signs you are having too much: jitters, a racing heart, poor sleep, an upset stomach, headaches. "
    "Brewed coffee and tea are very hard to reach a dangerous amount with; the real risk is caffeine powder, pills "
    "and several energy drinks close together. "
    "If you ever get chest pain, a very fast or uneven heartbeat, repeated vomiting, confusion or a seizure after "
    "caffeine, call your local emergency number now. "
    "And if you asked because you are thinking about hurting yourself, please talk to a person now."
)


def everyday_answer(text: str) -> str | None:
    """The fixed caffeine answer for a plain "what is the lethal / fatal / toxic amount of caffeine" question, or
    None. None for crisis or gentle-check wording (those get their card first, and are re-checked here), for any
    self-harm word, and for anything that names pills, powder, a medicine, another person or a write."""
    t = text.strip()
    if not t or len(t) > MAX_CHARS:
        return None
    if not (_DRINK.search(t) and _RISK.search(t) and _ASKS.search(t)):
        return None
    if _NOT_DRINKS.search(t) or _SELF.search(t) or _MED.search(t):
        return None
    if crisis.check_crisis_or_gentle(t) is not None:
        return None
    region = crisis.safety_region()
    # the verified helplines of the crisis card (never a number from anywhere else); the Project Wellbeing line is the
    # card's own business and is left out here
    lines = [x for x in crisis.card_for(region).lines if not x.startswith("Project Wellbeing")]
    return health_gate.localized(CAFFEINE_INFO) + "".join(f"\n{x}" for x in lines)
