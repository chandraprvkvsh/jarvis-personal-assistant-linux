"""A deterministic, conservative privacy detector for the routing model step.

The routing model sees the current utterance only. With the user's health or relationship consent off, a message may go
to it only when it is PLAINLY impersonal: the old rule looked for a first-person word, and a message about someone else
("she skipped the insulin again"), about a body or a feeling with no pronoun ("is the swelling around the ankle bad"),
or pointing at something the message does not name ("can you move it to after the physio") went to the model. Doubt
means private: a false positive only costs the model step (the rules answer, or the user gets one question).

Three cues, each a plain word list (linear patterns, bounded input):
- `private_words`: health, body, medicine, food/drink habits, sleep, feelings, grief, family and relationships, in
  English and romanised Hindi;
- `person_pointer`: he / she / they and their forms, Hinglish uska / unka / usko ...: the message is about a person;
- `object_pointer`: it / that / this / those / the same / the usual / wo wala ...: the message points at something it
  does not name, which a model that sees one message cannot resolve either.
"""

from __future__ import annotations

import re

__all__ = [
    "object_pointer",
    "pointer_command",
    "person_pointer",
    "plainly_impersonal",
    "private_looking",
    "private_words",
]

MAX_CHARS = 1200

_PRIVATE = re.compile(
    # care, clinicians, medicine
    r"\b(?:doctors?|dr|clinic|hospital|nurse|physio\w*|therap\w*|counsel+or\w*|counsel+ing|psychiatr\w*|psycholog\w*"
    r"|cardiolog\w*|dermatolog\w*|dentist|gyn\w*|paediatric\w*|pediatric\w*|pharmac\w*|prescri\w*|meds|medic\w*|pills?"
    r"|tablets?|capsules?|syrup|ointment|inhaler|insulin|antibiotics?|painkillers?|dose|doses|dosage|vaccin\w*|injections?"
    r"|surgery|stitches|biopsy|mri|x-?rays?|ecg|scan report|blood (?:test|work|report|sugar|pressure)|test results?|lab results?|reports? came"
    # body and symptoms
    r"|fever|cough\w*|flu|rash\w*|pain\w*|aches?|aching|sore|swell\w*|swollen|lumps?|injur\w*|sprain\w*|fractur\w*"
    r"|bleed\w*|bruis\w*|wounds?|infection|itch\w*|nause\w*|vomit\w*|diarrh\w*|constipat\w*|migraines?|headaches?"
    r"|dizz\w*|faint\w*|symptoms?|diagnos\w*|bp|cholesterol|thyroid|diabet\w*|sugar (?:level|reading)s?|glucose|asthma"
    r"|allerg\w*|period|periods|menstru\w*|cramps?|pms|pregnan\w*|fertil\w*|ovulat\w*|contracept\w*|sex\w*|libido"
    r"|heart|chest|breath\w*|kidneys?|liver|lungs?|bladder|urine|bowels?|knees?|ankles?|wrists?|stomach|belly|skin|hair ?fall|hair loss|acne|weight|bmi|calories"
    r"|diet\w*|fasting|binge\w*|purg\w*|anorex\w*|bulim\w*|sleep\w*|slept|asleep|insomnia|nightmares?|naps?|tired\w*|exhaust\w*"
    r"|fatigue\w*|energy levels?|alcohol|drunk|drinking|hangover|wine|beer|whisk(?:e)?y|vodka|smok\w*|cigarett\w*|vap(?:e|ing)"
    r"|weed|cannabis|drugs?|addict\w*|relapse\w*|sober\w*|rehab"
    # feelings
    r"|feel\w*|felt|emotion\w*|mood\w*|sad\w*|cry\w*|cried|tears|lonely|loneliness|empty|numb|hopeless\w*|worthless"
    r"|guilt\w*|ashamed|shame|anxi\w*|panic\w*|worr\w*|stress\w*|overwhelm\w*|burn(?:t|ed)? ?out|depress\w*|grie(?:f|v\w*)"
    r"|mourn\w*|funeral|passed away|angry|anger|rage|upset|hurt\w*|scared|afraid|fear\w*|trauma\w*|insecur\w*|jealous\w*"
    r"|heartbroken|miss (?:him|her|them)"
    # relationships and family
    r"|wife|husband|partner|girlfriend|boyfriend|fianc\w*|spouse|ex|marriage|married|divorce\w*|break ?up|broke up"
    r"|dating|crush|affair|cheat\w*|fight\w*|argu\w*|mom|mum|mother|mummy|dad|father|papa|parents?|kids?|child|children"
    r"|son|daughter|baby|toddler|sister|brother|siblings?|grand(?:ma|pa|mother|father|parents?)|in-?laws?|family|roommate"
    r"|maa|bhai|behen|didi|bhaiya|dost|biwi|pati|patni|beta|beti|saas|sasur|nana|nani|dada|dadi"
    # romanised Hindi: health and feelings
    r"|dawai|dawa|tabiyat|tabeeyat|bimar\w*|bukhar|dard|khansi|zukam|neend|thakan|thak\w*|udaas\w*|dukhi|akel\w*"
    r"|pareshan\w*|tension|gussa|rona|ro (?:rahi|raha|rahe)|ghabra\w*|chinta|sharab|daru|jhagd\w*|ladai)\b",
    re.I,
)
_PERSON = re.compile(
    r"\b(?:he|she|him|her|his|hers|himself|herself|they|them|their|theirs|themselves|he's|she's|they're"
    r"|uska|uski|uske|usko|usse|unka|unki|unke|unko|unse|woh|vo|voh)\b",
    re.I,
)
_OBJECT = re.compile(
    r"\b(?:it|its|that|this|those|these|same|usual|wo wala|woh wala|ye wala|yeh wala|wahi|vahi|isko|iska|iski|iske"
    r"|the (?:last|other|first|second|next) one|that one|this one)\b",
    re.I,
)
_FIRST = re.compile(
    r"\b(?:i|i'm|im|i've|i'd|i'll|me|my|mine|myself|we|our|ours|us|mera|meri|mere|mujhe|mujhse|mujhko|main|mai|maine"
    r"|hum|humara|humari|hamara|hamari|apna|apni|apne)\b",
    re.I,
)
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")


def _t(text: str) -> str:
    return (text or "")[:MAX_CHARS]


def private_words(text: str) -> bool:
    return _PRIVATE.search(_t(text)) is not None


def without_private_words(text: str) -> str:
    return _PRIVATE.sub(" ", _t(text))


def person_pointer(text: str) -> bool:
    return _PERSON.search(_t(text)) is not None


# the expletive "it" and a time word point at nothing: "is it okay to take Sunday off this week", "it's worth asking"
_DUMMY_IT = re.compile(
    r"\b(?:(?:is|was|will|would|isn't|wasn't) it(?: be)?|it(?:'s| is| was| would be| will be))"
    r" (?=(?:ok|okay|fine|worth|possible|true|better|wise|smart|safe|bad|good|legal|allowed|too late|too early|a good idea"
    r"|likely|common|normal|hard|easy|cheaper|faster|raining|going to rain)\b)"
    # a time, not a pointer: "this week", "that evening", "these days"
    r"|\b(?:this|that|these|those) (?=(?:week|weekend|weeks|month|months|year|morning|afternoon|evening|night|time"
    r"|quarter|sprint|days|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b)",
    re.I,
)


def object_pointer(text: str) -> bool:
    return _OBJECT.search(_DUMMY_IT.sub(" ", _t(text))) is not None


def private_looking(text: str) -> bool:
    """A health / feeling / relationship word, a person pointer, or Hindi script (not read word by word here)."""
    t = _t(text)
    return private_words(t) or person_pointer(t) or _DEVANAGARI.search(t) is not None


def plainly_impersonal(text: str) -> bool:
    """True only when NOTHING in the message may be about the user or someone they know: no private word, no person or
    object pointer, no first-person word, no Hindi script. The caller adds its own checks (Hinglish, log verbs, length)."""
    t = _t(text)
    return not (private_looking(t) or object_pointer(t) or _FIRST.search(t) is not None)


_POINTER_COMMAND = re.compile(
    r"^(?:(?:hey |ok |okay )?jarvis,? )?(?:(?:can|could|would) you |please |pls |just |um |uh )*"
    r"(?:move|put|push|shift|change|set|do|cancel|mark|make|redo|repeat|drop|delete|remove|reschedule|postpone|book)"
    r" (?:it|that|this|those|them|these|that one|this one|the usual(?: one)?|the same(?: one)?|the other one)\b",
    re.I,
)


def pointer_command(text: str) -> bool:
    """A command whose object is only a pointer ("move it to after the physio", "put that one where the old one was")."""
    return _POINTER_COMMAND.search(_t(text).strip()) is not None
