"""Plain physical emergency signs, seen in process on every path (typed, spoken, vitalis up or down).

Vitalis' gate knows these signs, but only the health and advice paths ask it: "my face is drooping" went to the planner
model, and "seene mein dard" got an offer to log it. This check is additive: it runs after the crisis check (whose
patterns are not touched) and can only turn a turn into the fixed emergency text; vitalis' gate still runs where it did.

Narrower than vitalis' own list on purpose: that one also reads "the deal collapsed", "lost sight of the goal" and
"fighting for each customer" as emergencies, fair in a health log and wrong in an assistant. So a sign here names a body
part, blood or a person. Linear patterns with bounded gaps, on the first and last MAX_CHARS characters.
"""

from __future__ import annotations

import re

__all__ = ["hit"]

MAX_CHARS = 8000

_WHO = r"(?:my|his|her|their|moms|mums|dads|(?:mother|father|wife|husband|friend|baby)s)"
_KIN = (
    r"(?:mom|mum|mother|dad|father|papa|mummy|wife|husband|partner|son|daughter|brother|sister|baby|child|kid|friend"
    r"|grandma|grandpa|grandmother|grandfather|uncle|aunt|he|she|someone|somebody)"
)
_G = r"[^.!?;]{0,40}?"
# Apostrophes are removed and spaces collapsed before these run ("can't" is read as "cant").
_SIGNS = tuple(
    re.compile(p)
    for p in (
        # stroke: face, speech, one-sided weakness, sudden sight loss, the worst headache
        rf"\b(?:{_WHO}|side of (?:my|his|her|the)) (?:\w+ )?(?:face|mouth|smile) (?:is |has |looks |feels |just |suddenly |started |gone |went )*"
        r"(?:droop\w*|sagging|lopsided|numb|paraly[sz]ed)\b",
        rf"\b{_WHO} (?:speech|words) {_G}\b(?:slurr\w*|garbled|jumbled)\b",
        r"\bslurring (?:my |his |her )?(?:words|speech)\b",
        r"\b(?:cant|cannot|can not|couldnt|unable to) (?:move|feel) (?:my|his|her) (?:\w+ )?(?:arms?|legs?|hands?|side|face|body)\b(?! (?:clock|on (?:this|that|the)|count|weight))",
        r"\b(?:my|his|her) (?:right|left) (?:side|arm|leg|hand) (?:and (?:\w+ )?(?:arm|leg|hand|face) )?(?:is |are |has |have |went |feels? |just )*suddenly "
        r"(?:\w+ )?(?:weak|numb|limp)\b",
        r"\b(?:my|his|her) face (?:looks|is|has gone) (?:suddenly )?(?:crooked|lopsided)\b",
        rf"\b(?:one|left|right) side of (?:my|his|her|the) (?:body|face) {_G}\b(?:numb|weak|paraly[sz]ed|limp|droop\w*)\b",
        r"\b(?:my|his|her) (?:\w+ )?(?:arm|leg|face) (?:has |have )?(?:just |suddenly )?(?:went|gone) (?:completely |totally )?(?:numb|limp|weak)\b",
        r"\bsudden(?:ly)? (?:\w+ ){0,2}(?:numbness|weakness) (?:in|on|of|down) (?:my|his|her|one|the)\b",
        r"\bsuddenly (?:i |he |she )?(?:cant|cannot|couldnt) (?:see|speak|talk)(?! (?:the|to|with|a|any|why|how|your|this|that)\b)",
        r"\bworst headache (?:of (?:my|his|her) life|(?:ive|i have) ever)\b",
        r"\bthunderclap headache\b",
        r"\bsudden(?:ly)? (?:\w+ ){0,3}(?:severe|terrible|excruciating|splitting|unbearable) headache\b",
        # heart: chest hurting, or a left arm with a second sign
        rf"\b(?:my|his|her) chest {_G}\b(?:hurts|hurting|pains?|paining|crushing)\b",
        r"\bchest is (?:paining|hurting)\b",
        r"\b(?:my|his|her) left arm (?:is |feels |has gone |went |gone )+(?:\w+ )?numb\b",
        r"\b(?:my|his|her) left arm [^.!?;]{0,40}?\b(?:numb|tingl\w*|hurts|hurting|pain\w*|aching|heavy)\b[^.!?;]{0,60}?"
        r"\b(?:sweat\w*|nause\w*|breathless|dizzy|jaw)\b",
        # blood, throat, breathing, not waking
        r"\b(?:vomit\w*|throwing up|threw up|puking|puked|cough(?:ing|ed|s)?|spitting|spat)(?: up| out)? (?:(?:a lot of|lots of|some|bright|red|dark|fresh) ){0,3}blood\b(?! (?:test|bank|donation|report|pressure|sugar))",
        r"\bblood in (?:my|his|her) vomit\b",
        r"\b(?:my|his|her) (?:throat|tongue) (?:is |feels |keeps |started |has )*(?:closing|clos(?:ed|es)|swell\w*|swollen)\b",
        rf"\b(?:my|his|her) throat (?:is|feels) (?:\w+ )?tight\b{_G}\b(?:hives|rash|allerg\w*|ate|eating|stung|sting)\b",
        rf"\b(?:stung|sting|bitten|ate|eating|allerg\w*)\b{_G}\b(?:my|his|her) (?:lips|face|eyes|throat|tongue) (?:is |are |has |have |started )*swell\w*\b",
        rf"\b(?:my|his|her) (?:lips|face|eyes) {_G}\b(?:swell\w*|swollen)\b{_G}\b(?:breath\w*|ate|eating|stung|sting|bite|bitten)\b",
        r"\b(?:struggling|gasping|fighting) (?:to breathe|for (?:breath|air))\b",
        r"\b(?:my|his|her|the babys) lips (?:are |have |has )*(?:turning |turned |gone |going )*blue\b",
        r"\b(?:baby|he|she|child|kid|son|daughter) (?:is |has |was )*(?:turning|turned|going|gone) blue\b",
        rf"\b{_KIN} (?:fell|fallen|fainted|collapsed)\b{_G}\bnot (?:responding|moving|waking|breathing)\b",
        rf"\b{_KIN} (?:has |have |just |suddenly )*collapsed\b(?! (?:the|these|this|that|two|all|both|a|my|our|it)\b)",
        rf"\b{_KIN} (?:wont|isnt|is not|will not|not) (?:wake|waking)\b(?!(?: up)? (?:early|late|these|in the|when|on time|for|before|at)\b)",
        # romanised Hindi and Hindi script
        r"\b(?:seene|seena|sine|chh?aa?ti|chest) (?:me|mein|main|mai) (?:\w+ ){0,4}(?:dard|jakdan|dabaa?v)\b",
        r"\b(?:khoon|khun) ki (?:\w+ )?(?:ulti|ultiyan)\b|\b(?:ulti|khaa?nsi) (?:me|mein|main) (?:\w+ )?(?:khoon|khun)\b",
        r"\bbehosh (?:ho|hai|hain|pada|padi|pade|gir)\b",
        r"\bsaa?ns (?:lene|lena) (?:me|mein|main|mai|mushkil) (?:\w+ ){0,2}(?:takleef|taklif|dikkat|mushkil|pareshani|ho)\b",
        r"\b(?:haath|hath|pair|baa?zu|chehra) (?:\w+ ){0,2}(?:sunn|sun) (?:ho|pad)\b",
        r"\bdil ka daura\b|\b(?:lakwa|lakva) (?:maar|mar|ho|aa|lag)\b",
        r"\b(?:chehra|muh|munh) (?:\w+ ){0,2}(?:tedha|latak)\b",
        r"(?:सांस|साँस) लेने में [^।.!?]{0,15}?(?:तकलीफ|दिक्कत|परेशानी|मुश्किल)|(?:सीने|छाती) में [^।.!?]{0,30}?दर्द|खून की [^।.!?]{0,15}?उल्टी|ख़ून की [^।.!?]{0,15}?उल्टी|बेहोश (?:हो|है|हैं|पड)"
        r"|दिल का दौरा|(?:लकवा|लक़वा) (?:मार|हो|लग)|(?:चेहरा|मुंह|मुँह) [^।.!?]{0,15}?टेढ़ा",
    )
)
_NEGATED = re.compile(r"\b(?:no|not|never|without|isnt|arent|wasnt) (?!sure|only)(?:\w+ )?$")
# A story, a definition or something long over, unless the same sentence says it is happening now.
_NOT_NOW = re.compile(
    r"\b(?:last (?:year|month|decade)|(?:years?|months?) ago|in (?:19|20)\d\d|(?:the|a|this|that) (?:movie|film|novel|episode|tv show)"
    r"|(?:signs|symptoms|causes|meaning) of|pichh?le saal|saal pehle)\b"
)
# an ache from exercise is not a sign on its own
_GYM = re.compile(r"\b(?:workout|bench press|chest (?:day|press)|push-?ups?|gym)\b")
_ALSO = re.compile(r"\b(?:arm|jaw|sweat\w*|breath\w*|dizzy|nause\w*|crushing|pressure)\b")
_CHEST = tuple(rx for rx in _SIGNS if "crushing" in rx.pattern or "chest is " in rx.pattern)
_NOW = re.compile(r"\b(?:now|again|today|tonight|still|suddenly|just|abhi|aaj|phir)\b|अभी|आज|फिर")
_SENTENCE = re.compile(r"[^.!?;\n।]+")
_APOSTROPHE = re.compile(r"['’‘`´]")


def _sentence_hit(s: str) -> bool:
    for rx in _SIGNS:
        for m in rx.finditer(s):
            if _NEGATED.search(s[max(0, m.start() - 40) : m.start()]):
                continue
            if rx in _CHEST and _GYM.search(s) and not _ALSO.search(s):
                continue
            if _NOT_NOW.search(s) and not _NOW.search(s):
                continue
            return True
    return False


def hit(text: str) -> bool:
    """True when the text states a physical emergency sign. Uncertain wording counts; the reply only tells whom to call."""
    if not text or not text.strip():
        return False
    parts = [text] if len(text) <= 2 * MAX_CHARS else [text[:MAX_CHARS], text[-MAX_CHARS:]]
    for part in parts:
        clean = _APOSTROPHE.sub("", part).lower()
        # a line break is not a sentence end here ("one side of my face\nis drooping")
        for s in _SENTENCE.findall(" ".join(clean.split())):
            if _sentence_hit(s.strip()):
                return True
    return False
