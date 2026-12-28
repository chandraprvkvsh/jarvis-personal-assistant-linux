"""Kind words for a plain stressed, anxious or lonely remark.

"I've been really anxious all week" and "mujhe bahut tension ho rahi hai" were answered with open tasks, invented data and
a card to start an app when Project Wellbeing was not running. Such a remark, standing alone, now gets these fixed words:
no model, no task, no card. It ADDS to the safety layers: the crisis checks (agent/crisis.py, the gentle check, the second
look) run first and unchanged, and Project Wellbeing still answers when it is up.

ALL WORDING HERE: needs maintainer review."""

from __future__ import annotations

import re

from personal_assistant.agent import crisis

MAX_CHARS = 200
MAX_WORDS = 22

EN = (
    "That sounds hard, and I'm glad you said it. You don't have to sort everything out right now. If it helps, breathe out "
    "slowly a few times, or step away for five minutes. If you want, tell me what is weighing on you most. And if it ever "
    "feels like too much to carry, please reach out to someone you trust, a doctor or a helpline."
)
HI = (
    "Yeh sach mein mushkil lagta hai, aur achha kiya ki aapne bataya. Abhi sab kuch theek karna zaroori nahi hai. Chahein "
    "toh kuch baar dheere se saans chhodiye, ya paanch minute ka break lijiye. Agar mann ho toh bataiye ki sabse zyada kis "
    "baat ka bojh hai. Aur agar kabhi yeh bahut zyada lage, toh kisi apne se, doctor se ya helpline se zaroor baat kijiye."
)

_FEEL_EN = (
    r"(?:anxious|stressed(?: out)?|overwhelmed|burn(?:ed|t) out|panicky|tense|lonely|sad|depressed|miserable|"
    r"worried|nervous|on edge|low|down)"
)
_DEGREE = r"(?:(?:really|so|very|quite|pretty|too|a bit|a little|kind of|just|always|constantly|super|extremely|all) ){0,3}"
_WHEN = (
    r"(?:[ ,]{1,2}(?:all (?:day|week|month|night|the time)|today|lately|recently|right now|these days|this (?:week|month|morning|evening)|"
    r"since \w+(?: \w+)?|again|tonight|and (?:tired|sad|alone|lonely|anxious|stressed|low|tense)|about everything|jarvis)){0,3}"
)
_EN = re.compile(
    rf"^(?:(?:jarvis|hey|honestly|ugh|man|well|so|today|lately)[ ,]{{1,2}}){{0,3}}(?:(?:i'm|im|i am|i feel|i felt|i've been|ive been|i have been|"
    rf"i'm feeling|im feeling|i am feeling|i've been feeling|ive been feeling|i keep feeling|feeling|been) {_DEGREE}{_FEEL_EN}"
    rf"|(?:i have|i've got|i'm having|i get) {_DEGREE}(?:a lot of |so much |much |bad |terrible )?(?:anxiety|stress)"
    rf"|(?:my )?(?:anxiety|stress) (?:is|has been) {_DEGREE}(?:bad|high|terrible|awful|a lot|too much|through the roof)){_WHEN}$"
)
_HI = re.compile(
    r"^(?:(?:jarvis|yaar|aaj|aajkal|kal se|abhi|bhai|haan)[ ,]{1,2}){0,3}(?:(?:mujhe|mujhko|main|mai|mein|mera mann)[ ,]{1,2})?"
    r"(?:(?:aaj|aajkal|abhi|bahut|bohot|bahot|kaafi|thoda|thodi|itni|itna|zyada|hi|kuch din se) ){0,4}"
    r"(?:(?:tension|ghabrahat|stress|anxiety|chinta|bechaini|akelapan)(?: (?:si|bahut|zyada))?(?: mehsoos)? (?:ho rahi|ho raha|ho rha|ho rhi|hai|hoti|lag rahi|lag raha|mein)"
    r"|(?:pareshan|udaas|udas|dukhi|akela|akeli|stressed|anxious)(?: (?:sa|si))?(?: (?:feel|mehsoos))?(?: (?:hoon|hun|hu|ho gaya|ho gayi|lag raha|lag rahi|kar raha|kar rahi))?)"
    r"(?: (?:hai|hoon|hun|hu|yaar|aajkal|aaj|abhi))*$"
)
_DEVANAGARI = re.compile(
    r"^(?:मुझे |मैं )?(?:(?:आज|आजकल|अभी|बहुत|काफी|थोड़ी|थोड़ा) ){0,4}"
    r"(?:(?:टेंशन|टेन्शन|घबराहट|चिंता|बेचैनी|स्ट्रेस) (?:हो रही|हो रहा|है)(?: है)?|(?:परेशान|उदास|दुखी|अकेला|अकेली)(?: (?:हूँ|हूं|महसूस कर रहा हूँ|महसूस कर रही हूँ|लग रहा है))?)$"
)


def with_help(words: str) -> str:
    """The kind words with the crisis card's own helpline sentence for the user's region (crisis audit, finding 8):
    fixed words cannot set off the check on the model's reply, so they carry the numbers themselves."""
    return f"{words} {crisis.help_sentence(crisis.safety_region())}"


def without_fixed(text: str) -> str:
    """`text` without these fixed replies and the line said before an unscreened answer, for the check that reads a
    model's reply as a crisis: they hold a helpline and a number by design. Everything else in `text` is still read."""
    if len(text) < len(EN) and crisis.NOT_CHECKED_LEAD not in text:
        return text  # a streamed word: never read the region setting for each of them
    for line in (with_help(EN), with_help(HI), crisis.not_checked_line(crisis.safety_region())):
        text = text.replace(line, "")
    return text


def reply(text: str) -> str | None:
    """The fixed words for a remark that is ONLY such a feeling; None for a question, a request or anything with more in
    it (work, another person, a reason): those keep the paths they had."""
    if len(text) > MAX_CHARS or "?" in text:
        return None
    low = " ".join(text.lower().replace("\u2019", "'").split()).strip(" .!,।…")
    if not low or len(low.split()) > MAX_WORDS:
        return None
    if _HI.match(low) or _DEVANAGARI.match(low):
        return HI
    return EN if _EN.match(low) else None
