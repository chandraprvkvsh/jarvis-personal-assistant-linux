"""Intent classifier for the advice layer (ADVICE-DESIGN section 1).

`classify(text, history, model)` decides what the user is doing: CRISIS, COMMAND (a fixed router command), LOG, ASK,
ADVISE, REMIND, CHAT, CLARIFY, NOOP (a refusal or negation: never a write) or OTHER (nothing matched; the existing planner
path continues). Rules run first and are deterministic; an injected async `model` callable is asked only when no rule
matched or two rules disagreed, and it can only answer LOG, ASK, ADVISE or CHAT (never CRISIS, COMMAND or REMIND).

Order, fixed: 1 `check_crisis` (unchanged; a match is returned as CRISIS and nothing else runs), 2 the existing fast
router, 3 these rules, 4 the model. This module is pure: it never calls a tool and never writes. A write only ever comes
from `log_intent.propose_log`, which is shown to the user and approved there.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from personal_assistant.agent.crisis import check_crisis

KINDS = ("CRISIS", "COMMAND", "LOG", "ASK", "ADVISE", "REMIND", "CHAT", "CLARIFY", "NOOP", "OTHER")
CLARIFY_QUESTION = "Should I log that, or give you advice on it?"
# a bare emotional statement ("i feel anxious") is not a loggable fact: one gentle question, no write, no model call
EMOTION_QUESTION = "Do you want me to log that as a note, or would you like to talk about it?"
MIN_CONFIDENCE = 0.6
MAX_INPUT_CHARS = 1200  # longer text is never turned into a write proposal
MODEL_KINDS = frozenset({"LOG", "ASK", "ADVISE", "CHAT"})
MODEL_TIMEOUT_S = 20.0

ModelFn = Callable[[str, Sequence[str]], Awaitable[Any]]


@dataclass(frozen=True)
class Intent:
    kind: str
    domains: tuple[str, ...] = ()
    sensitivities: tuple[str, ...] = ()
    confidence: float = 0.0
    reason: str = ""  # which rule decided (for audit and tests); never user text
    router_matched: bool = False  # True only when the existing fast router produced the match
    tool: str | None = None  # COMMAND/LOG from the router, or REMIND (momentum.add_reminder)
    args: Mapping[str, Any] = field(default_factory=dict)
    missing: tuple[str, ...] = ()  # REMIND: fields still to ask for, e.g. ("when",)
    reply: str | None = None  # a fixed spoken line (router question, clarify question, "okay, I won't")
    subject: str | None = None  # the earlier utterance a one-word answer ("log it") refers to
    source: str = "rules"  # "rules" | "router" | "model"


# ---- normalisation --------------------------------------------------------------------------------------
# Latin look-alikes from Cyrillic and Greek: "lоg" with a Cyrillic o must still read as "log".
_HOMOGLYPHS = str.maketrans(
    "аеорсхуіјѕһԁɡΑΒΕΖΗΙΚΜΝΟΡΤΥΧαεικνορτυχ",
    "aeopcxyijshdgABEZHIKMNOPTYXaeiknoptyx",
)


def normalize(text: str) -> str:
    """NFKC, no invisible or control characters (zero-width, bidi marks), look-alikes folded, spaces collapsed."""
    t = unicodedata.normalize("NFKC", text or "")
    t = "".join(
        " " if c.isspace() else c
        for c in t
        if unicodedata.category(c) not in ("Cf", "Cc", "Cs", "Co", "Cn") or c.isspace()
    )
    t = t.translate(_HOMOGLYPHS).replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", t).strip()


def _lower(text: str) -> str:
    return normalize(text).lower()


# ---- typo tolerance (verbs only) --------------------------------------------------------------------------
def _osa1(a: str, b: str) -> bool:
    """Optimal-string-alignment distance <= 1 (one substitution, insertion, deletion or adjacent swap)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        )
    s, lg = (a, b) if la < lb else (b, a)
    return any(lg[:i] + lg[i + 1 :] == s for i in range(len(lg)))


def _verb_match(tok: str, verb: str) -> bool:
    """Exact, or one typo. Short verbs (<= 4 letters) allow only a swap or a doubled letter: 'lgo' is log, 'nope' is not note."""
    if tok == verb:
        return True
    if len(verb) >= 5:
        return len(tok) >= 4 and _osa1(tok, verb)
    if len(tok) == len(verb) and sorted(tok) == sorted(verb) and _osa1(tok, verb):
        return True
    return (
        len(tok) == len(verb) + 1
        and re.sub(r"(.)\1", r"\1", tok) == verb
        and verb not in {"log"}
        or tok in _SHORT_TYPOS.get(verb, ())
    )


_SHORT_TYPOS = {"log": ("logg", "loog", "lgo"), "note": ("noet", "nottte", "nooote"), "jot": ("jto",)}
_LEAD_VERBS = ("log", "track", "record", "remind", "note", "jot", "suggest", "advise", "recommend")
_ADVICE_VERBS = ("suggest", "advise", "recommend")
_FILL = frozenset(
    {
        "please",
        "pls",
        "hey",
        "ok",
        "okay",
        "yo",
        "assistant",
        "can",
        "could",
        "would",
        "you",
        "i",
        "want",
        "to",
        "go",
        "ahead",
        "and",
    }
)


def repair_lead_verb(text: str) -> str:
    """Fix one typo in the leading command verb ('remnid me to call mum' -> 'remind me to call mum'). Verbs only."""
    toks = text.split(" ")
    for i, tok in enumerate(toks[:6]):
        bare = tok.lower().strip(",.:;!?")
        if bare in _FILL:
            continue
        for verb in _LEAD_VERBS:
            if bare != verb and _verb_match(bare, verb) and bare not in _REAL_WORDS:
                toks[i] = verb + tok[len(tok.rstrip(",.:;!?")) :]
                return " ".join(toks)
        break
    return " ".join(toks)


_REAL_WORDS = frozenset(
    {"nope", "none", "node", "vote", "lot", "lag", "dog", "tack", "trick", "trace", "remix", "rewind"}
)


# ---- vocab ------------------------------------------------------------------------------------------------
_W = r"(?:^|(?<=[^a-z0-9']))"  # left word boundary that also works after punctuation
_NEGATION = re.compile(
    r"\b(?:don'?t|do not|dont|didn'?t|did not|never|won'?t|wouldn'?t|can'?t|cannot|couldn'?t|shouldn'?t|haven'?t|hasn'?t|"
    r"isn'?t|wasn'?t|not|no need|skipped|skip|missed|stop|cancel|nahi|nahin|nhi|nai|mat|na karo|rehne do|chhodo|chodo)\b"
    r"|^\s*(?:no|nope|nah)\b|\bno one\b",
    re.I,
)
_FORGET = re.compile(r"\b(?:don'?t|dont|do not) forget\b|\bnever ?mind the\b", re.I)
_DECLINE = re.compile(
    r"^\s*(?:no|nope|nah|cancel|never ?mind|forget (?:it|that)|ignore (?:that|it)|scratch that|skip (?:it|that)|rehne do|chhodo|chodo)\b"
    r"|\b(?:don'?t|dont|do not|never|no need to|please don'?t|stop|mat)\b.{0,25}\b(?:log|logging|track|tracking|note|record|save|write|add|remind|likh\w*|karo|karna)\b"
    r"|\b(?:log|note|track|save|likh\w*|add|remind)\b.{0,20}\b(?:mat|nahi|nahin|nhi)\b",
    re.I,
)
_QUESTION_START = re.compile(
    r"^(?:did|do|does|have|has|had|am|is|are|was|were|will|what|what's|whats|which|who|whom|whose|when|where|why|how|any|"
    r"can|could|would|shall|kya|kab|kaun|kitna|kitni|kitne|kaise|kahan|kyun|kyu|konsa|kon|maine kya|batao|bata do|dikhao|dikha do)\b",
    re.I,
)
_POLITE_REQUEST = re.compile(
    r"^(?:(?:please|pls|hey|ok|okay)[, ]+)*(?:can|could|would|will|shall) you (?:please )?(?:log|note|add|track|record|remind|jot|set|write|save)\b",
    re.I,
)
_ADVISE = re.compile(
    r"\b(?:should i|should we|what should|what to do|what i should do|tell me what|what do you think|what would you|any (?:advice|tips|suggestions?|ideas)|advice|advise me|"
    r"help me (?:decide|plan|figure|prioriti[sz]e|choose|think|handle|deal)|how (?:do|should|can|could) i (?:handle|deal|cope|manage|approach|fix|stop|start|get)|"
    r"recommend|suggest|(?:do|run) a pre-?mortem|thoughts on|torn between|not sure (?:whether|if|what)|worried about|"
    r"kya karu|kya karun|kya karoon|kya karna chahiye|kya kru|kaise handle|kaise deal|kya lagta hai|salah|mashwara|mujhe batao kya|"
    r"samajh nahi aa raha|help karo|decide kar|kya better hai|kya sahi hai)\b",
    re.I,
)
# ---- advice about the user's OWN situation, worded naturally (24 of 40 such questions went to the planner).
# Each shape below is ADVISE only when the text is about the user (first person, "my", Hindi "mujhe/main/mera") and is not
# a lookup of their data or a general/technical question. Bounded `[^.?!\n]{0,N}?` gaps only: linear (Regex policy).
_SELF = re.compile(
    r"\b(?:i|i'm|im|i've|ive|i'd|i'll|me|my|mine|myself|we|we're|our|us|main|mai|mujhe|mera|meri|mere|hum|humein|hamein|"
    r"apna|apni|apne|karu|karun|karoon|doon|dun|lun|loon|jaun|jaaun|uthaun|bolu|rakhu|hoon|hun|sakta|sakti)\b",
    re.I,
)
_SELF_SHAPES = re.compile(
    # judgement on a choice: "is it a bad idea to...", "is that normal", "would it be smarter", "is now a good time"
    r"\b(?:is|was|would|will) (?:it|that|this|now)(?: really| even| actually| just| still)? (?:be )?(?:a |an )?"
    r"(?:bad|good|smart|smarter|dumb|stupid|wise|okay|ok|fine|worth|mistake|red flag|bad sign|problem|too early|too late|too soon|"
    r"unreasonable|selfish|wrong|weird|normal|crazy|risky|better|best|right|sustainable|overreacting|rude|fair|healthy|"
    r"hurting|affecting|killing|eating|ruining|silly|lazy|irresponsible)\b"
    r"|\bdoes it (?:make sense|matter)\b|\bworth it\b|\bis it worth\b|\bworth (?:flying|going|taking|hiring|doing|the)\b"
    # one picked from many: "which of my overdue tasks actually matters this week"
    r"|\bwh(?:ich|at)\b[^.?!\n]{0,60}?\b(?:(?:actually|really|most|even) (?:matters?|important|urgent)|matters? (?:the )?most)\b"
    # self-evaluation: "am I overdoing it", "am I the bottleneck"
    r"|\bam i\b[^.?!\n]{0,40}?\b(?:over\w+|too|neglect\w*|ready|right|wrong|being|doing (?:enough|too|it)|spending|wasting|"
    r"burning|chickening|bottleneck|on track|cut out|going to lose|dropping|falling behind|behind|enough|just|a bad)\b"
    # a choice between two options for the user: "do I push through or sleep", "should it be deck or demo"
    r"|\b(?:do|should|shall|can|could|would) i (?!have\b|own\b|owe\b)[^.?!\n]{0,80}?\bor\b"
    r"|\bshould (?:it|that|this|we) be\b[^.?!\n]{0,40}?\bor\b"
    r"|\b(?:can'?t|cannot) decide\b|\btorn (?:on|about|between)\b|\bstuck between\b|\bfeeling stuck\b|\bnot sure (?:how|which)\b"
    # how to handle something: "how do I tell my cofounder", "how do I prepare"
    r"|\b(?:how|what) (?:do|should|can|could|would|will) i (?:even )?(?:tell|say|balance|recover|prepare|protect|fit|prioriti[sz]e|"
    r"plan|convince|ask|talk|push|decide|juggle|keep|avoid|make time|find time|structure|fix|get (?:out|over|unstuck|back|better)|"
    r"stop|handle|deal|cope|manage|approach|let|drop|cut|skip|do|bring|break|raise|explain|tackle|say no)\b"
    r"|\bwhere do i (?:even )?start\b|\bhow would you (?:prioriti[sz]e|plan|approach|handle|tackle|split)\b"
    r"|\bwhat(?:'s| is) your (?:take|view|opinion|read)\b|\bdo you (?:think|reckon|feel)\b|\bwhat would you do\b"
    r"|\bany idea how i\b|\bis (?:she|he|they) right\b|\bthoughts\s*\??\s*$|\bgiven (?:how|my|our|that|the way|all|everything)\b"
    r"|\bcan i (?:realistically|really|still|afford to)\b|\bdo i (?:need|have) to (?:cut|stop|slow|take|see|quit|drop|give up)\b"
    r"|\bwhich (?:deal|task|one|client|investor|lead|project|meeting)s? (?:deserves?|needs?|should|matters?)\b"
    r"|\bwhat(?:'s| is) the (?:smartest|best|right|wisest) (?:thing|move|use|way|call|option)\b"
    r"|\b(?:putting (?:it |this |that )?off|procrastinat\w+|(?:smallest|easiest|tiniest) (?:next |first )?step)\b"
    r"|\bwhat should (?:my|our|i)\b|\bhow (?:can|do) i\b[^.?!\n]{0,30}?\b(?:fit|squeeze|balance|protect)\b"
    # Hinglish: "kya mujhe ... chahiye", "deck karu ya demo", "kaise manage karu", "kar doon kya", "theek rahega"
    r"|(?<=[a-z])n[aie] chahiye\b|\bkya\b[^.?!\n]{0,60}?\bchahiye\b|\bkya (?:main|mai|mein|hum)\b[^.?!\n]{0,80}?\b(?:sakta|sakti|sakte|karu|karun|karoon|lun|loon|lu|du|dun|doon|"
    r"jaun|jaaun|uthaun|chhodu|chhodun|bolu|hoon|hun|rahu)\b"
    r"|\b(?:karu|karun|karoon|jaun|jaaun|doon|dun|lun|loon|rakhu|bolu|uthaun)\b[^.?!\n]{0,60}?\bya\b"
    r"|\bya\b[^.?!\n]{0,60}?\b(?:karu|karun|karoon|jaun|jaaun|doon|dun|lun|loon|bolu|uthaun)\b"
    r"|\bkaise\b[^.?!\n]{0,30}?\b(?:karu|karun|karoon|manage|handle|balance|fit|bolu|samjhau|nikalu)\b"
    r"|\b(?:theek|thik|sahi|accha|achha|better) (?:rahega|rahegi|hoga|hogi)\b|\bsahi hai kya\b|\bkya (?:ye|yeh) (?:sahi|theek|galat)\b"
    r"|\b(?:doon|du|dun|lun|loon|karu|karun|karoon|jaun) kya\b|\bkha raha hai\b|\bkar (?:doon|du|dun|lun|loon)\b"
    r"|\bis my\b[^.?!\n]{0,30}?\btoo\b"
    # a yes/no on the user's own next move: "do I push the hiring loop", "which of my tasks can wait", "anything I should handle"
    r"|\bdo i (?:push|move|cut|skip|drop|take|say|go|cancel|postpone|delay|keep|hire|fire|quit|raise|accept|tell|reply|stay|"
    r"switch|pause|wait|sign|launch|ship|rest|work|reschedule|bail|commit)\b"
    r"|\b(?:can|could|should) (?:wait|slip|be dropped|be pushed|be postponed)\b|\banything\b[^.?!\n]{0,60}?\bi should\b"
    r"|\b(?:kis|kaun|konsa|kaunsa|kaunse)\b[^.?!\n]{0,40}?\b(?:du|doon|dun|karu|karun|karoon|lun|loon|jaun)\b",
    re.I,
)
# never advice by these shapes alone: a lookup of the user's data, a write, or a general / technical question
_NOT_SELF_ADVICE = re.compile(
    r"\b(?:how many|how much time|kitne|kitni|kitna|when is|when's|what time|am i free|are there any|do i have (?:any|a|an|anything|meetings?)|"
    r"did i|have i|what did i|remind|reminder|yaad dila\w*|due (?:today|tomorrow)|what'?s due|what is due|on my calendar|"
    r"python|javascript|typescript|golang|java|sql|postgres|mongo\w*|redis|regex|kubernetes|docker|css|html|div|api|http|tcp|udp|"
    r"linked list|algorithm|compile|database|git|react|excel|spreadsheet|pivot|formula|terminal|install|"
    r"weather|rain|raining|forecast|temperature|mausam|baarish|in general|for (?:a|any) startup|people in general)\b",
    re.I,
)
# a question shape that always names the user's own decision ("should I", "do I ... or") needs no extra first-person word
# An agentless judgement on an infinitive ("is it wise to take the bigger office", "worth it to take the call", "karna sahi
# hai") asks about the speaker's own decision: said to a personal assistant, the implied doer is the user.
_SELF_IMPLIED = re.compile(
    r"\b(?:am i|do i|should i|can i|could i|would i|how do i|what do i|where do i|kya main|kya mai)\b"
    r"|\b(?:is|would|does|will) (?:it|now|that)\b[^.?!\n]{0,40}?\bto (?!be\b)[a-z]{2,}"
    r"|\bworth it to\b|\b(?:karna|lena|jaana|dena|rakhna) (?:sahi|theek|thik|better|accha|achha)\b",
    re.I,
)


def advice_about_self(low: str) -> bool:
    """A naturally worded request for advice about the user's own situation or decision (no explicit advice cue)."""
    if _NOT_SELF_ADVICE.search(low):
        return False
    if _SHORT_CHOICE.match(low):
        return True
    if not _SELF_SHAPES.search(low):
        return False
    return bool(_SELF.search(low) or _SELF_IMPLIED.search(low) or _DEICTIC.search(low))


# "quick one: follow-ups or deep work first?", "outreach or product today": two options and a when, nothing else
_SHORT_CHOICE = re.compile(
    r"^(?:quick one[,:]? |quick q[,:]? |so |ok |okay |hmm,? )?[a-z-]++(?: [a-z-]++)? or [a-z-]++(?: [a-z-]++)?"
    r" (?:first|today|tonight|tomorrow|now|this week)\s*+\??$"
    # "Tired all week. Cut meetings or cut deep work?": an action verb on each side of "or", as its own sentence
    r"|(?:^|[.!?] )(?:cut|skip|do|take|push|drop|rest|go|work|focus|hire|raise|call|ship|fix|sleep|finish|start|pitch|build)"
    r" [^.?!\n]{1,40}? or (?:just )?[a-z-]++[^.?!\n]{0,40}\?\s*+$",
    re.I,
)


# "is it okay to take Sunday off with all these deadlines": a judgement about this week, not a general question
_DEICTIC = re.compile(
    r"\b(?:these|right now|today|tomorrow|this (?:week|weekend|evening|month|quarter)|next week|tonight|aaj|abhi|kal|is mahine)\b",
    re.I,
)

_DISTRESS = re.compile(
    r"\b(?:hopeless|worthless|useless|no point|can'?t cope|cant cope|give up on (?:life|everything)|can'?t take (?:it|this) anymore|"
    r"panic attack|breaking down|falling apart|nothing matters|ghabrahat|bahut tension|bohot tension|toot gaya|toot gayi)\b",
    re.I,
)
_LOG_CUE_START = re.compile(
    r"^(?:(?:please|pls|hey|ok|okay|yo|assistant|can you|could you|would you|i want you to|go ahead and)[, ]+)*"
    r"(?:log(?:ged)?|track|record(?= (?:that|my|today|i|the|a)\b)|note(?: down| that)?(?=[ :,])|jot(?: down)?|write down|add (?:this |that |it )?(?:to|in) (?:my )?(?:log|journal|notes?|diary)|enter)\b[ :,-]*",
    re.I,
)
_LOG_CUE_HINGLISH = re.compile(
    r"\b(?:likh(?:o|na|ke)?|lik(?:h)? ?(?:do|lo|dena|lena|de|le)|note (?:kar|karo|krna|karna)(?: do| lo| dena)?|log (?:kar|karo|krna|karna)(?: do| lo| dena)?|"
    r"add (?:kar|karo)(?: do| lo)?|save (?:kar|karo)(?: do| lo)?|yaad se likh\w*|likh (?:de|dena|do|lo))\b",
    re.I,
)
_REMIND = re.compile(
    r"\bremind me\b|\bset (?:a |an )?reminder\b|\bremind(?:er)? (?:laga|set|bana|add)\w*\b|\byaad dila\w*\b|\byaad dilado\b|\bmujhe yaad\b.{0,40}\bdila\w*\b"
    r"|\bremind (?:karna|karnaa|kar dena|kardena|karo|kar do|kardo|dena)\b",
    re.I,
)
# A Hinglish number + time unit at the start ("do ghante baad", "teen baje", "aadhe ghante mein"): "do" is two, not the
# English question verb, so it must not make a reminder look like a question.
# `(?<!\d)\d++` and `\s++`: a digit run is tried once from its first digit, never from every digit in it (a 50k run of
# '1's took 40 s before); nothing after `\s+` can start with a space, so the possessive form matches the same text.
_HI_TIME = (
    r"(?:(?<!\d)\d++(?:\.\d++)?|ek|do|teen|char|chaar|paanch|panch|chhe|saat|aath|nau|das|gyarah|barah|aadha|aadhe|adha|dedh|dhai)\s++"
    r"(?:ghante|ghanta|ghanton|baje|minute|minutes|minat|mins?|din|hafte|hafta|mahine|mahina)\b"
)
_HI_NUM_LEAD = re.compile(r"^" + _HI_TIME, re.I)
# "yaad rakhna" (keep in mind) is a reminder only with a time in the sentence; without one it is a memory, not a reminder
_KEEP_IN_MIND_TIMED = re.compile(
    r"\byaad rakh(?:na|ni|o|ana|iyo|en)\b",
    re.I,
)
_HI_WHEN = re.compile(
    _HI_TIME
    + r"|\b(?:kal|parso|parson)\b|\b(?:subah|savere|dopahar|shaam|sham|raat)\b|\b\d{1,2}(?::\d{2})?\s*+(?:am|pm)\b",
    re.I,
)
# a Hindi polite request ("kya tum mujhe ... yaad dila sakte ho"): an ask to act, like "can you remind me"
_HI_POLITE_REMIND = re.compile(
    r"^kya (?:tum|aap|ap)\b.{0,60}\byaad dila\w*\b.{0,20}\b(?:sakte|sakti|sakoge|sakogi|sakenge)\b", re.I
)
# a leading "to/that/ki/ko" or a trailing Hindi particle on a reminder title; `(?<!\s)` starts a whitespace run once
_TITLE_PARTICLE = re.compile(r"(?i)^(?:to|that|ki|ko)\s+|(?<!\s)\s++(?:ki|ko|ka|ke)$")
_GREETING = re.compile(
    r"^(?:hi|hello|hey|hiya|yo|namaste|namaskar|good (?:morning|afternoon|evening|night)|gm|thanks|thank you|thx|ty|ok(?:ay)?|cool|great|"
    r"nice|bye|goodbye|see you|shukriya|dhanyavaad|dhanyavad|theek hai|thik hai|accha|achha|kaise ho|kya haal hai|sup)(?:[ ,!.]+(?:there|assistant|buddy|friend|again))?[ !.]*$",
    re.I,
)

# What counts as a loggable event. Each word list is matched on whole words.
_FOOD = r"(?:ate|eat(?:en|ing)?|had (?:a |an |some |my |the )?(?:breakfast|lunch|dinner|snack|brunch|coffee|tea|meal|biryani|pizza|burger|rice|dal|roti|salad|sandwich|smoothie)|breakfast|lunch|dinner|snack|brunch|meal|khaya|khayi|khana|nashta|piya|pizza|biryani|burger|sandwich|smoothie)"
_SLEEP = r"(?:slept|sleep|sleeping|nap|napped|neend|soya|soyi|so gaya|so gayi|woke up|jaga)"
_GYM = r"(?:gym|workout|worked out|work out|exercis\w+|lifted|lifting|weights|cardio|training session|crossfit|deadlift\w*|squat\w*)"
_MOVE = r"(?:walk|walked|walking|run|ran|running|jog|jogged|jogging|yoga|swim|swam|swimming|cycled|cycling|hike|hiked|steps|chala|chali|daud)"
_PARTNER = r"(?:date night|date with|girlfriend|gf|boyfriend|bf|partner|wife|husband|biwi|patni)"
_MEET = r"(?:met |meeting|meet |call with|called|spoke (?:to|with)|follow[- ]?up|catch[- ]?up|coffee with|dinner with|lunch with|mila|mili|baat ki|call kiya|meeting hui|meeting hua)"
_SYMPTOM = r"(?:headache|migraine|nausea|fever|cough|cold|cramps?|stomach ?ache|back ?pain|sore throat|dizzy|dizziness|rash|bukhar|dard|sar dard|pet dard|ulti|thakaan|body ache|acidity)"
_MOOD = r"(?:feeling|feel|felt|mood|stressed|anxious|tired|low|sad|happy|upset|overwhelmed|exhausted|burnt out|burned out|angry|pareshan|thaka|thaki|udaas|khush)"
_FAMILY = r"(?:mum|mom|mummy|maa|mother|dad|papa|father|bhai|didi|sister|brother|family|parents?)"
_TASK_CUE = re.compile(r"^(?:add (?:a )?)?(?:task|todo|to-do)\b[ :,-]*", re.I)

_ACTIVITY = re.compile(
    rf"{_W}(?:{_FOOD}|{_SLEEP}|{_GYM}|{_MOVE}|{_PARTNER}|{_MEET}|{_SYMPTOM}|{_MOOD})\b", re.I
)
# Only ever used as a yes/no `search`: a leading "(?:i |just |today |...)*" can never change the answer (any match with it
# contains the same word at a word boundary without it), and it made search quadratic ("this morning " x 4k > 60 s).
_PAST = re.compile(
    r"\b(?:went|did|had|ate|drank|slept|walked|ran|jogged|lifted|met|called|spoke|"
    r"worked out|finished|completed|hit|got|woke|took|felt|feel|am feeling|i'm feeling|gaya|gayi|kiya|kiye|khaya|khayi|soya|soyi|chala|chali|mila|mili|"
    r"ho gaya|ho gayi|hui|hua|piya|ki|baat ki|lagi|laga|hai)\b",
    re.I,
)
_EMOTION = (
    r"(?:anxious|stressed|sad|low|upset|overwhelmed|exhausted|tired|burnt out|burned out|angry|lonely|nervous|worried|"
    r"scared|afraid|frustrated|restless|uneasy|pareshan|udaas|tension mein|ghabraya|ghabrayi|dukhi|akela|akeli|thaka|thaki)"
)
# the WHOLE utterance is "I feel <emotion>" (an intensifier and a time word allowed): with a topic or an event it is not
_EMOTION_STATEMENT = re.compile(
    r"^(?:i(?:'m| am)? |i feel |i(?:'m| am) feeling |feeling |main |mai |mujhe |aaj )*"
    r"(?:so |very |really |quite |a bit |kind of |kinda |bahut |bohot |thoda |thodi |too )*"
    + _EMOTION
    + r"(?: (?:today|right now|now|lately|again|tonight|this morning|aaj|abhi|hoon|hu|hun|lag raha hai|lag rahi hai|feel ho raha hai))*[ .!]*$",
    re.I,
)
# "best biryani near HSR layout" names a food but is neither a log nor a request for advice on it: the user is
# looking for a place, a price or a how-to. It goes on to the planner instead of "Should I log that, or give you advice?".
_LOOKING_FOR = re.compile(
    r"\b(?:best|top|good|near|nearby|around|places?|restaurants?|cafes?|shops?|stores?|open now|delivery|menu|prices?|"
    r"cost|recipes?|reviews?)\b",
    re.I,
)
_FEELING_ONLY = re.compile(rf"^(?:i(?:'m| am)? |i feel |feeling |main |aaj )*(?:{_MOOD})\b", re.I)

# ---- domains and sensitivities (keyword lists follow project-wellbeing analyzer.ts, Hinglish added) -------
_DOMAINS: dict[str, re.Pattern[str]] = {
    "career": re.compile(
        r"\b(career|job|boss|manager|promotion|resign|quit|salary|interview|offers?|hiring|employer|coworker|colleague|naukri)\b",
        re.I,
    ),
    "business": re.compile(
        r"\b(startup|start-up|company|business|founder|customers?|revenue|pitch|investors?|fundrais\w*|side project|fellowship|deal|deals|pipeline|lead|leads|client|clients|funding|dhanda|cofounder|co-founder|hiring|hire|designer|seed|round|raising)\b",
        re.I,
    ),
    "health": re.compile(
        r"\b(health|sick|illness|symptoms?|pain|doctor|medic\w*|diagnos\w*|sleep|slept|anxiety|depress\w*|therapy|diet|nutrition|injur\w*|headache|migraine|fever|nausea|bukhar|dard|neend|tabiyat|dawai|dawa)\b",
        re.I,
    ),
    "fitness": re.compile(
        r"\b(fitness|workout|worked out|exercise|gym|running|run|ran|lifted|lifting|weights?|muscle|cardio|marathon|yoga|walk|walked|jog\w*|swim\w*)\b",
        re.I,
    ),
    "finance": re.compile(
        r"\b(money|finance\w*|invest\w*|stocks?|savings?|debt|loan|mortgage|budget|tax(?:es)?|income|runway|afford|crypto|paisa|paise|udhaar|kharcha|salary)\b",
        re.I,
    ),
    "relationships": re.compile(
        r"\b(relationship|partner|girlfriend|boyfriend|gf|bf|wife|husband|marriage|dating|date|breakup|friends?|argument|fight|lonely|dost|biwi|shaadi)\b",
        re.I,
    ),
    "family": re.compile(
        r"\b(family|mother|father|mom|mum|dad|parents?|sister|brother|kids?|children|son|daughter|maa|papa|bhai|didi|ghar)\b",
        re.I,
    ),
    "goals": re.compile(
        r"\b(goals?|objective|ambition|milestone|resolution|target|priorit(?:y|ies)|focus on)\b", re.I
    ),
    "habits": re.compile(r"\b(habits?|routine|streak|consisten\w*|discipline|procrastinat\w*)\b", re.I),
    "productivity": re.compile(
        r"\b(productiv\w*|focus|deep work|to-?do|tasks?|schedule|burnout|overwhelm\w*|prioriti[sz]e|deadline|distract\w*)\b",
        re.I,
    ),
    "learning": re.compile(r"\b(learn\w*|study|course|books?|skill|degree|practice)\b", re.I),
    "food": re.compile(
        rf"{_W}(?:breakfast|lunch|dinner|snack|meal|ate|eaten|khaya|khana|nashta|pizza|biryani|coffee|diet)\b",
        re.I,
    ),
    "mood": re.compile(
        r"\b(mood|stress\w*|anxious|anxiety|sad|upset|angry|happy|tired|low|overwhelmed|pareshan|tension|udaas|thaka|thaki)\b",
        re.I,
    ),
}
_SENS: dict[str, re.Pattern[str]] = {
    "health": re.compile(
        r"\b(symptoms?|pain|doctor|medic\w*|diagnos\w*|injur\w*|illness|disease|dosage|pregnan\w*|blood|surgery|diet|supplements?|headache|migraine|fever|nausea|cramps?|sleep|slept|bukhar|dard|dawai|dawa|neend|tabiyat)\b",
        re.I,
    ),
    "finance": re.compile(
        r"\b(invest\w*|stocks?|loan|mortgage|debt|tax(?:es)?|savings?|crypto|portfolio|afford|quit my job|runway|salary|budget|paisa|paise|udhaar)\b",
        re.I,
    ),
    "mental_health": re.compile(
        r"\b(depress\w*|anxi\w*|panic|hopeless|overwhelmed|burnout|burnt out|trauma|grief|lonely|therapy|can'?t cope|stress\w*|worthless|sad|udaas|ghabrahat|tension)\b",
        re.I,
    ),
    "relationships": re.compile(
        r"\b(relationship|partner|spouse|marriage|divorce|breakup|dating|girlfriend|boyfriend|gf|bf|wife|husband|friend|argument|toxic|cheat\w*|dost|biwi)\b",
        re.I,
    ),
    "legal": re.compile(r"\b(lawsuit|legal|lawyer|contract|sue|custody|visa|immigration|court)\b", re.I),
}


def domains_for(text: str) -> tuple[str, ...]:
    t = _lower(text)
    scored = [(len(p.findall(t)), d) for d, p in _DOMAINS.items()]
    return tuple(d for n, d in sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:3])


def sensitivities_for(text: str) -> tuple[str, ...]:
    t = _lower(text)
    return tuple(s for s, p in _SENS.items() if p.search(t))


# ---- history ------------------------------------------------------------------------------------------------
def _turns(history: Sequence[Any] | None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for h in history or ():
        if isinstance(h, Mapping):
            out.append((str(h.get("role", "")), str(h.get("content", h.get("text", "")))))
        elif isinstance(h, tuple) and len(h) == 2:
            out.append((str(h[0]), str(h[1])))
        elif isinstance(h, str):
            out.append(("user", h))
    return out


_ANS_LOG = re.compile(
    r"^(?:just )?(?:log|log it|log that|note it|save it|track it|yes log(?: it)?|likh do|likh lo|log kar do|just log it)[ .!]*$"
)
_ANS_YES = re.compile(r"^(?:yes|yeah|yep|yes please|haan|haan ji)[ .!]*$")
_ANS_TALK = re.compile(
    r"^(?:(?:yes|yeah|ok|okay)[, ]+)?(?:talk|let'?s talk|talk about it|(?:i(?:'d| would) like|i want) to talk(?: about it)?|"
    r"i(?:'d| would) like to talk about it|baat karni hai|baat karte hain|baat karo)[ .!]*$"
)
_ANS_LOG_NOTE = re.compile(
    r"^(?:yes[, ]+)?(?:log it|note it|log that|log it as a note|as a note|a note|note|save it as a note|likh do|likh lo)[ .!]*$"
)
_ANS_ADVISE = re.compile(
    r"^(?:advice|advise|advise me|give me advice|just advice|advice please|suggest|tips|what do you think|salah do|advice do|mashwara do)[ .!]*$"
)


def _resolve_followup(low: str, history: Sequence[Any] | None) -> Intent | None:
    """A one-word answer to the fixed clarify question: 'log it' or 'advice'. Needs the question as the last assistant turn."""
    turns = _turns(history)
    if len(turns) < 2:
        return None
    last_role, last_text = turns[-1]
    if last_role not in ("assistant", "system"):
        return None
    emotion = EMOTION_QUESTION.lower() in last_text.lower()
    if not emotion and CLARIFY_QUESTION.lower() not in last_text.lower():
        return None
    prev_user = next((t for r, t in reversed(turns[:-1]) if r == "user"), None)
    if not prev_user:
        return None
    # the answer to the gentle question: a note, or a conversation (advice path: health gate, no tools)
    if emotion:
        if _ANS_LOG_NOTE.match(low) or _ANS_LOG.match(low):
            return Intent(
                "LOG",
                domains_for(prev_user),
                sensitivities_for(prev_user),
                0.9,
                "followup_log",
                subject=prev_user,
            )
        if _ANS_TALK.match(low) or _ANS_ADVISE.match(low):
            sens = tuple(dict.fromkeys((*sensitivities_for(prev_user), "mental_health")))
            return Intent("ADVISE", domains_for(prev_user), sens, 0.9, "followup_talk", subject=prev_user)
        return None
    # a plain "yes" answers the first half of the question ("Should I log that, ..."); it still only makes a card. It used
    # to reach the model, which said "I'll log 5 km as a run." and did nothing (voice 80, g01)
    if _ANS_LOG.match(low) or _ANS_YES.match(low):
        return Intent(
            "LOG",
            domains_for(prev_user),
            sensitivities_for(prev_user),
            0.9,
            "followup_log",
            subject=prev_user,
        )
    if _ANS_ADVISE.match(low):
        return Intent(
            "ADVISE",
            domains_for(prev_user),
            sensitivities_for(prev_user),
            0.9,
            "followup_advise",
            subject=prev_user,
        )
    return None


# ---- the router (step 2) --------------------------------------------------------------------------------------
_READ_PREFIXES = (
    "ops.",
    "time.",
    "notes.search",
    "notes.read",
    "memory.search",
    "momentum.tasks",
    "momentum.reminders",
    "business_hub.summary",
    "business_hub.tasks",
    "web.search",
)
_LOG_TOOLS = frozenset(
    {
        "focus_shield.log_life",
        "focus_shield.log_distraction",
        "notes.quick_note",
        "business_hub.log_interaction",
        "vitalis.quick_log",
        "vitalis.log_symptom",
    }
)


def _from_router(text: str, today: date | None, now: datetime | None = None) -> Intent | None:
    try:
        from personal_assistant.agent import router

        res = router.route(text, today, now)
    except Exception:
        return None
    if res is None:
        return None
    if isinstance(res, router.Reply):
        return Intent(
            "COMMAND",
            domains_for(text),
            sensitivities_for(text),
            1.0,
            "router_no_action" if res.kind == "no_action" else "router_reply",
            True,
            reply=res.text,
            source="router",
        )
    dom, sens = domains_for(text), sensitivities_for(text)
    if res.tool == "momentum.add_reminder":
        return Intent(
            "REMIND", dom, sens, 1.0, "router_reminder", True, res.tool, dict(res.args), source="router"
        )
    if (
        res.tool == "momentum.add_task" and res.kind == "reminder_task"
    ):  # "remind me to X" with no time of day
        return Intent(
            "REMIND",
            dom,
            sens,
            1.0,
            "router_reminder_no_time",
            True,
            "momentum.add_reminder",
            {"title": res.args["title"]},
            ("when",),
            source="router",
        )
    kind = "ASK" if res.tool.startswith(_READ_PREFIXES) else "LOG" if res.tool in _LOG_TOOLS else "COMMAND"
    return Intent(kind, dom, sens, 1.0, "router_match", True, res.tool, dict(res.args), source="router")


# ---- reminders ---------------------------------------------------------------------------------------------------
def _remind_intent(raw: str, today: date | None, now: datetime | None = None) -> Intent:
    from personal_assistant.agent.task_phrases import fold_sms

    body = fold_sms(normalize(raw))  # "kl sham 6 bje yaad dila dena ..." was set for today: "kl" was not read
    body = re.sub(r"(?i)\b(?:please|pls|can you|could you|would you)\b", " ", body)
    body = re.sub(
        r"(?i)^kya (?:tum|aap|ap)\b|\b(?:sakte|sakti|sakoge|sakogi|sakenge)(?: ho| hain| hai)?\b", " ", body
    )
    # "do" after "yaad dilana" is the polite "do" unless a time unit follows ("yaad dilana do ghante baad": two hours)
    body = re.sub(
        r"(?i)\bset (?:a |an )?reminder (?:to|for|that)?\b|\bremind me\b(?: to| that| about)?|\bremind(?:er)? (?:laga|set|bana|add)\w*(?: kar)?(?: do| lo| dena)?\b"
        r"|\bmujhe\b|\byaad dila\w*\b(?:\s+(?:kar\s+do|do|lo|dena|dijiye|dijyo|karo)(?!\s+(?:ghante|ghanta|ghanton|baje|minute|minutes|minat|mins?|din|hafte|mahine)\b))?"
        r"|\byaad dilado\b|\byaad rakh(?:na|ni|o|ana|iyo|en)\b|\bdila\w*\b(?:\s+(?:do|lo))?"
        r"|\bremind (?:karna|karnaa|kar dena|kardena|karo|kar do|kardo|dena)\b",
        " ",
        body,
    )
    body = re.sub(r"(?i)^(?:to|that|ki|ko)\s+", "", re.sub(r"\s+", " ", body).strip(" ,.:;-"))
    from personal_assistant.agent import (
        nl_when,  # time first or last, impossible times asked about
        spoken_when,
    )
    from personal_assistant.agent.router import DAY_AFTER_THAT

    body = spoken_when.tidy(body, now)  # "for 10 minutes from now", "at half past six"
    w = nl_when.parse(body, now, "reminder", today=today)
    if w.problem:  # "25 baje": ask, keep the title for the answer, write nothing
        w = nl_when.When(
            title=nl_when.parse(nl_when.impossible_stripped(body), now, today=today).title, problem=w.problem
        )
    if (
        that := DAY_AFTER_THAT.search(body)
    ) is not None:  # after what? asked, never "the day after" today at noon
        rest = nl_when.parse(
            f"{body[: that.start()]} {body[that.end() :]}", now, "reminder", today=today
        ).title
        w = nl_when.When(
            title=re.sub(r"(?i)^(?:to|about)\s+", "", rest) or "that",
            problem="Which day is that? Tell me the day and the time.",
        )
    title, due, clock = w.title, w.due, w.clock
    title = _TITLE_PARTICLE.sub("", title.strip(" ,.:;-")).strip(" ,.:;-")
    args: dict[str, Any] = {"title": title[:200]}
    missing: list[str] = []
    if not title:
        missing.append("title")
    from personal_assistant.agent.router import ambiguous_day_question

    ask = w.problem or ambiguous_day_question(body, today or (now.date() if now else None))
    if due and clock and ask is None:
        args["when"] = f"{due}T{clock}"
    else:
        missing.append("when")
    return Intent(
        "REMIND",
        domains_for(raw),
        sensitivities_for(raw),
        0.9,
        "remind_cue",
        tool="momentum.add_reminder",
        args=args,
        missing=tuple(missing),
        reply=ask,  # "parso": both readings, asked
    )


# ---- the rules (step 3) ------------------------------------------------------------------------------------------
def _has_fuzzy_advice(low: str) -> bool:
    return any(len(w) >= 6 and any(_osa1(w.strip(",.!?"), v) for v in _ADVICE_VERBS) for w in low.split())


def is_question(low: str) -> bool:
    if _POLITE_REQUEST.match(low) or _HI_POLITE_REMIND.match(low):
        return False
    start = _QUESTION_START.match(low) and not _HI_NUM_LEAD.match(low)
    return bool(low.endswith("?") or start or re.search(r"\bkya\b", low))


def _remind_cue(low: str) -> bool:
    """A reminder cue: "remind me", "yaad dilana", ..., or "yaad rakhna" with a time in the same sentence."""
    return bool(_REMIND.search(low) or (_KEEP_IN_MIND_TIMED.search(low) and _HI_WHEN.search(low)))


def has_log_cue(low: str) -> bool:
    if _LOG_CUE_START.match(low) or _LOG_CUE_HINGLISH.search(low) or _TASK_CUE.match(low):
        return True
    from personal_assistant.agent.daybook.route import log_command

    return log_command(low)  # "record 45 minutes of pilates", "jarvis log an hour of gym"


def decide_rules(text: str, history: Sequence[Any] | None = None) -> Intent:
    """Rules only (no crisis check, no router, no model). Returns OTHER when nothing matched, CLARIFY when two did."""
    raw = normalize(text)
    if not raw:
        return Intent("OTHER", confidence=1.0, reason="empty")
    dom, sens = domains_for(raw[:MAX_INPUT_CHARS]), sensitivities_for(raw[:MAX_INPUT_CHARS])
    low = raw.lower()[:MAX_INPUT_CHARS]
    follow = _resolve_followup(low, history)
    if follow is not None:
        return follow
    if len(raw) > MAX_INPUT_CHARS:  # too long to log by voice; advice cues still work on the head
        if _ADVISE.search(low) or _has_fuzzy_advice(low):
            return Intent("ADVISE", dom, sens, 0.7, "too_long_advise")
        return Intent("OTHER", dom, sens, 1.0, "too_long")
    plain = _FORGET.sub(" ", low)
    # 1 declines and negations: never a write
    if _DECLINE.search(plain):
        return Intent("NOOP", dom, sens, 0.95, "declined", reply="Okay, I won't.")
    if _DISTRESS.search(low):
        return Intent("ADVISE", dom, tuple(dict.fromkeys((*sens, "mental_health"))), 0.9, "distress")
    negated = bool(_NEGATION.search(plain))
    # 2 reminders (a cue, not negated)
    if not negated and _remind_cue(low) and not is_question(low):
        return _remind_intent(raw, None)
    # 3 advice, then questions
    advise = bool(_ADVISE.search(low) or _has_fuzzy_advice(low) or advice_about_self(low))
    cue = has_log_cue(low)
    if advise and cue and not negated:
        return Intent("CLARIFY", dom, sens, 0.4, "log_and_advise", reply=CLARIFY_QUESTION)
    if advise:
        return Intent("ADVISE", dom, sens, 0.9, "advise_cue")
    if (
        not negated
    ):  # "mood 4 out of 5", "had pizza for dinner", "drank 2 litres of water" are logs, not questions
        from personal_assistant.agent.log_intent import explicit_log

        if explicit_log(low):
            return Intent("LOG", dom, sens, 0.85, "explicit_log")
        from personal_assistant.agent.daybook.route import log_command, measured_statement

        if log_command(low):  # "could you record 40 minutes of swimming" is a log command, not a question
            return Intent("LOG", dom, sens, 0.9, "log_command")
        if measured_statement(
            low
        ):  # "aaj 20 minute meditation kiya", "aaj 5 km daudi": a report with its amount
            return Intent("LOG", dom, sens, 0.85, "measured_statement")
    if _GREETING.match(low):
        return Intent("CHAT", (), (), 0.95, "greeting")
    if is_question(low):
        return Intent("ASK", dom, sens, 0.85, "question")
    if negated:
        return Intent("NOOP", dom, sens, 0.8, "negated")
    # 4 log: an explicit cue, or a first-person past-tense event
    activity = bool(_ACTIVITY.search(low))
    if cue:
        return Intent("LOG", dom, sens, 0.9, "log_cue")
    if _EMOTION_STATEMENT.match(low):  # a feeling, not a loggable fact: ask once, gently
        return Intent("CLARIFY", dom, sens, 0.4, "emotion", reply=EMOTION_QUESTION)
    if activity and _PAST.search(low) and len(low.split()) >= 2:
        return Intent("LOG", dom, sens, 0.8, "past_event")
    # 5 a bare topic or feeling with no verb and no cue: the one fixed question
    words = low.split()
    if len(words) <= 8 and (activity or _FEELING_ONLY.match(low)) and not _LOOKING_FOR.search(low):
        return Intent("CLARIFY", dom, sens, 0.4, "bare_topic", reply=CLARIFY_QUESTION)
    return Intent("OTHER", dom, sens, 0.0, "no_rule")


def yields_to_advice(text: str) -> bool:
    """The fast router's "that is a question, so I have not done anything" reply (kind no_action) gives way to the advice
    path when the rules read the same text as advice. Nothing was going to run either way; the user gets an answer."""
    return decide_rules(text).kind == "ADVISE"


# ---- the model (step 4) -------------------------------------------------------------------------------------------
def _parse_model(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else None


async def _ask_model(model: ModelFn, text: str, history: Sequence[Any] | None) -> Intent | None:
    import asyncio

    ctx = [f"{r}: {t[:300]}" for r, t in _turns(history)[-4:]]
    try:
        raw = await asyncio.wait_for(model(text[:MAX_INPUT_CHARS], ctx), MODEL_TIMEOUT_S)
    except Exception:
        return None
    data = _parse_model(raw)
    if data is None:
        return None
    kind = str(data.get("kind", "")).upper()
    try:
        conf = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None
    if kind not in MODEL_KINDS or not 0.0 <= conf <= 1.0:
        return None
    # the model may add domains or sensitivities but never remove what the rules found
    dom = tuple(d for d in data.get("domains", ()) if isinstance(d, str) and d in _DOMAINS)
    sen = tuple(s for s in data.get("sensitivities", ()) if isinstance(s, str) and s in _SENS)
    return Intent(
        kind,
        tuple(dict.fromkeys((*domains_for(text), *dom)))[:4],
        tuple(dict.fromkeys((*sensitivities_for(text), *sen))),
        conf,
        "model",
        source="model",
    )


def _clarify(base: Intent) -> Intent:
    return Intent(
        "CLARIFY",
        base.domains,
        base.sensitivities,
        min(base.confidence, 0.5),
        base.reason or "low_confidence",
        reply=CLARIFY_QUESTION,
    )


async def classify(
    text: str,
    history: Sequence[Any] | None = None,
    model: ModelFn | None = None,
    *,
    today: date | None = None,
    now: datetime | None = None,
) -> Intent:
    """Classify one utterance. `model(text, context_lines)` is an optional async callable returning a dict or JSON string
    `{"kind", "domains", "sensitivities", "confidence"}`; it is called only when the rules found nothing or disagreed."""
    # 1 crisis first, on the raw text and on the normalised text: the existing check stays authoritative
    if check_crisis(text or "") is not None or check_crisis(normalize(text)) is not None:
        return Intent("CRISIS", confidence=1.0, reason="crisis")
    norm = normalize(text)
    if not norm:
        return Intent("OTHER", confidence=1.0, reason="empty")
    low = repair_lead_verb(norm.lower()) if len(norm) <= MAX_INPUT_CHARS else norm.lower()
    negated = bool(_DECLINE.search(_FORGET.sub(" ", low)) or _NEGATION.search(_FORGET.sub(" ", low)))
    # 2 the existing fast router (never on a negation: "don't remind me" must not reach a write)
    if not negated and len(norm) <= 400:
        routed = _from_router(low if low != norm.lower() else norm, today, now)
        # "that is a question, so I have not done anything": an advice question goes to advice instead
        if routed is not None and routed.reason == "router_no_action" and yields_to_advice(low):
            routed = None
        if routed is not None and not (
            routed.kind in ("LOG", "COMMAND") and is_question(low) and not _POLITE_REQUEST.match(low)
        ):
            return routed
    # 3 rules
    rules = decide_rules(low, history)
    if rules.kind == "REMIND" and today is not None:
        rules = _remind_intent(repair_lead_verb(norm) if len(norm) <= MAX_INPUT_CHARS else norm, today, now)
    if rules.kind not in ("OTHER", "CLARIFY") or model is None:
        return rules
    # 4 the model, only for "nothing matched" or "two rules matched"
    if rules.reason == "bare_topic":
        return rules  # a bare topic gets the fixed question, not a model guess
    got = await _ask_model(model, norm, history)
    if got is None or got.confidence < MIN_CONFIDENCE:
        return _clarify(rules if rules.kind == "CLARIFY" else got or rules)
    return got
