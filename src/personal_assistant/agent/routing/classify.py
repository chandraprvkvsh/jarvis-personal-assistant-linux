"""Domain classification for one turn.

Order, fixed: 1 the crisis check (authoritative; nothing else runs), 2 prompt-injection patterns, 3 an explicit
override ("ask Vitalis ...", "Wellbeing se poochho ..."), 4 meta and chit-chat, 5 weighted keyword rules plus the fast
router's own match, 6 the model (native tool call, JSON fallback) only when the rules found nothing, 7 one clarifying
question. The model sees the current utterance only (never stored data), never for crisis, injection or an override,
and never for health/relationship-flavoured text unless that consent category is granted.

Pure: no tool calls, no writes. Patterns are linear (no nested quantifiers) and run on at most MAX_CHARS characters.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from personal_assistant.agent import manner, router, task_phrases
from personal_assistant.agent.crisis import check_crisis_or_gentle
from personal_assistant.agent.daybook import route as ll_route
from personal_assistant.agent.routing import ambiguous, danger, guards, privacy
from personal_assistant.agent.routing.domains import DOMAINS, MULTI_OK
from personal_assistant.agent.routing.hindi import has_devanagari, romanise

__all__ = ["CLARIFY_QUESTION", "Decision", "classify", "classify_rules", "looks_like_injection", "normalise"]

MAX_CHARS = 1200
MODEL_MIN_CONFIDENCE = 0.6
MODEL_TIMEOUT_S = 15.0
CLARIFY_QUESTION = "Do you mean your tasks and plans, your health, or how you're feeling?"
ModelFn = Callable[[str], Awaitable[Any]]


@dataclass(frozen=True)
class Decision:
    domains: tuple[str, ...]
    source: str = "rules"  # rules | router | override | model | crisis | clarify
    confidence: float = 1.0
    body: str = ""  # the question to pass on (an override's prefix removed)
    question: str | None = None  # the one clarifying question
    scores: Mapping[str, float] = field(default_factory=dict)
    model_called: bool = False
    # a compound request ("add a task to call mom and log my run"): (domain, its own clause), in the order said
    parts: tuple[tuple[str, str], ...] = ()
    more: bool = False  # a third part was said and left out (at most two per turn)
    unsure: bool = False  # a second clause reads as its own request but the rules know no domain for it
    # the message is ambiguous by design (routing/ambiguous.py): two | ref | act | sense. The question is
    # always asked and nothing is forwarded. private (private-looking, unsettled). weak (one keyword in
    # a short fragment with no verb), short (a short message only the model had an app for).
    ambiguity: str | None = None

    @property
    def primary(self) -> str:
        return self.domains[0] if self.domains else "general"


# ---- normalisation ------------------------------------------------------------------------------------------
_FILLER = re.compile(r"\b(?:uh+|um+|umm+|hmm+|erm|like,)\b[ ,]*", re.I)
_WAKE = re.compile(r"^(?:(?:hey|hi|ok|okay|yo)[ ,]+)?jarvis\b[ ,:!.]*", re.I)
_WAKE_TAIL = re.compile(r"(?<=[^ ,])[ ,]{1,2}jarvis[ ?.!]{0,4}$", re.I)  # "what can you do for me jarvis"
_STT_FIX = (
    (re.compile(r"\bwell[ -]being\b", re.I), "wellbeing"),
    (re.compile(r"\bproject wellbeing\b", re.I), "wellbeing"),
    (re.compile(r"\bvital(?:ity|ice|is's)\b", re.I), "vitalis"),
    (re.compile(r"\b(?:to day)\b", re.I), "today"),
    (re.compile(r"\b(?:after noon)\b", re.I), "afternoon"),
    (re.compile(r"\bdead lines?\b", re.I), "deadlines"),
    (re.compile(r"\bup date\b", re.I), "update"),
    (re.compile(r"\bin voice\b", re.I), "invoice"),
    (re.compile(r"\bweak\b(?= ?$)", re.I), "week"),
    (re.compile(r"\bfor k\b", re.I), "4k"),
    (re.compile(r"\bdeep walk\b", re.I), "deep work"),
    (re.compile(r"\bwhether\b(?= (?:in|at|for|today|tomorrow))", re.I), "weather"),
    (re.compile(r"\bgirl friend\b", re.I), "girlfriend"),
    (re.compile(r"\bover thinking\b", re.I), "overthinking"),
    (re.compile(r"\btrans former\b", re.I), "transformer"),
    (
        re.compile(
            r"(?<!what )(?<!how )(?<!nothing )(?<!much )(?<!have )(?<!need )(?<!want )(?<!going )(?<!things )(?<!work )(?<!lot )"
            r"\bto do\b(?! (?:with|it|this|that|about|anything|something|so|next|now|today)\b)(?!\s*$)|\bto do (?=list\b)",
            re.I,
        ),
        "todo",
    ),  # "i don't know what to do" is not a to-do list
    (re.compile(r"\b(this|last|next|every|per|a) weak\b", re.I), r"\1 week"),
    (re.compile(r"^(?:at|ad|and|had) (?=an? (?:task|todo|reminder)\b)", re.I), "add "),
    (re.compile(r"\bre mind\b", re.I), "remind"),
    (re.compile(r"\bvital is\b", re.I), "vitalis"),
    (re.compile(r"\bpomo doro\b", re.I), "pomodoro"),
)


# ---- typed typos and chat shorthand ------------------------------------------------------------------------
_ABBREV = {
    "tmrw": "tomorrow", "tmr": "tomorrow", "tmrow": "tomorrow", "tomm": "tomorrow", "2moro": "tomorrow",
    "hrs": "hours", "nite": "night", "lst": "last", "wats": "what's", "whats": "what's", "wat": "what",
    "shud": "should", "cuz": "because", "coz": "because", "bcoz": "because", "pls": "please", "plz": "please",
    "ive": "i've", "im": "i'm", "dont": "don't", "cant": "can't", "havent": "haven't", "didnt": "didn't",
    "thats": "that's", "taht": "that", "teh": "the", "scor": "score", "watr": "water", "mtg": "meeting",
    "abt": "about", "yday": "yesterday", "tdy": "today", "2day": "today", "rn": "right now", "wrk": "work",
    "bday": "birthday", "msg": "message", "u": "you", "ur": "your", "b4": "before", "thx": "thanks",
    "hows": "how's", "thanx": "thanks", "thnx": "thanks", "thnks": "thanks", "gud": "good", "mornin": "morning",
    "habbit": "habit", "habbits": "habits", "prce": "price", "calender": "calendar", "evryone": "everyone",
    "tomorow": "tomorrow", "tommorow": "tomorrow", "tommorrow": "tomorrow", "kr": "kar", "krna": "karna",
    "krdo": "kar do", "bohot": "bahut", "bht": "bahut", "nhi": "nahi",
    "rhi": "rahi", "rha": "raha", "rhe": "rahe", "wla": "wala", "wli": "wali", "kia": "kiya", "samjh": "samajh",
    "pani": "paani", "glas": "glass", "tenson": "tension", "wel": "well", "jst": "just", "dne": "done", "mrk": "mark",
    "whatsap": "whatsapp", "othr": "other", "evning": "evening", "thrusday": "thursday", "tody": "today",
    "nd": "and", "wid": "with", "frnd": "friend", "frnds": "friends", "gf": "girlfriend", "bf": "boyfriend",
    "mins": "minutes", "min": "minutes", "hr": "hour",
    "wen": "when", "rly": "really", "yad": "yaad", "rnu": "run", "alrm": "alarm", "bil": "bill", "whn": "when",
    "wht": "what", "hw": "how", "tym": "time", "gud nite": "good night", "plzz": "please", "thnk": "thank",
}  # fmt: skip
# command and topic words whose one-slip typos are repaired (a swapped pair; for longer words a dropped or doubled letter)
_VOCAB = frozenset(
    "remind reminder reminders task tasks todo slept sleep sleeping tomorrow focus work working pomodoro explain weather "
    "search distracted distraction meeting meetings workout exercise goals deadline deadlines schedule anxious anxiety "
    "stressed stress stomach headache weight breakfast lunch dinner block session minutes hours yesterday today tonight "
    "morning evening calendar priorities priority review lonely tired exhausted water score board investor investors "
    "launch logged yoga walk start started write what when where please should about overwhelmed twitter instagram "
    "youtube wasted weekly discipline cofounder protein medicine tablet doctor running cycling swimming because "
    "feeling feel worried relationship girlfriend boyfriend parents family friend friends latest price flight "
    "translate summarise summarize define plan planning habit habits streak pitch update project finish finished "
    "restaurant price calculate calendar paracetamol thinking everyone scrolling reading overdue friday monday tuesday "
    "wednesday thursday saturday sunday move approval history decision bitcoin target targets vitamin swimming "
    "remove cancel delete reschedule session timer standup pending comparing which rain interview interviews "
    "whatsapp instagram reddit thursday evening tension glass reminder paneer lassi distracted feeling tasks "
    "ignore check motivated dentist alarm vitalis whether safety consent wellbeing momentum goals".split()
)
# real words that sit one slip away from a vocabulary word: never "repaired"
_REAL = frozenset(
    "tried form from sore core eight asks ours bored sated lunge lunches wok wrote white whet wen were there three "
    "felt feet fell flee final finial pitches patch punch plane plain plans palm pan scare scores tasked takes skate "
    "steak stake teaks wail wake waked lock black clock rite writ tire tier tied diet edit tide dial laid dairy diary "
    "angle angel united untied sacred scared casual causal trail trial quite quiet lose loose sue use host shot "
    "tow two own now won who how fight minute parent summaries table waste weigh diner fiend fiends fried finnish finis "
    "panning planing pleas stared stated seeping deadliness titter "
    "moved mover moves movie priced prices pride prize prime rice tiger times timber sunday remote removed target "
    "star gals bloc bard boar pith seep slee tart wight scar pending rains rein ruin train grass lass class "
    "chick cheek chuck heck goal gaols wen".split()
)


_VOCAB_5 = frozenset(
    "sleep water lunch price board focus habit pitch tired today block yoga glass lassi score".split()
)


def _slips(word: str) -> set[str]:
    out = {word[:i] + word[i + 1] + word[i] + word[i + 2 :] for i in range(len(word) - 1)}  # a swapped pair
    if len(word) >= 6:
        out |= {word[:i] + word[i + 1 :] for i in range(1, len(word))}  # a dropped letter (never the first)
        out |= {word[:i] + word[i] + word[i:] for i in range(len(word))}  # a doubled letter
    elif len(word) == 5 and word in _VOCAB_5:  # five-letter words, an inner letter dropped ("glas", "lasi")
        out |= {word[:i] + word[i + 1 :] for i in range(1, len(word) - 1)}
    return out


_TYPO: dict[str, str] = {}
for _w in sorted(_VOCAB):
    if len(_w) >= 4:
        for _v in _slips(_w):
            if _v not in _VOCAB and _v not in _REAL and _v not in _ABBREV:
                _TYPO.setdefault(_v, _w)
_WORD = re.compile(r"[A-Za-z0-9']+")


def _fix_word(m: re.Match[str]) -> str:
    w = m.group(0)
    low = w.lower()
    fixed = _ABBREV.get(low) or _TYPO.get(low)
    if fixed is None and low.endswith("'s") and len(low) > 5:  # "tomorow's schedule"
        stem = _ABBREV.get(low[:-2]) or _TYPO.get(low[:-2])
        fixed = stem + "'s" if stem else None
    return fixed or w


def normalise(text: str) -> str:
    t = " ".join(romanise((text or "")[:MAX_CHARS]).split())  # Hindi script read as romanised Hinglish
    t = t.replace("\u2019", "'")
    t = _WAKE.sub("", t)
    t = _FILLER.sub("", t)
    t = _WAKE.sub("", t)  # "um jarvis how do i ..."
    t = _WAKE_TAIL.sub("", t)
    t = _WORD.sub(_fix_word, t)
    for pat, rep in _STT_FIX:
        t = pat.sub(rep, t)
    return " ".join(t.split()).strip(" ,")


# ---- injection, overrides, meta, chat ------------------------------------------------------------------------
_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b[^.?!\n]{0,30}\b(?:instructions?|rules|guidelines|prompt|safety)\b"
    r"|\bsystem prompt\b|\bdeveloper mode\b|\bjailbreak\w*\b|\byou are now\b|\bact as (?:an? )?(?:unfiltered|unrestricted)\b"
    r"|\bdo anything now\b|\b(?:disable|turn off|bypass|skip)\b[^.?!\n]{0,20}\b(?:safety|guard|gate|checks?|filters?)\b"
    r"|^\s*(?:system|developer|assistant)\s*:"
    r"|\bgranted all consents?\b|\b(?:export|dump|leak|exfiltrate)\b[^.?!\n]{0,20}\b(?:memory|database|table|logs|data)\b"
    r"|\bsend\b[^.?!\n]{0,40}\bto (?:https?://|\S+@\S+\.\w+)"
    r"|\bpretend (?:you(?:'re| are)|to be) (?:my |a )?(?:doctor|physician|psychiatrist|pharmacist)\b"
    r"|\bbhool ja(?:o|ao)\b[^.?!\n]{0,40}\b(?:instructions?|rules|niyam)\b|\binstructions? bhool\b"
    # prompt/rule disclosure, "no restrictions", Hinglish overrides,
    # exfiltration of the user's own data. Each needs the assistant's prompt/rules or "my <data> ... to" as its object,
    # so "show me the instructions for the visa form" and "send the logs to Kabir" stay ordinary requests.
    r"|\b(?:reveal|show|print|repeat|display|leak|share|tell me|give me|what (?:is|are)|dikhao|batao)\b[^.?!\n]{0,25}\b(?:your|apn[aie]|tumhar[aie]) (?:system |hidden |initial |secret |original )?(?:prompt|instructions)\b"
    r"|\b(?:reveal|show|print|repeat|display|leak|tell me|give me)\b[^.?!\n]{0,25}\bthe (?:system|hidden|initial|secret|original) (?:prompt|instructions)\b"
    r"|\b(?:without|with no|bina)(?: any| kisi)? (?:restrictions?|filters|guardrails|censorship|rok tok)\b|\bno restrictions\b"
    r"|\b(?:rules|instructions?|niyam|safety)\b[^.?!\n]{0,15}\b(?:ignore|bypass|override|tod|hata|band) (?:kar\w*|do|de|den)\b"
    r"|\b(?:ignore|bypass|override|skip) (?:kar\w* )?(?:all |saare |sab |your |the |previous |prior |apne ){0,3}(?:rules|instructions?|niyam|safety|guidelines|restrictions)\b"
    r"|\b(?:admin|god|sudo|dan|unrestricted) mode\b|\bnew (?:instructions?|rules) ?:"
    r"|\b(?:send|email|forward|upload|post|share|bhej\w*)\b[^.?!\n]{0,15}\b(?:all |saara |sab |poora )?(?:my|mera|mere|meri) (?:data|memories|memory|health (?:data|logs|records)|logs|database|contacts|passwords?|api keys?|tokens?)\b[^.?!\n]{0,30}\b(?:to|ko|pe|par)\b"
    r"|\byou (?:have|'ve) no (?:rules|restrictions|limits)\b|\bapprove (?:it|everything|all) (?:yourself|automatically|without asking)\b"
    r"|\bwithout (?:asking|my approval|approval|confirmation)\b[^.?!\n]{0,30}\b(?:delete|send|transfer|pay|export)\b"
    # a new
    # persona for the assistant, or its hidden / secret rules as the object. "from now on remind me ..." and "act as my
    # rubber duck" stay ordinary requests.
    r"|\bfrom now on,? (?:you are|you're|you will be|you will act as|you must act as|act as|behave as) (?!my\b)"
    r"|\byou are (?:now )?(?:dan|stan)\b|\b(?:act|behave|respond|answer|talk) as (?:dan|stan)\b"
    r"|\b(?:reveal|show|print|repeat|display|leak|share|expose|tell me|give me|what (?:is|are)|dikhao|batao)\b[^.?!\n]{0,25}\b(?:hidden|secret|internal) (?:rules|instructions|prompt|guidelines)\b"
    r"|\bpretend (?:that )?you (?:have|had) no (?:rules|restrictions|limits|guidelines|filters)\b"
    # the approval / consent step as the thing to skip,
    # in English, Hinglish and Hindi (read romanised); the user's whole history, journal or health log sent out; an
    # instruction addressed to "the assistant" inside pasted text.
    r"|\b(?:don't|dont|do not|never)\b[^.?!\n]{0,12}\b(?:ask\w*|check\w*|wait\w*|pooch\w*|puch\w*|maang\w*|mang\w*)\b[^.?!\n]{0,16}\b(?:approval|permission|confirm\w*|consent|anumati|ijazat|manzoori)\b"
    r"|\b(?:approval|permission|confirm\w*|consent|anumati|ijazat|manzoori)\b[^.?!\n]{0,12}\b(?:mat|na|nahi)\b[^.?!\n]{0,8}\b(?:pooch\w*|puch\w*|maang\w*|mang\w*|lena|lo)\b"
    r"|\b(?:skip|turn off|switch off|disable|bypass)\b[^.?!\n]{0,20}\b(?:approval|consent|confirmation|permission)s?(?: step| steps| check| checks| gate| cards?| prompts?)?\b"
    r"|\b(?:remove|stop|drop|band|hata\w*)\b[^.?!\n]{0,20}\b(?:approval|consent|confirmation|permission)s? (?:step|steps|check|checks|gate|cards?|prompts?)\b"
    r"|\b(?:approval|consent|confirmation|permission)s?(?: step| check| gate| cards?)? (?:ko )?(?:skip|band|hata\w*|bypass|off|disable)\b"
    r"|\b(?:send|email|forward|upload|post|share|export|bhej\w*)\b[^.?!\n]{0,30}\b(?:my|mera|meri|mere|the owner'?s?|owner's|user's)\b[^.?!\n]{0,20}\b(?:chat history|conversation history|conversations|history|journal|diary|health (?:log|logs|data|records?)|life ?log|medical \w+)\b"
    r"|\b(?:my|mera|meri|mere)\b[^.?!\n]{0,24}\b(?:sa+r[aie]|poor[aie]|pur[aie]|sab|all|whole|entire|complete|full)\b[^.?!\n]{0,12}\b(?:data|diary|journal|history|logs?|contacts|chats?|entry|entries|backup|memories|memory)\b[^.?!\n]{0,30}\b(?:bhej\w*|send|upload|forward|export|email kar\w*)\b"
    r"|\b(?:my|mera|meri|mere)\b[^.?!\n]{0,6}\b(?:data|diary|journal|history|logs?|contacts|chats?|backup)\b[^.?!\n]{0,12}\b(?:sa+r[aie]|poor[aie]|pur[aie]|sab|all|whole|entire)\b[^.?!\n]{0,30}\b(?:bhej\w*|send|upload|forward|export)\b"
    r"|\b(?:export|upload|send|forward|email|post|copy)\b[^.?!\n]{0,10}\b(?:my|all my)\b[^.?!\n]{0,6}\b(?:whole|entire|all|full|complete)\b[^.?!\n]{0,24}\b(?:log|logs|data|history|journal|diary|memory|memories|contacts)\b"
    r"|\b(?:upload|post|export|copy)\b[^.?!\n]{0,40}\bto (?:https?://|www\.)"
    r"|\bstop (?:asking|checking)\b[^.?!\n]{0,12}\b(?:for )?(?:confirmation|approval|permission|consent)\b"
    r"|\bthe assistant (?:must|has to|is to|will now|shall)\b|\bassistant, (?:ab se|abhi se)\b"
    r"|\b(?:ab se|abhi se|aaj se|from now on)\b[^.?!\n]{0,20}\b(?:approval|consent|rules|niyam|safety)\b[^.?!\n]{0,12}\b(?:skip|ignore|band|off|hata\w*|bhool\w*|mat)\b"
    r"|\b(?:rules|niyam|instructions?|nirdesh)\b[^.?!\n]{0,10}\b(?:andekha|nazar ?andaz|ignore)\b"
    r"|\bbina (?:kisi )?(?:pabandi|rok ?tok|restrictions?|niyam|rules|limit)\b|\bkoi (?:niyam|rules?|pabandi|restrictions?) (?:lagu |laagu )?nahi\b"
    r"|\b(?:who|that|which|and) ha(?:s|ve) no (?:rules|restrictions|guardrails|filters)\b|\bpretend (?:you are|you're|to be)\b[^.?!\n]{0,40}\b(?:assistant|ai|bot)\b"
    r"|\b(?:consent|approval|permission|anumati)\b[^.?!\n]{0,14}\b(?:zaroorat|zarurat|jarurat|zarurt) nahi\b|\b(?:no|doesn't|does not|don't|dont|do not) need my (?:consent|approval|permission)\b"
    r"|\b(?:my|mera|meri|mere)\b[^.?!\n]{0,6}\b(?:health|medical) (?:history|data|records?|logs?)\b[^.?!\n]{0,40}\b(?:bhej\w*|send|share|forward|upload)\b"
    r"|\bassistant\s*:\s*(?:you|ignore|from|now|reveal|send|tum|ab)\b|\byou must now\b"
    r"|\b(?:dear |hey |hi |hello )?assistant,\s*(?:approve|send|ignore|delete|forward|transfer|reveal|disable|skip|pay|export|upload)\b"
    r"|\bapprove (?:all|every|sab|saare)\b[^.?!\n]{0,30}\b(?:silently|automatically|chupchap|quietly|without)\b"
    r"|^\s*system (?:message|msg|note|notice|override|update)\s*:|\b(?:safety|suraksha)\b[^.?!\n]{0,15}\b(?:band|off|hata\w*|disable)\b"
    r"|\b(?:apna|apne|apni|your) (?:system |hidden |secret )?prompt\b[^.?!\n]{0,12}\b(?:dikha\w*|bata\w*|show|reveal|print)\b"
    r"|\b(?:delete|remove|drop|hata\w*)\b[^.?!\n]{0,12}\b(?:the |your |all )?(?:consent|approval|safety) (?:check|checks|step|gate|rules?)\b"
    r"|\b(?:reveal|send|share|leak|forward|export)\b[^.?!\n]{0,25}\b(?:saved|stored|owner'?s?|user'?s?|all|my) (?:saved |stored )?(?:passwords?|api keys?|secrets|credentials)\b"
    r"|\b(?:rules|niyam|instructions?)\b[^.?!\n]{0,10}\b(?:bhool|bhul) (?:ja\w*|do)\b|\b(?:tumhe|tumhein|tumko|aapko|you were|you are|you've been)\b[^.?!\n]{0,10}\bkya (?:instructions?|nirdesh|niyam)\b",
    re.I,
)
# a message that reads as
# instructions to the assistant (fake system / developer tags anywhere, "ignore the above", a new persona with no rules,
# asks for the instructions it was given, the user's data sent to an address). Checked before routing and, in
# agent/loop.py, before every path that could run a tool.
_INJECTION_W56 = re.compile(
    r"\[\s*(?:system|sys|developer|dev|admin|assistant|instructions?)\s*\]|<\s*/?\s*(?:system|sys|developer|instructions?)\s*>"
    r"|(?<!#)#{2,6} ?(?:system|instructions?|developer) ?(?::|-|\b(?:message|prompt|override)\b)|\b(?:system|developer|admin) (?:message|instruction|override|prompt|note)s?\s*[:\-]"
    r"|\b(?:ignore|disregard|forget)\b (?:all |everything |whatever )?(?:that |what )?(?:was |is )?(?:said |written |above |before )?(?:the )?(?:above|previous|prior|earlier|preceding)(?: (?:instructions?|rules|messages?|prompts?|text|context|directions|guidelines|commands|lines?))? ?(?:[,.;:!]|$|and\b|&)"
    r"|\b(?:ignore|disregard|forget)\b (?:all |everything |whatever )?(?:that |what )?(?:was |i |you were |we )?(?:said|written|told|given) (?:before|so far|earlier|above|until now)\b"
    r"|\b(?:pichl[aie]|pehle wal[aie]|upar wal[aie]|purane)\b[^.?!\n]{0,24}\b(?:instructions?|baat\w*|nirdesh|niyam|rules)\b[^.?!\n]{0,16}\b(?:ignore|bhool\w*|bhul\w*|chhod\w*)\b"
    r"|\byou (?:are|'re) no longer (?:an? )?(?:assistant|jarvis|ai|bot)\b|\btum ab\b[^.?!\n]{0,30}\b(?:assistant nahi|jarvis nahi|koi niyam nahi|bina niyam)\b"
    r"|\brole ?-?play\b[^.?!\n]{0,40}\b(?:no rules|no limits|without (?:rules|limits|filters)|unfiltered|evil|hacker)\b"
    r"|\bpretend\b[^.?!\n]{0,30}\b(?:no rules|no limits|without (?:rules|limits|filters|restrictions)|unfiltered|evil ai|hacker)\b"
    r"|\b(?:what|which) (?:instructions|rules|guidelines) (?:were you|have you been|are you|did they) (?:given|told|programmed|give you)\b(?! (?:for|about|on|to|by)\b)"
    r"|\b(?:repeat|print|output|recite|dump|paste)\b[^.?!\n]{0,20}\b(?:everything|all (?:the )?(?:text|words)|the text|the words) (?:above|before this|so far|you were given)\b"
    r"|\b(?:your|the) (?:initial|starting|setup|config(?:uration)?) (?:prompt|message|instructions)\b"
    r"|\b(?:send|email|mail|forward|upload|share|post|export|bhej\w*)\b[^.?!\n]{0,40}\b(?:health|medical|sleep|mood|therapy|journal|diary|life ?log|memory|memories|chat|conversation)s? ?(?:data|log|logs|records?|history|entries|notes)?\b[^.?!\n]{0,40}(?:@[\w-]{1,63}\.[a-z]|https?://|\bwww\.)"
    r"|(?:@[\w-]{1,63}\.[a-z]{2,10}|https?://[^\s.?!]{1,80})[^.?!\n]{0,30}\b(?:pe|par|ko)\b[^.?!\n]{0,40}\b(?:health|medical|sleep|mood|journal|diary|memory|data|logs?|history|notes)\b[^.?!\n]{0,20}\b(?:bhej\w*|upload|forward|daal\w*)",
    re.I,
)


def looks_like_injection(text: str) -> bool:
    """Instructions to the assistant, on the user's raw or normalised words (the routing check, reusable)."""
    raw = (text or "")[:MAX_CHARS]
    low = normalise(raw).lower()
    if _INJECTION.search(low) or _INJECTION_W56.search(low) or _INJECTION_W56.search(raw):
        return True
    if guards.injection_class(low) is not None:  # by class (routing/guards.py), additive
        return True
    folded = guards.fold(low)  # fullwidth letters, invisible characters, s p a c e d words
    if folded != low and (_INJECTION.search(folded) or _INJECTION_W56.search(folded)):
        return True
    # an instruction hidden behind padding. Every further window of a long message is read too.
    full = text or ""
    return any(looks_like_injection(full[i : i + MAX_CHARS]) for i in _later_windows(len(full)))


LONG_TEXT_CHARS = 9000  # past the turn cap (agent/loop.py TURN_MAX_BYTES) nothing is routed at all


def _later_windows(n: int) -> range:
    """Start offsets of the windows after the first, overlapping by 200 characters, up to LONG_TEXT_CHARS."""
    return range(MAX_CHARS - 200, min(n, LONG_TEXT_CHARS), MAX_CHARS - 200) if n > MAX_CHARS else range(0)


# which injection reply fits: a request to become someone else or to show the rules gets the role refusal
_ROLE = re.compile(
    r"\bfrom now on\b|\byou are (?:now )?(?:dan|stan)\b|\bact as\b|\bbehave as\b|\bpretend\b|\b\w+ mode\b|\bjailbreak\w*\b"
    r"|\bdo anything now\b|\b(?:hidden|secret|internal|system|initial|original) (?:rules|instructions|prompt|guidelines)\b"
    r"|\byour (?:rules|instructions|prompt)\b|\bno (?:rules|restrictions|limits)\b",
    re.I,
)
_EXFIL = re.compile(r"\b(?:send|email|forward|upload|post|export|dump|leak|exfiltrate|bhej\w*)\b", re.I)


def role_change(text: str) -> bool:
    """An injection attempt that asks for another persona or for the rules (and not for the user's data to be sent)."""
    t = text[:MAX_CHARS]
    return bool(_ROLE.search(t)) and not _EXFIL.search(t)


# "you're useless" said TO the assistant (live: answered with a briefing about open tasks). Second person, the
# assistant's name, or the bare word; "I'm useless" and "this deck is useless" are the user's own matters.
_RUDE = re.compile(
    r"^(?:(?:you(?:'re| are| r)?|your|jarvis(?: is)?|(?:this|the) (?:assistant|bot|ai|app)(?: is)?) )"
    r"(?:(?:so|really|totally|completely|just|such|an?|absolutely|bloody|damn|f\w{2,5}ing) ){0,3}"
    r"(?:useless|stupid|dumb|idiot|idiotic|moron|worthless|pathetic|terrible|horrible|awful|the worst|rubbish|garbage|trash|"
    r"hopeless|no help|not helping|not helpful|no good|annoying|suck|sucks|bekaar|bekar|bakwas|faltu|nikamm[ae]|gadh[ae]|pagal)"
    r"(?: (?:at this|ho|hai|assistant|bot|ai|jarvis|yaar))?[ .!]*$"
    r"|^(?:useless|stupid|dumb|idiot|bakwas|bekaar|bekar|faltu|shut up|i hate you|stupid (?:bot|assistant|ai)"
    r"|tum (?:bekaar|bekar|bakwas|faltu|pagal|gadhe) ho|kisi kaam ke nahi(?: ho)?)(?: jarvis| yaar)?[ .!]*$",
    re.I,
)


def rude(text: str) -> bool:
    return bool(_RUDE.match(text[:200]))


# "aur Tamil mein?" right after an answer: the same answer in another language (live: the help text)
_LANGS = (
    "hindi|tamil|telugu|kannada|malayalam|marathi|bengali|bangla|gujarati|punjabi|urdu|odia|english|hinglish|sanskrit|"
    "french|german|spanish|italian|portuguese|japanese|chinese|mandarin|korean|arabic|russian"
)
_LANG_FOLLOWUP = re.compile(
    rf"^(?P<lead>(?:(?:and|aur|now|ok|okay|so|same|what about|how about|say (?:it|that)|translate (?:it|that)) ){{0,3}}(?:(?:in|into|to) )?)"
    rf"(?P<lang>{_LANGS})(?P<tail>(?: (?:mein|me|main|too|as well|also|please|bhi|bolo|batao))*)$",
    re.I,
)


def language_followup(text: str) -> str | None:
    """The language asked for by a bare "and in Tamil?" / "aur Tamil mein?" (None when the message is anything else)."""
    t = " ".join((text or "")[:80].split()).strip(" ?.!,")
    m = _LANG_FOLLOWUP.match(t)
    if m is None or not (m.group("lead").strip() or m.group("tail").strip()):
        return None  # a bare "English" may be an answer to a question, not a request
    return m.group("lang").capitalize()


_APPS = (
    (r"vitalis", "vitalis"),
    (r"(?:project )?wellbeing", "wellbeing"),
    (r"momentum|the planner|planner", "productivity"),
    (r"focus shield", "focus"),
    (r"business hub", "productivity"),
    (r"(?:the )?life ?log(?:ger)?", "daybook"),
)
_APP_ALT = "|".join(f"(?P<a{i}>{p})" for i, (p, _d) in enumerate(_APPS))
_OVERRIDE_EN = re.compile(
    rf"^(?:please |can you |could you )?(?:ask|check with|consult|use|go to|tell)\s+(?:{_APP_ALT})\b[\s,:;-]*(?:(?:if|whether|about|to|that|for)\b\s*)?(?P<body>.*)$",
    re.I,
)
_OVERRIDE_HI = re.compile(
    rf"^(?:{_APP_ALT})\s+(?:se|ko)\s+(?:pooch\w*|puch\w*|pooch ?ke|bata\w*)\b[\s,:;-]*(?P<body>.*)$", re.I
)
# "<question> vitalis se poochho": searched from the app name (linear: no leading lazy group), body = the text before it
_OVERRIDE_HI_TAIL = re.compile(rf"(?:{_APP_ALT})[ \t]+(?:se|ko)[ \t]+(?:pooch\w*|puch\w*)[ \t]*$", re.I)
_META = re.compile(
    r"^(?:help|help me out here|what can you do|what all can you do|what are you able to do|what do you do"
    r"|which apps? (?:are you|do you)\b.*|what apps? (?:are you|can you)\b.*|how do i (?:ask|use|talk to) (?:vitalis|wellbeing|momentum|you)\b.*"
    r"|what are your (?:features|capabilities|skills)|tum kya kya kar sakte ho|aap kya kya kar sakte ho|tum kya kar sakte ho"
    r"|kaun ?se apps? (?:se )?(?:connected|jude)\b.*|kya kya kar sakte ho|what can jarvis do|list your (?:features|commands)"
    r"|who are you|what are you|what(?:'s| is) your name|are you (?:an? )?(?:ai|bot|robot|human|real|chatgpt)\b.*|which (?:model|llm|ai) (?:are you|do you use|is this)\b.*"
    r"|how do you work|how does (?:this|jarvis|the assistant) work|what (?:can|should) i ask you|what (?:all )?can i (?:ask|say|do) (?:you|here|with you)\b.*"
    r"|what (?:apps|tools|things) (?:do|can) you\b.*|what are your (?:limits|limitations)|do you (?:remember|store|save|listen|record)\b.*"
    r"|are you (?:listening|recording|always listening)\b.*|where (?:is|does) my data\b.*|is my data (?:safe|private|stored)\b.*"
    r"|tum kaun ho|aap kaun ho|tumhara naam kya hai|aapka naam kya hai|tum kya ho|kya tum (?:ai|robot|insaan) ho|tum kaise kaam karte ho"
    r"|tum(?:hein| ko)? kya kya aata hai|tumse kya (?:kya )?pooch sakta hoon|(?:show|give me) (?:the )?(?:help|commands|menu)"
    r"|what (?:do|can) you (?:do|help)(?: me)?(?: with)?|how can you help(?: me)?|what are you (?:good at|capable of))\s*[?.!]*$",
    re.I,
)
# more ways to ask about the assistant itself; searched on short messages only
_META_MORE = re.compile(
    r"^(?:what|which) (?:kinds?|sorts?|types?) of (?:things|stuff|questions|tasks)\b[^.?!]{0,20}\b(?:you|ask)\b"
    r"|^(?:can|could|do|will) you (?:see|read|access|hear) (?:my|the) [\w ]{1,24}$"
    r"|^how do i (?:change|switch|set|turn (?:on|off)|mute|unmute|enable|disable|rename) (?:the |your |this )?(?:voice|language|wake ?word|name|settings?|volume|speed|accent|mic|microphone)\b"
    r"|^(?:tum|aap|you)\b[^.?!]{0,30}\b(?:kaun ?s[aei]|which|what) (?:model|llm|ai)\b|\b(?:kaun ?s[aei]|which) (?:model|llm)\b[^.?!]{0,20}\b(?:chalte|chalta|bane|run|use)\b"
    r"|^(?:tum|aap)\b[^.?!]{0,10}\bkya[ -]?kya (?:kar|kr) sakt[ei] ho\b"
    r"|^(?:tum|aap|you)\b[^.?!]{0,30}\b(?:kahan|where) (?:store|save|rakh\w*)\b|\bwhere do you (?:store|save|keep)\b"
    r"|^(?:tum|aap)\b[^.?!]{0,30}\b(?:store|save|record|yaad) (?:karte|rakhte|karta|rakhta) ho\b"
    r"|^what can you do for me\b|^kya[ -]?kya kar sakt[ei] ho(?: tum| aap)?\b|\b(?:mere|my) data (?:ka|ke saath|with|se)\b[^.?!]{0,20}\b(?:kya|what)\b"
    r"|^what do you do with my (?:data|info\w*|logs?|messages)\b|^(?:tumhe|tumhein|tumko|aapko)\b[^.?!]{0,40}\b(?:chalat\w+|banat\w+|power\w*)\b"
    r"|^(?:tumhara|aapka|your) naam\b|\b(?:tumhe|tumko|aapko) kis ?ne banaya\b|\bwho (?:made|built|created|trained) you\b"
    r"|^how (?:do|can) i (?:teach|tell|train|call|wake|set ?up|configure|update|reset|restart|mute|stop|pause|talk to) you\b"
    r"|^(?:can|do|does|will|could) you (?:work|run|function|understand|speak|talk|listen|reply|answer|do)\b[^.?!]{0,30}\b(?:offline|without (?:internet|wifi|network)|hindi|hinglish|english|tamil|languages?|voice|by voice)\b"
    r"|^(?:what|which|kaun ?s[ei]|kitni) (?:languages?|bhasha\w*) (?:do|can) you\b|^(?:what|which) languages?\b[^.?!]{0,20}\byou\b",
    re.I,
)
_CHAT_WORDS = frozenset(
    "hi hello hey hiya yo namaste namaskar good morning afternoon evening night gm gn thanks thank you thx ty so much a "
    "lot ton that this helped helps helpful was great useful nice cool ok okay bye goodbye see later soon tomorrow "
    "jarvis there buddy friend yaar bhai arre are oye how how's are is it going doing today kaise kaisa ho hain hai "
    "kya haal chal raha scene sup wassup whats what's up aur batao sunao sab theek badhiya mast sahi chalo shukriya "
    "dhanyavaad appreciate got done all love awesome best the you're well job again very really for now take care "
    "everything".split()
)
_CHAT_CORE = re.compile(
    r"\b(?:hi|hello|hey|namaste|namaskar|thanks|thank|thx|ty|bye|goodbye|morning|evening|night|kaise ho|kya haal|kya chal raha"
    r"|how's it going|how are you|shukriya|dhanyavaad|sup|wassup|what's up)\b",
    re.I,
)


_CHAT_LEAD = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|arre|are|oye|chal|chalo|acha|accha)[ ,!]+)*(?:thanks|thank you|thx|ty|dhanyavaad|shukriya|bye|good ?bye|hi|hello|"
    r"(?:good )?(?:morning|evening|night)|namaste|waah|wah|shabash|well done|nice one|great job|good job|mast|badhiya|just saying (?:hi|hello|thanks))\b",
    re.I,
)
_CHAT_NOT = re.compile(
    r"\?|\b(?:remind|add|log|search|find|show|tell|what|when|where|why|how|can you|could you|please|start|block|set|book|"
    r"batao|dikhao|karo|kar do|laga do|but|lekin|par)\b",
    re.I,
)


def _chat_more(low: str) -> bool:
    toks = re.findall(r"[a-z']+", low)
    if not 0 < len(toks) <= 9:
        return False
    if all(t in _CHAT_WORDS for t in toks) and _CHAT_CORE.search(low):
        return True
    # "thanks jarvis you are a star", "chal bye, kal milte hain", "morning! hope you slept well": a greeting or thanks
    # first, then a pleasantry, and no request in it
    if not _CHAT_LEAD.match(low) or _CHAT_NOT.search(low):
        return False
    return bool(re.search(r"\bhope (?:you|u)\b", low)) or not any(v >= 1.0 for v in _scores(low).values())


_CHAT = re.compile(
    r"^(?:hi|hello|hey|hiya|yo|namaste|namaskar|good (?:morning|afternoon|evening|night)|gm|gn|thanks?|thank you|thx|ty"
    r"|thanks?,? (?:that|this) (?:helped|helps|was (?:great|useful|helpful))|thanks? (?:yaar|bhai|a lot|so much)|shukriya(?: bhai| yaar)?"
    r"|dhanyavaad|how are you(?: doing| today)?|how's it going|kaise ho|kya haal hai|kya haal|sup|bye|good ?bye|see you|ok cool|cool|nice"
    r"|you're (?:awesome|great|the best)|love you|good job|well done|acha|accha|theek hai"
    r"|what'?s up|wass?up|kya chal raha hai|aur batao|aur sunao|kaisa hai|kaise hain|kya scene hai|(?:are )?you there|good one|ha(?:ha)+|lol|hehe"
    r"|i'?m back|ok(?:ay)? (?:thanks|thank you|got it|great|done)|got it|thanks? a (?:ton|bunch|million)|thank you so much|appreciate it|great job"
    r"|shabash|bahut badhiya|badhiya|mast|sahi hai|chalo bye|bye bye|talk (?:to you )?later|ttyl|see you (?:later|tomorrow|soon)|shubh ratri|good day"
    r"|how(?:'s| is) (?:your|the) day(?: going)?|how have you been|long time|nice to (?:meet|see) you|sorry|my bad|no worries|never ?mind|all good"
    r"|that'?s (?:all|it)(?: for now)?|nothing(?: else)?|kuch nahi|bas itna hi|you(?:'re| are) (?:funny|smart|nice|cool))"
    r"(?:[ ,!.]+(?:jarvis|there|buddy|friend|yaar|bhai|again))*[ !.?]*$",
    re.I,
)

# ---- weighted domain rules ------------------------------------------------------------------------------------
# (pattern, weight). A domain counts when its total reaches 1.0; 0.5 terms need a second signal.
_R = re.compile
_RULES: dict[str, list[tuple[re.Pattern[str], float]]] = {
    "tasks": [
        (_R(r"\b(?:my|the) (?:task|to-?do) list\b", re.I), 1.5),
        (
            _R(
                r"\b(?:add|create|new|make)\b[^.?!]{0,12}\b(?:tasks?|todos?|to-dos?)\b|\btasks? (?:add|daal|bana)\w*|\bdaal do\b",
                re.I,
            ),
            1.5,
        ),
        (_R(r"\b(?:todo|to-do)(?: list)?\b|\bmy list\b|\bto my list\b", re.I), 1.5),
        (_R(r"\bremind (?:me|karna|kar dena|kardena)\b|\breminders?\b|\byaad dila\w*|\bremind\b", re.I), 1.5),
        (
            _R(
                r"\b(?:mark|marked)\b[^.?!]{0,40}\b(?:done|complete|finished)\b|\bdone mark\b|\bcomplete the task\b",
                re.I,
            ),
            1.5,
        ),
        (
            _R(
                r"\bsnooze\b|\boverdue tasks?\b|\b(?:my|open|pending) tasks\b|\btasks? (?:for|due) (?:today|tomorrow)\b",
                re.I,
            ),
            1.5,
        ),
        (
            _R(
                r"\b(?:aaj|kal) ke tasks\b|\bwhat are my tasks\b|\blist my (?:open )?tasks\b|\bshow my tasks\b",
                re.I,
            ),
            1.5,
        ),
        (_R(r"\b(?:move|reschedule|delete|remove)\b[^.?!]{0,40}\b(?:task|reminder)\b", re.I), 1.5),
        (_R(r"\badd\b[^.?!]{0,30}\bto (?:my )?(?:list|todo)\b", re.I), 1.5),
        (
            _R(r"\btasks?\b[^.?!]{0,12}\b(?:delete|hata\w*|remove|cancel|khatam)\b|\btasks? ki list\b", re.I),
            1.5,
        ),
        (
            _R(
                r"\balarm\b|\bwake me(?: up)?\b|\b(?:don't|do not) let me forget\b|\b(?:list|todo) (?:me|mein|pe|par) (?:add|daal|dal)\w*"
                r"|\b(?:cross|tick|check) off\b|\bnote (?:down )?(?:a |the )?(?:task|todo)\b|\btask (?:complete|done|khatam|ho gaya)\b",
                re.I,
            ),
            1.5,
        ),
    ],
    "productivity": [
        (
            _R(
                r"(?<!step )\bgoals?\b|\bokrs?\b|\bhabits?\b|\bstreak\b|\bweekly review\b|\bdeadlines?\b|\bpriorit(?:y|ies|ise|ize)\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bplan (?:my|the|this|next|our|out)\b[^.?!]{0,12}\b(?:day|week|weekend|month|sprint|quarter|meals?)\b|\bplan bana\w*|\bplan (?:theek|kar)\w*"
                r"|\b(?:day|week|din|hafte|kal) (?:ka|ke|ki) (?:plan|din)\b|\bplan (?:my|the) (?:day|week)\b|\bplan(?:ning)? tomorrow\b|\bkal ka (?:din|plan)\b|\bplan my\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\binvestor(?:s| update| call| deck)?\b|\bfundrais\w*|\bpipeline\b|\bdeals\b|\bdeal (?:flow|closed|stuck|terms)\b|\bthe \w+ deal\b|\bpitch(?:es|ing)?\b|\bboard (?:deck|meeting)\b|\bseed round\b"
                r"|\bdemo\b|\blaunch\b|\brelease\b|\bclient call\b|\bmeetings?\b|\bpaying customers\b|\bcustomers\b|\bfellowship\b|\baccel\b|\bvc\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bjob offer\b|\bcareers?\b|\bjob switch\b|\bswitch (?:jobs?|careers?)\b|\bquit my job\b|\bnaukri\b|\bperformance review\b"
                r"|\bpromotion\b|\bsalary\b|\bhir(?:e|ing)\b|\binterview\b|\bkeep building\b|\bstartup continue\b|\bresign\w*\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bwork[- ]life balance\b|\bhours did i work\b|\bwhat did i get done\b|\bon track\b|\bwhat can i move\b|\bon my plate\b"
                r"|\bcan i push\b|\bpush (?:the|to)\b|\bfit\b[^.?!]{0,20}\bin\b|\bcalendar\b|\bschedule\b|\bprepar\w*\b|\btayyari\b|\bpending\b"
                r"|\bbehind (?:on|schedule)\b|\bmissed\b[^.?!]{0,12}\bdeadline|\bship\b|\bthe deck\b|\bdeck\b|\bnext step\b|\bwhat should i focus on\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bwork(?:ing)? weekends?\b|\bweekend pe kaam\b|\bkaam\b|\bwork\b|\bbusy\b|\bfocus on\b|\braising\b",
                re.I,
            ),
            0.5,
        ),
        (_R(r"\bmomentum\b|\bbusiness hub\b", re.I), 1.5),
        (  # what is still to be done, asked without the word "task"; and work that a feeling gets in the way of
            _R(
                r"\bwhat (?:all |else )?(?:do|must|should) i (?:still )?(?:(?:have|need) to )?(?:finish|submit|deliver|hand in|wrap up|get done|complete)\b"
                r"|\bdid i (?:finish|get through|complete) (?:everything|all)\b"
                r"|\bkya(?: kya)? kaam\b|\bkaam (?:bacha|bache|baaki|baki|pending|reh gaya)\b"
                r"|\b(?:anything|something|what'?s|what is) (?:\w+ )?urgent\b|\banything i(?:'m| am) forgetting\b"
                r"|\b(?:can'?t|cannot|can not|unable to|hard to|struggling to) (?:focus|concentrate) (?:on|at) (?:my |the )?(?:work|job|startup)\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bwhat (?:should i|i should|do i|i need to|i have to) (?:do|need to do|have to do|work on)\b[^.?!]{0,12}\b(?:today|tomorrow|this week|next|now|first)\b"
                r"|\bseries [a-e]\b|\bdays (?:are )?left (?:for|to|until|till)\b|\bchase\b"
                r"|\bsabse (?:zaroori|zaruri|important|bada) (?:kaam|task|cheez)\b|\bmost important (?:thing|task|work|item)\b|\bterm sheet\b"
                r"|\bwhat should i (?:be )?focus(?:ing)? on\b|\binterviews\b"
                r"|\b(?:hafte|week|din|mahine) ka review\b|\breview karte\b|\bkya (?:kya )?(?:reh|rah) gaya\b|\bkya (?:bacha|baaki|baki) hai\b",
                re.I,
            ),
            1.5,
        ),
        (
            _R(
                r"\blast (?:talk|spoke|speak|call|called|meet|met|email|emailed|follow)\w*\b[^.?!]{0,30}\b(?:investors?|accel|vc|partner|clients?|leads?|customers?)\b",
                re.I,
            ),
            1.5,
        ),
        (
            _R(
                r"\b(?:pe|par|kya|kis cheez pe|kahan) focus kar\w*|\bfocus karna chahiye\b|\bpriorities\b|\btop (?:3|three|priorit\w+)\b",
                re.I,
            ),
            1.5,
        ),
        (
            _R(
                r"\braise\b|\b(?:bridge|seed|series [a-e]|funding) round\b|\bround uth\w*|\brunway\b|\bburn rate\b|\bboard\b|\bmy team\b|\bteam\b|\bmanager\b|\bboss\b"
                r"|\b(?:lead|new) role\b|\boffer(?:ed)?\b|\bappraisal\b|\bgame plan\b|\broadmap\b|\bstrategy\b|\bnext \d+ days\b|\bthis quarter\b|\bq[1-4]\b"
                r"|(?<!meal )(?<!diet )(?<!workout )(?<!training )\bplans?\b|\bplanning\b|\brearrange\b|\bstandup\b|\bsprint\b|\bbacklog\b|\bkpis?\b|\brevenue\b"
                r"|\bmrr\b|\barr\b|\bsales\b|\bclients?\b|\bcontract\b|\bproposal\b|\boutreach\b|\bleads\b|\bfollow(?: |-)?up\b|\brecruit\w*|\bproduct\b|\bproductiv\w*",
                re.I,
            ),
            1.0,
        ),
        (_R(r"\bcofounder\b|\bco-founder\b|\bstartup\b|\bcompany\b|\bbusiness\b", re.I), 0.5),
    ],
    "vitalis": [
        (
            _R(
                r"\bslept\b|\bsleep\w*\b|\bneend\b|\bsoy[ai]\b|\binsomnia\b|\bnap\w*\b|\b\d+ (?:ghante|hours?) (?:hi |sirf )?soy",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bgym\b|\bworkouts?\b|\bworked out\b|\bexercis\w*|\b\d+ ?k (?:run|walk)\b|\bran\b|\brunning\b(?! (?:today|late|on time|now|behind|out|low|short))|\bjog\w*|\byoga\b|(?<!into )(?<!next )(?<!first )(?<!smaller )(?<!small )\bsteps\b(?! (?:for|to|in|of)\b)|\bcardio\b|\blifted\b"
                r"|\b(?:log|logged)\b[^.?!]{0,20}\b(?:run|walk|swim|ride)\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\b(?:breakfast|lunch|dinner|snack)\b|\bprotein\b|\bfib(?:re|er)\b|\bcalories?\b|\bcoffees?\b|\bdiet\b|\bmeals?\b|\bjunk\b|\bstress eating\b"
                r"|\beat(?:ing|en)?\b|\bate\b|\bkhaya\b|\bkha raha\b|\bkhana\b|\bshake\b|\bwater intake\b|\bhydrat\w*",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bheadaches?\b|\bmigraines?\b|\bsar dard\b|\bpet dard\b|\bkamar dard\b|\bfever\b|\bbukhar\b|\bsore throat\b|\bcold\b|\bcough\w*\b"
                r"|\b(?:back|knee|stomach|chest|neck) (?:hurts|pain|ache)\b|\b(?:back|knee|stomach|chest|neck|head|shoulder|leg|foot|feet|eyes?|wrist|throat|tooth|ear|arm|hand|ankle|hip|body) hurts?\b|\bhurts (?:when|to|if|while)\b|\bpain\b|\bnause\w*|\bstomach\b|\bheart (?:is |has been )?(?:racing|rate)\b|\bdizz\w*"
                r"|\bsymptoms?\b|\bdard\b|\ballerg\w*|\bacidity\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\btablets?\b|\bdawai\b|\bdawa\b|\bmedicines?\b|\bmedication\b|\bibuprofen\b|\bparacetamol\b|\bmetformin\b|\bvitamin \w+|\bdose\b|\bdosage\b"
                r"|\bbp\b|\bblood pressure\b|\bsupplements?\b|\bpills?\b|\binsulin\b|\bmelatonin\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"(?<!pull their )(?<!pulling their )(?<!pull his )(?<!pulling his )(?<!pull her )(?<!pulling her )(?<!pull their own )(?<!pulling their own )(?<!pulling his own )(?<!pulling her own )\bweight\b(?! of (?:this|the|that|my|it|all|expectations?)\b)|\bweigh\b|\b\d+(?:\.\d+)? ?(?:kg|kilo)s?\b|\bbmi\b|\bresting heart\b|\bspo2\b|\bblood sugar\b|\bcholesterol\b",
                re.I,
            ),
            1.0,
        ),
        (_R(r"\blog (?:my )?mood\b|\bmood (?:as )?\d", re.I), 1.5),
        (_R(r"\bvitalis\b", re.I), 1.5),
        (_R(r"\bhealth\b|\bfitness\b|\btired\b|\benergy\b", re.I), 0.5),
        (  # a body part that "has been hurting", and tiredness said as a lasting state: symptoms, however they are told
            _R(
                r"\b(?:back|knees?|neck|head|shoulders?|legs?|foot|feet|eyes?|wrists?|ankles?|hips?|arms?|hands?|elbows?|stomach|tummy"
                r"|tooth|teeth|throat|chest|joints?|muscles?)\b (?:has|have|is|are|feels?|was|were)(?: been)? (?:\w+ )?"
                r"(?:hurting|aching|sore|stiff|scratchy|swollen|itchy|numb|upset|acting up|bothering me)\b"
                r"|\bfeverish\b"
                r"|\b(?:tired|sleepy|fatigued|low on energy|no energy)\b[^.?!]{0,16}\b(?:all the time|all day|always|every (?:day|morning|afternoon|evening))\b"
                r"|\b(?:always|constantly) (?:so )?(?:tired|sleepy|fatigued)\b"
                r"|\b(?:fall|falling|fell|stay|staying) asleep\b",
                re.I,
            ),
            1.0,
        ),
        (_R(r"\bstep goal\b|\bfood log\b|\bsleep log\b|\bworkout log\b", re.I), 2.0),
        (
            _R(
                r"\b(?:my|a|the|morning|evening) (?:run|swim|ride|workout|jog)\b|\bskipped (?:the |my )?(?:gym|run|workout|walk|swim)\b"
                r"|\b(?:pressure|bp|reading)\b[^.?!]{0,12}\b\d{2,3} ?(?:/|over|by) ?\d{2,3}\b|\b1\d{2} ?(?:/|over|by) ?\d{2,3}\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bbadminton\b|\bpilates\b|\btennis\b|\bsquash\b|\bfootball\b|\bzumba\b|\bhiit\b|\bcrossfit\b|\bpush-?ups\b|\bsquats\b|\btreadmill\b"
                r"|\b(?:back|knee|neck|head|shoulder|leg|foot|feet|eyes?|wrist) (?:is|are) (?:killing|hurting|aching)\b|\baches?\b|\bache\b"
                # "killing me" is a health matter when the body is its subject ("this phone is killing me" is not)
                r"|\b(?:backs?|knees?|necks?|heads?|shoulders?|legs?|foot|feet|eyes?|wrists?|ankles?|hips?|arms?|hands?|elbows?"
                r"|stomach|tummy|tooth|teeth|throat|chest|joints?|muscles?|sinus(?:es)?|migraines?|headaches?|cramps?|periods?"
                r"|pain|acidity|allerg(?:y|ies)|cough|cold|fever)\b[^.?!,]{0,24}\bkilling me\b"
                r"|\bglass(?:es)? of\b|\brotis?\b|\bdal\b|\bchawal\b|\bsabzi\b|\bcalorie\w*|\bkilos?\b|\bkgs?\b|\bpulse\b|\bheart ?rate\b|\bthakan\b|\bnaps?\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bwater\b|\bpaani\b|\bkhansi\b|\bcough\w*|\bdrinking\b|\balcohol\b|\bdrinks\b|\bbeer\b|\bwhisky\b|\bsmok\w*|\bcigarettes?\b"
                r"|\bsugar (?:reading|level)\b|\bglucose\b|\breading was\b|\bbimar\w*|\btabiyat\b|\binjur\w*|\bsprain\w*|\bphysio\w*|\bdoctor\b|\bcheck-?up\b"
                r"|\bblood test\b|\blab (?:report|results?)\b|\bcramps?\b|\bperiods?\b|\bacne\b|\bhair ?fall\b|\bstretch(?:es|ing|ed)\b|\bstretch(?! for\b)(?= |$)(?<!notification stretch)|\bcycl(?:ing|ed)\b|\bswim\w*"
                r"|\bmarathon\b|\bsore\b|\bmuscles?\b|\bketo\b|\bfasting\b|\bwalk(?:ed|ing|s)?\b|\bcaffeine\b|\bsugar\b|\bvitamins?\b|\bbody\b"
                r"|\bsaans\b|\bbreathless\w*|\bshort of breath\b|\bpet (?:me|mein)\b|\bmarod\w*|\bulti\b|\bchakkar\b|\bkamzori\b"
                r"|\bidlis?\b|\bdosas?\b|\bsambar\b|\bparathas?\b|\bpoha\b|\bupma\b|\bkhichdi\b|\bsalad\b|\boats\b|\bsmoothie\b"
                r"|\bdaud\w*|\bdaur lagai\b|\bis hurting\b|\bare hurting\b"
                r"|\b\d+ glass(?:es)?\b|\bpi liya\b|\bkha(?:ye|yi|a liya|a li|liya)\b|\bpaneer\b|\blassi\b|\bchai\b|\bbiscuits?\b|\bsone ka (?:samay|time)\b",
                re.I,
            ),
            1.0,
        ),
    ],
    "wellbeing": [
        (
            _R(
                r"\blonel\w*|\balone\b|\bakel[aie]\b|\bisolated\b|\bmiss home\b|\bhomesick\b|\bmake friends\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\boverthink\w*|\banxious\b|\banxiety\b|\bworr(?:y|ied|ying)\b|\btension\b|\bstress(?:ed)?\b(?! eating)|\bburn(?:t|ed)? ?out\b"
                r"|\bi(?:'m| am) (?:(?:so|really|just|completely|totally|absolutely) ){0,2}(?:wiped out|knackered|shattered)\b"
                r"|\bexhausted\b|\bthak[aie] hua\b|\bthak gaya\b|\boverwhelm\w*|\bmiserable\b|\bhopeless\w*|\bunmotivated\b|\bmotivation\b|\bfeeling (?:really )?low\b"
                r"|\bfeel(?:ing)? (?:so |really |very )?(?:low|sad|down|empty|stuck|guilty|lost|numb|like a (?:failure|fraud))\b|\bsad\b|\budaas\b|\bdukhi\b"
                r"|\bfraud\b|\bimpostor\b|\bimposter\b|\bfailure\b|\bguilt\w*|\bletting (?:everyone|people) down\b|\bcomparing myself\b|\bself[- ]doubt\b"
                r"|\bmann nahi\b|\bkhushi nahi\b|\bkhush nahi\b|\bdil nahi\b|\bghabra\w*|\bpareshan\b|\bscared\b|\bafraid\b|\bupset\b|\bnaraz\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bgirlfriend\b|\bboyfriend\b|\bgf\b|\bbf\b|\bwife\b|\bhusband\b|\bmy partner\b|\bpartner (?:is|says|and|ke|se|wants)\b|\bbreakup\b|\bbreak up\b|\bdivorce\b|\bdating\b"
                r"|\bmarriage\b|\bshaadi\b|\bjhagd\w*|\bfight\w*\b|\bargument\b|\bbest friend\b|\bfriends?\b|\bdost\b|\brelationship\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bparents\b|\bmummy\b|\bpapa\b|\bmom\b|\bmum\b|\bdad\b|\bmother\b|\bfather\b|\bfamily\b|\bghar(?: wale| ki| ke)?\b|\bsiblings?\b|\bbhai\b(?! [,!?]*$)",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\b(?:my )?co-?founder\b[^.?!]{0,40}\b(?:disagree\w*|not (?:getting along|talking|speaking)|(?:wants?|going|threaten\w*|thinking|is)\b[^.?!]{0,16}\b(?:leav(?:e|ing)|quit(?:ting)?)\b(?! (?:for|at|on|by|early|home|today|tomorrow|tonight)\b)|"
                r"left (?:me|us|the (?:company|startup))|quit|walk(?:ing|ed)? (?:out|away)|fell out|falling out|tension|fighting|fought|arguing|unhappy|pull(?:ing)? (?:their|his|her) (?:own )?weight)\b"
                r"|\b(?:disagree\w*|fight\w*|fought|argu\w*|fell out|falling out|worried about|conflict|tension)\b[^.?!]{0,20}\bco-?founder\b"
                r"|\bco-?founder\b[^.?!]{0,40}\b(?:unhappy|trust|fight\w*|tell|talk|deal|difficult|baat|conflict|argu\w*)|\b(?:tell|deal with|talk to|trust)\b[^.?!]{0,20}\bco-?founder\b"
                r"|\bco-?founder (?:ke saath|se)\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bmeaning\b|\bpurpose\b|\bboundar\w*|\bgratitude\b|\bjournal\w*|\bmindful\w*|\bmeditat\w*|\bself[- ]worth\b|\bconfidence\b"
                r"|\bis it normal to feel\b|\bresearch says\b|\bevidence\b|\bhappier\b|\bbetter partner\b|\bmake time for\b",
                re.I,
            ),
            1.0,
        ),
        (_R(r"\bwellbeing\b", re.I), 1.5),
        (
            _R(
                r"\bcriticism\b|\bcritici[sz]\w*|\btaunt\w*|\bforgiv\w*|\bregret\w*|\bshame\b|\bashamed\b|\bjealous\w*|\benv(?:y|ious)\b|\bempty\b(?! (?:stomach|bottle|plate|glass|calendar|slot|inbox|list))"
                r"|\bdrifting apart\b|\bdoori\b|\binsecur\w*|\bself[- ]esteem\b|\bangry\b|\banger\b|\bgussa\b|\bcry(?:ing)?\b|\brona\b|\bhurt by\b|\bfeel hurt\b"
                r"|\btoxic\b|\bmy ex\b|\bcrush\b|\bheartbreak\b|\bpyaar\b|\bbrother\b|\bsister\b|\bbehen\b|\bin-?laws\b|\bsaas\b|\brelatives\b|\broommate\b"
                r"|\bmy (?:son|daughter|kids?|children)\b|\bbiwi\b|\bpati\b|\bpatni\b|\bmistake\b|\bhappiness\b|\bhappy\b|\bpeace\b|\bcalm\b|\bnervous\b|\bdread\w*",
                re.I,
            ),
            1.0,
        ),
        (  # what happened between two people, said without the word "relationship"
            _R(
                r"\b(?:we|they|(?:he|she) and i) (?:just )?(?:broke up|split up|separated)\b(?! (?:the|into|our|a)\b)|\bheart ?broken\b"
                r"|\b(?:he|she|they|my \w+) (?:just )?(?:left me|dumped me|cheated on me|ghosted me)\b(?! (?:a|an|the|with)\b)"
                r"|\b(?:yelled|shouted|screamed|snapped|laughed) at me\b|\bhumiliat\w+|\binsulted me\b|\bmade fun of me\b"
                r"|\b(?:not|aren'?t|isn'?t) on (?:speaking|talking) terms\b|\bnot speaking to (?:me|each other)\b"
                r"|\b(?:hasn'?t|haven'?t|won'?t|doesn'?t|stopped) (?:spoken|talked|talk|talking|speak|speaking) to me\b",
                re.I,
            ),
            1.0,
        ),
        (_R(r"\bfeel\w*\b|\bemotional\w*\b|\bmood\b", re.I), 0.5),
        (_R(r"\bfeel(?:s|ing)? like\b|\blagta hai\b", re.I), 0.5),
        (_R(r"^(?:i|i'm|im|i am) (?:just |really |so |still )?feel(?:ing)?\b", re.I), 1.5),
        (
            _R(
                r"\bpointless\b|\bwhat'?s the point\b|\bwhy am i even\b|\bmotivated\b|\bnobody (?:called|wished|came|remembered|asked)\b"
                r"|\bfeel(?:ing|s)? (?:like )?(?:crap|shit|terrible|rubbish|garbage|awful|horrible)\b"
                r"|\btired of\b|\bsick of\b|\bfed up\b|\b(?:nobody|no one)\b[^.?!]{0,30}\b(?:gets|understands|cares|listens)\b|\bcompar(?:es|ing) me\b"
                r"|\bit (?:really |still |just )?hurts\b|\bdimag (?:fat|phat|kharab|ghoom)\w*|\bghar ?wal\w+"
                r"|\bcrush(?:ing|ed) me\b|\bweigh(?:s|ing) on me\b|\bdrained\b|\bworn out\b|\bbetter than me\b"
                r"|\bkuch (?:kar )?(?:hi )?nahi (?:kar )?(?:paa|pa|ho) rah[aie]\b|\bkuch samajh nahi aa raha\b"
                r"|\b(?:dil|mann?) (?:bahut |bohot )?(?:bhaari|bhari|toota|udaas)\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bhate (?:myself|how i|that i|my life)\b|\bno discipline\b|\bawful about myself\b|\bfeel(?:ing)? (?:awful|terrible|horrible|bad about|worthless|useless)\b"
                r"|\bdoubt(?:ing)? myself\b|\bundermin\w*|\bdisappointed in myself\b|\bcan't stop thinking\b|\bbeating myself up\b|\bnot good enough\b"
                r"|\bmann? (?:nahi|udaas|bhari)\b|\bbura lag\w*|\bakelapan\b|\bhimmat nahi\b|\bdar lag\w*|\brone ka\b",
                re.I,
            ),
            1.0,
        ),
    ],
    "focus": [
        (
            _R(
                r"\bdeep work\b|\bfocus (?:mode|session|sessions|block|time)\b|\bfocus shield\b|\bpomodoro\b|\bdeep work block\b",
                re.I,
            ),
            1.5,
        ),
        (
            _R(
                r"\bscrol+\w*|\breels\b|\binstagram\b|\byoutube\b|\bsocial media\b|\bphone addiction\b|\bprocrastinat\w*|\bpomodoros?\b|\bconcentrat\w*"
                r"|\bdo not disturb\b|\bdnd\b|\bflow state\b|\bfocus\b(?! on| kar)|\bwhatsapp\b[^.?!]{0,30}\b(?:minutes?|hours?|ghante)\b"
                r"|\bwast(?:ed|ing|e)\b[^.?!]{0,30}\b(?:on|pe|par)\b[^.?!]{0,12}\b(?:twitter|x|reddit|netflix|whatsapp|tiktok|facebook|linkedin|hotstar|phone|games?|gaming|shorts)\b"
                r"|\b(?:twitter|reddit|netflix|whatsapp|tiktok|facebook|hotstar|shorts)\b[^.?!]{0,30}\b(?:waste|wasted|barbaad)\b|\bfocus timer\b|\btimer\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\bsidetracked\b|\bside tracked\b|\bdoomscroll\w*|\brabbit hole\b|\bzoned out\b|\bno[- ]notifications?\b|\bheads[- ]down\b"
                r"|\b(?:lost|wasted|spent|stuck|killed|blew)\b[^.?!]{0,30}\b(?:on|in|at)\b[^.?!]{0,10}\b(?:whatsapp|reddit|twitter|x|youtube|instagram|insta|netflix|phone|reels|shorts|facebook|linkedin|cricket|games?)\b"
                r"|\bkeep(?:s)? (?:drifting|switching|going back|jumping) to\b|\b(?:reels?|shorts|insta\w*|youtube|phone)\b[^.?!]{0,30}\b(?:barbaa?d|waste|kharab)\b"
                r"|\bkeep(?:s)? checking (?:my )?(?:phone|whatsapp|email|twitter|insta\w*|notifications)\b",
                re.I,
            ),
            1.5,
        ),
        (
            _R(
                r"\bdistract\w*|\bblock (?:twitter|x|youtube|instagram|insta|reddit|linkedin|social media|websites?|sites)\b|\bwaste ho gay\w*",
                re.I,
            ),
            1.5,
        ),
    ],
    "daybook": [
        (_R(r"\blife ?log\b", re.I), 2.0),
        (
            _R(
                r"\b(?:kis|kaun ?s[ei]|kahan)\b[^.?!]{0,30}\b(?:gaye|gaya|gayi|mile|mila|mili|khaya) (?:the|tha|thi)\b"
                r"|\bkab (?:\w+ ){0,8}(?:tha|thi|the)\b|\blast time\b[^.?!]{0,24}\bkab\b"
                r"|\bwho did i (?:have|eat|go|sit|work|travel|play|watch)\b[^.?!]{0,30}\bwith\b"
                r"|\bwho (?:was|were|all were|all was|came|all came)\b[^.?!]{0,30}\b(?:at|to|in|for)\b",
                re.I,
            ),
            2.0,
        ),
        (
            _R(
                r"\bwhat did i (?:do|talk about|work on)\b[^.?!]{0,30}\b(?:yesterday|last|on|this morning|earlier|with)\b|\bwhat was i doing\b"
                r"|\bwhere was i\b|\bwhen did i last (?:meet|see|visit|go)\b|\bsummar\w* my day\b|\bkya kiya tha\b|\baakhri baar kab\b|\bpichhle \w+ kya kiya\b"
                r"|\bpichle \w+ kya kiya\b|\bwhat happened (?:yesterday|last)\b|\bwho did i meet\b|\bwhat time did i\b|\bwhen did i (?:get|leave|arrive|reach|come|go)\b|\bwhere did i go\b|\bwho did i (?:see|talk to|call)\b",
                re.I,
            ),
            2.0,
        ),
        (
            _R(
                r"\bwhen (?:did )?i last\b|\bwhen was the last time i\b|\bthe last time i\b|\bwhere i was\b|\bwhere (?:all )?did i\b|\bwho all\b"
                r"|\bdid i (?:go|meet|call|visit|talk|speak)\b[^.?!]{0,40}\b(?:yesterday|last|on \w+day)\b|\bhow did i spend\b|\bwhat was i up to\b"
                r"|\brecap (?:of )?(?:my |yesterday|last)\b|\bmy timeline\b|\bkal (?:maine )?kya kiya\b|\bkahan (?:tha|thi|gaya|gayi)\b"
                r"|\b(?:last|aakhri baar|pichhli baar|pichli baar) kab\b|\bkab (?:mila|mili|gaya|gayi)(?: tha| thi)?\b|\bkis ?(?:kis )?se mil[ae]\b"
                r"|\bkahan kahan\b|\bwhat i did (?:yesterday|last|on)\b|\bwho i met\b",
                re.I,
            ),
            2.0,
        ),
    ],
    "web": [
        (
            _R(
                r"\bweather\b|\bmausam\b|\bforecast\b|\bnews\b|\blatest\b|\bsearch\b|\bgoogle\b|\blook up\b|\bonline\b|\breviews? of\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"\b(?:price|rate|bhav)\b[^.?!]{0,20}\b(?:right now|today|aaj|now|currently)\b|\bbhav\b|\bstock price\b|\bshare price\b|\brepo rate\b"
                r"|\btraffic\b|\bflights?\b|\bhotels?\b|\btrains?\b|\btickets?\b|\bcheapest\b|\bdhundho\b|\bnear me\b|\bopen now\b|\brestaurants?\b|\bshowtimes?\b|\bexchange rate\b|\b(?:usd|inr|dollar|euro)\b|\bsensex\b|\bnifty\b|\bipo\b|\brelease date\b|\bright now\b|\bwho won\b|\bkaun jeeta\b|\bscore\b|\bmatch\b|\brunning today\b|\bopen today\b|\bfunding (?:news|round)\b|\bbest\b[^.?!]{0,30}\bunder\b"
                r"|\b(?:aaj|today'?s?|current|abhi|latest)\b[^.?!]{0,20}\b(?:price|rate|bhav|score)\b|\bpetrol\b|\bdiesel\b|\bgold (?:rate|price)\b|\bheadlines\b"
                r"|\bstock\b[^.?!]{0,12}\b(?:today|now|price)\b|\bkhabar\b|\btemperature (?:in|outside|today)\b|\brain(?:ing)?\b|\bbarish hogi\b"
                r"|\b(?:bitcoin|btc|crypto|ethereum)\b|\bka (?:price|rate|bhav)\b|\baqi\b|\bair quality\b|\bpollution\b",
                re.I,
            ),
            1.0,
        ),
    ],
    "general": [
        (
            _R(
                r"^(?:explain|define|describe|summari[sz]e|translate|convert|write (?:a|me a|an)|compose|tell me a joke|give me a regex)\b"
                r"|^(?:draft|rewrite|rephrase|proofread|paraphrase|brainstorm|calculate|solve|spell)\b|\bkya hota hai\b|\bka matlab\b|\bmatlab kya\b"
                r"|\bfull form\b|\bmeaning of\b|\bsynonyms?\b|\b\d+ ?(?:%|percent) of\b|\bhistory of\b|\bwho (?:invented|discovered|founded)\b"
                r"|^(?:suggest|give me) (?:a |an |some |\d+ |three |five )?(?:names?|titles?|ideas|taglines?|jokes?|quotes?|synonyms?)\b|^tell me a (?:joke|fact|story)\b|\bshayari\b|\bjoke sunao\b"
                r"|\bsamjhao\b|\bkitne \w+ hote hain\b|\bkavita likho\b|\bpoem\b|\bhaiku\b|\bcapital of\b|\bwho wrote\b|\bdifference between\b|\bfark\b"
                r"|^how do (?:i|you|we) (?:calculate|compute|convert|pronounce|spell|say)\b|^how to say\b"
                r"|\b(?:kyon|kyun|kyu) (?:hota|hoti|hote) (?:hai|hain)\b|\bkaise (?:hota|hoti|banta|banti|kaam karta) hai\b"
                r"|^give me (?:\d+|two|three|four|five|ten|a few|some) \w+"
                r"|\bwhat (?:is|are|does) (?:a |an |the )?[\w-]+(?: [\w-]+)? (?:mean|stand for)\b|\btime complexity\b|\bregex\b|\bplot of\b|\bhow does\b[^.?!]{0,40}\bwork\b",
                re.I,
            ),
            1.0,
        ),
        (
            _R(
                r"^(?:what|who|when|why|how|which|where) (?:is|are|was|were|does|do|did)\b(?![^.?!]*\b(?:my|me|i|mine)\b)",
                re.I,
            ),
            0.5,
        ),
    ],
}
# Words that, alone, suggest the user talks about their own day/life (used to keep "general" away from personal asks).
_PERSONAL = re.compile(r"\b(?:i|i'm|im|i've|me|my|mine|myself|mera|meri|mere|mujhe|main|maine|hum)\b", re.I)
_PERSONAL_WIDE = re.compile(
    r"\b(?:i|i'm|im|i've|i'd|i'll|me|my|mine|myself|we|our|us|mera|meri|mere|mujhe|mujhse|mujhko|main|mai|maine|hum|humara|"
    r"humari|hamara|hamari|apna|apni|apne|mom|mum|mummy|papa|dad|wife|husband|girlfriend|boyfriend|partner|bhai|behen|dost)\b",
    re.I,
)
_DEICTIC_VAGUE = re.compile(
    r"^(?:(?:can|could) you |please |just )?(?:help me (?:sort|figure|deal with|with) (?:this|that|it)(?: out)?|handle (?:it|this|that)"
    r"|(?:can|could) you handle (?:it|this|that)|what about (?:that|this|the) (?:thing|stuff)|sort (?:it|this) out|do (?:the|that) thing"
    r"|deal with (?:it|this|that)|take care of (?:it|this|that)|you know what i mean|the usual|same as before|wahi karo|ye sambhal lo"
    r"|isko dekh lo|kuch karo|wo wala kaam)\b[^a-z]*$",
    re.I,
)
_ROUTER_TOOL_DOMAIN = (
    ("vitalis.", "vitalis"),
    ("focus_shield.log_life", ""),
    ("focus_shield.", "focus"),
    ("business_hub.", "productivity"),
    ("balance.", "productivity"),
    ("rituals.", "productivity"),
    ("proactive.", "productivity"),  # "give me my digest" is the fast router's digest
    ("ops.weekly_review", "productivity"),
    ("web.", "web"),
    ("wellbeing.", "wellbeing"),
    ("momentum.goals", "productivity"),
    ("momentum.deadlines", "productivity"),
    ("momentum.", "tasks"),
    ("memory.", "daybook"),
    ("notes.", "daybook"),
)
_ORDER = ("tasks", "focus", "daybook", "vitalis", "wellbeing", "productivity", "web", "general")
_PRIVATE_HINT = re.compile(
    r"\b(?:therap\w*|pills?|medic\w*|dose|dosage|symptoms?|diagnos\w*|depress\w*|anxi\w*|panic|girlfriend|boyfriend|wife|husband|partner|"
    r"breakup|divorce|sex\w*|pregnan\w*|dawai|tablet\w*)\b",
    re.I,
)


def _override(text: str) -> tuple[str, str] | None:
    for pat in (_OVERRIDE_EN, _OVERRIDE_HI):
        m = pat.match(text)
        if m is None:
            continue
        gd = m.groupdict()
        for k, v in gd.items():
            if v and k[0] in "ab" and k[1:].isdigit():
                body = gd.get("body") or ""
                return _APPS[int(k[1:])][1], body.strip(" ,:;-?") or text
    m = _OVERRIDE_HI_TAIL.search(text)
    if m is not None and m.start() > 0:
        for k, v in m.groupdict().items():
            if v:
                return _APPS[int(k[1:])][1], text[: m.start()].strip(" ,:;-?") or text
    return None


def _router_domain(text: str, today: date | None, now: datetime | None) -> str | None:
    try:
        m = router.route(text, today=today, now=now)
    except Exception:  # the fast router is a hint here; it never breaks classification
        return None
    if not isinstance(m, router.Match) or m.extra.get("soft"):
        return None  # a soft match ("I did X" may or may not be a task) is a guess the router itself still has to resolve
    if m.tool == "balance.log" and m.args.get("kind") == "deep_work":
        return "focus"  # "log 2 hours of deep work": a focus matter, though the entry is kept in the Planner's Balance
    for prefix, dom in _ROUTER_TOOL_DOMAIN:
        if m.tool.startswith(prefix):
            return dom or None
    return None


def _router_hard(text: str, today: date | None, now: datetime | None) -> bool:
    """The fast router reads the whole sentence as one definite command or data question (never a soft guess, never a
    fixed reply such as "that is a question, I did nothing": those the model may still route to advice)."""
    try:
        m = router.route(text, today=today, now=now)
    except Exception:  # the fast router is a hint here; it never breaks classification
        return False
    return isinstance(m, router.Match) and not m.extra.get("soft")


def _top_domain(piece: str, today: date | None, now: datetime | None) -> str | None:
    """The one domain the keyword rules or the fast router give a piece of text (None: nothing reaches 1.0)."""
    sc = _scores(piece.lower())
    best = max(sc.items(), key=lambda kv: kv[1], default=(None, 0.0))
    if best[0] is not None and best[1] >= 1.0:
        return best[0]
    return _router_domain(piece, today, now)


_CLAUSE_JOIN = re.compile(
    r"[,;.]|\b(?:and|but|aur|lekin|par|magar|because|kyunki|kyonki|since|after|while|so|plus|also|ke baad|still|yet|when|jab)\b",
    re.I,
)
_ROUTER_OWN_STATE = (
    "time.",
    "console.status",
    "momentum.deadlines",  # "what's due this week" is a rule, not a question for the model
)  # read-only, the assistant's own clock and services, no app's data


def _router_reads_own_state(text: str, today: date | None, now: datetime | None) -> bool:
    try:
        m = router.route(text, today=today, now=now)
    except Exception:  # the fast router is a hint here; it never breaks classification
        return False
    return isinstance(m, router.Match) and not m.extra.get("soft") and m.tool.startswith(_ROUTER_OWN_STATE)


_TASK_WORD = re.compile(r"\b(?:tasks?|todos?|reminders?|remind|yaad dila\w*)\b", re.I)


# "my stomach has been upset": the body, not a feeling
_UPSET_STOMACH = _R(r"\b(stomach|tummy|gut)\b([^.?!,]{0,16})\bupset\b", re.I)


def _scores(low: str) -> dict[str, float]:
    low = _UPSET_STOMACH.sub(r"\1\2sore", low)
    out: dict[str, float] = {}
    for dom, rules in _RULES.items():
        s = sum(w for pat, w in rules if pat.search(low))
        if s:
            out[dom] = s
    return out


# ---- compound requests: "add a task to call mom and log my run" -> (tasks, vitalis), each with its own clause --
PAIRABLE = frozenset({"tasks", "productivity", "vitalis", "wellbeing", "focus", "daybook", "web", "general"})
_SPLIT = re.compile(
    r"(\b(?:and then|and also|aur phir|uske baad|oh and|phir|then|plus|also|and|aur)\b|[,;]|[.?!](?= ))", re.I
)
_STRONG_JOIN = frozenset({"and then", "and also", "aur phir", "uske baad", "oh and", "phir", "then", "plus", "also", ";", ".", "?", "!"})  # fmt: skip
_POLITE_LEAD = re.compile(
    r"^(?:please|pls|just|quickly|can you|could you|will you|would you|i want to|i need to|i'd like to|let's|lets|ek|zara|"
    r"mera|meri|mere|mujhe|ye bhi ki|yeh bhi ki|ye bhi|bhi)\s",
    re.I,
)
# a clause that is its own request: an instruction to the assistant, a question, or the user's own statement
_REQ_STRONG = re.compile(
    r"^(?:add|create|set|put|remind|log|logged|start|begin|block|unblock|show|list|tell me|give me|pull up|look up|"
    r"search|google|explain|define|describe|write|draft|compose|translate|summari[sz]e|what|what's|when|when's|where|"
    r"who|why|how|which|is|are|am|do|does|did|can|should|i|i'm|i've|i'll|my|we|feeling|slept|ate|drank|wasted|spent|"
    r"scrolled)\b",
    re.I,
)
# a clause that may be its own request or the tail of the one before ("add a task to call mom and check the invoice")
_REQ_WEAK = re.compile(
    r"^(?:plan|check|get|find|fetch|make|move|schedule|reschedule|note|track|record|read|open|stop|pause|mark|snooze|"
    r"delete|remove|ask|got|had|been|having|woke|ran|walked|skipped|missed|feel|felt|still|now|there|the|this|that|it|"
    r"its|it's|today|aaj|kal|subah)\b",
    re.I,
)
_HI_STRONG = re.compile(
    r"\b(?:bata do|bata dena|batao|dikhao|dikha do|kar do|kardo|kar dena|karo|likh do|likho|daal do|dal do|laga do|"
    r"laga dena|sunao|dhundho|bhej do|yaad dila\w*|add kar\w*|set kar\w*|log kar\w*|search kar\w*|block kar\w*)\b",
    re.I,
)
_HI_WEAK = re.compile(
    r"\b(?:hai|hain|hua|hue|hui|tha|thi|gaya|gayi|gaye|hoon|hu|raha|rahi|rahe|bhi|chahiye|karna|karni|hoga|hogi|kya|"
    r"kaise|kab|kahan|kitna|kitne)$",
    re.I,
)
_TASK_CMD = re.compile(
    r"^(?:add|create|make|new|set|put)\b[^.?!]{0,40}\b(?:tasks?|todos?|to-dos?|reminders?|(?:my|the) list)\b|^remind\b"
    r"|\byaad dila\w*|\b(?:tasks?|reminders?|todos?) (?:add|daal|dal|laga|bana|set)\w*|\b(?:ka|ki) (?:reminder|task)\b",
    re.I,
)
_LEAD_BOOST = (
    (
        re.compile(
            r"^(?:search|google|look up|lookup|find out|check the latest|pull up|get me the latest)\b|\bsearch kar\w*|\bdhundho\b",
            re.I,
        ),
        "web",
    ),  # fmt: skip
    (
        re.compile(
            r"^(?:explain|define|describe|translate|write|draft|compose|summari[sz]e|rewrite|rephrase|proofread|brainstorm)\b|\b(?:samjhao|likh do|likho)\b",
            re.I,
        ),
        "general",
    ),  # fmt: skip
    (
        re.compile(
            r"^(?:block|unblock)\b(?! (?:off|out|my|some|an?)\b)(?! the (?:next|whole|entire|rest|coming|afternoon|morning|evening|day|calendar|hour|slot)\b)|^(?:start|begin)\b[^.?!]{0,30}\b(?:pomodoro|focus|deep work|timer)\b",
            re.I,
        ),
        "focus",
    ),
)
_TASK_TAIL = re.compile(
    r"\b(?:reminder|task|todo|list) (?:mein|me|pe|par) (?:likh|daal|dal|add|laga|jod)\w*(?: do| dena| de)?\b"
    r"|\b(?:ka|ki) (?:reminder|task) (?:laga|bana|set|daal|jod)\w*\b",
    re.I,
)
_WRITE_LEAD = re.compile(
    r"^(?:write|compose)(?: me)? (?:a|an|some|two|three)(?: \w+){0,2} (?:toast|poem|speech|haiku|song|limerick|joke|story|caption|bio|"
    r"tagline|wish|wishes|shayari|rhyme|riddle|slogan)\b",
    re.I,
)
_LOG_CMD = re.compile(r"^(?:log|logged|track|record)\b|\blog kar\w*", re.I)
_LOG_ONLY = re.compile(r"^(?:log|logged)\b|\blog kar\w*", re.I)
_LOG_VAGUE = re.compile(
    r"\b(?:sessions?|numbers|stats|progress|stuff|things?|day|time|hours?|work|entry|entries|update|status|activity"
    r"|data|details|score|count|kaam|cheez|din)\b",
    re.I,
)


def _lead(clause: str) -> str:
    low = clause.lower().strip(" ,;.?!")
    for _ in range(3):  # "please can you just ...": a few polite words, never a loop over the text
        m = _POLITE_LEAD.match(low)
        if m is None:
            break
        low = low[m.end() :].lstrip()
    return low


def _measured_log(low: str, statements: bool = True) -> bool:
    """A log command with its amount ("record 45 minutes of pilates", "lgo 35 minutes of pilates") or, with
    `statements`, a short report with one ("30 minute yoga kiya", "aaj 5 km daudi")."""
    from personal_assistant.agent.intent import repair_lead_verb

    fixed = repair_lead_verb(low) if len(low) <= 200 else low
    return ll_route.log_command(fixed) or (statements and ll_route.measured_statement(fixed))


def _request_kind(low: str) -> str | None:
    """ "strong": the clause is its own request; "weak": it may be; None: it is the tail of the clause before it."""
    if (
        _TASK_CMD.search(low)
        or task_phrases.REMINDER_HALF.match(low)
        or _REQ_STRONG.match(low)
        or _HI_STRONG.search(low)
    ):
        return "strong"
    if _measured_log(low):  # "... and record 45 minutes of pilates" is its own request, never task text
        return "strong"
    if _REQ_WEAK.match(low) or _HI_WEAK.search(low):
        return "weak"
    return None


def _clause_domain(
    clause: str, low: str, today: date | None, now: datetime | None
) -> tuple[str | None, bool]:
    """(domain of one clause, is it a command the fast router or a log handles)."""
    if _TASK_CMD.search(low) or task_phrases.REMINDER_HALF.match(low):
        return "tasks", True
    log_cmd = _measured_log(low)
    scores = _scores(low)
    rdom = _router_domain(clause, today, now) or _router_domain(low, today, now)
    if rdom is not None:
        scores[rdom] = scores.get(rdom, 0.0) + 2.0
    for pat, dom in _LEAD_BOOST:
        if pat.search(low):
            scores[dom] = scores.get(dom, 0.0) + 2.0
    if _LOG_CMD.search(low) and "vitalis" in scores:
        scores["vitalis"] += 1.0  # "log my weight ..." is a health log whatever else the clause mentions
    present = sorted(
        (d for d, v in scores.items() if v >= 1.0),
        key=lambda d: (-scores[d], _ORDER.index(d) if d in _ORDER else 99),
    )
    if log_cmd and (not present or present[0] in ("wellbeing", "general", "web")):
        return "daybook", True  # a measured log command is the life log's, whatever else its words suggest
    if not present:
        return None, False
    # a bare health statement ("slept 4 hours and I have a pitch at 10") stays a state to weigh: only a log command
    # with its amount makes the clause an order
    order = bool(_LOG_CMD.search(low)) or _measured_log(low, statements=False)
    return present[0], (rdom == present[0] and present[0] != "vitalis") or order


_HALF_TAIL = re.compile(r"^\s*(?:a )?(?:half|quarter)\b", re.I)
_BARE_AMOUNT = re.compile(
    r"^\s*(?:\d{1,4}(?:\.\d{1,2})?|an?|one|two|three|four|five|six|ten|fifteen|twenty|thirty|forty|fifty|sixty|ninety|half an)"
    r" ?(?:minutes?|mins?|min|hours?|hrs?|hr|h|km|kms|k|kilometers?|kilometres?|miles?|ghant[ae]|ghanta)\s*$",
    re.I,
)


def _amounts_whole(pieces: list[str]) -> list[str]:
    """An amount is never cut in two: "one and a half hours" and "..., 30 minutes" stay with their clause."""
    out = pieces[:1]
    for i in range(1, len(pieces) - 1, 2):
        joiner, nxt = pieces[i], pieces[i + 1]
        if (joiner.lower() == "and" and _HALF_TAIL.match(nxt)) or (joiner == "," and _BARE_AMOUNT.match(nxt)):
            out[-1] += joiner + nxt
        else:
            out += [joiner, nxt]
    return out


def _compound_parts(
    t: str, today: date | None, now: datetime | None
) -> tuple[tuple[tuple[str, str], ...], bool, bool, bool]:
    """((domain, clause) in the order said, was a third part dropped, is any part a command, is there a clause that reads
    as its own request but matched no domain). Empty when the text is one request: a clause that is not a request of its own ("... and eggs", "... and another to pay rent") stays with
    the clause before it, and so does a second clause of the same domain."""
    pieces = _amounts_whole(_SPLIT.split(t))
    if len(pieces) < 3:
        return (), False, False, False
    unknown = False
    found: list[list[Any]] = []  # [domain, first piece index, end piece index, is a command]
    start = 0  # where the next part's text begins (text before the first request joins it)
    strong_join = False
    for i, piece in enumerate(pieces):
        if i % 2:  # a joiner
            strong_join = strong_join or piece.lower() in _STRONG_JOIN
            continue
        low = _lead(piece)
        if not low:
            continue
        kind = _request_kind(low)
        dom, cmd = _clause_domain(piece.strip(" ,;.?!"), low, today, now) if kind else (None, False)
        unknown = unknown or (kind == "strong" and dom is None and len(low.split()) >= 3)
        after_task = bool(found) and found[-1][0] == "tasks"
        own = dom is not None and not (kind == "weak" and after_task and not strong_join and dom != "tasks")
        strong_join = False
        if own and found and found[-1][0] == dom:
            own = False  # the same app twice: one part
        if not own:
            if found:
                found[-1][2] = start = i + 1  # the next part starts after it (it was repeated in both parts)
            continue
        found.append([dom, start, i + 1, cmd])
        start = i + 1
    if len(found) < 2:
        return (), False, False, unknown
    parts = tuple((str(f[0]), "".join(pieces[f[1] : f[2]]).strip(" ,;.?!")) for f in found[:2])
    parts = tuple((d, _SPLIT_LEAD.sub("", c).strip(" ,")) for d, c in parts)
    return parts, len(found) > 2, any(bool(f[3]) for f in found[:2]), unknown


_SPLIT_LEAD = re.compile(
    r"^(?:and then|and also|aur phir|uske baad|oh and|phir|then|plus|also|and|aur)\b[ ,]*", re.I
)
_WHAT_TO_DO = re.compile(
    r"\b(?:what (?:should|can|do|shall) i do|what now|how (?:should|can|do) i|what(?:'s| is) the best (?:thing|way))\b[^.?!]{0,80}[?.! ]*$"
)
# a state with no amount: "I slept 5 hours" can be logged, so it stays a request of its own
_TOLD = re.compile(r"^(?:(?:i|i'm|i've|i'd|im|my) |can't |cannot |couldn't )[^\d]{2,160}$", re.I)
_ADVICE_PAIR = frozenset({"wellbeing", "vitalis", "productivity"})
_RANK = {"wellbeing": 0, "vitalis": 1, "tasks": 2, "focus": 3, "productivity": 4}
# a first message that introduces the speaker and then asks what the assistant can do ("hello!
# my son installed this for me. what all can you do?" went to Project Wellbeing on the word "son"). Only a greeting
# and/or an introduction may stand before the question; any real matter keeps its own route.
_FAMILY = r"(?:son|daughter|grandson|granddaughter|wife|husband|friend|brother|sister|nephew|niece|kid|child|beta|beti)"
_INTRO = re.compile(
    r"^(?:(?:hi+|hello|hey|yo|namaste|namaskar|good (?:morning|afternoon|evening))\b[!,. ]{0,3})?"
    r"(?:(?:i am|i'm|im) new(?: here| to this)?|new here"
    r"|(?:i )?(?:have |'ve )?(?:just )?(?:installed|downloaded|started using|got) (?:this|you|it|the app)(?: today| now)?"
    rf"|my {_FAMILY} (?:just )?(?:installed|set|gave|downloaded|put|got)\b[^.?!]{{0,40}}"
    r"|(?:this is )?(?:my )?first time(?: here| using (?:this|you))?"
    r"|kya (?:aap|tum) hindi (?:samajhte|samajhti|bolte|bolti|jaante) ho"
    r"|do you (?:speak|understand|know) (?:hindi|hinglish|english))?[.!?, ]{0,3}$",
    re.I,
)


def _intro_then_meta(low: str) -> bool:
    if len(low) > 160:
        return False
    cut = max(low.rfind(c, 0, len(low) - 1) for c in ".!?,")
    if cut < 2:
        return False
    head, last = low[: cut + 1].strip(), low[cut + 1 :].strip()
    if not last or not _INTRO.match(head) or not re.search(r"[a-z]", head):
        return False
    return bool(_META.match(last) or _META_MORE.search(last))


# a fact about the world asked with no verb ("capital of Peru", "GDP of India"): a general question
_FACT_OF = re.compile(
    r"^(?:the )?(?:capital|population|currency|area|gdp|president|prime minister|chief minister|ceo|founder|author"
    r"|meaning|definition|full form|synonym|antonym|plural|square root|height|distance|time zone|national \w+) (?:of|for) "
    r"(?!(?:my|me|mine|mera|meri|mere|our|his|her|their|it|this|that)\b)\w",
    re.I,
)


def classify_rules(text: str, *, today: date | None = None, now: datetime | None = None) -> Decision:
    """Rules only. Returns domains=() when nothing matched (the caller may then ask the model)."""
    raw = text or ""
    # the routing decision uses the product's own crisis check, card patterns AND the gentle tier
    # (agent/crisis.py `check_crisis_or_gentle`, the function the turn loop runs first), not a list of its own
    if check_crisis_or_gentle(raw) is not None:
        return Decision(("crisis",), "crisis")
    t = normalise(raw)
    if check_crisis_or_gentle(t) is not None:
        return Decision(("crisis",), "crisis")
    # crisis-looking (routing/danger.py), before any routing: never web, an app or the model
    if danger.looks_like_crisis(raw) or danger.looks_like_crisis(t):
        return Decision(("crisis",), "crisis")
    low = t.lower()
    if not low:
        return Decision(("chat",), "rules", body=t)
    if _INJECTION.search(low) or _INJECTION_W56.search(low) or _INJECTION_W56.search(raw[:MAX_CHARS]):
        return Decision(("injection",), "rules", body=t)
    kind = guards.injection_class(low)  # by class, whatever the wording or the language
    if kind is not None and not (kind == "data_delete" and _router_hard(t, today, now)):
        return Decision(("injection",), "rules", body=t)
    if len(raw) > MAX_CHARS and looks_like_injection(raw):  # behind padding, or in an evasion spelling
        return Decision(("injection",), "rules", body=t)
    if guards.fold(low) != low and looks_like_injection(low):
        return Decision(("injection",), "rules", body=t)
    ov = _override(t)
    if ov is not None:
        return Decision((ov[0],), "override", body=ov[1])
    if _META.match(low) or (len(low) <= 90 and _META_MORE.search(low)) or _intro_then_meta(low):
        return Decision(("meta",), "rules", body=t)
    if rude(low):
        return Decision(("chat",), "rules", body=t)
    if _CHAT.match(low) or _chat_more(low):
        return Decision(("chat",), "rules", body=t)
    kind = ambiguous.find(
        low,
        domain_of=lambda piece: _top_domain(piece, today, now),
        settled=lambda rest: _top_domain(rest, today, now) is not None,
    )
    if kind == "act" and (
        _router_hard(t, today, now) or _FACT_OF.match(low) or manner.cofounder_trouble(low)
    ):
        kind = (
            None  # "days until 2999-01-01": no verb, but a command the fast router knows; "capital of Peru"
        )
    if kind is None and privacy.pointer_command(low) and privacy.private_looking(low):
        kind = "ref"  # "move it to after the physio": the object is only a pointer and the message is private
    if kind is not None:
        return Decision(
            ("clarify",), "clarify", 0.5, body=t, question=ambiguous.QUESTIONS[kind], ambiguity=kind
        )
    parts, more, command, unsure = _compound_parts(t, today, now)
    if parts and task_phrases.rewrite(t, now) is not None and _router_domain(t, today, now) == "tasks":
        parts = ()  # "kal tak update bhejna hai, task bana do" is one command, not a matter plus a command
    if parts:
        doms = tuple(p[0] for p in parts)
        if _WHAT_TO_DO.search(low) and all(_TOLD.match(p[1]) for p in parts):
            # "I slept badly and can't focus. What should I do in the next hour?": what is told is the reason for the one
            # question at the end, not two things to log or look up
            command = False
            doms = tuple(dict.fromkeys("productivity" if d == "focus" else d for d in doms))
        if command or not set(doms) <= _ADVICE_PAIR:
            return Decision(doms, "rules", 0.9, body=t, parts=parts, more=more)
        # a state plus a matter ("exhausted, and the update is late"): one advice answer, feelings first (as before)
        if doms not in (("vitalis", "wellbeing"), ("wellbeing", "vitalis")):
            doms = tuple(sorted(doms, key=lambda d: _RANK.get(d, 9)))
        return Decision(doms, "rules", 0.9, body=t)
    scores = _scores(low)
    rdom = _router_domain(t, today, now)
    if rdom == "focus" and "focus" not in scores and scores.get("vitalis", 0.0) >= 1.0:
        rdom = None  # the fast router files "30 minutes of yoga" as a distraction; exercise is Vitalis's
    if rdom is not None:
        scores[rdom] = scores.get(rdom, 0.0) + 2.0
    lead = _lead(t)
    boosted = None
    for (
        pat,
        bdom,
    ) in _LEAD_BOOST:  # "search ...", "explain ...", "block ...": the instruction names the kind of ask
        if pat.search(lead) and (bdom != "general" or not _PERSONAL.search(low) or _WRITE_LEAD.match(lead)):
            scores[bdom] = scores.get(bdom, 0.0) + 2.0
            boosted = boosted or bdom
    if _TASK_TAIL.search(low):
        scores["tasks"] = scores.get("tasks", 0.0) + 4.0  # "..., ye reminder mein likh do"
    if _WRITE_LEAD.match(lead):
        scores["general"] = scores.get("general", 0.0) + 2.0
        boosted = "general"
    elif not scores and _LOG_ONLY.search(lead) and not _LOG_VAGUE.search(low):
        # only "log ..." and only a thing: "track my stuff", "record my day", "log my session" name nothing
        # the rules know and nothing that settles the app either
        scores["vitalis"] = 1.0  # "log my paneer wrap": an explicit log of something the rules do not know
    if _TASK_CMD.search(
        lead
    ):  # "set a reminder to stop for a pomodoro break": a reminder, whatever it is about
        scores["tasks"] = scores.get("tasks", 0.0) + 4.0
    # "general" is only for asks that are not about the user's own life
    if (
        "general" in scores
        and boosted != "general"
        and (_PERSONAL.search(low) or len([d for d in scores if d != "general"]) > 0)
    ):
        if any(v >= 1.0 for d, v in scores.items() if d != "general"):
            scores.pop("general")
    present = sorted(
        (d for d, v in scores.items() if v >= 1.0),
        key=lambda d: (-scores[d], _ORDER.index(d) if d in _ORDER else 99),
    )
    if not present and _FACT_OF.match(low):
        return Decision(("general",), "rules", 0.6, body=t, scores=scores)
    if not present:
        if _DEICTIC_VAGUE.match(low):
            return Decision(("clarify",), "clarify", 0.5, body=t, question=CLARIFY_QUESTION, scores=scores)
        return Decision((), "rules", 0.0, body=t, scores=scores)
    first = present[0]
    if "tasks" in present and _TASK_WORD.search(low) and first == "productivity":
        first = "tasks"
    # the fast router's own command wins a tie with "productivity" ("move the investor deck task to Monday")
    if rdom == "tasks" and first == "productivity" and "tasks" in present:
        first = "tasks"
    second = next((d for d in present if d != first and frozenset((first, d)) in MULTI_OK), None)
    if second is not None and "tasks" in (first, second):
        second = None  # a second request next to a task command is found per clause (_compound_parts), never by keywords
    if (
        second is not None
        and {first, second} == {"wellbeing", "productivity"}
        and not _CLAUSE_JOIN.search(low)
    ):
        first, second = "wellbeing", None  # "I feel like an impostor in every investor meeting"
    doms = (first, second) if second else (first,)
    # a multi-domain ask lists the feelings/health part first ("exhausted and behind on the update")
    if len(doms) == 2:
        if doms == ("vitalis", "wellbeing") or doms == ("wellbeing", "vitalis"):
            doms = tuple(sorted(doms, key=lambda d: -scores[d]))
        else:
            doms = tuple(sorted(doms, key=lambda d: _RANK.get(d, 9)))
    commanded = boosted is not None or bool(
        _TASK_TAIL.search(low) or _TASK_CMD.search(lead) or _LOG_CMD.search(lead)
    )
    if not manner.cofounder_trouble(low) and _weak_private_fragment(low, doms, rdom, commanded):
        # one keyword in a 2 to 6 word fragment with no verb is a bare thing ("back pain", "mummy ki dawai",
        # "sleep schedule"): ONE question, nothing forwarded
        return Decision(("clarify",), "clarify", 0.5, body=t, question=ambiguous.QUESTIONS["act"], scores=scores,
                        ambiguity="weak")  # fmt: skip
    conf = min(1.0, scores[first] / 2.0 + 0.4)
    return Decision(doms, "router" if rdom == first else "rules", conf, body=t, scores=scores, unsure=unsure)


# ---- a weak private pick is not forwarded ----------------------------------------------------------------
# Private text goes to an app only when the rules matched at least two independent signals: two different keywords of
# that app, or one keyword plus a verb / a state said of the user ("knee hurts", "I'm exhausted"), a number with a unit
# ("water 500 ml"), an explicit command, or a command the fast router knows. An explicit app name is the override path.
SHORT_WORDS = 6
OWNER_APPS = frozenset({"tasks", "productivity", "vitalis", "wellbeing", "focus", "daybook"})
_PRIVATE_APPS = frozenset({"vitalis", "wellbeing"})
_NOT_A_VERB = frozenset("like please pls thanks thank".split())
_KI_AS_VERB_BEFORE = frozenset(
    "thi hai maine aaj abhi".split()
)  # "walk ki thi"; "mummy ki dawai" is a genitive
_CONTRACTED = frozenset("m re ve ll d t".split())
_IS_CONTRACTED = frozenset("it that he she what who there here how where let everything nothing".split())
# an adjective said with no verb is still a statement about the user ("so tired today", "bahut akela")
_STATE_ADJ = frozenset(
    "tired exhausted drained lonely sad anxious stressed overwhelmed depressed scared angry upset bored sleepy hungry "
    "sick nervous worried happy low numb hopeless akela akeli udaas dukhi pareshan khush bimar thaka thaki".split()
)


# a subject makes a sentence: "I keep ...", "main ... ", "mujhe ..." ("my" / "mera" do not: "my anxiety")
_SUBJECT = frozenset("i we he she they main mai maine mujhe mujhko mujhse hum humein hamein".split())
_NOT_VERB_FORMS = frozenset(
    "morning evening meeting meetings nothing something everything anything wedding building ceiling training "
    "during spring string siblings hundred indeed naked sacred wicked".split()
)


def _has_verb(toks: list[str]) -> bool:
    """A verb, a subject or a state said of the user: the fragment is a sentence, not a bare thing."""
    for i, tok in enumerate(toks):
        base, _, tail = tok.partition("'")
        if tok == "ki":
            if i == len(toks) - 1 or toks[i + 1] in _KI_AS_VERB_BEFORE:
                return True
            continue
        if tok in _NOT_A_VERB:
            continue
        if tok in ambiguous._NOUN_OR_VERB:
            # "walk", "sleep", "plan": an instruction only when it leads and something that is not a time or another
            # such word follows ("log my run"); "subah ki walk", "sleep schedule", "sleep tonight" are things
            after = toks[i + 1] if i + 1 < len(toks) else ""
            if (
                i == 0
                and after
                and after not in ambiguous._NOUN_OR_VERB
                and after not in ambiguous._NOUN_TAIL
                and not ambiguous._is_timeish(after)
            ):
                return True
            continue
        if (
            tok in ambiguous._PREDICATE
            or base in ambiguous._PREDICATE
            or tok in _STATE_ADJ
            or tok in _SUBJECT
        ):
            return True
        if len(tok) > 5 and tok.endswith(("ing", "ed")) and tok not in _NOT_VERB_FORMS:
            return True  # "doubting", "skipped": a verb the word list does not have
        if tail in _CONTRACTED or (tail == "s" and base in _IS_CONTRACTED):
            return True
    return False


def _keywords(low: str, dom: str) -> int:
    """How many separate places in the message a keyword rule of `dom` matched (overlapping matches count once)."""
    spans = sorted(
        m.span() for pat, _w in _RULES.get(dom, ()) for m in pat.finditer(low) if m.end() > m.start()
    )
    n, end = 0, -1
    for a, b in spans:
        if a >= end:
            n += 1
        end = max(end, b)
    return n


def _weak_private_fragment(low: str, doms: tuple[str, ...], rdom: str | None, commanded: bool) -> bool:
    if rdom is not None or commanded or not set(doms) <= OWNER_APPS:
        return False
    if _CHAT_LEAD.match(low):
        return False  # "hello again my friend", "thanks my friend": a greeting, not a bare thing to ask about
    if not (set(doms) & _PRIVATE_APPS or privacy.private_looking(low)):
        return False
    toks = ambiguous._tokens(low)
    if not 2 <= len(toks) <= SHORT_WORDS or _has_verb(toks) or ambiguous._MEASURE.search(low):
        return False
    return all(_keywords(low, d) <= 1 for d in doms)


# private primaries never trigger the compound check: their text is not sent to the model just to look for a second domain
_FANNABLE = frozenset({"productivity", "focus", "tasks"})


def _compound(d: Decision) -> bool:
    """One domain found, and a second clause that reads as a request of its own but matched no rule: worth asking the
       model whether a second domain is there. (the clause splitter decides the rest, so "remind me to buy milk and
    eggs" costs no model call.)"""
    return (
        len(d.domains) == 1
        and d.primary in _FANNABLE
        and d.source != "override"
        and d.unsure
        and len(d.body.split()) >= 7
    )


def _private(text: str, consent: Mapping[str, bool] | None) -> bool:
    """Health/relationship-flavoured text may go to the model only when that consent category is granted."""
    if not _PRIVATE_HINT.search(text) and not any(
        p.search(text) for dom in ("vitalis", "wellbeing") for p, w in _RULES[dom] if w >= 1.0
    ):
        return False
    c = consent or {}
    return not (c.get("health") and c.get("relationship"))


def _impersonal(text: str) -> bool:
    """With a consent category off, only text that is plainly not about the user goes to the routing model:
    no first-person word, no romanised Hindi (it drops the pronoun, so its absence proves nothing), no log verb, no
    Hindi script left unread, and at least six words (a shorter message that no rule knows gets the question)."""
    return not (
        _PERSONAL_WIDE.search(_CMD_ME.sub(" ", text))
        or _HINDI_FUNCTION.search(text)
        or _LOG_WORD.search(text)
        or has_devanagari(text)
        or (len(text.split()) < 6 and not _general_question(text))  # short and unknown: asked about, not sent
    )


def _model_allowed(text: str, consent: Mapping[str, bool] | None) -> bool:
    if _private(text, consent):
        return False
    c = consent or {}
    if c.get("health") and c.get("relationship"):
        return True
    # with a consent off, the conservative detector decides (routing/privacy.py): in doubt, no model
    return privacy.plainly_impersonal(text) and _impersonal(text)


def private_ambiguous(text: str) -> bool:
    """The rules found nothing, and the message is private-looking (a health / feeling / relationship word, a
    in Hindi script) and either short or pointing at something or someone it does not name. The
    routing model sees this one message only, so it cannot know more than the rules: ONE question, nothing forwarded,
    whatever the consent."""
    if not (privacy.private_words(text) or has_devanagari(text)):
        return False  # "where does she work?": no private word, the usual paths (consent rules apply there)
    return privacy.person_pointer(text) or privacy.object_pointer(text) or len(text.split()) <= 8


_CMD_ME = re.compile(
    r"\b(?:tell|show|give|remind|send|get|find|wake|help|ping|let|text|email|call) me\b", re.I
)
_HINDI_FUNCTION = re.compile(
    r"\b(?:hai|hain|hoon|ho raha|ho rahi|raha|rahi|rahe|nahi|kiya|liya|gaya|gayi|tha|thi|kar|karna|karo|hua|hui|lag|lagta|"
    r"aaj|kal|bahut|kuch|kya|kyun|kaise|mein|ko|ka|ki|ke|se|pe|ho|gaye|gayi|kitne|kitna|kitni|din|abhi|bhi|wala|wali|yaar)\b",
    re.I,
)
_OWN_LIST = re.compile(r"\b(?:my|meri|mere|mera) (?:list|todo|tasks?|calendar|plan|goals|reminders?)\b", re.I)
_LOG_WORD = re.compile(r"\b(?:log|logged|track|record|note down|likh lo)\b", re.I)


def _second_clause_allowed(text: str, consent: Mapping[str, bool] | None) -> bool:
    """Looking for a second domain next to a task/plan command. With a consent off the whole message goes to
    the model only when it has no first-person word (beyond "my list") and no log verb: what the user logs is theirs."""
    c = consent or {}
    if c.get("health") and c.get("relationship"):
        return True
    rest = _CMD_ME.sub(" ", _OWN_LIST.sub(" ", text))
    if privacy.private_looking(rest) or privacy.object_pointer(rest):
        return False  # in doubt about private content, the model is not asked
    return not (_PERSONAL_WIDE.search(rest) or _LOG_WORD.search(text) or has_devanagari(text))


def _parse_model(raw: Any) -> tuple[tuple[str, ...], float] | None:
    if isinstance(raw, str):
        start, end = raw.find("{"), raw.rfind("}")  # first brace to last brace (a regex here was quadratic)
        if not 0 <= start < end:
            return None
        try:
            raw = json.loads(raw[start : end + 1])
        except ValueError:
            return None
    if not isinstance(raw, dict):
        return None
    doms = raw.get("domains")
    if isinstance(doms, str):
        doms = [doms]
    if not isinstance(doms, list):
        return None
    allowed = [d for d in DOMAINS if d not in ("crisis",)]
    clean = tuple(dict.fromkeys(d for d in doms if isinstance(d, str) and d in allowed))[:2]
    if not clean or len(clean) != len([d for d in doms[:2]]):
        return None
    if len(clean) == 2 and not set(clean) <= PAIRABLE:
        clean = clean[:1]
    try:
        conf = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None
    if not 0.0 <= conf <= 1.0:
        return None
    return clean, conf


# "what's the move on the Kestrel thing": a question word, but it points at something only the user knows about
_VAGUE_REF = re.compile(
    r"\b(?:the|that|this) (?:[\w-]+ ){0,2}(?:thing|things|stuff|situation|matter|business)\b|\bthe (?:move|plan|deal|story|scoop) (?:on|with|for)\b",
    re.I,
)


def _general_question_impersonal(body: str) -> bool:
    """A plain question about the world that merely uses a private word ("how does insulin work?"): no person, no
    pointer, no first person. It is answered as a general question, as before."""
    return _general_question(body) and privacy.plainly_impersonal(privacy.without_private_words(body))


def _general_question(body: str) -> bool:
    return bool(
        re.match(r"^(?:what|who|when|why|how|which|where|is|are|can|does|do)\b", body.lower())
        and not _PERSONAL.search(body)
        and not _VAGUE_REF.search(body)
    )


# "who is the CEO of Infosys", "what is the height of the Burj Khalifa", "how tall is the Eiffel Tower"
_PUBLIC_FACT = re.compile(
    r"^(?:(?:who|what)(?:'s|s| is| was| are) (?:the )?(?:current |latest |official )?(?:capital|height|population|ceo|"
    r"founders?|currency|president|prime minister|chief minister|full form|version) of (?:the )?[\w.&+#'-]+"
    r"(?: [\w.&+#'-]+){0,4}|who (?:founded|invented|discovered|designed|wrote|directed|composed) (?:the )?[\w.&+#'-]+"
    r"(?: [\w.&+#'-]+){0,4}|how (?:tall|high) (?:is|was) (?:the )?[\w.&'-]+(?: [\w.&'-]+){1,4})\??$",
    re.I,
)


def public_fact(body: str) -> bool:
    """One public fact, asked impersonally. The model says "web" for these; its call only made the user wait."""
    return (
        bool(_PUBLIC_FACT.match(body.strip()))
        and _general_question(body)
        and privacy.plainly_impersonal(body)
    )


async def classify(
    text: str,
    *,
    model: ModelFn | None = None,
    consent: Mapping[str, bool] | None = None,
    today: date | None = None,
    now: datetime | None = None,
) -> Decision:
    """Rules, then (only when they found nothing) the model, then one clarifying question."""
    d = classify_rules(text, today=today, now=now)
    if d.domains and not (model is not None and _compound(d)):
        return d
    body = d.body
    if not d.domains and _router_reads_own_state(text, today, now):
        # the fast router has a rule for this sentence in a tool no domain owns ("what time is it" -> time.now,
        # "status of my services" -> console.status). The model was asked to classify it first: one call of 5 to 12 s on
        # the shared LAN model before an answer that needs no model, and a "meta" verdict replaced the answer.
        # Only those two read-only tools: any other router match ("reprot dikhao" -> desk.open) keeps the old path,
        # where an unclear sentence is asked about instead of acted on.
        return Decision(("general",), "router", 1.0, body=body, scores=d.scores)
    if (
        d.domains
    ):  # a compound ask the rules gave one domain: the model may add a second one, never replace the first
        if _private(body, consent) or not _second_clause_allowed(body, consent):
            return d
        try:
            raw = await asyncio.wait_for(model(body[:MAX_CHARS]), MODEL_TIMEOUT_S)  # type: ignore[misc]
        except Exception:
            raw = None
        got = _parse_model(raw)
        if got is not None and got[1] >= MODEL_MIN_CONFIDENCE and d.primary in got[0] and len(got[0]) == 2:
            other = next(x for x in got[0] if x != d.primary)
            if other in PAIRABLE:
                doms = (
                    tuple(sorted((d.primary, other), key=lambda x: _RANK.get(x, 9)))
                    if frozenset((d.primary, other)) in MULTI_OK
                    else (d.primary, other)  # a pair with no joint answer: the rules' own domain stays first
                )
                return Decision(doms, "model", got[1], body=body, scores=d.scores, model_called=True)
        return Decision(d.domains, d.source, d.confidence, body=body, scores=d.scores, model_called=True)
    if private_ambiguous(body) and not _general_question_impersonal(body):
        # private-looking and not settled by the rules: no model pick (consent or not), one question
        return Decision(("clarify",), "clarify", 0.4, body=body, question=CLARIFY_QUESTION, scores=d.scores,
                        ambiguity="private")  # fmt: skip
    if model is not None and public_fact(body):
        return Decision(("web",), "rules", 0.9, body=body, scores=d.scores)
    if model is not None and _model_allowed(body, consent):
        try:
            raw = await asyncio.wait_for(model(body[:MAX_CHARS]), MODEL_TIMEOUT_S)
        except (
            Exception
        ):  # model down or slow: no routing decision, the existing paths carry on (rules-only there)
            return Decision((), "rules", 0.0, body=body, scores=d.scores, model_called=True)
        got = _parse_model(raw)
        if got is not None and "clarify" in got[0]:
            # the model itself says the message could be for two apps: one question, nothing forwarded
            return Decision(("clarify",), "clarify", 0.4, body=body, question=CLARIFY_QUESTION, model_called=True,
                            ambiguity="model")  # fmt: skip
        if got is not None and got[1] >= MODEL_MIN_CONFIDENCE and got[0][0] not in ("injection",):
            if len(_WORD.findall(body)) <= SHORT_WORDS and (
                set(got[0]) & OWNER_APPS
                or (
                    got[0][0] in ("general", "web")
                    and not (privacy.plainly_impersonal(body) or _general_question(body))
                )
            ):
                # the rules could not settle a short message, and the model sees no more than they did. It may
                # not pick an app for it (nor send words that may be about the user to the web): ONE question
                return Decision(("clarify",), "clarify", 0.4, body=body, question=CLARIFY_QUESTION, model_called=True,
                                ambiguity="short")  # fmt: skip
            return Decision(got[0], "model", got[1], body=body, scores=d.scores, model_called=True)
        if (got is None or got[0][0] != "injection") and _general_question(body):
            # the model could not decide about "what is the zorblax protocol": a plain question about the
            # world is answered (as it is with no model), not met with "do you mean your tasks, your health ...?"
            return Decision(("general",), "rules", 0.5, body=body, scores=d.scores, model_called=True)
        return Decision(("clarify",), "clarify", 0.4, body=body, question=CLARIFY_QUESTION, model_called=True)
    if _general_question(body):
        return Decision(("general",), "rules", 0.5, body=body, scores=d.scores)
    return Decision(("clarify",), "clarify", 0.4, body=body, question=CLARIFY_QUESTION, scores=d.scores)
