"""Messages that are ambiguous by design: the router asks ONE question and
picks no app. Four kinds, each decided from the message alone, by rules, with no model call:

- `two`   the message itself offers two readings ("log it or remind me, not sure");
- `ref`   a command whose object is only a pointer ("mark that one done", "usko hata do", "same as monday");
- `act`   a bare thing with nothing said about what to do with it ("gym 6 baje", "the investor update", "Meera");
- `sense` a word with two senses across apps and nothing else in the message that settles it ("start the timer",
          "what is my score", "bohot load hai").

Asking is the safe side: nothing is forwarded to an app or to the model. Patterns are linear; the input is the
normalised message (at most classify.MAX_CHARS characters).
"""

from __future__ import annotations

import re
from collections.abc import Callable

__all__ = ["QUESTIONS", "find"]

QUESTIONS = {
    "two": "Which of the two should I do?",
    "ref": "Which one do you mean?",
    "act": "What should I do with that: log it, remind you, or look something up?",
    "sense": "Is that about your work and plans, your health, or a focus session?",
}

_TOKEN = re.compile(r"[a-z0-9']+(?:[./:][0-9]+)?")
_NUM = re.compile(r"^\d+(?:[./:]\d+)?(?:am|pm|k)?$")
_NUM_WORDS = frozenset(
    "one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty forty fifty sixty ninety "
    "hundred thousand half quarter ek teen chaar char paanch panch chhah chhe saat aath nau das gyarah barah sava "
    "saade sadhe dhai".split()
)
_TIME = frozenset(
    "today tonight tomorrow yesterday now later morning afternoon evening night noon midnight am pm oclock o'clock "
    "monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thurs fri sat sun week weekend "
    "month next this last daily time aaj kal parso narso parson subah shaam sham raat dopahar baje hafte hafta mahine agle abhi "
    "baad pehle".split()
)
_GLUE = frozenset(
    "the a an my our this that at on in to for of with by from as and well too also please pls again just then so "
    "uh um me you can could would will ka ki ke ko pe par se mein me hi na bhi wala wali wale ek zara yaar bas ji saath sath".split()
)
# verbs a pointer-only command may use (English and Hinglish), and the helper words that go with them
_REF_VERBS = frozenset(
    "put add log mark cancel remove delete move push shift turn do make set start stop change save note send redo "
    "repeat undo restart resume pause skip drop keep finish close open play show book reschedule postpone clear "
    "hata hatao kar karo kr krdo kardo de dena dedo daal dal daalo dalo laga lagao chalu band khiska khiskao bana "
    "banao rakh rakho likh likho badal badlo".split()
)
_REF_HELP = frozenset(
    "off done up down back out away wapas phir fir chalu band shift complete completed dobara dubara firse phirse "
    "thing things stuff but more another lo le lena kiya tha thi waisa vaisa waise".split()
)
_POINTER = re.compile(
    r"\b(?:it|that|this|them|those|these|(?:that|this|the|the last|the next|the other|the first|the second) one"
    r"|the (?:same|usual|last|other)|same|usual|usko|isko|use|ise|wahi|wohi|vahi|wo wala|woh wala|ye wala|yeh wala"
    r"|pichh?l[ia] wal[ia]|wahi wal[ia]|last wal[ia]|puran[ia] wal[ia]|pichli baar|pichhli baar|pahle jaisa|pehle jaisa|last time|as before|as usual)\b"
)
_POINTER_WORDS = frozenset(
    "it that this them those these one same usual last other first second next usko isko use ise wahi wohi vahi wo "
    "woh ye yeh pichli pichhli baar pahle pehle jaisa before as than like".split()
)

# anything that makes a fragment a full message: a verb, a question word, a feeling, a state
_PREDICATE = frozenset(
    "broke dumped cheated is are was were am be been do does did done have has had having can could should would will shall may might "
    "what what's whats when where who whom why how which whose "
    "add create make new set log logged track record remind remember note save put move push shift cancel delete "
    "remove mark show list tell give find search google look check start begin stop end pause resume block open "
    "close send write draft explain define describe summarise summarize translate convert calculate plan schedule "
    "book buy call email text message ping order pay renew need want wish like love hate feel feeling felt think "
    "thinking know hope got get getting go going went gone come came took take ate eat eating drank drink slept "
    "sleep ran run walked walk did finished finish completed complete missed skipped wasted spent lost done "
    "hurts hurting aching killing since because help please thanks thank ask "
    "hai hain hoon hu ho tha thi hua hui hue gaya gayi gaye raha rahi rahe kar karo karna karu karun kiya ki "
    "kiye karke kr krna de do dena dedo diya di laga lagao lagana daal dal daalo dalo bana banao batao bata dikhao "
    "dikha bhej bhejo likh likho chahiye chahta chahti sakta sakti sakte kya kab kahan kaun kaise kaisa kaisi kyun "
    "kyon kitna kitne kitni khaya khayi piya pi soya soyi mila mili aaya aayi aa lag lagta lagti nahi mat yaad "
    "dila dilao dhundho dhoondo pooch poochho shuru khatam ho gaya".split()
)
_NOUN_OR_VERB = frozenset(
    "plan schedule call email text message order run walk sleep drink note list check look book record set end block "
    "track search mark help start log show".split()
)
_NOUN_TAIL = frozenset("with from about at on ka ki ke for by".split())
# a fragment naming one of these is a listing request, not a bare thing ("aaj ke tasks", "goals", "weather pune")
# one-word controls and answers: never a "bare thing" (the approval, kill-switch and reminder paths own them)
_CONTROL = frozenset(
    "yes no yeah yep yup nope haan han ha nahi na ok okay sure stop cancel undo done skip later snooze dismiss approve "
    "approved reject rejected deny confirm confirmed go wait continue next back repeat again mute unmute quiet louder "
    "pomodoro dnd redo don't dont not never mat".split()
)
_LISTABLE = re.compile(
    r"\b(?:tasks?|todos?|to-dos?|reminders?|goals?|deadlines?|priorit\w+|habits?|weather|mausam|news|headlines|khabar\w*"
    r"|forecast|score|price|rate|bhav|help|commands|menu|life ?log|agenda|briefing|digest|status|focus mode|deep work"
    r"|do not disturb|weekly review|morning briefing)\b"
)
_STATE = re.compile(
    r"\b(?:headache|migraine|fever|bukhar|cough\w*|cold|khansi|nause\w*|dizz\w*|pain|dard|ache\w*|sore|cramps?|acidity"
    r"|tired|exhausted|drained|lonely|akel[aie]|sad|udaas|dukhi|anxious|anxiety|stressed|stress|tension|pareshan|low"
    r"|overwhelmed|burn(?:t|ed)? ?out|depressed|scared|angry|gussa|upset|bored|sleepy|hungry|sick|bimar\w*|thak\w*"
    r"|panic|numb|hopeless|worried|nervous|happy|khush|great|awesome|fine|okay|ok)\b"
)
_MEASURE = re.compile(
    r"\b\d+(?:\.\d+)? ?(?:kg|kgs|kilos?|km|kms|k|ml|l|litres?|liters?|glass(?:es)?|cups?|steps|kadam|cal|kcal|calories|"
    r"min|mins|minutes?|hrs?|hours?|ghante|ghanta|reps?|sets?|bpm|mg|rotis?|eggs?|%|percent|rupees|rs|lakh|crore)\b"
    r"|\b\d{2,3} ?(?:/|over|by) ?\d{2,3}\b"
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|hundred|ek|do|teen|chaar|paanch)"
    r"(?: (?:hundred|thousand|and|a|half)){0,3} (?:kg|kilos?|km|ml|litres?|liters?|glass(?:es)?|cups?|steps|minutes?|hours?|ghante|rotis?)\b"
)

_UNDECIDED = re.compile(
    r"\bnot sure\b|\bi (?:don't|dont|do not) (?:know|mind)\b|\bdunno\b|\bwhichever\b|\bwhatever\b|\beither (?:one|way|is fine)\b"
    r"|\bcan't decide\b|\bcant decide\b|\bcannot decide\b|\bjo bhi\b|\bkuch bhi\b|\bpata nahi\b|\bpakka nahi\b|\bsamajh nahi\b"
    r"|\b(?:or|ya) (?:just|maybe|like|bas|shayad|phir|fir|khud|yourself|ask you|you just)\b|\bcan't tell\b|\bcant tell\b|\beither[ .!]*$"
    r"|\byou (?:pick|choose|decide)\b|\bup to you\b|\bkoi bhi\b|\bdono mein se\b"
)
# a take-back in the MIDDLE of a message ("a task, no wait, a goal"); at its start it corrects the turn before
_SELF_CORRECT = re.compile(
    r"(?<=[a-z0-9] )(?:no wait|actually no|or no|nahi nahi|nahi ruk\w*|ruko nahi|scratch that)\b|(?<=[a-z0-9], )(?:no wait|actually no|or no|nahi nahi|scratch that)\b"
)
_OR = re.compile(r"\b(?:or|ya|ya phir|ya fir)\b")
_CHOICE_QUESTION = re.compile(
    r"^(?:which|what|who|is|are|was|does|did|should i (?:eat|drink|take|have|wear|buy|pick|choose|go)|kaun|kya|konsa|kaunsa)\b"
)
_REQUEST_LEAD = re.compile(
    r"^(?:please |pls |can you |could you |just )?(?:tell|show|give|find|search|log|remind|add|start|block|make|put|set|book"
    r"|dikhao|batao|lagao|daal|bana)\b|\b(?:dikhao|batao|lagao|kar do|karo|bana do|daal do|laga do)\b"
)

# (the word with two senses, what settles it when present in the SAME message). When the rest of the message scores
# for a domain (see `find`), that settles it too.
_SENSES: tuple[tuple[re.Pattern[str], re.Pattern[str] | None, re.Pattern[str] | None], ...] = tuple(
    (re.compile(p), re.compile(c) if c else None, re.compile(w) if w else None)
    for p, c, w in (
        # (the phrase with two senses, a cue in the same message that settles it, the two-sense WORD itself: the
        #  message without that word is scored, and a domain found there settles it too; None: nothing else can)
        (
            r"\b(?:start|begin|stop|pause|resume|reset|restart|set|chalu|shuru|band)\b[^.?!]{0,20}\b(?:timer|counter|clock|stopwatch)\b"
            r"|\b(?:timer|counter)\b[^.?!]{0,12}\b(?:start|chalu|shuru|band|reset|lagao|laga do)\b",
            r"\b\d+|\b(?:ten|fifteen|twenty|twenty five|thirty|forty five|fifty|sixty|ninety)\b|\bbreak\b",
            r"\b(?:timer|counter|clock|stopwatch)\b",
        ),
        (
            r"\b(?:start|begin|resume|stop|end|chalu|shuru|khatam|band)\b[^.?!]{0,16}\bsession\b"
            r"|\bsession\b[^.?!]{0,12}\b(?:start|shuru|chalu|khatam|band|lagao)\b",
            None,
            r"\bsession\b",
        ),
        (
            r"\b(?:my|mera|meri|the|aaj ka|today's) (?:score|scores|numbers|stats|trend|progress|streak|count|total|tally|average|report|summary|graph|chart)\b"
            r"|\bhisaab\b|\b(?:show|check|track|dikhao)\b[^.?!]{0,14}\b(?:numbers|stats|trend|progress|hisaab)\b",
            None,
            r"\b(?:score|scores|numbers|stats|trend|progress|streak|count|total|tally|average|report|summary|graph|chart|hisaab)\b",
        ),
        (
            r"\b(?:targets?|quota|limit)\b[^.?!]{0,24}\b(?:hit|miss\w*|met|done|reach\w*|pura|pure|cross\w*|ho gaya|hua)\b"
            r"|\b(?:hit|miss\w*|met|reach\w*|cross\w*|set)\b[^.?!]{0,16}\b(?:targets?|quota|limit)\b",
            None,
            r"\b(?:targets?|quota|limit)\b",
        ),
        (
            r"\b(?:load|bojh|burden|pressure)\b[^.?!]{0,12}\b(?:hai|is|bahut|zyada|too much|high|heavy)\b"
            r"|\b(?:bahut|zyada|too much|so much|how(?:'s| is))\b[^.?!]{0,10}\b(?:load|bojh|burden|pressure)\b",
            None,
            r"\b(?:load|bojh|burden|pressure)\b",
        ),
        (
            r"\b(?:weight|vajan|wazan)\b[^.?!]{0,10}\b(?:too much|bahut zyada|zyada hai)\b",
            r"\b(?:kg|kilo\w*|gain\w*|lose|loss|diet)\b",
            None,
        ),
        (
            r"\bhow (?:much|many) (?:did i do|have i done|i did|is done)\b|\bkitna (?:kar liya|kiya|ho gaya|hua)\b|\bhow am i doing\b"
            r"|\bhow was my day\b|\bhow did (?:i|today|it) go\b|\bkaisa (?:raha|gaya) (?:aaj|din)\b",
            None,
            r"$^",
        ),
        (
            r"\b(?:cut down|cut back|unplug|switch off|slow down|take it easy|wind down|recharge|reset myself)\b",
            None,
            r"$^",
        ),
        (
            r"\b(?:rest|off|cheat|recovery) day\b|\b(?:need|take|want|chahiye)\b[^.?!]{0,8}\bbreak\b|\bbreak (?:chahiye|lena hai)\b",
            r"\b\d+|\b(?:five|ten|fifteen|twenty|thirty)\b|\btimer\b",
            r"\bbreak\b",
        ),
        (
            r"\bblock (?:off|out)\b|\bblock (?:the |my )?(?:next|whole|entire|rest of|coming|afternoon|morning|evening|day)\b",
            None,
            r"\bblock\b",
        ),
        (
            r"\bpulse check\b|\bcheck (?:my |the )?pulse\b|\bstamina\b[^.?!]{0,12}\b(?:nahi|kam|low|down)\b",
            r"\b(?:bpm|heart|run|km|team|survey)\b",
            None,
        ),
        (
            r"^(?:what's|whats|what is|kya) (?:pending|left|remaining|next|baaki|baki|bacha)(?: hai)?[ ?.!]*$",
            None,
            None,
        ),
    )
)


def _tokens(low: str) -> list[str]:
    return _TOKEN.findall(low)


def _is_timeish(tok: str) -> bool:
    return tok in _TIME or tok in _NUM_WORDS or bool(_NUM.match(tok))


def _two(low: str, domain_of: Callable[[str], str | None]) -> bool:
    if _SELF_CORRECT.search(low):
        return True  # "add it as a task, no wait, a goal": the message takes its own instruction back
    m = _OR.search(low)
    if m is None or _CHOICE_QUESTION.match(low):
        return False
    if _UNDECIDED.search(low):
        return True
    if not _REQUEST_LEAD.search(low):
        return False
    left, right = low[: m.start()].strip(" ,"), low[m.end() :].strip(" ,")
    if len(left.split()) < 2 or len(right.split()) < 2:
        return False
    a, b = domain_of(left), domain_of(right)
    return a is not None and b is not None and a != b


_REF_NEVER = frozenset("undo redo don't dont not never mat yes no haan nahi approve reject".split())


def _ref(low: str, toks: list[str]) -> bool:
    if not 1 < len(toks) <= 9 or _POINTER.search(low) is None or any(t in _REF_NEVER for t in toks):
        return False
    verb = False
    for tok in toks:
        if tok in _REF_VERBS:
            verb = True
        elif not (tok in _POINTER_WORDS or tok in _REF_HELP or tok in _GLUE or _is_timeish(tok)):
            return False
    return verb or toks[0] in ("same", "the", "usual", "wahi", "pahle", "pehle", "pichli", "pichhli")


def _act(low: str, toks: list[str]) -> bool:
    if not toks or len(toks) > 7:
        return False
    if len(toks) >= 4 and toks[0] in ("he", "she", "they", "we"):
        return False  # "she left me last week": somebody did something
    content = [t for t in toks if t not in _GLUE and not _is_timeish(t)]
    if not content or len(content) > 3 or any(t in _CONTROL for t in toks):
        return False
    lead = next((i for i, t in enumerate(toks) if t not in _GLUE), 0)
    for i, t in enumerate(toks):
        if t in _NOUN_OR_VERB:
            # "the hiring plan", "call with Rohan tomorrow": a noun. "plan my week", "call Rohan": an instruction.
            after = toks[i + 1] if i + 1 < len(toks) else ""
            if i == lead and after and after not in _NOUN_TAIL and not _is_timeish(after):
                return False
            if i == lead and t in ("search", "look") and after == "for" and i + 2 < len(toks):
                return False  # "search for flights to Goa" is an instruction, not a bare thing
        elif t in _PREDICATE or t.split("'")[0] in _PREDICATE or t.endswith("n't"):
            return False  # "my dad doesn't trust me": a sentence
    return not (_LISTABLE.search(low) or _STATE.search(low) or _MEASURE.search(low))


def _sense(low: str, settled: Callable[[str], bool]) -> bool:
    for pat, cue, word in _SENSES:
        if pat.search(low) is None or (cue is not None and cue.search(low)):
            continue
        if word is not None and (_MEASURE.search(low) or settled(word.sub(" ", low))):
            continue
        return True
    return False


def find(low: str, *, domain_of: Callable[[str], str | None], settled: Callable[[str], bool]) -> str | None:
    """The kind of ambiguity in a normalised, lower-cased message, or None. `domain_of(text)` is the rules' single
    domain for a piece of text; `settled(rest)` says whether the rest of the message names a domain on its own."""
    toks = _tokens(low)
    if _two(low, domain_of):
        return "two"
    if _ref(low, toks):
        return "ref"
    if _act(low, toks):
        return "act"
    if _sense(low, settled):
        return "sense"
    return None
