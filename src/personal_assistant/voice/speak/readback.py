"""Low-confidence read-back for WRITE intents: "Did you say: add a task to call Ravi?"."""

from __future__ import annotations

import re

from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.speak.settings import SpeechSettings

PENDING_TTL_S = 20.0
_WRITE_VERBS = re.compile(
    r"^\s*(?:(?:please|hey|ok|okay)[ ,]+)*(?:add|create|remind|log|mark|snooze|remember|note|delete|remove|forget|"
    r"schedule|set|move|complete|finish|cancel|send|save|update|rename|reschedule|done)\b",
    re.IGNORECASE,
)
_READ_ONLY_TOOLS = {
    "business_hub.summary", "momentum.reminders", "ops.days_until", "ops.what_changed", "ops.snapshot", "time.now",
}  # fmt: skip
_YES = {"yes", "yeah", "yep", "yup", "correct", "right", "sure", "ok", "okay", "haan", "ha", "go ahead", "do it",
        "that's right", "thats right", "yes please"}  # fmt: skip
_NO = {"no", "nope", "nah", "cancel", "stop", "nahi", "never mind", "nevermind", "don't", "dont", "no thanks"}


def is_write_intent(text: str) -> bool:
    """True when the request looks like it changes something (router match first, then a verb check)."""
    try:
        from personal_assistant.agent import router

        m = router.route(text)
        if isinstance(m, router.Match):
            return m.tool not in _READ_ONLY_TOOLS
        if isinstance(m, router.Reply):
            return False
    except Exception:  # noqa: S110 - the verb check below is the fallback
        pass
    return bool(_WRITE_VERBS.match(text))


# Unclear speech: anything that is not plainly a question, a "show me", a remark or small talk may write something and is
# read back. The lists below say what is safe to run as heard; a verb nobody thought of is read back, never the reverse.
_POLITE = r"^\s*(?:(?:please|hey|ok|okay|so|and|well|jarvis|(?:can|could|would|will) you(?: please)?)[ ,]+)*"
_PERSON = r"(?:i|you|we|they|he|she|it|people|any|anyone|these|those)"
_DAY = r"(?:day|week|morning|afternoon|evening|weekend|today|tomorrow)"
_READS = re.compile(
    _POLITE
    + r"(?:(?:what|what's|whats|how|how's|who|who's|when|when's|where|where's|which|why|is|are|am|does|did|was|were|"
    r"should|has|tell me|explain|show|find|search|research|look up|summari[sz]e)\b(?!\s+(?:about|if|don't|not)\b)"
    rf"|(?:do|have|will(?! you\b)) {_PERSON}\b|(?:list|read)(?: out)? (?:me|my|the|all|today's|tomorrow's)\b|plan (?:my|the|our) {_DAY}\b"
    r"|open (?:the |my )?(?!a\b|an\b|new\b|another\b)[\w-]+(?: (?:app|page|list|window|tasks|calendar))?[ .!?]*$)",
    re.IGNORECASE,
)
# ... unless it also orders something: "plan my day and remind me to call", "what's due, and also note that ..."
_ORDERS = re.compile(
    r"\b(?:remind me (?:to|at|on|in|about|tomorrow|today|tonight|every)|note (?:that|down)|make a note|"
    r"(?:add|create|make|open|start|put|log|book|schedule) (?:a|an|another|this|that|it|new|my)|"
    r"set (?:a|an|another|my) (?:\w+ )?(?:alarm|timer|reminder)|"
    r"(?:delete|cancel|remove|move|mark|change) (?:the|my|that|this|it|all))\b",
    re.IGNORECASE,
)
# a second part after a question must be one too, or only add to it ("and tomorrow", "and my calendar")
_JOIN = re.compile(r"(?:[,;.?!]\s*|\s)(?:and then|and also|and|then|also|plus)\s+", re.IGNORECASE)
_ADDS_TO_IT = re.compile(
    rf"^\s*(?:my|the|our|a|an|in|on|at|for|with|of|by|to|from|{_DAY}|yesterday|tonight|next|this|if|because|{_PERSON})\b",
    re.IGNORECASE,
)
_REMARK = re.compile(
    r"^\s*(?:(?:so|well|and|but|oh|hey|okay|ok|honestly|today|yesterday)[ ,]+)*"
    r"(?:i|i'm|i've|i'd|my|he|he's|she|she's|they|they're|we|we're|we've|it|it's|this|that|that's|there|there's|nobody|"
    r"everyone|everybody|people|work|life)\b",
    re.IGNORECASE,
)
# a remark with one of these, or a wish, may still be a request that lost its verb ("my list needs milk")
_WRITE_WORDS = re.compile(
    r"\b(?:tasks?|remind(?:er|ers|ed)?|notes?|alarm|timer|to-?do|lists?|calendar|meeting|appointment|add|delete|cancel|log|"
    r"remember|schedule|put|move|mark|change|book|send|save|pay|want|need|like you)\b",
    re.IGNORECASE,
)


# words that make a request to write plain enough to be repeated even when the speech was too doubtful to act on at all
_PLAIN_WRITE = re.compile(
    r"\b(?:tasks?|remind(?:er|ers|ed)?|notes?|alarm|timer|to-?do|shopping list|add|delete|cancel|log|remember|schedule)\b",
    re.IGNORECASE,
)


def only_reads(text: str) -> bool:
    """Plainly a question or a "show me", in every part: nothing is written for it, so it is answered as heard."""
    text = text.replace("\u2019", "'")
    if not _READS.match(text) or _ORDERS.search(text):
        return False
    if re.search(r"\bbetween\b", text, re.IGNORECASE):  # "the difference between X and Y"
        text = re.sub(r"\band\b", ",", text, count=1, flags=re.IGNORECASE)
    return all(_READS.match(x) or _ADDS_TO_IT.match(x) for x in _JOIN.split(text)[1:])


def _small_talk(text: str) -> bool:
    from personal_assistant.agent import small_turns

    return (
        is_yes(text)
        or is_do_it(text)
        or is_no(text)
        or small_turns.reply(text) is not None
        or small_turns.is_light(text)
    )


def plainly_writes(text: str) -> bool:
    return is_write_intent(text) or (not only_reads(text) and bool(_PLAIN_WRITE.search(text)))


def may_write(text: str) -> bool:
    """For unclear speech: everything, except what plainly only reads, a remark, a yes or no, and small talk. (Remarks and
    the rest still run tainted: whatever is made of them, a write needs its card.)"""
    text = text.replace("\u2019", "'")
    if is_write_intent(text):
        return True
    if only_reads(text) or _small_talk(text):
        return False
    return not _REMARK.match(text) or bool(_WRITE_WORDS.search(text))


def is_unclear(tr: Transcript | None, cfg: SpeechSettings, noise_db: float | None = None) -> bool:
    """The recogniser was unsure, or the voice stood too little above the room (voice/quiet.py), where it is wrong while
    sounding sure."""
    return is_low_confidence(tr, cfg) or (noise_db is not None and noise_db < cfg.readback_noise_db)


def is_low_confidence(tr: Transcript | None, cfg: SpeechSettings) -> bool:
    if tr is None:
        return False
    return bool(
        (tr.avg_logprob is not None and tr.avg_logprob < cfg.readback_logprob)
        or (tr.compression_ratio is not None and tr.compression_ratio > cfg.readback_compression)
    )


def is_probably_silence(tr: Transcript | None, cfg: SpeechSettings) -> bool:
    return tr is not None and tr.no_speech_prob is not None and tr.no_speech_prob > cfg.no_speech_prob


def _norm(text: str) -> str:
    return re.sub(r"[^a-z' ]", "", text.lower()).strip()


def is_yes(text: str) -> bool:
    from personal_assistant.agent.clear_yes import is_question

    return not is_question(text) and _norm(text) in _YES  # "yes?" is a question, not a yes


def is_do_it(text: str) -> bool:
    from personal_assistant.agent.clear_yes import is_question

    return not is_question(text) and _norm(text).replace(" jarvis", "") == "yes do it"


def takes_do_it(pending: str) -> bool:
    """ "Yes, do it" to "Did you say: ...?" counts when those words add or move a task or a reminder, nothing else."""
    from personal_assistant.agent import router
    from personal_assistant.agent.policy import DO_IT_TOOLS

    m = router.route(pending)
    return isinstance(m, router.Match) and m.tool in DO_IT_TOOLS


def is_no(text: str) -> bool:
    return _norm(text) in _NO


def just_yes_phrase(text: str) -> str:
    return f"Say just yes or no. {readback_phrase(text)}"


def readback_phrase(text: str) -> str:
    return f"Did you say: {text.strip().rstrip('.?!')}?"
