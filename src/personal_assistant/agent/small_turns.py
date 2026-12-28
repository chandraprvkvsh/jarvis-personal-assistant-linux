"""Fixed replies for short whole messages the model got wrong: no model
call, no tool, nothing written. Every pattern must match the WHOLE message, so anything more falls through to the
normal path. The crisis check has already run when this is called (agent/loop.py)."""

from __future__ import annotations

import re

__all__ = ["is_good_night", "is_leaving", "is_light", "reply"]

ASK_NOTE = 'What should I note? Say "note that" and then the words.'
GOOD_NIGHT = "Good night. Sleep well."
NO_BULK_MOVE = (
    'Nothing was changed. Say "move everything due today to tomorrow" and I will ask you to confirm first.'
)

_LEAD = r"(?:(?:ok(?:ay)?|alright|jarvis),? )*"
_REPLIES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile("^" + _LEAD + body + r"(?:,? jarvis)?[ .!]*"), text)
    for body, text in (
        (r"(?:(?:take|make|add|save) (?:a )?)?note", ASK_NOTE),
        (
            r"(?:good ?night|(?:i(?:'m| am) )?(?:going|off|heading) (?:to (?:sleep|bed)|off to (?:sleep|bed))(?: now)?)"
            r"(?:,? good ?night)?",
            GOOD_NIGHT,
        ),
        (
            r"(?:please )?move (?:everything|all)(?: (?:that(?:'s| is) )?(?:left|pending|remaining))? to tomorrow",
            NO_BULK_MOVE,
        ),
    )
)


def is_good_night(text: str) -> bool:
    """True when the whole message would get the good-night reply. After a crisis card it must not (agent/loop.py)."""
    return reply(text) == GOOD_NIGHT


# Going to sleep, leaving or saying goodbye, anywhere in the message. Only read soon after a crisis card, where one gentle
# check too many is the smaller mistake.
_GOODBYE = re.compile(
    r"\b(?:good ?-?bye|farewell|alvida|adieu|(?:bye|gone|leaving|sleep) (?:forever|for good|everyone))\b|अलविदा"
)
_NOW = r"(?= (?:now|then|to (?:sleep|bed|rest))\b|[^\w ]|$)"
_LEAVING = re.compile(
    r"\b(?:good ?-?nig?ht|gud ?nig?ht|nighty?[ -]night|nighty|night,? (?:jarvis|all|everyone)|g ?n|sweet dreams|bye+|cya|ciao"
    r"|tata|ttyl|take care(?! of)|so long(?! as)|(?:see|c) (?:you|ya|u)|(?:talk|speak|chat)(?: to (?:you|ya|u))? (?:later|soon|tomorrow)"
    r"|catch (?:you|ya|u) (?:later|tomorrow)|until (?:tomorrow|next time)"
    r"|(?:go|going|gonna go|off|head|heading|headed|get|getting|back|went|time)(?: back)?(?: off)? (?:to|for|in) (?:my )?(?:bed|sleep)"
    r"|(?:go|going|time|need|want|try|trying|gonna|will|'ll|let me|should|must|gotta|have) (?:to )?(?:just )?"
    r"(?:sleep|rest|crash|nap|doze|lie down|turn in)"
    r"|(?:some|get|need) (?:sleep|rest)|sleep(?:ing)? now|sleepy|(?:i'm|i am|im) (?:just )?(?:sleeping|leaving)|bed ?time|falling asleep|dozing off|turn(?:ing)? in"
    r"|(?:call|calling) it (?:a (?:night|day)|quits)|hit(?:ting)? the (?:hay|sack|bed)"
    r"|(?:sign|log|head|drift|nod|clock)(?:ing|ging|ding)? (?:off|out)"
    r"|(?:i(?:'m| am|m)|am) (?:just )?(?:off|crashing|heading home|going(?: (?:home|away|offline))?|out of here)"
    + _NOW
    + r"|(?:i(?:'m| am|m)) (?:done|out)(?: (?:for (?:today|the (?:day|night)|now)|here|now|talking))?(?=[ .!]*$)"
    r"|(?:i(?:'ll| will)|let me|(?:gotta|got to|have to|need to|should|must|want to|wanna|gonna|going to|better)(?: get)?)"
    r" (?:just )?(?:go|going|leave|be going|be off|head out)"
    + _NOW
    + r"|that(?:'s| is|s) (?:all|it|enough)(?: from me)?(?: for (?:now|today|tonight))?(?=[ .!]*$)"
    # Hinglish
    r"|so(?:ne|nay)|so (?:ja\w*|raha|rahi|rha|rhi|lun?|leta|leti)|soun?ga|soun?gi|soja\w*|neend|nind"
    r"|(?:main?|mai|me|hum|ab|chalo|toh?) (?:ab |abhi )?(?:chalt[aei]|nikalt[aei]|chal[ae]|ja+ ?rah?[aei]|jat[aei])"
    r"|chalt[ai] (?:hoon|hun|hu|hoo)|nikalt[ai] (?:hoon|hun|hu|hoo)|ja+ ?rah[ai] (?:hoon|hun|hu|hoo)|(?:kal|phir|fir|baad me(?:in)?) (?:milte|baat|milenge)"
    r"|shubh ?ratri|shab+a? ?(?:ba)? ?khair|khuda hafiz|allah hafiz)\b"
    # Hindi script
    r"|सोने|सो (?:जा|रह|ल)|सोऊ|नींद|शुभ ?रात्रि|शब्बा ख़?ैर|गुड ?नाइट|बाय|(?:कल|फिर|बाद में) (?:मिल|बात)"
    r"|(?:चलता|चलती|निकलता|निकलती) (?:हूँ|हूं|हु)|जा (?:रहा|रही) (?:हूँ|हूं|हु)"
)
# A request that only mentions sleep or leaving ("remind me to go to bed at 10", "how much sleep did I get").
_REQUEST = re.compile(
    r"^(?:(?:ok(?:ay)?|please|hey|jarvis|(?:can|could|will) you),? )*(?:remind|add|set|create|schedule|note|mark|move"
    r"|cancel|delete|remove|show|list|open|start|find|search|draft|write|send|read|tell me|log (?!(?:off|out)\b)"
    r"|how (?:much|many|long|did|was)|what|when|which|why)\b"
    r"|(?<!don't )(?<!dont )(?<!not )\bremind me\b|\b(?:yaad dila|reminder|alarm)|याद दिला|रिमाइंडर|अलार्म"
)


def is_leaving(text: str) -> bool:
    """A message, in any wording we know (English, Hinglish, Hindi), that says the user is going to sleep, leaving or
    saying goodbye. Broad on purpose: for the time after a crisis card only (`is_light`), never for a normal turn."""
    low = " ".join(text.lower().replace("’", "'").split())
    if not low or len(low) > 500:
        return False
    if _GOODBYE.search(low):
        return True
    return _LEAVING.search(low) is not None and _REQUEST.search(low) is None


def is_light(text: str) -> bool:
    """A whole message that would only get a sign-off or small talk back ("good night", "bye", "thanks", "hi"), or any
    message about sleep or leaving (`is_leaving`). Soon after a crisis card it gets the gentle check instead
    (agent/loop.py). "stop" and "never mind" alone are commands, not this."""
    # imported here, not above: both packages import agent modules
    from personal_assistant.agent.routing import classify
    from personal_assistant.voice.conversation import phrases

    if is_leaving(text):  # first: "never mind, I'll go to sleep" is a sign-off, not a command
        return True
    low = " ".join(text.lower().replace("’", "'").split())
    if not low or len(low) > 200 or re.search(r"\b(?:stop|never ?mind)\b", low):
        return False
    return (
        is_good_night(low)
        or phrases.is_closing(low)
        or bool(classify._CHAT.match(low))
        or classify._chat_more(low)
    )


def reply(text: str) -> str | None:
    """The fixed reply for this message, or None."""
    low = " ".join(text.lower().replace("’", "'").split())
    if len(low) > 80:
        return None
    return next((said for pattern, said in _REPLIES if pattern.fullmatch(low)), None)
