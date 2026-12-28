"""Is a wake-less utterance in the follow-up window plausibly addressed to the assistant? The guard against a TV, a
podcast or people in the room continuing a session (false-session-continuation).

Rules-first and conservative: a follow-up must look like a reply or a request (a closing, a local command, yes/no, a
question or command opener, a continuation such as "and tomorrow?" / "what about Friday", second-person address), be
short, and carry none of the broadcast / third-person narration markers. Anything else needs the wake phrase again.
"""

from __future__ import annotations

import re

from personal_assistant.voice.conversation import commands, phrases

MAX_WORDS = 24

_YESNO = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|ok|okay|no|nope|nah|correct|right|exactly|haan|haa|ha|han|ji|ji haan|nahi|nahin|"
    r"na|bilkul|theek hai|thik hai|accha|acha|do it|go ahead|please do|not now|later|snooze(?: it)?|done)"
    r"(?:[ ,]+(?:please|thanks|thank you|jarvis|ji|do it|go ahead))*$"
)
_YES_NO_LEAD = re.compile(
    r"^(?:yes|yeah|yep|no|nope|nah|haan|ha|han|ji|nahi|nahin|ok|okay|sure|right|correct|actually|bilkul|accha|acha)"
    r"\b[ ,]+\S"
)  # "no, make it ten", "haan, kal subah", "nahi, Friday"
_REFERENCE = re.compile(
    r"^(?:the |that |this )?(?:first|second|third|fourth|last|next|other|same|earlier|later|top|bottom)"
    r"(?: one| task| reminder| item| option| block)?$|^(?:that|this) one$"
)
_OPENER = re.compile(
    r"^(?:(?:and|also|then|so|ok|okay|oh|um|uh|hmm|aur|phir|fir|toh|to|accha|acha|haan|ha)[ ,]+)*"
    r"(?:what|what's|whats|when|when's|where|which|who|how|why|is|are|can|could|would|will|should|do|does|did|"
    r"add|create|remind|log|mark|snooze|move|push|shift|reschedule|cancel|delete|remove|set|make|change|rename|"
    r"schedule|plan|put|block|book|start|stop|finish|complete|undo|tell|give|read|show|list|check|find|search|note|"
    r"remember|forget|approve|reject|confirm|send|call|text|email|open|play|keep|clear|drop|swap|split|"
    r"kya|kab|kahan|kaun|kaise|kitna|kitne|kitni|batao|bata|bolo|daalo|dalo|karo|kar do|hata do|hatao|yaad)\b"
)
_CONTINUATION = re.compile(
    r"^(?:and|also|plus|then|but|or|what about|how about|same for|same with|instead|actually|aur|phir|fir|lekin|"
    r"uske baad|iske baad|usko|isko|woh|wo|ye|yeh)\b"
)
_TIME_ELLIPSIS = re.compile(
    r"^(?:(?:and|or|aur|ya)[ ,]+)?(?:(?:for|on|at|by|till|until|to)[ ]+)?(?:today|tomorrow|tonight|this evening|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|next week|this week|the weekend|aaj|kal|parso|"
    r"\d{1,2}(?::\d{2})?(?: ?[ap]\.? ?m\.?)?|noon|morning|evening|afternoon)\b"
)
_SECOND_PERSON = re.compile(r"\b(?:you|your|jarvis|aap|tum|tumne|aapne)\b")
# broadcast / narration / other-people markers: any one of them sends the utterance back behind the wake phrase
_BROADCAST = re.compile(
    r"\b(?:in other news|breaking news|stay tuned|after the break|we'?ll be right back|brought to you by|"
    r"ladies and gentlemen|this just in|reporting (?:live|from)|according to (?:reports|sources|officials|police)|"
    r"officials said|police said|the (?:president|prime minister|minister|government|chief minister|ceo) (?:said|says|has)|"
    r"viewers|subscribe|like and subscribe|sponsored|commercial|weather forecast|box office|"
    r"he said|she said|they said|he told|she told|said that|episode|season|previously on|"
    r"welcome back|joining us|our guest|my guest|on the show)\b"
)
_THIRD_PERSON_START = re.compile(
    r"^(?:he|she|they|his|her|their|the (?:man|woman|team|company|police|market|minister))\b"
)


def addressed(text: str) -> tuple[bool, str]:
    """(accepted, reason). Reasons: closing, command, yes_no, opener, continuation, time_ellipsis, second_person;
    rejections: empty, too_long, broadcast, third_person, no_reply_shape."""
    t = phrases._norm(text)
    if not t:
        return False, "empty"
    words = t.replace(",", " ").split()
    if len(words) > MAX_WORDS:
        return False, "too_long"
    if _BROADCAST.search(t):
        return False, "broadcast"
    if phrases.is_closing(t):
        return True, "closing"
    if commands.parse(t) is not None:
        return True, "command"
    if _YESNO.match(t) or (_YES_NO_LEAD.match(t) and len(words) <= 10):
        return True, "yes_no"
    if _REFERENCE.match(t):
        return True, "reference"
    if _THIRD_PERSON_START.match(t):
        return False, "third_person"
    if _OPENER.match(t):
        return True, "opener"
    if _CONTINUATION.match(t):
        return True, "continuation"
    if _TIME_ELLIPSIS.match(t) and len(words) <= 6:
        return True, "time_ellipsis"
    if _SECOND_PERSON.search(t) and len(words) <= 12:
        return True, "second_person"
    return False, "no_reply_shape"
