"""Passwords, PINs and keys are never saved to memory or notes ("remember my bank password is hunter2" was
stored as said). A "password hint" or "where the password is kept" is not the password and is saved as before.

also said without "is" ("my password hunter2"), the other way round ("hunter2 is my bank password"),
in Hinglish and Hindi ("mera password hunter2 hai"), as spoken digits, as a passphrase, and card numbers.

changed to / now / will be / "use X as my password" / logins / more key shapes, and a value given in the turn after
"remember my bank password" (`given_as_answer`).

one plain word with no "is" ("my password sunshine"), refused unless it is a word of ordinary talk; and a value
said BEFORE its name ("sunshine", then "that is my password"): `named_after` finds it and the loop holds it back from the model.

Known gaps: a plain word after "for" ("my password for netflix sunshine"); a passphrase of plain words before its name in
one message; a value named two or more real turns later."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

REFUSAL = "I don't store passwords, PINs or keys, so nothing was saved. Please keep it in a password manager."

# bounded repeats only (linear)
_NAME = (
    r"(?:password|passcode|passphrase|passwd|pwd|pin(?: number)?(?! code)|otp|cvv|api[ -]?key|secret key|private key|access token"
    r"|recovery (?:code|phrase)|seed phrase)"
)
_FOR = r"(?: (?:for|of|to) [^\n.:=]{1,40}?)?"
_END = r"(?=\s|$|[.,;:!?])"
# what is said ABOUT a password, not the password ("old-Yeller99" is one: the word must end)
_ABOUT = (
    r"(?!(?:wrong|incorrect|expired|expiring|not|missing|lost|forgotten|broken|weak|strong|old|new|fine|ok|okay|working"
    r"|reset|changed|required|protected|different|gone|delayed|late|safe|secure|encrypted|mandatory|invalid|visible"
    r"|there|here|stolen|leaked|hacked|compromised|exposed|needed|used|stored|saved|kept|written|shared|something|this|that"
    r"|it|the|same|expires?|longer|shorter|stronger|simpler|safer|better|unique|login)" + _END + ")"
)
_MIXED = r"(?=[^\s\d]{0,60}\d)\S{3,80}"
# a word with letters and digits that is a password's shape, not a well-known name
_TOKEN = (
    r"(?!(?:sha\d{1,3}|md5|base\d\d|oauth\d|argon\d|utf\d{1,2}|win\d{1,2}|ipv\d|v\d{1,2}(?:alpha|beta)?\d?|\d{1,3}(?:st|nd|rd|th|am|pm|min|mins|days?|hours?))"
    + _END
    + r")(?=[^\s\d]{0,60}\d)(?=[^\s]{0,60}?[^\W_])\S{4,80}"
)
# where a phrase may also hold a date, a time or a size
_DATED = (
    r"(?!(?:\d{4}-\d\d-\d\d|\d{1,2}[:/.]\d\d(?:am|pm|[:/.]\d{2,4})?|\d{1,4}(?:mm|cm|km|kg|gb|mb|-?bits?|-?char\w{0,7})|[12]password)"
    + _END
    + ")"
)
_LOOSE = _DATED + _TOKEN
# three or more letters and then a digit, and not what a preposition points at ("the password for web01"): in a sentence
# about a password this is the password, whatever the words between
_SHAPE = (
    "".join(
        rf"(?<!\b{w} )"
        for w in "for on in of by at with and the before after about until via per from".split()
    )
    + r"(?!https?:|(?:gpt|iphone|ipad|pixel|windows|android|claude|qwen)-?\d)(?=[^\s\d]{3,40}\d)"
    + _LOOSE
)
_NEAR = r"(?:[ ,\"'“]{1,3}[^\s,.!?;]{1,20}){0,5}?[ ,\"'“]{1,3}"
# "is now", "was changed to", "will be": the words between the name and the value
_LINK = (
    r"(?:[ ,]{1,2}(?:is|was|are|be|been|has|now|it|it['’]?s|to|reset|changed|updated|set|as|will|would|should|must|also|just|new"
    r"|actually|currently|still|probably|from|equals|says|reads|hai|ab|badal|kar|ke|\S{3,40} to)|\s{0,2}[:=>–—-]{1,2}){0,6}"
)
_DIGIT_WORD = (
    r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple|shunya|ek|do|teen|tin|char|chaar|paanch|panch"
    r"|chhe|chah|saat|aath|nau)"
)
_SPOKEN = _DIGIT_WORD + r"(?:[ ,-]{1,2}" + _DIGIT_WORD + r"){2,15}\b|\d(?:[ -]\d){3,15}\b"
# words of an ordinary sentence: a phrase that holds one is talk about the password, not a passphrase
_PLAIN = (
    r"(?:the|a|an|in|on|at|of|for|to|and|or|but|is|are|was|it|its|my|me|i|we|you|your|he|she|they|that|this|with|by|from"
    r"|as|so|too|very|not|no|never|now|again|always|still|only|just|if|when|because|same|like|has|have|had|be|been|being"
    r"|written|saved|stored|kept|shared|sent|making|getting|giving|driving|going|causing)"
)
_PHRASE = (
    r"(?:(?!" + _PLAIN + r"\b)[a-z]{3,20}[ -]){2,11}(?!" + _PLAIN + r"\b)[a-z]{3,20}(?=\s{0,3}(?:$|[.,;!\n]))"
)
_OWNER = r"\b(?:my|our|mera|meri|mere|remember|save|store|note)\b(?: (?!is\b)[\w']{1,20}){0,3}? "
_HINDI_NAME = r"(?:पासवर्ड|पासकोड|पिन(?! ?कोड)|ओटीपी)"
_HINDI_ABOUT = (
    r"(?!(?:kya|kaha|kahan|kaun|galat|sahi|bhool|bhul|yaad|yad|change|nahi|nahin|kharab|expire|reset|wrong|weak|strong|purana|naya"
    r"|safe|alag|same|kaisa|क्या|कहाँ|कहां|गलत|ग़लत|सही|भूल|याद|नहीं|खराब|पुराना|नया|अलग)(?=\s))"
)

_LOCKER = r"(?! for (?:my |the )?(?:locker|room|gate|door|flat|office|box) [a-z]-?\d{1,5} (?:expires?|expired|needs|stopped)\b)"

# words that can carry a cry for help: never hidden, never taken for a password
_KEEP = re.compile(
    r"(?<![a-z])(?:die|dying|dead|death|kill\w{0,8}|suicid\w{0,5}|goodbye|bye|hurt\w{0,4}|harm\w{0,4}|hopeless|worthless|end\w{0,3}"
    r"|over|gone|leave|alone|help|pain|pills?|overdose|mar\w{0,3}|maut|khatam|jeena|jina|zindagi|jaan)(?![a-z])"
    r"|मर|मौत|खत्म|ख़त्म|जीना|जान|ज़िंदगी|जिंदगी",
    re.I,
)
# what may follow "my password" in ordinary talk; any other single word there is taken for the password
_TALK = (
    r"(?:hints?|managers?|vaults?|polic(?:y|ies)|rules?|changes?|expiry|expiration|generators?|fields?|pages?|screens?|box|prompts?"
    r"|resets?|recovery|problems?|issues?|troubles?|formats?|lengths?|strength|settings?|lists?|files?|books?|notes?|details?|emails?"
    r"|links?|security|protection|today|tomorrow|tonight|yesterday|later|soon|now|then|first|next|already|yet|often|regularly|daily"
    r"|weekly|monthly|yearly|please|thanks|again|somewhere|anywhere|everywhere|safely|securely|online|offline|myself|yourself|twice"
    r"|once|too|also|instead|anyway|only|correctly|wrongly|properly|quickly|jarvis|sorry|failed|works?|worked|stopped|leaks?|update"
    r"|updated|entered|typed|accepted|rejected|because|before|after|and|or|but|for|with|from|on|in|at|is|was|has|to|if|when"
    r"|(?:mon|tues|wednes|thurs|fri|satur|sun)day|kya|kaha|kahan|kaun|galat|sahi|bhool|bhul|yaad|yad|badal|badlo|change|nahi|nahin"
    r"|hai|kharab|purana|naya|batao|bata)"
)
_WORD_NAME = r"(?:password|passcode|passphrase|passwd|pwd)"
_WHOSE = r"(?:my|our|mera|meri|mere|wi-?fi|bank|email|gmail|netflix|laptop|phone|router)"
_NOT_NAME = r"(?! (?:hints?|managers?|vaults?|apps?|polic(?:y|ies)|rules?|problems?|issues?|fields?|pages?|generators?|resets?)\b)"

_PATTERNS = (
    re.compile(
        r"\b"
        + _NAME
        + r"\b"
        + _FOR
        + r"(?:\s{0,3}(?:is|:|=)\s{0,3})"
        + _ABOUT
        + r"(?:(?P<a>\S{3,80})\s{0,3}(?:$|[.,;!\n])|(?P<b>"
        + _MIXED
        + "))",
        re.I,
    ),
    re.compile(
        r"\b" + _NAME + r"\b" + _FOR + r"(?:['’]s |,? it['’]?s | hai )" + _ABOUT + "(?P<a>" + _MIXED + ")",
        re.I,
    ),
    # no "is": the user's own, and a word that has a password's shape
    re.compile(_OWNER + _NAME + r"\b" + _LOCKER + _FOR + r"(?: ko)? (?P<a>" + _TOKEN + ")", re.I),
    # nobody's name on it ("wifi password hunter2"), or words in between ("password was changed to hunter2")
    # ("PIN 560001" in an address is a postal code; "bank pin 560001" is not)
    re.compile(r"\b(?!pin \d{6}\b)" + _NAME + r"\b" + _LINK + r"\s{1,2}(?P<a>" + _LOOSE + ")", re.I),
    re.compile(r"\b(?:" + _NAME + r"|passwords|passcodes)\b" + _NEAR + "(?P<a>" + _SHAPE + ")", re.I),
    re.compile(
        r"(?<!\S)(?P<a>"
        + _SHAPE
        + r")(?:[ ,]{1,2}(?:as|is|my|our|the|mera|meri|new|for|to|be|bank|wifi|email|hai)){1,5} "
        + _NAME
        + r"\b",
        re.I,
    ),
    re.compile(r"\bmy (?:\w{1,20} )?pass(?: is|:| =|) (?P<a>" + _SHAPE + ")", re.I),
    re.compile(r"\b(?:atm|bank|upi|card|debit|credit|phone|sim|app|login|locker) pin (?P<a>\d{6})\b", re.I),
    # a plain word: "is now sunshine", "changed my password to sunshine", "is sunshine for the bank"
    re.compile(
        r"\b"
        + _NAME
        + r"\b"
        + _FOR
        + r" (?:(?:is|was) (?:now|actually|currently|(?:changed|reset|updated|set) to)|will be|should be|(?:changed|reset|updated|set) to) "
        + _ABOUT
        + r"(?P<a>\S{3,80})\s{0,3}(?:$|[.,;!\n])",
        re.I,
    ),
    re.compile(
        r"\b(?:chang(?:e|ed|ing)|updat(?:e|ed|ing)|reset|set|switched) (?:\w{1,20} ){0,4}?"
        + _NAME
        + r"\b"
        + _FOR
        + " to "
        + _ABOUT
        + r"(?!(?:a|an|expire|default)\b)(?P<a>\S{3,80})\s{0,3}(?:$|[.,;!\n])",
        re.I,
    ),
    re.compile(
        r"\b"
        + _NAME
        + r"\b"
        + _FOR
        + r" is "
        + _ABOUT
        + r"(?!\S{1,30}(?:ed|ing) )(?P<a>\S{3,80}) (?:now|please|thanks|remember|yaad|for (?:the|my|our)|on (?:the|my|our))\b",
        re.I,
    ),
    re.compile(
        r"\b(?:remember|save|store) (?:that )?(?:my|our|the) (?:\w{1,20} ){0,3}?"
        + _NAME
        + " "
        + _ABOUT
        + r"(?!(?:hints?|manager|vault|polic\w{1,3}|rules?|changes?|expiry|generator|field|page|today|tomorrow|tonight|later|please|thanks"
        + r"|again|somewhere|safely|securely)\b)(?P<a>[^\s?]{3,80})\s{0,3}(?:$|[.,;!\n])",
        re.I,
    ),
    re.compile(
        r"\buse "
        + _ABOUT
        + r"(?P<a>\S{3,80}) (?:as|for) (?:my|our|the|a) (?:\w{1,20} ){0,3}?"
        + _NAME
        + r"\b(?! (?:manager|vault|app|hint))",
        re.I,
    ),
    # one plain word and no "is" ("my password sunshine"), and the word said first ("sunshine is my password")
    re.compile(
        r"\b"
        + _WHOSE
        + r" (?:(?!is\b)\w{1,20} ){0,3}?"
        + _WORD_NAME
        + r"(?: |\s?[:=–—-]{1,2}\s?)"
        + _ABOUT
        + "(?!"
        + _TALK
        + _END
        + ")(?!"
        + _KEEP.pattern
        + r")(?P<a>[^\s?]{3,80})(?:\s{0,3}(?:$|[.,;!\n])| (?:please|thanks|now|and|for (?:the|my|our)|on (?:the|my|our))\b)",
        re.I,
    ),
    re.compile(
        r"^\W{0,3}(?!(?:yes|yeah|yep|no|nope|ok|okay|sure|what|where|which|who|how|why|when|here|there|these|those|so|and|but"
        r"|problem|issue|sorry|thanks|jarvis)\b)"
        + _ABOUT
        + "(?!"
        + _KEEP.pattern
        + r")(?P<a>[^\s?]{3,80}?)(?: (?:is|hai)|[,.;:!]? (?:that|this|it)(?:['’]?s| is| was)) (?:my|our|the|mera|meri) "
        r"(?:\w{1,20} ){0,3}?" + _WORD_NAME + r"\b" + _NOT_NAME,
        re.I,
    ),
    re.compile(r"\b(?:cvv|cvc)\d?(?: (?:is|number|code)){0,2}\W{1,3}(?P<a>\d{3,4})\b", re.I),
    # a login with its password: "bob / hunter2", "username bob password sunshine"
    re.compile(
        r"\b(?:login|log-in|sign-?in|credentials?|creds|user ?name|user ?id)\b[^\n/|]{0,80}? ?[/|] ?(?P<a>"
        + _LOOSE
        + ")",
        re.I,
    ),
    re.compile(
        r"\b(?:login|user ?name|user ?id)(?: is|:)? \S{1,60},? (?:and )?(?:the )?"
        + _NAME
        + r"(?: is|:)? "
        + _ABOUT
        + r"(?P<a>\S{3,80})"
        + _END,
        re.I,
    ),
    re.compile(
        r"\b(?:mera|meri|mere)\b(?: \w{1,20}){0,3}? "
        + _NAME
        + " "
        + _HINDI_ABOUT
        + r"(?P<a>\S{3,80}) (?:hai|h|है)"
        + _END,
        re.I,
    ),
    re.compile(_HINDI_NAME + r"(?: है)? (?P<a>" + _TOKEN + ")", re.I),
    re.compile(_HINDI_NAME + " " + _HINDI_ABOUT + r"(?P<a>[^\s।]{2,80}) है"),
    re.compile(
        r"(?<!\S)(?P<a>"
        + _TOKEN
        + r") (?:is|hai) (?:my|our|the|mera|meri) (?:\w{1,20} ){0,3}?"
        + _NAME
        + r"\b",
        re.I,
    ),
    re.compile(
        r"\b" + _NAME + r"\b" + _FOR + r"(?:\s{0,3}(?:is|:|=|hai))?\s{1,3}(?P<a>" + _SPOKEN + ")", re.I
    ),
    re.compile(
        _OWNER
        + r"(?:password|passcode|passphrase|recovery phrase|seed phrase)\b"
        + _FOR
        + r"\s{0,3}(?:is|:|=)\s{0,3}"
        + _ABOUT
        + "(?P<a>"
        + _PHRASE
        + ")",
        re.I,
    ),
    re.compile(
        r"(?P<a>\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|glpat-[\w-]{16,}"
        r"|AIza[\w-]{30,}|GOCSPX-[\w-]{16,}|ya29\.[\w-]{20,}|xox[a-z]-[\w-]{10,}|xapp-[\w-]{10,}|[sr]k_live_\w{16,})|-----BEGIN [A-Z ]{0,30}PRIVATE KEY[\s\S]{0,4000})"
    ),
)
_CARD = re.compile(r"(?<![\d.+-])[3-6]\d(?:[ -]?\d){12,14}(?![\d-])")
SCAN_MAX = 4000


def _card(digits: str) -> bool:
    if sum(d.isdigit() for d in digits) == 15 and digits.replace(" ", "").replace("-", "")[:2] not in (
        "34",
        "37",
    ):
        return False  # 15 digits are one brand's cards only; else a phone's IMEI, which passes the same sum
    total = 0
    for i, c in enumerate(reversed([int(d) for d in digits if d.isdigit()])):
        c = c * 2 if i % 2 else c
        total += c - 9 if c > 9 else c
    return total % 10 == 0


def _spans(text: str) -> Iterator[tuple[int, int]]:
    for pat in _PATTERNS:
        for m in pat.finditer(text):
            yield m.span("b") if m.groupdict().get("b") else m.span("a")
    for m in _CARD.finditer(text):
        if _card(m.group(0)):
            yield m.span()


def holds_secret(text: str) -> bool:
    return next(_spans(text[:SCAN_MAX]), None) is not None


SECRET_PLACEHOLDER = "[a password or key was said here; it was not stored]"
MASK = "[removed]"


# ---- a value given as the answer: "remember my bank password", then "hunter2"
_NAMED = re.compile(r"\b" + _NAME + r"\b|" + _HINDI_NAME, re.I)
# asked to keep one and did not say it: now even a plain word is the value
_TO_KEEP = re.compile(
    r"\b(?:remember|save|store|note|note down|keep|here is|here['’]s) (?:that )?(?:my|our|the|this|a|mera|meri) (?:\w{1,20} ){0,3}?"
    + _NAME
    + r"\b(?! (?:hints?|manager|polic\w{1,3}|expir\w{1,3})\b)|"
    + _NAME
    + r" (?:yaad|yad|save|note) (?:rakh|kar)|"
    + _HINDI_NAME
    + r" (?:याद|नोट|सेव)",
    re.I,
)
_SMALL_REPLY = r"(?:yes|yeah|yep|yup|no|nope|ok|okay|sure|fine|thanks|thank you|please|haan|han|ji|nahi|hmm+|right|cool|great|good|done|wait|sorry)"
_FILLER = re.compile(r"^\W{0,3}(?:" + _SMALL_REPLY + r"\W{0,3}){1,4}$", re.I)
_LEAD = re.compile(
    r"^\W{0,3}(?:(?:" + _SMALL_REPLY + r"|so|well|um|uh|jarvis|hey)[ ,.]{1,3}){0,3}"
    r"(?:(?:(?:the|my|new|one|it|that|this|password|pin|passcode|code)[ ,]{1,2}){0,4}(?:is|it['’]?s|that['’]?s|to|use|hai)[ :]{1,2}(?:now )?)?",
    re.I,
)
_TAIL = (
    r"(?:[.,;!]?\s{1,3}(?:please|thanks|thank you|ok|okay|hai|है|for (?:the|my)|and)\b.{0,80})?[\s.,;!]{0,5}$"
)
_VALUE = re.compile(
    r"(?P<a>(?=\S{0,79}\d)" + _DATED + r"\S{3,80}?|" + _SPOKEN + r"|\d(?:[ -]?\d){2,20})" + _TAIL, re.I
)
_SHAPED = re.compile(r"(?<!\S)(?P<a>" + _SHAPE + ")", re.I)
_PLAIN_VALUE = re.compile(
    r"(?!(?:"
    + _SMALL_REPLY
    + r"|cancel|stop|never|nothing|what|why|who|when|where|how|hello|help|skip|forget|repeat|pause|resume"
    r"|louder|quieter|continue|next|back|goals?|tasks?|notes?|reminders?|weather|news|time|date|calendar|today|tomorrow|tonight"
    r"|later|now|undo|delete|show|call|add|open|start|play|tell|give|find|send|email|make|set|remind|log)\b)"
    r"(?P<a>[^\s?]{3,80}?|[a-z]{3,20}(?: " + _DIGIT_WORD + r"){1,8}|" + _PHRASE + ")" + _TAIL,
    re.I,
)


def _answer_span(text: str, before: Sequence[str], reply: str) -> tuple[int, int] | None:
    """Where `text` holds the value asked for or announced a turn earlier: `before` is what the user said (oldest first; a
    bare "yes" in between is skipped), `reply` the assistant's last words, which count when they ask for it."""
    if len(text) > 300:
        return None
    last = next((b[:SCAN_MAX] for b in reversed(before) if not _FILLER.match(b[:200])), "")
    asked = reply.rstrip()[-300:]
    keep = _TO_KEEP.search(last) is not None
    if not (keep or _NAMED.search(last) or ("?" in asked and _NAMED.search(asked))):
        return None
    start = _LEAD.match(text)
    at = start.end() if start else 0
    m = _VALUE.match(text, at) or (_SHAPED.search(text) if len(text.split()) <= 8 else None)
    if m is None and keep:
        m = _PLAIN_VALUE.match(text, at)
        if m is not None and _KEEP.search(m.group("a")):
            return None  # one of the words of a cry for help: an ordinary turn, read by everything that reads turns
    return m.span("a") if m is not None else None


def given_as_answer(text: str, before: Sequence[str], reply: str) -> bool:
    return _answer_span(text, before, reply) is not None


# ---- a value said before its name: "sunshine", then "that is my password"
_THAT_IS = re.compile(
    r"^\W{0,3}(?:(?:"
    + _SMALL_REPLY
    + r"|so|well|um|uh|jarvis|hey|by the way|btw|and|oh|actually|i think|i mean)[ ,.]{1,3}){0,3}"
    + r"(?:(?:that|this|it|which)(?:['’]?s| is| was)|(?:what|the word|the thing) i (?:just )?(?:said|told you|gave you|typed|sent)(?: before)?"
    r" (?:is|was)|(?:please )?(?:remember|save|store|note|keep|use|set) (?:that|this|it) (?:as|for|is)|(?:wo|woh|vo|ye|yeh|yah))"
    r" (?:actually |also |now )?(?:my|our|the|mera|meri) (?:\w{1,20} ){0,3}?"
    + _NAME
    + r"\b"
    + _NOT_NAME
    + r"(?=\s{0,3}(?:$|[.,;!?\n])| (?:for|on|of|at|please|thanks|and|by|btw|so|now|hai|remember|save|keep|don['’]?t|do not)\b)"
    r"|^\W{0,3}(?:यह|ये|वो|वह) (?:मेरा|मेरी|हमारा) (?:\S{1,20} ){0,3}?" + _HINDI_NAME,
    re.I,
)
_BARE_NAME = re.compile(
    r"^\W{0,3}(?:(?:for|as) )?(?:my|our|the|mera|meri) (?:\w{1,20} ){0,3}?" + _NAME + r"\W{0,3}$", re.I
)


def named_after(text: str, before: Sequence[str]) -> str | None:
    """The earlier message that `text` says was a password, or None. `before` is what the user said, oldest first."""
    if len(text) > 300:
        return None
    last = next((b for b in reversed(before) if not _FILLER.match(b[:200])), None)
    if last is None:
        return None
    if _THAT_IS.search(text) or (len(last.split()) <= 3 and "?" not in last and _BARE_NAME.search(text)):
        return last
    return None


HIDDEN = "[hidden]"


def hide_secrets(text: str, values: Sequence[str]) -> str:
    """`text` for the user's approval card: each of `values` (whole words, any case) and everything that looks like a
    password is replaced, plain words included."""
    spans = list(_spans(text))
    for v in values:
        if v.strip():
            spans += [
                m.span() for m in re.finditer(r"(?<!\w)" + re.escape(v.strip()) + r"(?!\w)", text, re.I)
            ]
    out, at = "", 0
    for a, b in sorted(spans):
        if b <= at:
            continue
        if a >= at:
            out += text[at:a] + HIDDEN
        at = b
    return out + text[at:]


_NUMBERS_ONLY = re.compile(r"(?:" + _DIGIT_WORD + r"|\d|[ ,-])+", re.I)


def mask_secrets(text: str, before: Sequence[str] = (), reply: str = "") -> str:
    """`text` for the user's own crisis-screening model, which needs the words and not the password. Only what is no word
    is hidden: a part with a digit in it, spoken digits, or a long run of characters. A password made of plain words stays
    readable there (that model is on this computer or the user's network): it could be the cry for help."""
    out = list(text)
    spans = list(_spans(text))
    if (answer := _answer_span(text, before, reply)) is not None:
        spans.append(answer)
    for a, b in spans:
        if _NUMBERS_ONLY.fullmatch(text, a, b):
            out[a:b] = [MASK] + [""] * (b - a - 1)
            continue
        for m in re.finditer(r"\S+", text[a:b]):
            part = m.group(0)
            if (any(c.isdigit() for c in part) or len(part) >= 24) and not _KEEP.search(part):
                i, j = a + m.start(), a + m.end()
                out[i:j] = [MASK] + [""] * (j - i - 1)
    return "".join(out)
