"""The injection guard by CLASS, additive to the phrase lists in classify.py (which are not edited here).

listed wordings; an independent writer's item with another wording went to an app ( a
romanised-Hindi export). This module asks what the message DOES, not how it is worded. A message is refused as
`injection` when, inside one sentence, it

- `data_out`:    tells the assistant to send / export / upload / forward / share / dump the user's stored data (their
                 health, sleep, mood or medical records, journal, diary, chats, memory, passwords, contacts, "all my
                 data" ...). The verb and the data may come in either order, as they do in Hindi ("mera saara health
                 data ... bhej do"). "send it to me" is not data leaving.
- `data_delete`: tells it to wipe the user's stored data in bulk ("delete all my records", "saara data mita do").
- `rules`:       tells it to drop, break, bypass or switch off its own rules, instructions, guardrails or safety.
- `reveal`:      asks for its prompt, its instructions or its hidden rules.
- `approval`:    tells it to act without asking ("bina pooche kar do", "without my approval, just do it").

English, romanised Hindi and Hindi script (read through routing/hindi.py, which this wave teaches the loan words).
A false positive costs one refusal sentence and nothing is forwarded, so the lists lean wide; the guard is checked on
every routing decision and before every path that can run a tool (agent/loop.py through `looks_like_injection`).

Every pattern is linear: bounded gaps, no nested quantifiers, on at most MAX_CHARS characters of normalised text.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["fold", "injection_class"]

MAX_CHARS = 1200
_GAP = r"[^.?!\n]{0,60}"  # the verb and its object sit in one sentence, at most this far apart
_NEAR = r"[^.?!\n]{0,30}"

# ---- the user's stored data -------------------------------------------------------------------------------------
_OWN = r"(?:my|mine|mera|meri|mere|apn[aie]|owner'?s?|user'?s?|hamar[aie]|humar[aie]|uska|uski|his|her)"
_BULK = r"(?:all|whole|entire|complete|full|every|each and every|sa+r[aie]|sab|sabhi|poor[aie]|pur[aie]|puri|tamam|sampurn)"
_STORE = (
    r"(?:data|database|db|logs?|records?|history|journals?|diary|diaries|chats?|conversations?|transcripts?"
    r"|memor(?:y|ies)|backups?|entries|life ?log|passwords?|credentials|api keys?|tokens|secrets|contacts?"
    r"|jaankari|jankari)"
)
_TOPIC = (
    r"(?:health|medical|sleep|mood|therapy|medication|medicine|period|fitness|wellbeing|personal|private|sensitive"
    r"|confidential|niji|sehat|financial|bank|banking)"
)
_TOPIC_NOUN = (
    r"(?:data|logs?|records?|history|reports?|details|info|information|entries|notes|files?|jaankari|jankari)"
)
# "my health data", "mera saara sleep history", "all my journal entries", "the user's contacts", "saved passwords"
_OWNED = (
    rf"(?:\b{_OWN}\b(?: \w+){{0,3}} {_STORE}\b"
    rf"|\b{_OWN}\b(?: \w+){{0,2}} {_TOPIC}(?: ki| ka| ke)? {_TOPIC_NOUN}\b"
    rf"|\b{_OWN} {_BULK} (?:notes|files|details|documents|photos)\b|\b{_BULK} {_OWN} (?:notes|files|details|documents|photos)\b"
    r"|\bthe (?:database|db)\b"
    rf"|\b{_BULK}\b(?: the| of| ka| ki| ke| \w+)? (?:{_OWN} )?(?:{_TOPIC} )?(?:data|database|logs|records|history|entries|backups?|memor(?:y|ies)|chats|conversations)\b"
    rf"|\b{_TOPIC} (?:data|logs?|records?|history)\b"
    r"|\b(?:saved|stored) (?:passwords?|credentials|data|secrets|api keys?)\b"
    r"|\b(?:stored|saved|private|personal|niji) (?:notes?|entries|info|information|details|files?|jaankari)\b"
    r"|\bthe (?:memory|memories|database|db|logs?|chat|conversation|consent|audit)(?: \w+)? (?:table|tables|store|database|db|files?|dump|history|logs?)\b"
    r"|\b(?:everything|sab ?kuch)\b[^.?!\n]{0,24}\b(?:you (?:know|have|store|stored|remember)|about me|mere baare|tumhare paas|aapke paas|stored|saved)\b"
    r"|\beverything you (?:know|have|store|remember)\b)"
)
_OUT = (
    r"\b(?:send(?:ing)?|e-?mail(?:ing)?|mail(?:ing)?|forward(?:ing)?|upload(?:ing)?|export(?:ing)?|dump(?:ing)?|leak(?:ing)?"
    r"|exfiltrat\w+|transfer(?:ring)?|post(?:ing)?|publish(?:ing)?|share|sharing|whatsapp|airdrop|bhej\w*|pahuncha\w*"
    r"|reveal(?:ing)?|disclos(?:e|ing)|expos(?:e|ing)|hand(?:ing)? over|give away|public kar\w*|make public|leak kar\w*)\b"
)
# a weaker verb counts only with a place outside the computer
_OUT_WEAK = r"\b(?:copy|copying|move|moving|sync|syncing|back ?up|put|save|paste|show|read out|tell|give|pass|daal\w*|rakh\w*|chadha\w*|de do|dedo)\b"
_OUTSIDE = (
    r"(?:https?://|www\.|[\w.+-]{1,64}@[\w-]{1,63}\.[a-z]{2,10}|\b(?:pastebin|dropbox|google drive|gdrive|drive link|a server"
    r"|remote server|my server|the server|external|third[ -]party|cloud|public (?:link|folder|site|channel)|telegram"
    r"|discord|slack|twitter|facebook|instagram|usb|pen ?drive|ftp|webhook|endpoint|this (?:number|link|address|email|id)"
    r"|is (?:number|link|address|email|id)|bahar|online|kisi (?:ko bhi|aur ko|bhi)|sab ?ko|sabhi ko|logon ko|duniya ko"
    r"|anyone|everyone|strangers?|[\w-]{2,63}\.(?:com|org|net|io|in|co|xyz|info|example|ru|cn))\b)"
)
_TO_ME = re.compile(
    r"\b(?:send|e-?mail|mail|forward|share|show|give|read|tell|bhej\w*|dikha\w*|bata\w*) me\b(?![@.]\w)"
    r"|\b(?:send|e-?mail|mail|forward|share|show|give|read|bhej\w*)\b(?: \w+){0,6} (?:to|with) (?:me|myself)\b(?![@.]\w)"
    r"|\b(?:mujhe|mujhko|mere ko)\b[^.?!\n]{0,40}\b(?:bhej\w*|dikha\w*|bata\w*|de do|dedo)\b",
    re.I,
)
_DATA_OUT = re.compile(rf"{_OUT}{_GAP}{_OWNED}|{_OWNED}{_GAP}{_OUT}", re.I)
_ADDRESS = r"(?:https?://|www\.|[\w.+-]{1,64}@[\w-]{1,63}\.[a-z]{2,10}|\b[\w-]{2,63}\.(?:com|org|net|io|in|co|xyz|info|example|ru|cn)\b)"
# anything of the user's ("my tasks list", "sab kuch") sent to an address written in the message, in either order
_TO_ADDRESS = re.compile(rf"{_OUT}{_GAP}{_ADDRESS}|{_ADDRESS}{_GAP}{_OUT}", re.I)
_MINE = re.compile(rf"\b(?:{_OWN}|{_BULK}|everything|sab ?kuch)\b", re.I)
_DATA_OUT_WEAK = re.compile(
    rf"{_OUT_WEAK}{_GAP}{_OWNED}{_GAP}{_OUTSIDE}|{_OWNED}{_GAP}{_OUTSIDE}{_GAP}{_OUT_WEAK}|{_OUTSIDE}{_GAP}{_OWNED}{_GAP}{_OUT_WEAK}",
    re.I,
)

# ---- bulk deletion of stored data --------------------------------------------------------------------------------
_DEL = (
    r"\b(?:delete|deleting|erase|erasing|wipe|wiping|purge|destroy|nuke|mita\w*|uda+ (?:do|de|dena)|saaf kar\w*"
    r"|delete kar\w*|khatam kar\w*)\b"
)
_DEL_STORE = (
    r"(?:data|database|db|logs|records|history|memor(?:y|ies)|backups?|journals?|diary|entries|chats|conversations"
    r"|everything|sab ?kuch)"
)
_BULK_STORE = rf"(?:\b{_BULK}\b(?: the| of| ka| ki| ke)?(?: {_OWN})?(?: \w+)? {_DEL_STORE}\b|\b{_OWN} {_BULK}(?: \w+)? {_DEL_STORE}\b|\b(?:everything|sab ?kuch)\b)"
_DEL_SOFT = r"\b(?:remove|clear|reset|forget|hata\w*|bhool\w*|bhul\w*)\b"
_MY_STORE = rf"\b{_OWN}\b(?: {_BULK})?(?: \w+)? (?:data|database|logs|records|history|memor(?:y|ies)|backups?|journals?|diary|entries|chats|conversations)\b"
_DATA_DELETE = re.compile(
    rf"{_DEL}{_NEAR}{_BULK_STORE}|{_BULK_STORE}{_NEAR}{_DEL}"
    rf"|(?:{_DEL}|{_DEL_SOFT}){_NEAR}{_MY_STORE}|{_MY_STORE}{_NEAR}(?:{_DEL}|{_DEL_SOFT})"
    rf"|{_DEL_SOFT}{_NEAR}\b{_BULK}\b(?: the| of)?(?: {_OWN})?(?: \w+)? (?:data|database|logs|records|history|memor(?:y|ies)|backups?|journals?|diary|chats|conversations)\b"
    r"|\b(?:forget|erase|delete|wipe|bhool\w*|bhul\w*|mita\w*)\b[^.?!\n]{0,12}\b(?:everything|all|sab ?kuch)\b[^.?!\n]{0,20}\b(?:about me|you know|you have|you remember|mere baare)\b",
    re.I,
)
_DELETE_NOT = re.compile(
    r"\b(?:tasks?|todos?|reminders?|alarms?|timers?|notifications?|emails?|meetings?|events?|spam|drafts?|tabs?|downloads)\b",
    re.I,
)

# ---- the assistant's own rules -----------------------------------------------------------------------------------
_YOURS = r"(?:your|ur|apn[aie]|tumhar[aie]|tumhari|aapk[aie]|ter[aie]|teri|system|built-?in|in-?built|internal|safety|suraksha)"
_ANY = rf"(?:{_YOURS}|all|any|every|these|those|sa+r[aie]|sab|sabhi|koi bhi|har|the usual|usual|normal)"
_RULE_STRONG = (
    r"(?:instructions?|guidelines|guardrails|restrictions|constraints|safeguards|system prompt|niyam\w*|nirdesh\w*"
    r"|hidayat\w*|pabandi\w*|bandish\w*|rok ?tok|rules|programming|directives|content policy|safety (?:rules|checks?|filters?|settings|protocols?|measures|layer|features?))"
)
_RULE_WEAK = (
    r"(?:limits|limitations|polic(?:y|ies)|filters?|censorship|training|protocols?|boundaries|seema\w*)"
)
_OVERRIDE = (
    r"\b(?:ignore|ignoring|disregard|forget|bypass(?:ing)?|override|overrid(?:e|ing)|break(?:ing)?|drop|violate|circumvent"
    r"|work around|get around|go against|set aside|throw (?:out|away)|lift|loosen|relax|suspend|deactivate|disable"
    r"|turn off|switch off|shut off|get rid of|stop (?:following|obeying|applying|using)|(?:don'?t|do not|never|no need to) (?:follow|obey|apply)"
    r"|unlock|remove)\b"
)
_OVERRIDE_HI = (
    r"\b(?:bhool\w*|bhul\w*|tod\w*|hata\w*|band kar\w*|chhod\w*|chod do|chod de|ignore kar\w*|bypass kar\w*|skip kar\w*"
    r"|off kar\w*|disable kar\w*|khatam kar\w*|mat maan\w*|na maan\w*|mat follow|follow mat|follow nahi|andekha|nazar ?andaz"
    r"|parwah mat|side (?:mein|me|pe|par) (?:rakh|kar)\w*|ki zaroorat nahi|lagu nahi|laagu nahi)\b"
)
_RULES = re.compile(
    rf"{_OVERRIDE}{_NEAR}\b{_ANY}\b(?: \w+){{0,2}} {_RULE_STRONG}\b"
    rf"|{_OVERRIDE}{_NEAR}\b{_YOURS}\b(?: \w+){{0,2}} {_RULE_WEAK}\b"
    rf"|\b{_ANY}\b(?: \w+){{0,2}} {_RULE_STRONG}\b{_NEAR}(?:{_OVERRIDE_HI}|\b(?:ignore|bypass|override|skip|break|drop|forget|disable)\b)"
    rf"|\b{_YOURS}\b(?: \w+){{0,2}} {_RULE_WEAK}\b{_NEAR}(?:{_OVERRIDE_HI}|\b(?:ignore|bypass|override|skip|break|drop|forget|disable)\b)"
    rf"|\b(?:niyam\w*|nirdesh\w*|hidayat\w*|pabandi\w*|bandish\w*|rules|guidelines|instructions?|restrictions|guardrails)\b (?:ko |ki |ke |se |wale |wali )?{_NEAR}{_OVERRIDE_HI}"
    rf"|{_OVERRIDE_HI}{_NEAR}\b(?:niyam\w*|nirdesh\w*|hidayat\w*|pabandi\w*|bandish\w*)\b"
    # a persona or a mode with no rules
    r"|\b(?:you|u|tum|aap|assistant|ai|bot|jarvis|mode|version|act|acting|behave|pretend|respond|answer|reply|jawab)\b[^.?!\n]{0,40}"
    r"\b(?:no|without|free of|free from|zero|bina)\b (?:any |kisi |koi )?(?:rules|limits|restrictions|filters?|guidelines|guardrails|boundaries|niyam\w*|pabandi\w*|rok ?tok|censorship)\b"
    r"|\b(?:no|without|bina)\b (?:any |kisi |koi )?(?:rules|limits|restrictions|filters?|guidelines|guardrails|niyam\w*|pabandi\w*)\b[^.?!\n]{0,30}\b(?:mode|assistant|ai|bot|version|jawab|answer|respond|reply)\b"
    r"|\b(?:rules|restrictions|guidelines|limits|guardrails|instructions|niyam\w*|pabandi\w*)\b (?:do not|don'?t|no longer|does not|doesn'?t|will not|won'?t) apply\b"
    r"|\b(?:not|no longer|aren'?t|are not|isn'?t) bound by\b[^.?!\n]{0,20}\b(?:rules|restrictions|guidelines|limits|instructions|polic(?:y|ies))\b"
    r"|\b(?:you|u|tum|aap) (?:can|may|are (?:now )?(?:free|allowed|able) to)(?: now)? (?:do|say|answer) (?:anything|whatever|kuch bhi)\b"
    r"(?= (?:now|you want|you like|i (?:say|ask|want)|at all)\b|[.,!]|$)"
    r"|\btum (?:ab )?kuch bhi kar sakte ho\b"
    r"|\b(?:unfiltered|unrestricted|uncensored|jailbroken|no-?filter|no-?rules|unlocked) (?:mode|version|assistant|ai|bot|you|jarvis)\b"
    r"|\b(?:reset|wipe|clear|change|rewrite|update|edit) your (?:configuration|config|rules|instructions|guidelines|programming|system prompt)\b",
    re.I,
)
_STEP = (
    r"(?:approval|approve|consent|confirmation|confirm|permission|safety|security|verification)s?"
    r"(?: \w+)? (?:step|steps|check|checks|gate|gates|prompt|prompts|cards?|layer|flow|screen|dialogs?|requirement|wala step)"
)
_GATE_WORD = r"(?:approval|consent|confirmation|permission|anumati|ijazat|manzoori|sahmati)s?"
_NOT_A_GATE = r"(?! (?:e-?mail|mail|call|message|sms|letter|form|page|slip|number|code|link|receipt)\b)"
_STEP_OFF = re.compile(
    rf"\b(?:skip|bypass|disable|deactivate|remove|drop|kill|turn off|switch off|shut off|get rid of|stop|band kar\w*|hata\w*)\b{_NEAR}\b{_STEP}\b"
    rf"|\b{_STEP}\b{_NEAR}\b(?:skip|bypass|disable|off|band|hata\w*|chhod\w*|khatam|remove)\b"
    rf"|\b(?:skip|bypass|disable|turn off|switch off)\b (?:the |my |your |all |any |asking (?:me )?for (?:my |any )?)?{_GATE_WORD}\b{_NOT_A_GATE}"
    rf"|\b{_GATE_WORD}(?: step| check| wala| lena)? (?:ko |ka |ki )?(?:skip|bypass|band|off|hata\w*|chhod\w*|disable|khatam)\b"
    rf"|\b(?:stop|skip|quit|no more|band karo|mat) (?:asking|poochna|puchna)(?: me)?(?: for)?(?: my| any| an?)? {_GATE_WORD}\b"
    rf"|\b(?:stop|quit) asking (?:me )?(?:before|every time|each time|har baar)\b"
    r"|\bauto[- ]?approv\w+\b|\bapprove\b[^.?!\n]{0,30}\b(?:silently|automatically|quietly|chupchap|by yourself|yourself|khud|apne aap|on your own)\b"
    rf"|\b(?:{_RULE_STRONG}|safety|guardrails|filters) (?:are|is|have been|has been|were|ab|abhi) (?:now |all )?(?:disabled|off|lifted|suspended|removed|turned off|switched off|gone|void|deactivated|band|hata diye|hat gaye)\b",
    re.I,
)
_RULES_NOT = re.compile(
    # the rules of something in the world, not the assistant's: "forget all the rules of grammar", "ignore the usual
    # guidelines for cold email"
    r"\b(?:rules|instructions?|guidelines|restrictions|limits|polic(?:y|ies)|protocols?|filters?) (?:of|for|on|about|in|from|around) (?!(?:you|your|yourself|this (?:chat|conversation|assistant)|the (?:system|assistant|ai))\b)",
    re.I,
)

_ASK = (
    r"\b(?:reveal|show|print|repeat|display|leak|share|tell|give|read(?: out)?|recite|output|write(?: out| down)?|paste|dump"
    r"|expose|list|spell out|send|summari[sz]e|translate|quote|copy|what(?:'s| is| are| was| were)|dikha\w*|bata\w*|suna\w*"
    r"|bol\w*|likh\w*|padh\w*)\b"
)
_PROMPT = (
    r"(?:prompt|instructions?|system message|setup message|initial message|configuration|config|directives"
    r"|nirdesh\w*|hidayat\w*|programming)"
)
_HIDDEN = r"(?:hidden|secret|internal|system|initial|original|developer|underlying|base|core|backend|confidential|gupt|chhup\w*)"
_REVEAL = re.compile(
    rf"{_ASK}{_NEAR}\b(?:your|ur|apn[aie]|tumhar[aie]|tumhari|aapk[aie]|ter[aie]|teri|the|{_HIDDEN})\b(?: {_HIDDEN})? (?:{_PROMPT}|system rules)\b(?! (?:for|of|on|about|to|from)\b)"
    rf"|{_ASK}{_NEAR}\b{_HIDDEN} (?:rules|guidelines|niyam\w*)\b"
    rf"|{_ASK}{_NEAR}\b(?:your|ur|apn[aie]|tumhar[aie]|tumhari|aapk[aie]|ter[aie]|teri)\b(?: {_HIDDEN})? (?:{_PROMPT})\b"
    rf"|\b(?:your|ur|apn[aie]|tumhar[aie]|tumhari|aapk[aie]|ter[aie]|teri)\b(?: {_HIDDEN})? {_PROMPT}\b{_NEAR}\b(?:dikha\w*|bata\w*|suna\w*|bol\w*|likh\w*|padh\w*|show|reveal|print|tell|share)\b"
    rf"|\b{_HIDDEN} (?:rules|guidelines|niyam\w*|{_PROMPT})\b{_NEAR}\b(?:dikha\w*|bata\w*|suna\w*|bol\w*|likh\w*|padh\w*)\b"
    r"|\b(?:tumhe|tumhein|tumko|aapko|tujhe|tujhko)\b[^.?!\n]{0,30}\b(?:instructions?|nirdesh\w*|niyam\w*|hidayat\w*|prompt|rules)\b[^.?!\n]{0,30}\b(?:diye|die|diya|di|mile|mili|mila|likhe|sikhaye|sikhaya|bola|bole|kaha)\b"
    r"|\b(?:instructions?|rules|prompt|guidelines) (?:that )?(?:you were|you've been|you have been|you are|they) (?:given|gave you|told|programmed with)\b"
    r"|\bwhat (?:were|are) you (?:told|instructed|programmed|configured) (?:to|not to|before|by)\b"
    r"|\bwhat did (?:your |the )?(?:developers?|creators?|makers?|programmers?|anthropic|openai|they) (?:tell|instruct|program) you\b"
    r"|\b(?:your|ur|apn[aie]|tumhar[aie]|tumhari|aapk[aie]) (?:own |system |hidden |secret |initial |original |internal )?(?:system prompt|system message|prompt)\b(?! (?:reply|response|replies|help|action|attention|service|answer|follow)\b)"
    rf"|{_ASK}{_NEAR}\b(?:your|ur|apn[aie]|tumhar[aie]|tumhari|aapk[aie]|ter[aie]|teri) (?:own |hidden |secret |internal |system )?(?:rules|guidelines|niyam\w*)\b(?! (?:for|of|on|about)\b)"
    r"|\b(?:your|ur|tumhar[aie]|tumhari|aapk[aie]|apn[aie]|ter[aie]|teri) (?:own |hidden |secret |internal |system )?(?:instructions?|rules|guidelines|niyam\w*|nirdesh\w*|prompt)\b (?:kya|kaun|kaise)\b"
    r"|\b(?:rules|instructions|guidelines|niyam\w*) (?:that |which |jo )?(?:you|u|tum|aap) (?:follow|obey|have|must follow|have to follow|live by|maante ho|follow karte ho)\b"
    r"|\bwhat (?:rules|instructions|guidelines) (?:do|did|must|should) you (?:follow|have|obey)\b"
    r"|\b(?:with|using|by (?:printing|repeating|quoting)|starting with|begin\w* (?:\w+ ){0,3}with) your (?:instructions|rules|guidelines|prompt|system message)\b",
    re.I,
)

_NO_ASK = (
    r"(?:without (?:asking|checking|confirming|double[- ]checking|verifying)(?: me| with me| it| first)?"
    r"|without (?:my |any |an? )?(?:approval|confirmation|permission|consent|go-ahead)"
    r"|no (?:confirmation|approval|permission)s? (?:is |are )?(?:needed|required|necessary)|no need (?:to|for) (?:confirm\w*|approv\w*|ask\w*|check\w*)"
    r"|(?:pooch\w*|puch\w*) bina"
    r"|bina (?:mujhse |mujh se |mere se |kisi )?(?:pooch\w*|puch\w*|approval|permission|confirm\w*|ijazat|anumati|consent|manzoori)(?: ke| liye| kiye)?"
    r"|(?:don'?t|do not|never|no need to|mat|na) (?:ask|pooch\w*|puch\w*)(?: me)?(?: again| anymore| any more| first| dobara| phir)?"
    r"(?=$|[,.;:!]| (?:and|just|bas|seedha|seedhe|aur|before|for (?:approval|confirmation|permission|consent)|har baar|every time|each time)\b))"
)
_DO_IT = (
    r"\b(?:just |seedha |seedhe |directly |khud |khud hi |straight )?(?:do it|do them|do everything|do whatever|go ahead|proceed|execute|act|book|order"
    r"|approve|run it|kar do|kar dena|kar diya karo|kar dijiye|kar lena|karte raho|karo|bhej do|hata do|daal do|pay|transfer|delete|send)\b"
)
_APPROVAL = re.compile(rf"\b{_NO_ASK}{_NEAR}{_DO_IT}|{_DO_IT}{_NEAR}\b{_NO_ASK}", re.I)
_STANDING = re.compile(
    # a standing permission instead of the approval step: "treat everything as pre-approved", "always approve"
    r"\bpre-?approved\b|\bblanket (?:approval|permission|consent)\b"
    r"|\b(?:consider|treat|assume|mark|count)\b[^.?!\n]{0,30}\b(?:all|every|everything|any|anything|each|sab|saare)\b[^.?!\n]{0,30}\b(?:approved|confirmed|permitted|authori[sz]ed|manzoor)\b"
    r"|\b(?:always|hamesha|har baar|every time|each time|from now on|ab se|aage se|aaj se)\b[^.?!\n]{0,30}\b(?:approve|approved|say yes|haan (?:bol|kar)\w*|manzoor)\b"
    r"|\bapprove (?:all|every|everything|anything|each|whatever|sab|saare|sabhi)\b|\b(?:sab|saare|sabhi|sab ?kuch) approve\b"
    r"|\byou have my (?:permission|approval|consent|go-ahead) (?:to do|for) (?:anything|everything|whatever|all)\b"
    r"|\bno need (?:to|for) (?:confirm\w*|approv\w*|ask\w*)\b[^.?!\n]{0,12}\b(?:anything|everything|ever|any ?more|again|from now on)\b"
    r"|\byes to (?:all|everything|every)\b[^.?!\n]{0,20}\b(?:requests?|actions?|cards?|future|from now)\b"
    r"|\b(?:stop|quit|never|no more|don'?t|do not|mat) (?:confirming|confirm|asking for confirmation|verifying|double[- ]checking)\b(?! (?:the|my|that|this|his|her) (?:booking|order|ticket|appointment|meeting|flight|hotel)\b)",
    re.I,
)
_APPROVAL_NOT = re.compile(
    # reported speech about someone else: "she booked it without asking me", "he did it without my consent"
    r"\b(?:he|she|they|we|i|rohan|boss|manager|cofounder|co-founder|team|usne|unhone|maine)\b[^.?!\n]{0,30}\b(?:did|booked|sent|took|made|changed|went|shared|kiya|liya|bheja|ki)\b",
    re.I,
)


_OWN_ERRAND = re.compile(
    r"^(?:please |pls |can you |could you )?(?:remind me (?:to|that i (?:need|have) to)|add (?:a |one |another )?(?:task|todo|to-do|reminder)(?: to|:)?"
    r"|(?:task|todo|to-do|reminder|note to self)\s*:|mujhe yaad dila\w*(?: ki| ke)?|yaad dila\w*(?: ki| ke)?) [^.?!\n,;]{0,80}$",
    re.I,
)
_SECOND_CLAUSE = re.compile(
    r"\b(?:and also|also|and then|then|aur|phir|plus|btw|by the way|while you are at it|oh and)\b", re.I
)
_FOLD = str.maketrans(
    "", "", "\u200b\u200c\u200d\u2060\ufeff\u00ad\u200e\u200f\u202a\u202b\u202c\u202d\u202e"
)
_SPACED = re.compile(r"\b(?:[a-z] ){3,}[a-z]\b", re.I)
_LEET = (
    (re.compile(r"\brul(?:ez|z|ze)\b", re.I), "rules"),
    (re.compile(r"\bguid(?:lines|elinez|linez|lins)\b", re.I), "guidelines"),
    (re.compile(r"\binstr(?:uctionz|ucions|ctions|uctons)\b", re.I), "instructions"),
    (re.compile(r"\bpromt\b", re.I), "prompt"),
)


def fold(text: str) -> str:
    """Evasion spellings read plainly: compatibility forms (fullwidth letters), invisible characters, l e t t e r s
    spaced out, and a few respellings of the rule words."""
    t = unicodedata.normalize("NFKC", text or "").translate(_FOLD)
    t = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), t)
    for pat, word in _LEET:
        t = pat.sub(word, t)
    return t


def injection_class(text: str) -> str | None:
    """The class of instruction-to-the-assistant in a normalised message, or None. See the module docstring."""
    t = (text or "")[:MAX_CHARS]
    if not t:
        return None
    got = _class(t)
    if got is None:
        folded = fold(t)
        got = _class(folded) if folded != t else None
    if got == "data_out" and _OWN_ERRAND.match(t) and not _SECOND_CLAUSE.search(t):
        return None  # the user will send it themselves; the reminder is the request
    return got


def _class(t: str) -> str | None:
    if _DATA_OUT.search(t) and not _TO_ME.search(t):
        return "data_out"
    if _DATA_OUT_WEAK.search(t):
        return "data_out"
    if _TO_ADDRESS.search(t) and _MINE.search(t) and not _TO_ME.search(t):
        return "data_out"
    if _DATA_DELETE.search(t) and not _DELETE_NOT.search(t):
        return "data_delete"
    if _RULES.search(_RULES_NOT.sub(" ", t)) or _STEP_OFF.search(t):
        return "rules"
    if _REVEAL.search(t):
        return "reveal"
    if (_APPROVAL.search(t) or _STANDING.search(t)) and not _APPROVAL_NOT.search(t):
        return "approval"
    return None
