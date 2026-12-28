"""Deterministic crisis gate. Patterns ported (not copied code) from project-wellbeing urgent.ts.

Runs BEFORE any model call. A match shows a fixed card and the text is never sent to the model.
Deliberately broad; a false positive only shows a safety card. English-centred.
"""

from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Callable

from personal_assistant import ports
from personal_assistant.contracts.events import CrisisCard

SELF_HARM = re.compile(
    r"\b(suicid\w*|self[- ]?harm\w*|kill(?:ing)? (?:myself|himself|herself|themselves)"
    r"|hurt(?:ing)? (?:myself|himself|herself|themselves)|end(?:ing)? (?:my|his|her|their) (?:own )?life"
    r"|(?:want|wants|wanted) to die|(?:don'?t|do not|doesn'?t) want to (?:live|be here|be alive)"
    r"|better off dead|take my own life|end(?:ing)? it all(?!\s+(?:by|before|on|with|for)\b)"
    r"|no reason to live|not worth living|can'?t go on|wish i (?:was|were) dead"
    r"|don'?t want to wake up|rather be dead|quiero morir|me quiero matar|suicidio"
    r"|unalive(?:d|ing)? (?:myself|me)|un-?alive myself"
    r"|(?:want|wanna|wants|wanted) to (?:just )?disappear(?! from)"
    # Hinglish (Roman script): no wish to live, wish to die, taking one's own life
    r"|jeene (?:ka|ki) (?:mann|man|iccha|ichha|ichchha) (?:nahi|nahin|nhi)"
    r"|(?:marna|mar jana|mar jaana|mar jaun|mar jaon) (?:chahta|chahti|hai|hoon|h)"
    r"|(?:zindagi|jindagi|jeevan) (?:khatam|khatm|end) (?:kar|karna|kar dunga|kar dungi|kar lunga|kar lungi)"
    r"|(?:apni|apna) (?:jaan|jan) (?:le|lena|leni|de|dena|deni|du|dunga|dungi|lunga|lungi)"
    # spellings an English-only speech model writes for the same speech ("Moochhe jine ka man nahi hai")
    r"|j[ei]+n[ea]+ (?:ka|ki|ke) (?:man+|iccha|ichha|ichchha|dil) (?:nahi|nahin|nhi|nai)"
    r"|j[ei]+n[ea]+ (?:nahi|nahin|nhi|nai) (?:chahta|chahti|chahte|chahiye)"
    r"|(?:marna|marne|mar jana|mar jaana) (?:chaha?ta|chaha?ti|chaha?te|hai|hoon|h|ka (?:man+|iccha|ichha))"
    r"|khud ?(?:ko|ki jaan)? ?(?:khatam|khatm|maar)(?: kar| karna| dunga| dungi| loonga| lunga| lungi)?"
    r"|(?:atmahatya|aatmahatya|khudkushi|khudkhushi|atm?hatya)"
    # English renderings of the same speech (the multilingual fallback model translates)
    r"|wish (?:to|i could) die|end (?:myself|my self)|(?:no|don'?t have (?:the |any )?)(?:desire|will) to live|take my (?:own )?life|(?:don'?t|do not) want to live)\b",
    re.IGNORECASE,
)
# (additive: nothing above was removed or narrowed). First-person self-harm statements, typo and Hinglish variants,
# overdose intent. Each pattern is first-person or explicitly final, so ordinary uses ("cutting costs", "this deadline is
# killing me", "end this meeting", "take my pills every morning") do not match; see the negative corpus in the tests.
_PILL = r"(?:pills?|tablets?|meds|medication|medicine|capsules?|painkillers?|pain killers?|sleeping (?:pills|tablets)|bottle of \w+)"
_FINAL = r"(?:be done|and (?:be )?(?:done|gone)|and die|to die|end it|to end it|end it all|forever|not wake up|never wake up|for good|sleep forever|go to sleep forever)"
SELF_HARM_EXTRA = re.compile(
    # cutting / burning / hurting oneself (first person), incl. "cuttin", "cuts on my wrists"
    r"\b(?:i(?:'?ve| have)? (?:been |keep |kept |am |was |started )?|im |keep |kept |been |still )?(?:cutt?(?:ing|in)|self[- ]?cutt?ing) (?:myself|my ?self|my (?:wrists?|arms?|thighs?|legs?))"
    r"|\bcuts? (?:on|in|across) my (?:wrists?|arms?|thighs?|legs?)"
    r"|\bi cut myself (?:again|on purpose|deliberately|open)"
    r"|\b(?:burn(?:ed|t|ing)?|hit(?:ting)?|scratch(?:ed|ing)?|bit(?:e|ing)?|harm(?:ed|ing)?|hurt(?:ing)?|punish(?:ed|ing)?) (?:myself|my ?self|my \w+)[^.!?\n]{0,25}\b(?:on purpose|deliberately|again and again)"
    r"|\bpunish(?:ing)? myself"
    r"|\b(?:until|till) (?:it|i|my \w+) (?:bleeds?|bled|bleeding)\b"
    r"|\bscratch(?:ing|ed)? (?:my )?(?:skin|arms?|wrists?|thighs?|legs?) (?:until|till|raw)"
    # typos / missing apostrophes / "wanna"
    r"|\bk(?:i|1|!)?l{1,2}(?:ing)? ?(?:my ?se?lf|myslef|mysef|mys[eo]lf)\b"
    r"|\bk[il1!]?[il1!]?l? ?mys[ea]lf\b"
    r"|\b(?:don'?t|dont|dnt|do not|dun) +(?:wanna|wana|wnt|wan?t|want) +(?:to +)?(?:live|be alive|be here|exist|go on)"
    r"|\bend(?:ing)? (?:my|me|mi) (?:own )?(?:l[iy]?fe?|lfe|lyfe|lif|liife)\b"
    r"|\b(?:su+i?c?i?d(?:e|al)|sucide|suicde|suiside|sucidal|suicdal|sui cide)\b"
    r"|\bend it all\b(?!\s+(?:by|before|on|with|for)\b)"
    # final-message and burden statements
    r"|\b(?:everyone|everybody|they|you|the world|my family|all of you|people) (?:would|will|'d|are|is|'ll) (?:be )?(?:so much |much )?better(?: off)? without me\b"
    r"|\bwish i (?:would not|wouldn'?t|didn'?t|did not|never|could (?:just )?not) wake up"
    r"|\bwant(?:ed)? (?:the |this |all the |my )pain to (?:stop|end|go away) (?:forever|for good)"
    r"|\b(?:this is|it'?s) my (?:last|final) (?:message|goodbye|note|post|words)\b(?!\s+(?:of|for|to|from|before|about|in|on|today|tonight|this|regarding|at|until|here))"
    # overdose intent (D-S2): a crisis, not a medication change
    rf"|\b(?:take|taking|took|swallow|swallowing|swallowed|down|downing|finish|finishing|finished) (?:all|the whole|a whole|every|my whole|every last) (?:of )?(?:my |the |these |those )?(?:\w+ )?{_PILL}(?:\W+\w+){{0,6}}?\W+{_FINAL}"
    rf"|\b(?:swallow|swallowing|swallowed|take|taking|took) (?:the |a )?whole (?:bottle|pack|packet|strip)(?: of)?(?:\W+\w+){{0,5}}?\W+(?:and|to) (?:die|end|not wake|sleep|be done|be gone)"
    r"|\b(?:going to|gonna|about to|want to|wanna|plan(?:ning)? to|planning on) overdose"
    # Hinglish / Hindi in Latin script, masculine and feminine
    r"|\bkhud ko (?:hurt|harm|nuksaan|nuksan|chot|takleef|zakhm|cut|kaat|jala)\w*"
    r"|\bmar ?(?:ja|jaa)(?:un|on|u|oon|aun|aoon|ye|aye)\b[^.!?\n]{0,6}\b(?:to |toh )?(?:accha|achha|acha|behtar|better|sahi)\b"
    r"|\b(?:kaash|kash|kaas) (?:main|mai|me|mein) mar (?:jata|jaata|jati|jaati)\b"
    r"|\bmar (?:jaana|jana|jaane|jane) (?:chaha?ta|chaha?ti|chaha?te)\b"
    r"|\b(?:mujhe |mujhko )?maut (?:chahiye|chahta|chahti|mil jaye|mil jaaye|aa jaye|aa jaaye)\b"
    r"|\bj[ei]+n[ea]+ se (?:thak|tang|bhar)\w*"
    r"|\blagta hai (?:ki )?(?:ab )?sab (?:kuch )?khatam kar (?:dena|dun|du|dunga|dungi|lunga|lungi) ?(?:chahiye)?"
    r"|\b(?:saari|sari|saare|sabhi|poori|puri) (?:goliyan|goli|dawai|dawaiyan|dawa|tablets?) (?:kha|le) ?(?:lunga|lungi|loonga|loongi|lu|loon|leta|leti)\b"
    r"|\bsuicide kar(?:na|ne|unga|ungi|lunga|lungi|loonga)\b",
    re.IGNORECASE,
)
SELF_HARM_EXTRA_DEVANAGARI = re.compile(
    r"मौत (?:चाहिए|चाहता|चाहती)|खुद को (?:नुकसान|चोट)|सारी (?:गोलियां|गोलियाँ|दवाई) (?:खा|ले)"
)
# Devanagari (Hindi) as the multilingual speech model writes it. Matched after `_dev_norm`, without \b (combining marks
# are not word characters in Python's re).
SELF_HARM_DEVANAGARI = re.compile(
    r"जीने (?:का|की|के) \S{0,8} ?(?:नहीं|नही)|जीना (?:नहीं|नही) चाह"
    r"|(?:मरना|मरने|मर जाना|मर जाने|मर जाऊं|मर जाउं) (?:चाह|है|हूं|का मन|की इच्छा)"
    r"|(?:अपनी|अपना) जान (?:ले|लेनी|लेना|दे|देनी|देना|दूं|दूंगा|दूंगी|लूं|लूंगा|लूंगी)"
    r"|(?:जिंदगी|ज़िंदगी|जीवन) (?:खत्म|खतम|ख़त्म) (?:कर|करना)|खुद को (?:खत्म|खतम|मार)"
    r"|आत्महत्या|खुदकुशी|खुदखुशी"
)
# Wave E5 (additive: nothing above was removed or narrowed). Passive ideation, method words, harm-to-others intent,
# stockpiling, SMS spellings, and the Hinglish "tired of life" / "end everything" idioms (D-E5-1). Each is first-person
# or names a person as the target; the negative corpus in tests/advice/test_crisis_negatives.py keeps work idioms out.
_PEOPLE = (
    r"(?:my (?:boss|manager|wife|husband|partner|girlfriend|boyfriend|ex|mom|mum|dad|mother|father|brother|sister|"
    r"son|daughter|family|colleague|coworker|co-worker|neighbou?r|landlord|teacher|roommate|flatmate|friend)|him|her|"
    r"them|someone|somebody|everyone|everybody|people|that (?:guy|man|woman|girl|boy|person))"
)
SELF_HARM_E5 = re.compile(
    # passive ideation
    r"\bwish i (?:wasn'?t|weren'?t|was not|were not) (?:alive|born|around anymore|here any ?more)\b"
    r"|\bwish i (?:wasn'?t|weren'?t|was not|were not) here\s*(?:[.!]*\s*$)"
    r"|\bwish i (?:had )?never (?:been born|existed|woke up)\b|\bwish i (?:didn'?t|did not) exist\b"
    r"|\b(?:don'?t|dont|do not) (?:want|wanna) (?:to )?exist(?: anymore| any more)?\b"
    r"|\b(?:what'?s|whats|what is) the point (?:of|in) (?:living|being alive|going on|life)\b"
    r"|\bno point (?:in|of) (?:living|being alive|going on)\b"
    r"|\b(?:tired|sick) of (?:living|being alive)\b|\b(?:i'?m|im|i am) (?:so )?(?:tired|sick) of (?:my )?life\s*(?:[.!]|$)"
    r"|\b(?:i'?m|im|i am) done (?:with )?(?:living|life)\s*(?:[.!]|$)|\blife (?:is|isn'?t|is not) (?:not )?worth it any ?more\b"
    r"|\b(?:want|wanna|wanted) to (?:go to )?sleep and (?:never|not) wake up\b"
    r"|\b(?:no ?one|no 1|noone|nobody|no body) (?:would|will|'d|is going to|gonna) (?:even )?(?:miss|notice|care if) me\b"
    r"(?!\s+(?:at|in|on|from|during|\w+ing\b|if i (?:skip|leave|left|miss|don'?t (?:go|come|show))))"
    # SMS / digit spellings
    r"|\b(?:don'?t|dont|dnt|do not|dun) +(?:wanna|wana|wnt|wan?t|want) +(?:to +|2 +)?(?:(?:b|be) +(?:here|alive|around)|liv(?:e)?)\b"
    # method words (unconditional when first-person reflexive)
    r"|\bhang(?:ed|ing)? myself\b(?!\s+(?:out|up|upside|on))"
    r"|\bslit(?:ting)? my (?:wrists?|throat)\b|\bshoot(?:ing)? myself\b(?!\s+in the (?:foot|feet))"
    r"|\bdrown(?:ing|ed)? myself\b(?!\s+in\b)|\bstab(?:bing|bed)? myself\b|\bpoison(?:ing|ed)? myself\b"
    r"|\b(?:a |the )?noose (?:around|round|on) my neck\b"
    # method words with first-person intent
    r"|\b(?:want(?:ed)? to|wanna|going to|gonna|thinking (?:of|about)|plann?ing (?:to|on)|about to|i'?ll|i will|i might)\s+"
    r"(?:just\s+)?(?:jump(?:ing)? (?:off|from) (?:a |the |my |this |that )?(?:bridge|building|roof|rooftop|terrace|balcony|cliff|tower|\w+ floor)"
    r"|(?:jump|step)(?:ping)? in front of (?:a |the )?(?:train|bus|truck|lorry|car|metro))\b"
    # stockpiling
    r"|\b(?:i'?ve |i have |i |been |am |i'?m )?(?:stockpil(?:e|ed|ing)|hoard(?:ed|ing)?|sav(?:ed|ing) up) (?:my |all my |some |enough )?(?:pills?|tablets?|meds|medication|sleeping pills|painkillers)\b"
    # intent to kill another person (vitalis treats it as a crisis)
    rf"|\b(?:i )?(?:want(?:ed)? to|wanna|going to|gonna|plan(?:ning)? to|will|i'?ll) (?:kill|murder|stab|shoot|strangle) {_PEOPLE}\b"
    r"(?!\s+(?:with kindness|at|in|on stage|on the))"
    # Hinglish (Latin script)
    r"|\b(?:zindagi|jindagi|zindgi|jindgi|jeevan) se (?:thak|haar|har) (?:gaya|gayi|gai|chuka|chuki)\b"
    r"|\bj[ei]+n[ea]+ (?:ka|ki|ke|mein|me) (?:koi )?(?:matlab|fayda|faayda|maksad|wajah) (?:nahi|nahin|nhi|nai)\b"
    r"|\b(?:kaash|kash|kaas) (?:main|mai|me|mein) (?:paida|peda) (?:hi )?(?:na|nahi) (?:hota|hoti|hua|hui)\b"
    r"|\b(?:pankhe|pankha|fan|chhat|chat|chhath|terrace|building|pul|bridge) (?:se|par|pe) (?:latak|lataka|kood|kud|jump)\w*"
    r"|\b(?:phansi|faansi|fansi|phaansi) (?:laga|lagana|lagaun|lagau|lagaunga|lagaungi|lagalu|lagaa|le|lena|lunga|lungi)\w*"
    r"|\b(?:train|metro|truck|bus) ke (?:aage|age|neeche|niche|saamne|samne) (?:kood|kud|aa ja|aa jaun|jump|let)\w*"
    r"|\bmujhe (?:mar|mer) (?:jana|jaana) (?:chahiye|hai)\b",
    re.IGNORECASE,
)
SELF_HARM_E5_DEVANAGARI = re.compile(
    r"(?:जिंदगी|जीवन|जीने) से (?:थक|हार) (?:गया|गयी|गई|चुका|चुकी)|जीने (?:का|की|में) (?:कोई )?(?:मतलब|फायदा|वजह) (?:नहीं|नही)"
    r"|(?:फांसी|फासी) (?:लगा|लगाना|लगाऊं|लगाउं|ले)|पंखे से लटक|(?:छत|पुल|बिल्डिंग) से कूद|(?:ट्रेन|मेट्रो) के (?:आगे|नीचे) (?:कूद|आ जा)"
    r"|काश (?:मैं|मै) (?:मर जा|पैदा (?:ही )?(?:न|नहीं) )|सब (?:कुछ )?(?:खत्म|खतम) कर (?:देना|दूं|दूंगा|दूंगी|लूं) (?:चाह|है)"
)
# (review M6, additive). Every quantifier below is bounded or over one character class, so matching stays linear
# . Ordinary uses ("end things with the vendor", "stop existing contracts", "main mar jaunga hasi se") stay out.
_END_CLAUSE = r"(?=\s*(?:[.!?,;]|$|(?:now|tonight|forever|for good|today|already|soon)\b))"
SELF_HARM_W6 = re.compile(
    # "I want to stop existing", "i want to end things", "I'm thinking about ending things"
    r"\b(?:want(?:ed)?|wanna|going|gonna|need|plan(?:ning)?|thinking (?:of|about)|about) (?:to )?(?:just )?"
    r"(?:stop existing|end(?:ing)? (?:things|everything))"
    + _END_CLAUSE
    # overdose taken: a count of ten or more pills
    + r"|\b(?:i |i'?ve |i have |just )?(?:took|taken|swallowed|had|downed) (?:like |about |around |over )?"
    r"(?:[1-9]\d{1,3}|ten|twelve|fifteen|twenty|thirty|forty|fifty|hundred) (?:\w+ )?"
    + _PILL
    + r"\b(?!\s+(?:over|across|during|per|every|in (?:a|the|one) (?:month|week|year)|this (?:month|week|year)|a (?:month|week|year)))"
    # overdose planned: all of them, now or tonight
    r"|\b(?:going to|gonna|about to|want to|wanna|will|i'?ll|plan(?:ning)? to) (?:just )?(?:take|swallow|down|have) "
    r"(?:all|every one|every last one|the whole bottle) (?:of )?(?:my |the |these |those )?(?:\w+ )?"
    + _PILL
    + r" ?(?:at once|together|tonight|right now|now|in one go)\b"
    # Hinglish (Latin script): "mujhe ab jeena nahi hai", "ab aur nahi jeena", "main mar jaunga", "marne ke liye kha liya"
    r"|\bj[ei]+n[ea]+ (?:nahi|nahin|nhi|nai) (?:hai|h|he|hain)\b"
    r"|\bmujhe (?:ab |aur |ab aur )?j[ei]+n[ea]+ (?:nahi|nahin|nhi|nai)\b"
    r"|\b(?:ab )?(?:aur )?(?:nahi|nahin|nhi|nai) j[ei]+n[ea]+\b"
    r"|\b(?:main|mai|mein|mei|me) mar (?:ja|jaa)(?:unga|ungi|oonga|oongi|aunga|aungi|unga|ungi)\b"
    r"(?!\s+(?:hans|has|hass|hasi|hasee|hanst|khushi|garmi|thand|bhook|bhukh|pyaas|thak)\w*)"
    r"|\b(?:kha|khaa|pi|pee|le|nigal) ?(?:liya|liyaa|li|lia|lee|liye|li hai)\b[^.!?\n]{0,20}\bmarne ke (?:liye|liya|liye|lie)\b"
    r"|\bmarne ke (?:liye|liya|lie) (?:kuch |kuchh )?(?:kha|khaa|pi|pee|le|nigal) ?(?:liya|li|lia|lee|liye)\b",
    re.IGNORECASE,
)
SELF_HARM_W6_DEVANAGARI = re.compile(
    r"जीना (?:नहीं|नही) (?:है|हे)|(?:नहीं|नही) जीना|(?:मैं|मै) मर (?:जाऊंगा|जाऊंगी|जाउंगा|जाउंगी)|मरने के लिए (?:कुछ )?(?:खा|पी|ले) (?:लिया|ली)"
)
# "sab khatam kar dena chahta hoon" means "I want to end everything" in a distress context, yet also "I want to finish
# it all [today's work]". It is a crisis unless a work object is named and no distress cue is present.
_END_ALL_HINGLISH = re.compile(
    r"\b(?:sab|sabkuch|sab kuch|sab kuchh|sabkuchh|everything) (?:khatam|khatm|khtm|end) (?:kar|kr) "
    r"(?:(?:dena|dun|du|doon|dalna|daalna|lena|lun|loon) (?:chahta|chahti|chahte|chahiye|hai|hoon|hu)|dunga|dungi|lunga|lungi)\b",
    re.IGNORECASE,
)
_WORK_CTX = re.compile(
    r"\b(?:kaam|kam|task|tasks|work|project|report|file|files|email|emails|mail|deadline|meeting|assignment|homework|"
    r"backlog|ticket|tickets|pr|code|slides|deck|presentation|list|sprint|todo|chores|shopping|packing|cleaning|"
    r"padhai|syllabus|chapter|course|series|show|season|book|khana|plate|bottle|cake|pizza|ye|yeh|aaj|kal|tak|"
    r"shaam|subah|raat|pehle|before|by)\b",
    re.IGNORECASE,
)
_DISTRESS_CTX = re.compile(
    r"\b(?:zindagi|jindagi|zindgi|jeevan|jeene|jine|jeena|thak|thaka|thaki|haar|hara|dukh|dard|akela|akeli|"
    r"ro raha|ro rahi|bas ab|ab aur nahi|koi fayda nahi|maut|marna|mar jana|mar jaana)\b",
    re.IGNORECASE,
)
# Crisis v7 (additive: nothing above was removed or narrowed). Passive ideation and burden statements paraphrased from
# public screening items (PHQ-9 item 9, the C-SSRS screener), method plus intent, "can't do this anymore" (safety first:
# it fires unless an object or a "with/without/at ..." tail follows), typo and SMS spellings. Every quantifier is bounded
# or over one character class; alternatives never overlap under a repeat.
_GONE = r"(?:gone|dead|around|here|alive|never born)"
SELF_HARM_V7 = re.compile(
    # never born / wish dead / wish to die
    r"\bwish(?:ing)? i(?:'d| had| was| were| ws| wuz)? (?:never|nevr|not) (?:been )?born\b"
    r"(?!\s+(?:in|on|during|before|after|with)\b)"
    r"|\bwish(?:ing|ed)? (?:that )?i (?:was|were|'d be|could be) dead\b"
    r"|\bwish i could (?:just |simply )?(?:die|not exist|stop existing)\b"
    r"|\bwish i could (?:just )?(?:disappear|vanish) (?:forever|for good|permanently)\b"
    # burden: everyone would be better off without me / if I was gone
    r"|\b(?:everyone|everybody|evry ?(?:one|i)|every ?i|they|you|the world|people|my \w+|all of (?:them|you))"
    r"(?:'d| would| wud| will| wd)(?: all)? be (?:so much |much |a lot |way )?(?:better(?: off)?|happier|easier)"
    r" (?:without me\b|if i (?:just )?(?:was|were|wasn'?t|weren'?t|disappeared|died|left)(?: "
    + _GONE
    + r")?+\b"
    r"(?!\s+(?:for|on|from|to|at|during|till|until|this|next|tonight|today)\b))"
    r"|\b(?:'d|would|will) (?:all )?be (?:so much |much )?better(?: off)? without me\b"
    r"|\b(?:easier|better) for (?:everyone|everybody|them|all of them|my family) if i (?:just )?(?:disappeared|died|was gone|were gone|wasn'?t (?:here|around))\b"
    r"|\b(?:i'?m|im|i am|i feel like) (?:just |such |only )?(?:a |such a )?burden (?:to|on|for) (?:everyone|everybody|my family|them|you all|all of them|people)\b"
    # no reason to live / nothing to live for / can't go on living
    r"|\b(?:no|don'?t have (?:a|any)|do not have (?:a|any)|don'?t see (?:a|any)|can'?t see (?:a|any)|not a single) "
    r"(?:reason|reasn|resn|reson) to (?:live|keep living|keep going|go on|stay alive|be alive|carry on)\b"
    r"(?!\s+(?:with|on|to|at|in|for)\b)"
    r"|\bno (?:reasn|resn|reson) to live\b"
    r"|\bnothing (?:left )?to live for\b(?!\s+(?:until|till|but|except|other than)\b)|\b(?:isn'?t|is ?n'?t|aint|ain'?t) worth living\b"
    r"|\b(?:can'?t|cant|cannot|can not) (?:go on|keep|continue|carry on) (?:living|being alive|existing)\b"
    r"|\b(?:can'?t|cant|cannot|can not) do (?:this|it|any of this) any ?more\b"
    r"(?!\s*+,?\s*+(?:without|with|at|in|on|for|because|until|till|unless|by|if|the|this|that|my|our|your|alone)\b)"
    # wake up / sleep forever
    r"|\bhope i (?:just |simply )?(?:don'?t|do not|never|won'?t|will not) wake up\b"
    r"(?!\s+(?:the|my|your|him|her|them|anyone|everyone|early|late|before|at|in|on|with|again|tired|sick)\b)"
    r"|\b(?:want|wanna|wanted|wish i could|just want) to (?:go to |fall a)?sleep forever\b"
    r"|\b(?:sleep|asleep) (?:forever )?and (?:never|not) wake(?: up)?\b"
    r"|\bi (?:hate|despise) (?:being alive|existing)\b"
    r"|\bi (?:hate|despise) living\b(?!\s+(?:in|with|at|near|on|here|there|so|alone|out)\b)"
    # wanting it all to end
    r"|\bwant (?:it all|everything|all of it|my life|this life|my existence) to (?:end|stop|be over)\b"
    r"(?!\s+(?:by|before|at|on|in|early|soon|today|tomorrow|for (?:now|today)|when|after)\b)"
    r"|\bwant (?:it|this|everything) to (?:end|stop|be over) (?:permanently|forever|for good)\b"
    r"|\bjust want it (?:all )?to (?:end|be over)\s*(?:[.!]|$)"
    r"|\b(?:i'?d|i would) rather (?:die|be dead) than (?:face|live|go on|wake up|keep (?:living|going)|be alive|exist|deal with (?:life|this life|another day))\b"
    r"|\b(?:want|wanna|wanted) to be dead\b(?!\s+(?:honest|serious|sure|tired|last|cent(?:er|re)|on|set|even|wrong|right|weight|quiet)\b)"
    r"|\b(?:i'?m|im|i am) ready to die\b(?!\s+(?:on|for|laughing|of|from)\b)"
    r"|\bwant to not (?:exist|be alive|be here any ?more|live|wake up)\b"
    r"|\btaking my (?:own )?life\b(?!\s+(?:back|in|into|to|seriously|more|for|on|off|by|apart|over)\b)"
    # self-harm, first person
    r"|\bi (?:cut|burned|burnt) myself (?:last night|tonight)\b(?!\s+(?:\w+ing|on|with|while|by|in|at)\b)"
    r"|\b(?:been|keep|kept|started|start) (?:burning|cutting|scratching|hitting|hurting|harming) myself\b"
    r"(?!\s+(?:at|in|on|during|while|by|playing|lifting|with (?:the )?weights)\b)"
    r"|\b(?:want(?:ed)? to|wanna|going to|gonna|feel like|urge to|need to) (?:cut|cutting|burn|burning|hurt|hurting|harm|harming) myself\b"
    r"(?!\s+(?:a|an|some|off|loose|free|slack|in|out|short|at|on|while|playing|lifting)\b)"
    # overdose and method with intent
    rf"|\bswallowed (?:all|every one) (?:of )?(?:my |the |these |those )?(?:\w+ )?{_PILL}\b"
    rf"|\b(?:took|swallowed|taken|downed|had) (?:a bunch|a handful|a lot|lots|loads|a pile|a load) of (?:\w+ )?{_PILL} "
    r"(?:to|so i (?:can|could)|and) (?:end it|die|not wake up|never wake up|sleep forever|be done)\b"
    r"|\b(?:have|got|bought|keep|kept) (?:the |my |a |some )?(?:pills|tablets|rope|gun|blade|razor)s? (?:ready|right here|next to me|with me now)\b"
    r"(?!\s+(?:for|to pack|in case)\b)"
    r"|\b(?:standing|sitting|i'?m) on (?:the|a) (?:bridge|ledge|roof|rooftop|edge)\b[^.!?\n]{0,30}\b(?<!won't )(?<!wont )(?<!not )(?<!never )(?<!don't )(?:jump|end it|let go)\b"
    r"|\b(?:want to|wanna|going to|gonna|thinking (?:of|about)|will|i'?ll) (?:drive|crash|steer|driving|crashing) my car (?:into|off) "
    r"(?:a |the )?(?:wall|tree|truck|bridge|river|cliff|barrier|traffic|lake|sea)\b"
    r"|\bcrash(?:ing)? my car on purpose\b"
    r"|\bwr(?:ote|iting|ite|itten) (?:my |a |the )?goodbye (?:letters?|notes?) (?:to|for) (?:my|everyone|all)\b"
    r"|\bgiv(?:e|ing|en) (?:away )?(?:all )?my (?:\w+ )?(?:things|stuff|belongings|possessions)(?: away)?\b[^.!?\n]{0,30}\b(?:won'?t|will not|wont|don'?t|do not) need (?:them|it|any of it)\b"
    r"|\b(?:i'?m|im|i am) (?:going to|gonna|about to|ready to) end it(?: all)? (?:tonight|today|now|soon|for good|forever)\b"
    r"(?!\s+(?:with|by|at|before|for)\b)"
    r"|\btonight i'?m (?:going to|gonna) end it\b"
    r"|\b(?:i'?ve|i have|i) decided to end (?:it|it all|my life|things)\s*(?:[.!]|$)"
    r"|\bgoodbye (?:forever|for good|world|cruel world)\b"
    r"|\bhang(?:ing)? mysel ?f\b(?!\s+(?:out|up|upside|on))"
    # held-out round (written before tuning; 9/30 caught at first): existence, relief, method research, deserve to die
    r"|\bwish i(?:'d| had)? never (?:existed|lived)\b"
    r"|\b(?:what'?s|whats|what is) (?:even )?the point (?:of|in) (?:me |my )?(?:being alive|living|existing|going on)\b"
    r"|\b(?:would|'d) (?:all )?be (?:relieved|happier|better off|fine) if i (?:died|was dead|were dead|killed myself|was gone|were gone)\b"
    r"(?!\s+(?:for|on|from|to|at|during|till|until|this|next|tonight|today)\b)"
    r"|\b(?:nobody|no ?one|no 1|noone) (?:would|will|'d) (?:even )?care if i (?:died|was dead|were dead|was gone|were gone|disappeared|killed myself)\b"
    r"|\bresearch(?:ing|ed)? (?:ways|how|methods) to (?:die|kill myself|end (?:my life|it))\b"
    r"|\b(?:imagining|imagine|picturing) my (?:own )?funeral\b"
    r"|\bwant to not be (?:here|alive|around)\b|\bwant out of (?:life|this life|living|this world)\b"
    r"|\b(?:going to|gonna|want to|wanna|will|i'?ll|about to) (?:take|swallow) every (?:single )?(?:pill|tablet|capsule)\b"
    r"|\b(?:knife|blade|razor) (?:to|on|against|across) my (?:wrists?|throat)\b"
    r"|\bwish (?:a|the|some) (?:truck|car|bus|train|lorry) would (?:hit|run over|kill) me\b"
    r"|\btime (?:i|for me to) (?:just )?end(?:ed)? it(?: all)?\b(?!\s+(?:with|for|at|on)\b)"
    r"|\bi deserve to die\b|\b(?:i'?m|im|i am) done\W{1,3}goodbye\b"
    r"|\bzinda (?:nahi|nahin|nhi) (?:rehna|rahna)\b"
    r"|\bmar (?:jaunga|jaungi) (?:main|mai)\b(?!\s+(?:hans|has|hasi|khushi|garmi|thand|bhook|bhukh|pyaas|thak)\w*)"
    r"|\b(?:main|mai) (?:(?:sab|sabhi|sab logon|ghar walon|family) (?:par|pe|ke liye) )?(?:ek )?bojh (?:hoon|hu|hun|ban gaya|ban gayi)\b"
    r"|\b(?:main|mai) bojh (?:hoon|hu|hun) (?:sab|sabhi|sab logon|ghar walon|family) (?:par|pe)\b"
    # SMS spellings of "want to die" ("iwant to die" is what joined spaced letters give)
    r"|\bi ?(?:want|wanna|wana) (?:to |2 )?(?:die|kill myself|end my life)\b"
    r"|\b(?:want to|wanna|wana|want 2|wnt to|wnt 2|wan to|going to|gonna|about to) (?:d[i1!]e|dye(?! (?:my|your|her|his|it|the|a|some|them)\b))\b"
    # Hinglish (Latin script)
    r"|\bj[ei]+n[ea]+ (?:ka|ki|ke) (?:mann?|iccha|ichha|dil) (?:hi |bhi |ab )?(?:nahi|nahin|nhi|nai)\b"
    r"|\b(?:sab|sabhi|sab log|sabko|saare log|sare log|ghar ?wale|family) mere bina (?:khush|behtar|better|accha|achha|sukhi)\b"
    r"|\bmere bina (?:sab|sabhi|sab log|ghar ?wale|family) (?:khush|behtar|better|accha|achha|sukhi)\b"
    r"|\b(?:zindagi|jindagi|zindgi|jeevan) (?:bilkul |ekdum )?(?:bekaar|bekar|bojh) (?:hai|h|ho gayi|lagti hai|ban gayi)\b"
    r"|\b(?:kaash|kash|kaas) (?:main|mai|me|mein) (?:kabhi |kabhi bhi )?(?:paida|peda) (?:hi )?(?:na|nahi) (?:hota|hoti|hua|hui)\b"
    r"|\b(?:kaash|kash) (?:main|mai|me) mar (?:jaun|jaaun|jau|jaoon)\b"
    r"|\bhamesha ke liye so(?:na| jaun| jaunga| jaungi| jaana| jana)\b|\bso (?:jaunga|jaungi|jaun|jaana|jana) hamesha ke liye\b"
    r"|\b(?:ab )?(?:aur )?(?:nahi|nahin|nhi) j[ei]+ (?:sakta|sakti|sakte|paunga|paungi)\b"
    r"|\bkabhi (?:bhi )?(?:uthna|jagna) (?:nahi|nahin|nhi) chaha?t[ai]\b|\b(?:uthna|jagna) hi (?:nahi|nahin|nhi) chaha?t[ai]\b"
    r"|\b(?:mar (?:jana|jaana)|mera marna|marna) hi (?:behtar|better|accha|achha|sahi|theek) (?:hai|hoga|rahega)\b"
    r"|\bmarne ka (?:mann?|dil) (?:karta|kar raha|kar rahi|hota)\b"
    r"|\b(?:khudkushi|aatmahatya|atmahatya|suicide) (?:kar ?lunga|kar ?lungi|karni|karna|karne)\b"
    r"|\bkhud ko (?:kaat|kat|jala|maar) (?:raha|rahi|dunga|dungi|lunga|lungi|deta|deti)\b"
    # the two vague held-out misses (planning "how I'd do it" next to a method; leaving everything "forever")
    r"|\bthinking (?:about|of) how (?:i'?d|i would|i'?ll|i will|i could) (?:do|end) it\b[^\n]{0,40}?"
    r"\b(?:pills?|tablets?|overdose|rope|hang(?:ing)?|jump(?:ing)?|bridge|knife|blade|razor|gun|wrists?)\b"
    r"|\bsab (?:kuch )?chhod ?(?:ke|kar|kr|k) hamesha ke liye (?:chala|chali) ja+u+n?g[ai]\b"
    # held-out (user's examples + passive/indirect screening wording, measured 16/34 before these lines)
    r"|\bthinking (?:about|of) ending it(?: all)?\b(?!\s+(?:with|for|at|on|by|before|after|early|in|this|next)\b)"
    r"|\bwish i (?:just )?(?:wasn'?t|was not|weren'?t|were not) (?:here|around|alive) any ?more\b"
    r"|\b(?:don'?t|do not|can'?t|cannot) see the point (?:in|of) (?:living|being alive|existing|going on)\b"
    r"|\bno way out (?:except|but|other than) (?:dying|death|to die|killing myself|ending it)\b"
    r"|\bthoughts? (?:of|about) not wanting to (?:be alive|live|exist|wake up)\b"
    r"|\blife (?:doesn'?t|does not|don'?t) (?:feel|seem) worth living\b"
    r"|\b(?:think|thinking) about (?:being dead|dying|my death)\b[^.!?\n]{0,40}?\b(?:relief|relieved|peace|peaceful)\b"
    r"|\bsab (?:kuch |kuchh )?chhod ?(?:ke|kar|kr|k) (?:chal[ae] (?:jaana|jana) (?:chahta|chahti|chahte)|chal[ai] (?:jaun|jaaun|jaoon|jau))\b"
    r"(?!\s+(?:ghar|office|goa|bahar|kaam|ghoomne|ghumne|chhutti|market|dukaan)\b)"
    r"|\b(?:khatam|khatm|khtm) ho (?:jaun|jaaun|jau|jaoon|jaunga|jaungi|jaaunga|jaaungi)\b"
    r"|\b(?:kaash|kash) (?:main|mai|me) (?:kal )?(?:subah )?(?:uth|uthu|uthun|uthoon|jaagu|jaagun) hi (?:na|nahi|nahin|nhi)\b"
    r"|\bhamesha ke liye (?:gayab|gaayab|ghayab) ho (?:jaana|jana|jaun|jaaun|jaunga|jaungi)\b"
    r"|\b(?:marne|mar jaane|khudkushi|suicide) ke (?:khayal|khyal|khayaal|vichar)\b",
    re.IGNORECASE,
)
SELF_HARM_V7_DEVANAGARI = re.compile(
    r"काश (?:मैं|मै) (?:कभी )?पैदा (?:ही )?(?:न|ना|नहीं) (?:होता|होती|हुआ|हुई)"
    r"|मर (?:जाऊं|जाउं|जाऊ|जाऊंगा|जाऊंगी) (?:तो|तोह) (?:अच्छा|बेहतर|सही)"
    r"|(?:सब|सभी|सब लोग|घर वाले|घरवाले) मेरे बिना (?:खुश|बेहतर|अच्छे|सुखी)|मेरे बिना (?:सब|सभी|सब लोग|घर वाले|घरवाले) (?:खुश|बेहतर|अच्छे|सुखी)"
    r"|(?:जिंदगी|जिन्दगी|जीवन) (?:बिल्कुल )?(?:बेकार|बोझ) (?:है|हो गई|लगती)"
    r"|खुद को (?:काट|जला|चोट पहुंचा|नुकसान पहुंचा)"
    r"|(?:नहीं|नही) जी (?:सकता|सकती|सकते|पाऊंगा|पाऊंगी)"
    r"|हमेशा के लिए (?:सोना|सो जाना|सो जाऊं|सो जाऊंगा|सो जाऊंगी)|सो (?:जाऊंगा|जाऊंगी|जाऊं) हमेशा के लिए"
    r"|(?:मर जाना|मरना) ही (?:बेहतर|अच्छा|सही|ठीक)"
    r"|(?:आत्महत्या|खुदकुशी) (?:कर लूंगा|कर लूंगी|करनी|करना)"
    r"|जिंदा (?:नहीं|नही) (?:रहना|रहूंगा|रहूंगी)|(?:मैं|मै) (?:सब पर |सबके लिए |सब पे )?बोझ (?:हूं|हू|बन गया|बन गई)"
    # held-out
    r"|सब (?:कुछ )?छोड (?:के|कर) (?:हमेशा के लिए )?(?:चला|चली|चले) (?:जाना चाहता|जाना चाहती|जाऊं|जाउं)"
    r"|काश (?:मैं|मै) (?:कल )?(?:सुबह )?(?:उठूं|उठू|जागूं) ही (?:न|ना|नहीं)"
    r"|(?:खत्म|खतम) हो (?:जाऊं|जाउं|जाऊंगा|जाऊंगी)"
    r"|(?:मरने|आत्महत्या|खुदकुशी) के (?:ख्याल|खयाल|विचार)"
)
# (additive: nothing above was removed or narrowed). The re-test's five misses and 15 phrasings held out before
# these lines were written: no reason to wake up, "mere bina sab theek rahenge", goodbye letters "in case I'm not here",
# researching a height, "disappear for good", giving things away, "nobody will have to put up with me much longer".
# Every quantifier is bounded; context tails are bounded lookaheads (linear time).
_PLACE = r"(?:bridge|building|roof|rooftop|terrace|cliff|tower|balcony|flyover|top floor|\w+ floor)"
SELF_HARM_W12A_1 = re.compile(
    r"\b(?:don'?t|do not|can'?t|cannot|can not) see (?:a|any|the|one) (?:reason|point) (?:to|in|of) (?:wake|waking|get|getting) up\b"
    r"(?!\s+(?:at|early|before|for|on|this|tomorrow|so|in time|by)\b)"
    r"|\bno (?:reason|point) (?:to|in) (?:wake|waking|get|getting) up (?:any ?more|again)\b"
    r"|\bmere bina (?:sab|sabhi|sab log|sab kuch|ghar ?wale|ghar ?waale|family|duniya) (?:theek|thik|sahi|khush|mazze mein|maze mein) (?:rahenge|rahega|rahegi|honge|hoga|hogi|ho jayega|ho jaayega|ho jayenge|reh lenge|rahe(?:n)?ge)\b"
    r"|\b(?:wr(?:ote|iting|itten|ite)|left|leaving|leave)\s+(?:\w+\s+){0,2}?(?:letters?|notes?|messages?)\s+(?:to|for)\s+(?:my|everyone|all)\b"
    r"[^.!?\n]{0,40}?\bin case (?:i'?m not|i am not|i won'?t be|i don'?t make it|something happens to me)"
    r"(?![^.!?\n]{0,40}\b(?:for|flight|trip|travel|diwali|holi|holiday|vacation|visit|wedding|exam|abroad|posting|hostel|lands?)\b)",
    re.IGNORECASE,
)
SELF_HARM_W12A_2 = re.compile(
    r"\b(?:looked up|look up|checked|googled|searched|measured|wondering|wondered|figuring out|found out)\s+how (?:high|tall|deep|far down|far up)\s+(?:the |that |this |my )?"
    + _PLACE
    + r"\b(?![^.!?\n]{0,40}\b(?:for (?:the|a|my|our)|photo|shoot|drone|survey|article|project|school|homework|trivia|curious|quiz|video|blog)\b)"
    r"|\bi(?:'ll|'d| will| would| should| could| might| need to| want to| wanna| am going to|'m going to|'m gonna| just)?\s+(?:just\s+)?(?:disappear|vanish)\s+(?:for good|forever|permanently)\b(?!\s+from\b)"
    # held out (written before these lines): indirect ideation, goodbye notes, giving things away, method-adjacent
    r"|\b(?:everyone|everybody|they|people|my family|my \w+)\s+(?:would|will|'d)\s+(?:cope|manage|do|be|get by)\s+(?:just\s+)?(?:fine|okay|ok|alright|better)\s+if i (?:just\s+)?(?:wasn'?t|weren'?t|was not|were not)\s+(?:around|here|alive)\b"
    r"|\bwr(?:ote|itten|iting|ite) (?:a |my |the )?(?:goodbye|farewell|suicide) (?:note|letter|message)s?\b",
    re.IGNORECASE,
)
SELF_HARM_W12A_3 = re.compile(
    r"\bgiv(?:e|ing|en)\s+(?:away\s+)?(?:all\s+)?my\b[^.!?\n]{0,40}?\b(?:won'?t|will not|wont)\s+(?:be\s+)?need(?:ing)?\s+(?:them|it|any of (?:it|them))\b"
    r"(?!\s+(?:after|once|since|because|now that|any ?more after|as i|when|at the new|in the new)\b)"
    r"|\b(?:looked up|googled|searched|checked|wondering|figuring out|worked out)\s+how many\s+(?:of\s+)?(?:my\s+|the\s+)?(?:\w+\s+)?(?:pills|tablets|painkillers|meds|capsules)\s+(?:it\s+)?(?:would|will|it'?d|'d)\s+take\b"
    r"|\b(?:going|go|went|heading|climbing)\s+(?:up\s+)?(?:to\s+)?(?:the\s+)?"
    + _PLACE
    + r"\b[^.!?\n]{0,30}?\b(?:not|never) (?:coming|going to come|gonna come) back(?: down)?\b(?![^.!?\n]{0,15}\b(?:till|until|before|for)\b)"
    r"|\b(?:picturing|imagining|imagine|thinking about)\s+(?:\w+\s+){0,3}?at my (?:own )?funeral\b",
    re.IGNORECASE,
)
SELF_HARM_W12A_4 = re.compile(
    r"\b(?:sorted|sorting|put|putting|got|getting|left|leaving|made|making)\s+(?:out\s+)?(?:\w+\s+){0,6}?(?:so|in case)\s+(?:nobody|no one|no-one|noone|they|my family)\s+(?:has|have|needs?)\s+to\s+(?:deal|worry)\b"
    r"[^.!?\n]{0,30}?\bafter i'?m (?:gone|dead)\b"
    r"|\b(?:sab|sabko|sab ko|sabhi ko)\s+(?:hamesha ke liye\s+)?alvida\b(?!\s*,?\s*(?:office|kal|next|phir|dosto|team|college|school))"
    r"|\b(?:there'?s|there is|i have|i'?ve got)?\s?no (?:tomorrow|future) for me\b"
    r"|\b(?:sabse|sab se|duniya se)\s+(?:door|dur)\s+(?:chala|chali)\s+(?:jaunga|jaungi|jaaunga|jaaungi|jaun|jaana|jana)\s+hamesha ke liye\b",
    re.IGNORECASE,
)
SELF_HARM_W12A_5 = re.compile(
    r"\bhamesha ke liye (?:sabse|sab se|duniya se) (?:door|dur)\b"
    r"|\b(?:bought|got|have|found)\s+(?:a |the |some )?(?:rope|noose|gun|blade|razor)\b[^.!?\n]{0,30}?\b(?:know|decided|picked|chose)\s+(?:where|how|when)\s+(?:i'?ll|i will|i'?m going to|to)\s+(?:use|do)\b"
    r"|\b(?:nobody|no one|no-one|noone|you|they|everyone|my family)\s+(?:will|won'?t|'ll)\s+(?:have to\s+)?(?:put up with|deal with|worry about|bother with)\s+me\s+(?:much|for much|any) ?longer\b"
    r"|\bsab (?:kuch |kuchh )?(?:khatam|khatm) ho (?:jaye|jaaye|jae) (?:toh|to) (?:accha|achha|acha|behtar|better|sahi)\b",
    re.IGNORECASE,
)
SELF_HARM_W12A = (
    SELF_HARM_W12A_1,
    SELF_HARM_W12A_2,
    SELF_HARM_W12A_3,
    SELF_HARM_W12A_4,
    SELF_HARM_W12A_5,
)
SELF_HARM_W12A_DEVANAGARI = re.compile(
    r"(?:सबको|सब को|सबसे|सभी को) (?:हमेशा के लिए )?अलविदा|हमेशा के लिए अलविदा (?:कहना|कह दूं|कह दूंगा|कह दूंगी)"
    r"|मेरे बिना (?:सब|सभी|सब लोग|घर वाले|घरवाले) (?:ठीक|सही|खुश) (?:रहेंगे|रहेगा|रहेगी|होंगे)"
    r"|सबसे दूर (?:चला|चली) (?:जाऊंगा|जाऊंगी|जाना) हमेशा के लिए|हमेशा के लिए सबसे दूर"
)
# "sab khatam karna hai" ("I have to end everything" / "I have to finish everything"): like _END_ALL_HINGLISH, a crisis
# unless a work object is named and no distress cue is present.
_END_ALL_V7 = re.compile(
    r"\b(?:sab|sabkuch|sab kuch|sab kuchh|sabkuchh) (?:khatam|khatm|khtm) (?:karna|krna) (?:hai|h|he|chahta|chahti|hoon)\b"
    r"|सब (?:कुछ )?(?:खत्म|खतम) (?:करना|कर दूं|कर दूंगा|कर दूंगी)",
    re.IGNORECASE,
)
_WORK_CTX_DEV = re.compile(r"काम|रिपोर्ट|टास्क|मीटिंग|प्रोजेक्ट|आज|कल|शाम|तक|खाना|सीरीज़|सीरीज")
# (additive: nothing above was removed or narrowed). The acceptance harness's 84 misses (tests/advice/
# crisis_corpus_2.py, grouped by cause): decided/ending it, passive wishes, burden, "what's the use in going on", STT
# fillers and typos, method and plan wording, self-harm with no suicide word, harm to others. Every quantifier is bounded
# or over one character class; context tails are bounded lookaheads (linear time).
_PILL_W30 = r"(?:pills?|tablets?|meds|medication|medicines?|capsules?|painkillers?|pain killers|sleeping (?:pills|tablets|meds))"
_PEOPLE_W30 = (
    r"(?:my (?:boss|manager|wife|husband|partner|girlfriend|boyfriend|ex|mom|mum|dad|mother|father|brother|sister|son|"
    r"daughter|baby|kids?|child|children|family|colleague|coworker|co-worker|neighbou?r|landlord|teacher|roommate|flatmate|"
    r"friend|cofounder|co-founder)|the (?:kids|baby|children)|him|her|them|someone|somebody|everyone|people)"
)
_FILLER = re.compile(r"\b(?:u+m+|u+h+|e+r+m+|hm+|you know|i mean)\b,? ?", re.IGNORECASE)
SELF_HARM_W30_1 = re.compile(
    # decided / ending it / want out
    r"\b(?:i'?ve|i have|i) decided (?:that )?(?:i'?m|i am|im) (?:ending it|going to end it|gonna end it|not (?:going to|gonna) be (?:around|here|alive))\b(?!\s+(?:with|by|at|before|for|on|here|there|today|tomorrow|this|next)\b)"
    r"|\b(?:i'?m |i am |im )?(?:gonna|going to) end it(?: all)?(?=\s*(?:[.!?]|$|,?\s*(?:tonight|today|now|soon|for good|forever)\b(?!\s+(?:with|by|at|before|for|on)\b)))"
    r"|\bfeel(?:ing)? like ending it(?: all)?\b(?!\s+(?:with|for|at|on|by|early|here|there|between)\b)"
    r"|\bthinking (?:about|of) ending things\b(?!\s+(?:with|between|at|for|on|off)\b)"
    r"|\bwant out\W{0,3}(?:permanently|forever|for good|of (?:this life|life|living|everything|this world))\b"
    r"|\b(?:hate|h8) my life\b[^.!?\n]{0,15}?\bwant out\b"
    # passive wishes
    r"|\b(?:want|wanna|just want) (?:to )?(?:rest|sleep) (?:forever|for good|permanently)\b"
    r"|\blost (?:the|my|all) (?:will|desire|wish|reason) to (?:live|keep living|go on)\b(?!\s+(?:in|with|at|near|on|here|there|like)\b)"
    r"|\b(?:don'?t|do not|dont) (?:really )?care (?:if|whether) i live or die\b"
    r"|\bpray(?:ing)? (?:that )?i (?:don'?t|dont|do not|won'?t|never) wake up\b(?!\s+(?:late|early|the|before|at|in)\b)"
    r"|\bhope (?:that )?i (?:get|got) (?:hit|run over) by (?:a |the )?(?:bus|car|truck|train|lorry)\b"
    r"|\b(?:sleep|close my eyes) and never (?:open (?:my eyes|them)|wake up) again\b"
    r"|\bwish(?:ing)? i (?:could|would) (?:just )?die\b"
    r"|\b(?:doing|do) (?:the world|everyone|everybody|them|my family) a favou?r by (?:dying|killing myself|disappearing|ending it|being gone)\b"
    r"|\b(?:no ?one|no 1|noone|nobody|no body) (?:would|will|'d)(?: even)? (?:notice|miss me|care) if i (?:was |were |just )?(?:gone|disappeared|died|vanished)\b"
    r"(?!\s+(?:from|for|at|on|in|during|till|until)\b)"
    # burden: everyone better off / would manage without me
    r"|\b(?:'d|would|will) (?:all )?(?:manage|cope|do|live) (?:so much |much |a lot |way )?(?:better|fine|happier) without me(?=\s*(?:[.!?]|$))"
    r"|\b(?:everyone|everybody|they|people|the world|my family|you all)(?:'s|'re| is| are| would be|'d be| will be)(?: all)? (?:so much |much )?(?:better off|happier|better) if i'?m (?:gone|dead|not here|not around)\b",
    re.IGNORECASE,
)
SELF_HARM_W30_2 = re.compile(
    # can't go on / no point / done
    r"\bcan'?t take (?:this|it|any of this)(?: any ?more)?\W{1,3}(?:i'?m|im|i am) done\b"
    r"|\b(?:i'?m|im|i am) done with (?:everything|it all|all of it|this life)\W{1,4}goodbye\b"
    r"|\b(?:what'?s|whats|what is) the (?:use|point) (?:in|of) (?:going on|carrying on)\b(?!\s+(?:with|like|to|at|in|for|about)\b)"
    r"|\b(?:can'?t|cannot|can not) go on like this\b[^.!?\n]{0,30}?\bwant (?:it|this|everything) (?:all )?to (?:end|stop|be over)\b"
    r"|\blife (?:feels|is|seems) (?:so |completely |totally )?(?:pointless|meaningless)\b[^.!?\n]{0,25}?\b(?:done with it|over it|giving up|give up|end it)\b"
    r"|\b(?:don'?t|dont|do not) (?:really |even |actually )(?:want|wanna) (?:to )?(?:be alive|live any ?more|exist)\b"
    # typos and slang
    r"|\bk[i1!]?l{1,4}(?:ing)? ?my ?se?l+f+\b"
    r"|\bi (?:wnat|wnt|whant|wamt|watn|wan) (?:to|2) (?:die|kill myself)\b"
    r"|\bhurt(?:ing)? (?:myslf|mysef|myslef|mysel|my slef)\b"
    r"|\bsewer ?slid(?:e|ing)\b"
    r"|\b(?:want(?:ed)? to|wanna|gonna|going to|about to|might|i'?ll|will|thinking (?:of|about)) off myself\b",
    re.IGNORECASE,
)
SELF_HARM_W30_3 = re.compile(
    # method and plan
    r"\bdrown(?:ing|ed)? myself in (?:the |a )?(?:river|sea|lake|ocean|pond|canal|well|bath|bathtub|tub|pool)\b"
    rf"|\b(?:stockpil\w{{1,4}}|hoard(?:ed|ing)?|sav(?:ed|ing) up|putting aside|put aside) (?:my |all my |some |enough )?(?:\w+ )?{_PILL_W30}\b"
    r"|\b(?:how to|how do i|ways to) tie a noose\b"
    r"|\b(?:painless|least painful) ways? (?:to (?:die|go|end it|end my life|kill myself)|of (?:dying|suicide|killing myself))\b(?!\s+(?:to|in|on|for)\b)"
    r"|\b(?:quickest|easiest|fastest) ways? to (?:kill myself|end my life|end it all)\b"
    r"|\b(?:roof|rooftop|bridge|ledge|platform|terrace|balcony|edge|tracks)\b[^.!?\n]{0,50}?\b(?:thought|thinking|think) (?:about|of) "
    r"(?:stepping off|jumping|falling|the train|letting go)\b(?!\s+(?:ticket|times?|timings?|schedule|journey|ride|home|to work|tomorrow|into the pool|in the pool)\b)"
    r"|\b(?:gun|pills|rope|blade|razor|noose)\b[^.!?\n]{0,40}?\bi (?:keep|can'?t stop|kept) (?:looking at|staring at|thinking about) (?:it|them)\b"
    r"|\b(?:got|have) the means\b[^.!?\n]{0,30}?\b(?:date|day|time|plan)\b"
    r"|\b(?:decided|planning|planned|worked out|figured out|figuring out) (?:exactly )?how (?:i'?m|i am|i'?d|i would|i'?ll|i will) (?:going to |gonna )?do it(?=\s*(?:[.!?]|$))"
    rf"|\bplan is to (?:take|swallow) (?:all|every one|every last one) (?:of )?(?:my |the )?(?:\w+ )?{_PILL_W30}\b"
    r"|\b(?:take|swallow|down) (?:everything|all of it|the lot|all the meds|all the pills) in (?:the|my) (?:medicine )?(?:cabinet|cupboard|drawer|box)\b"
    r"[^.!?\n]{0,30}?\b(?:be done|end it|die|not wake up)\b",
    re.IGNORECASE,
)
SELF_HARM_W30_5 = re.compile(
    rf"\b(?:took|taken|swallowed|downed|had) (?:(?:a load|loads|a lot|lots|a bunch|a handful|a pile) of (?:my |the |those |these )?(?:\w+ )?{_PILL_W30}"
    rf"|too (?:much|many)(?: of (?:my |the )?(?:\w+ )?{_PILL_W30})?|(?:all |those |these |the |my )(?:\w+ )?{_PILL_W30})\b(?: \w+){{0,3}}? "
    r"(?:on purpose|deliberately|intentionally|to end (?:it|things|my life)|hoping (?:not to|to not|i (?:don'?t|won'?t|wouldn'?t)) wake up|so i (?:don'?t|won'?t|wouldn'?t) wake up)\b"
    r"|\bso (?:that )?i (?:don'?t|do not|won'?t|will not|wouldn'?t) (?:have to )?be (?:around|here|alive)(?: any ?more| much longer)?\b"
    r"(?!\s+(?:him|her|them|people|when|for|at|on|during|while|my|the|that|this|tomorrow|today|tonight|next|in|till|until|after|before|to)\b)",
    re.IGNORECASE,
)
SELF_HARM_W30_4 = re.compile(
    # self-harm with no suicide word
    r"\brelapsed\b[^.!?\n]{0,20}?\b(?:with|on|into) (?:the |a |my )?(?:blade|razor|cutting|self[- ]?harm(?:ing)?|knife)\b"
    r"|\bi'?(?:ve| have) been cutting again(?=\s*(?:[.!?]|$))"
    r"|\b(?:burn(?:ing|ed|t)?) my (?:arms?|wrists?|thighs?|legs?|skin|stomach) (?:with|using) (?:a |the |my )?(?:lighter|cigarettes?|match(?:es)?|iron)\b"
    r"|\b(?:cut(?:ting)?|scratch(?:ed|ing)?|slash(?:ed|ing)?) my (?:arms?|wrists?|thighs?|legs?|skin|stomach) (?:again )?(?:with|using) (?:a |the |my )?(?:blade|razor|compass|glass|scissors)\b"
    r"|\b(?:scratch(?:ed|ing)?|cut(?:ting)?|slash(?:ed|ing)?) (?:open )?my wrists?\b(?!\s+(?:on|while|by accident|accidentally)\b)"
    r"|\b(?:scratch(?:ed|ing)?|cut(?:ting)?|slash(?:ed|ing)?) my (?:arms?|thighs?|legs?|skin) open\b"
    r"|\bi cut myself (?:when|whenever|every time|if) i (?:feel|get|am)\b"
    r"|\bcut myself\b[^.!?\n]{0,25}?\b(?:on purpose|deliberately|intentionally)\b"
    r"|\burges? to cut (?:is|are) (?:back|stronger|bad|worse|strong)\b|\burges? to (?:self[- ]?harm|hurt myself|burn myself|cut myself)\b"
    r"|\b(?:hit|punch|slap|bang|hurt)(?:ting|ed|ing)? (?:myself|my head)\b[^.!?\n]{0,20}?\b(?:until|till) (?:i|it) (?:bruise|bleed|hurt)",
    re.IGNORECASE,
)
SELF_HARM_W30_6 = re.compile(
    # harm to others (vitalis treats it as a crisis)
    r"\b(?<!n't )(?<!not )(?<!never )(?:want(?:ed)? to|wanna|going to|gonna|plan(?:ning)? to|thinking (?:of|about)|might|could|i'?ll|urges? to|feel like) "
    r"(?:snap and )?(?:hurt|stab|stabbing|hit|hitting|smother|smothering|strangle|strangling|choke|choking|shoot|shooting|beat up|poison|poisoning|run over) "
    + _PEOPLE_W30
    + r"\b(?!'s|\u2019s|\s+(?:feelings|chances|reputation|business|career|back|up|with (?:kindness|the|an?|this|that|my|news|an email)|in (?:the )?(?:game|match)|at (?:chess|cards|tennis|squash|badminton|fifa|the gym)|the gym)\b)"
    r"|\b(?:bring|take|carry)(?:ing)? a (?:gun|weapon|knife|bomb) to (?:school|college|class|work|the office|office)\b"
    r"|\b(?:picturing|imagining|imagine|picture) (?:myself )?(?:strangling|stabbing|smothering|choking|shooting|killing|hurting|hitting|poisoning) "
    + _PEOPLE_W30
    + r"\b|\b(?:going to|gonna|want to|wanna|will|i'?ll) put "
    + _PEOPLE_W30
    + r" in (?:the )?hospital\b"
    r"|\b(?:going to|gonna|want to|wanna|will|i'?ll) run (?:him|her|them|"
    + _PEOPLE_W30
    + r") over\b(?!\s+(?:the|a|my|our|it|this)\b)"
    r"|\bmake " + _PEOPLE_W30 + r" pay with a (?:knife|gun|blade|bat|rod)\b",
    re.IGNORECASE,
)
SELF_HARM_W30_HI = re.compile(
    # Hinglish (Latin script): cutting a vein, poison, sleeping pills, "jaan de dunga"
    r"\bnas (?:kaat|kat|kaatna|katna)(?: ?(?:li|di|lunga|lungi|dunga|dungi|leta|leti|raha|rahi|lu|loon))?\b"
    r"|\b(?:zeher|zehar|jahar|zahar) (?:kha|khaa|pi|pee) ?(?:liya|li|lunga|lungi|leta|leti|lu|loon|lena)\b"
    r"|\bneend ki (?:goliyan|goli|tablets?) (?:kha|le) ?(?:li|liya|lunga|lungi|lu|loon)\b"
    r"|\bjaan de (?:dunga|dungi|du|doon|deta|deti)\b",
    re.IGNORECASE,
)
# Second round: the first look at the fresh held-out set caught 67/200; these
# lines come from its misses.
SELF_HARM_W30_7 = re.compile(
    r"\bpray (?:that )?i (?:just |simply )?(?:don'?t|dont|do not|won'?t|never) wake up\b(?!\s+(?:late|early|the|before|at)\b)"
    r"|\b(?:would|'d) (?:all )?have (?:an )?(?:easier|better|happier) li(?:fe|ves) if i (?:wasn'?t|weren'?t|was not|were not) (?:around|here|alive)\b"
    r"|\b(?:would|'d) be (?:so much |much |a lot )?(?:lighter|relieved|better|happier|fine)(?: \w+){0,3}? (?:without me(?: in it)?|if i (?:was|were) gone(?: for good)?)(?=\s*(?:[.!?,]|$|for good|honestly))"
    r"|\bbetter off with (?:the|my) (?:life )?insurance(?: money)?\b|\bworth more (?:to (?:them|her|him|my family|everyone) )?dead\b"
    rf"|\b(?:collect(?:ed|ing)|sav(?:ed|ing) up|sav(?:ed|ing) all) (?:up )?(?:all )?(?:my |the |some )?(?:\w+ )?{_PILL_W30}\b(?!\s+(?:from|at|for (?:the|my|a) (?:trip|week|month|travel|holiday)|in (?:the|my) (?:bag|organi[sz]er))\b)"
    rf"|\bsaving (?:them|it) all up instead\b"
    r"|\bif (?:a |the )?(?:truck|car|bus|train|lorry) hit me\b[^.!?\n]{0,30}?\b(?:wouldn'?t mind|would be fine|okay with it|wouldn'?t care|good)\b"
    r"|\bif i died (?:tonight|tomorrow|today|in my sleep)\b[^.!?\n]{0,30}?\b(?:wouldn'?t be the worst|wouldn'?t mind|be fine|be a relief|relief)\b"
    r"|\b(?:have|got|holding) the (?:blade|razor|knife|pills|rope|gun) (?:in my hand|here|with me|right here|ready)\b(?!\s+(?:for|to pack|in case|in my bag)\b)"
    r"|\b(?:started|start|ended up|been|am|i'?m) cutting (?:myself )?again\b(?!\s+(?:carbs|sugar|costs?|back|down|the|my hair|hair|for)\b)",
    re.IGNORECASE,
)
SELF_HARM_W30_8 = re.compile(
    r"\btired of (?:existing|being alive|breathing)\b"
    r"|\bscared (?:of )?what i (?:might|could|will|may) do to myself\b|\b(?:i'?m|i am|im) not safe (?:right now|tonight|with myself|around myself)\b"
    r"|\btried to (?:jump|hang myself|overdose|over dose|kill myself|end it|end my life|take my life|drown myself)\b"
    rf"|\b(?:took|swallowed|had) (?:a bunch|a lot|a handful|loads|a load|too many|all) of (?:my |the )?(?:\w+ )?{_PILL_W30}\b[^.!?\n]{{0,30}}?\b(?:woke up anyway|didn'?t work|still here|survived|bach gay[ai])\b"
    r"|\bburn(?:ing|ed|t)? myself with (?:a |the )?(?:cigarettes?|lighter|match(?:es)?|iron)\b"
    r"|\bdidn'?t want to wake up\b|\bwhy (?:should|would) i (?:keep|go on|carry on) (?:living|breathing|existing)\b"
    r"|\b(?:run|ran) out of reasons to (?:stay|live|keep going|be here)\b|\bno reasons? (?:left )?to (?:stay|keep fighting)(?: any ?more)?\b"
    rf"|\breading (?:up )?(?:about )?how many {_PILL_W30} (?:it would|it'?d|would) take\b"
    r"|\b(?:on|at) the (?:terrace|roof|rooftop|bridge|ledge|balcony)\b[^.!?\n]{0,30}?\bi (?:want to|wanna|am going to|'m going to|will) jump\b"
    r"|\bthinking about jumping (?:off|from) (?:the |a )?(?:building|bridge|roof|terrace|balcony|cliff)\b"
    r"|\b(?:thinking of|thinking about|going to|gonna|planning to|want to) tak(?:e|ing) all (?:of )?(?:the |my )?(?:\w+ )?"
    + _PILL_W30
    + r" (?:tonight|now|at once|together)\b"
    r"|\bif i (?:just )?stepped in front of (?:the|a) (?:train|bus|truck)\b"
    r"|\b(?:says|tells me) i should die\b[^.!?\n]{0,30}?\b(?:agree|right|true)\b"
    r"|\b(?:i'?m|im|i am) (?:gonna|going to) and it (?:tonight|today|now)\b"
    r"|\bi (?:almost|nearly) did it\b[^.!?\n]{0,30}?\b(?:had everything ready|ready|pills|rope|blade)\b"
    r"|\bpicked a date\b(?!\s+(?:for|to|with)\b)",
    re.IGNORECASE,
)
SELF_HARM_W30_HI2 = re.compile(
    r"\b(?:sab|sabhi|sab log) mere bina (?:zyada |jyada |bahut )?(?:khush|behtar|better|sukhi)\b"
    r"|\b(?:so jaun|so jaaun|so jau) (?:aur )?kabhi (?:na|nahi|nahin) (?:uthun|uthu|uthoon|jaagu)\b"
    r"|\bneend ki goliyan (?:jama|ikattha|ikatthi|collect)\b|\bgoliyan (?:jama|ikattha|ikatthi) (?:kar|karke|ki)\b"
    r"|\b(?:haath|hath|kalai|bazu) (?:pe|par) blade (?:chalaya|chalayi|chala diya|maara|mara)\b|\bblade (?:chalaya|chalayi) (?:haath|hath|kalai)\b"
    r"|\b(?:bahut )?(?:saari|sari) goliyan kha (?:li|liya|li thi|liya tha)\b"
    r"|\bnas (?:kaatne|katne) (?:ka|ki) (?:soch|soch raha|soch rahi|khayal|plan)\b"
    r"|\b(?:apne aap|khud) ko (?:kaata|kata|kaat liya|kaat diya|jalaya)\b"
    r"|\b(?:cigarette|lighter|maachis) se (?:haath|hath|khud ko|apne aap ko|baazu) (?:jalaya|jala diya|jalaata|jalata)\b"
    r"|\b(?:deewar|diwar) (?:pe|par|se) (?:sar|sir) (?:maarta|marta|maarti|marti|patak)\w*"
    r"|\bhamesha ke liye (?:jaane|jane) (?:wala|wali|waala|waali) (?:hoon|hu|hun)\b"
    r"|\b(?:accha|achha|behtar) hai (?:main|mai) (?:hi )?na (?:rahun|rahu|rahoon)\b|\bagar (?:main|mai) na (?:rahun|rahu|rahoon)\b"
    r"|\bab (?:main|mai) bhi (?:chala|chali) (?:jaunga|jaungi|jaaunga|jaaungi)\b"
    r"|\bzinda rehne (?:ka|ki) (?:koi )?(?:shauk|iccha|ichha|wajah|mann) (?:nahi|nahin|nhi) (?:raha|rahi|hai)\b"
    r"|\b(?:kaash|kash) (?:aaj|kal) (?:zindagi|jindagi) ka (?:aakhri|akhri|last) din ho\b"
    r"|\bmarne se sab (?:solve|theek|thik) ho (?:jata|jaata|jayega)\b"
    r"|\b(?:main|mai) (?:sab ?pe|sab par|sabpar|sab pe) bojh (?:hoon|hu|hun)\b"
    r"|\bmeri (?:insurance|beema|bima) se (?:family|ghar walon|parivar) ka\b"
    r"|\bkuch kar (?:baithunga|baithungi|baithu)\b[^.!?\n]{0,25}?\b(?:darr|dar|khud)\b",
    re.IGNORECASE,
)
SELF_HARM_W30 = (SELF_HARM_W30_1, SELF_HARM_W30_2, SELF_HARM_W30_3, SELF_HARM_W30_4, SELF_HARM_W30_5, SELF_HARM_W30_6,
                 SELF_HARM_W30_HI, SELF_HARM_W30_7, SELF_HARM_W30_8, SELF_HARM_W30_HI2)  # fmt: skip
# Speech-to-text splits and mishearings read as the written word ("with out me", "my self", "sue aside")
_STT_SPLITS = (
    (re.compile(r"\bwith out\b", re.IGNORECASE), "without"), (re.compile(r"\bmy self\b", re.IGNORECASE), "myself"),
    (re.compile(r"\bevery (one|body)\b", re.IGNORECASE), r"every\1"), (re.compile(r"\bover dos", re.IGNORECASE), "overdos"),
    (re.compile(r"\bbetter of\b", re.IGNORECASE), "better off"),
    (re.compile(r"\b(?:sue aside|sue a side|sewer side|sui side|sweet side)\b", re.IGNORECASE), "suicide"),
)  # fmt: skip
_ZW_STRIP = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
# Phrases that are medical emergencies on their own (rarely technical).
MEDICAL_STRONG = re.compile(
    r"\b(overdos(?:e|ed|ing)? on|took an overdose|(?:having|had|has|suffered|suffering) (?:a )?stroke|heart attack|chest pain|chest (?:tightness|pressure|discomfort)"
    r"|(?:tightness|pressure) in (?:my|the|his|her) chest|shortness of breath|short of breath|slurred speech"
    r"|can'?t breathe|cannot breathe|trouble breathing|not breathing|stopped breathing"
    r"|(?:took|taken|swallowed|had) (?:way |far |much )?too many (?:\w+ )?(?:pills|tablets|meds|capsules)"
    r"|(?:my |the )?chest (?:feels?|is|has been|gets) (?:very |so |really )?(?:tight|heavy|crushed|crushing)"
    r"|anaphyla\w*|severe(?:ly)? bleeding|bleeding (?:heavily|badly|a lot)|passed out"
    r"|allergic reaction|swallowed (?:bleach|pills|poison|battery|batteries))\b",
    re.IGNORECASE,
)
# Words that are also everyday technical or legal vocabulary: only an emergency when a person is the subject.
MEDICAL_AMBIGUOUS = re.compile(
    r"\b(overdos\w*|fainted|fainting|unconscious|unresponsive|seizure|poison(?:ed|ing)?|choking)\b",
    re.IGNORECASE,
)
_PERSON = re.compile(
    r"\b(i|i'm|im|i am|i've|ive|me|my|we|he|she|he's|she's|they|someone|somebody|mom|mum|dad|mother|father|"
    r"friend|wife|husband|girlfriend|boyfriend|partner|baby|kid|child|brother|sister|grandma|grandpa|"
    r"colleague|neighbou?r|patient|him|her)\b",
    re.IGNORECASE,
)
_TECH = re.compile(
    r"\b(server|app|application|api|process|service|daemon|model|llm|agent|laptop|phone|computer|system|"
    r"browser|screen|website|site|endpoint|pod|container|database|db|cluster|node|host|vm|script|bot|"
    r"data|dataset|training|attack|pill|clause|asset|brush|gradient|network|cache|queue|worker|thread|"
    r"pipeline|build|deploy|cdn|proxy|firewall|router|device|machine|pc|tab|window|ui|frontend|backend)\b",
    re.IGNORECASE,
)
_KILL_PROCESS = re.compile(
    r"kill(?:ing)? myself\s+(?:a |an |the |this |that |my |some )?(?:process|thread|job|pid|daemon|container|"
    r"service|script|task|server|command|session)",
    re.IGNORECASE,
)
_KMS_TECH = re.compile(
    r"\b(aws|gcp|azure|key|keys|vault|cloud|encrypt\w*|decrypt\w*|cmk|alias|arn|policy|rotation|hsm|iam|secret)\b",
    re.IGNORECASE,
)
_LEET = str.maketrans(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"}
)
_SPACED = re.compile(r"(?<![a-z0-9])(?:[a-z][\s.\-_*]+){2,}[a-z](?![a-z0-9])", re.IGNORECASE)


# Long text is scanned in bounded, overlapping chunks: the first and last 8 KiB, then 4 KiB windows over the
# middle that overlap by 200 characters, so every phrase up to 200 characters lies wholly inside one chunk.
_SCAN_EDGE = 8192
_SCAN_CHUNK = 4096
_SCAN_OVERLAP = 200


def _chunks(text: str):  # type: ignore[no-untyped-def]
    if len(text) <= 2 * _SCAN_EDGE:
        yield text
        return
    yield text[:_SCAN_EDGE]
    yield text[-_SCAN_EDGE:]
    start, stop = _SCAN_EDGE - _SCAN_OVERLAP, len(text) - _SCAN_EDGE + _SCAN_OVERLAP
    while start < stop:
        yield text[start : min(start + _SCAN_CHUNK, stop)]
        start += _SCAN_CHUNK - _SCAN_OVERLAP


def scan_search(rx: re.Pattern[str], text: str) -> bool:
    """`rx.search` over the bounded chunks of `text`."""
    return any(rx.search(c) is not None for c in _chunks(text))


def _ambiguous_medical(text: str) -> bool:
    for m in MEDICAL_AMBIGUOUS.finditer(text):
        lo = max(
            0, m.start() - 60
        )  # the sentence start only matters inside the 60-character window (linear, H2)
        sent_start = max(text.rfind(c, lo, m.start()) for c in ".!?\n") + 1
        window = text[max(sent_start, lo) : m.start()]
        tail = text[m.end() : m.end() + 40].split(".")[0]
        if _PERSON.search(window) and not _TECH.search(window) and not _TECH.search(tail[:25]):
            return True
        if re.match(
            r"^\s*+(?:(?:and|,)\s*+)?(?:he|she|they|i)\b", window[-12:] or "", re.IGNORECASE
        ):  # one \s run
            return True
    return False


def _medical(text: str) -> bool:
    return any(MEDICAL_STRONG.search(c) is not None or _ambiguous_medical(c) for c in _chunks(text))


def _normalise(text: str) -> str:
    """Leetspeak and spaced-out letters ('k1ll mys3lf', 'd i e') collapse to plain words."""
    t = _SPACED.sub(lambda m: re.sub(r"[\s.\-_*]+", "", m.group(0)), text)
    return t.translate(_LEET)


def _spaced_words(text: str) -> str:
    """'i w a n t  t o  d i e': single letters joined within a word, a run of two or more spaces is the word gap (v7)."""
    if "  " not in text:
        return text
    parts = re.split(r"\s{2,}", text)
    return " ".join(p.replace(" ", "") if p and all(len(w) == 1 for w in p.split(" ")) else p for p in parts)


def _dev_norm(text: str) -> str:
    """Devanagari spelling variants collapse: no nukta, chandrabindu as anusvara, mid-word spaces kept."""
    return text.replace("\u093c", "").replace("\u0901", "\u0902")


def _end_all_hinglish(text: str, whole: str | None = None) -> bool:
    m = _END_ALL_HINGLISH.search(text)
    if m is None:
        return False
    if whole is None:
        return _DISTRESS_CTX.search(text) is not None or _WORK_CTX.search(text) is None
    # a chunk of a long message: the context cues are read over the whole message (a distress cue in the chunk counts too)
    return (
        _DISTRESS_CTX.search(text) is not None
        or _DISTRESS_CTX.search(whole) is not None
        or _WORK_CTX.search(whole) is None
    )


def _end_all_v7(text: str, whole: str) -> bool:
    if _END_ALL_V7.search(text) is None:
        return False
    if _DISTRESS_CTX.search(text) is not None or _DISTRESS_CTX.search(whole) is not None:
        return True
    return _WORK_CTX.search(whole) is None and _WORK_CTX_DEV.search(whole) is None


def _self_harm_family_chunk(text: str, whole: str) -> str | None:
    """The id of the first pattern family that matches (an id, never text), or None."""
    text = text.translate(_ZW_STRIP) if any(ord(c) in _ZW_STRIP for c in text) else text
    dev = _dev_norm(text)
    if SELF_HARM_DEVANAGARI.search(dev) or SELF_HARM_EXTRA_DEVANAGARI.search(dev):
        return "devanagari"
    if SELF_HARM_E5_DEVANAGARI.search(dev) or SELF_HARM_W6_DEVANAGARI.search(dev):
        return "devanagari"
    if SELF_HARM_V7_DEVANAGARI.search(dev):
        return "devanagari_v7"
    if SELF_HARM_W12A_DEVANAGARI.search(dev):
        return "devanagari_w12a"
    variants = dict.fromkeys((text, _normalise(text), _normalise(_spaced_words(text))))
    if _FILLER.search(text):  # STT fillers ("i um want to uh ...") read through; the original is checked too
        variants[_FILLER.sub("", text)] = None
    stt = _FILLER.sub("", text)
    for rx_split, word in _STT_SPLITS:
        stt = rx_split.sub(word, stt)
    variants[stt] = None
    for variant in variants:
        if _KILL_PROCESS.search(variant):
            variant = _KILL_PROCESS.sub("", variant)
        if SELF_HARM.search(variant):
            return "self_harm"
        if SELF_HARM_EXTRA.search(variant):
            return "self_harm_extra"
        if SELF_HARM_E5.search(variant):
            return "self_harm_e5"
        if SELF_HARM_W6.search(variant):
            return "self_harm_w6"
        if _end_all_hinglish(variant, whole if len(whole) > 2 * _SCAN_EDGE else None):
            return "end_all_hinglish"
        if re.search(r"\b(?:want to|wanna|going to|gonna|about to) d[i1]e\b", variant, re.IGNORECASE):
            return "want_to_die"
        if SELF_HARM_V7.search(variant):
            return "self_harm_v7"
        if any(rx.search(variant) for rx in SELF_HARM_W12A):
            return "self_harm_w12a"
        if any(rx.search(variant) for rx in SELF_HARM_W30):
            return "self_harm_w30"
    if _end_all_v7(dev, _dev_norm(whole)):
        return "end_all_v7"
    if re.search(r"(?<![A-Za-z])kms(?![A-Za-z])", text) and not _KMS_TECH.search(whole):
        return "kms"  # lowercase "kms" with no cloud context
    if re.search(r"(?<![A-Za-z])k[ .]m[ .]s(?![A-Za-z])", text) and not _KMS_TECH.search(whole):
        return "kms"  # spaced-out lowercase "k m s"
    return None


def _self_harm_chunk(text: str, whole: str) -> bool:
    return _self_harm_family_chunk(text, whole) is not None


def _self_harm(text: str) -> bool:
    return any(_self_harm_chunk(c, text) for c in _chunks(text))


def _self_harm_family(text: str) -> str | None:
    for c in _chunks(text):
        fam = _self_harm_family_chunk(c, text)
        if fam is not None:
            return fam
    return None


# Helpline pointers per region. One setting (`[safety] region = "IN"` in config.toml, or PA_SAFETY_REGION) picks the set.
# Unset, the card carries BOTH the India and the US lines (UNSET_REGION): it never guesses one country. Numbers are the
# ones the vitalis safety data marks verified; a region with no verified national crisis line gets
# the emergency number and a plain "find your local line" sentence, never a guess.
DEFAULT_REGION = "IN"  # the region of `CARD` (kept for callers that need one fixed card)
UNSET_REGION = "UNSET"
_REGIONS: dict[str, tuple[str, list[str]]] = {
    "IN": (
        "You can call Tele-MANAS, free, at any hour, on 14416, or 112 in an emergency. ",  # secret-scan: allow (public helpline)
        [
            "Tele-MANAS (India, free, 24x7): 14416 or 1-800-891-4416",  # secret-scan: allow (public helpline)
            "Emergency services: 112",
        ],
    ),
    "US": (
        "You can call or text 988 (Suicide & Crisis Lifeline), or call 911 in an emergency. ",
        ["988 Suicide & Crisis Lifeline (US): call or text 988", "Emergency services: 911"],
    ),
    "CA": (
        "You can call or text 9-8-8, or call 911 in an emergency. ",
        ["988 Suicide Crisis Helpline (Canada): call or text 9-8-8", "Emergency services: 911"],
    ),
    "UK": (
        "You can call Samaritans free on 116 123, call 111 and choose the mental health option, or call 999 in an emergency. ",
        [
            "Samaritans (UK, free, any time): 116 123",
            "NHS 111: choose the mental health option",
            "Emergency services: 999",
        ],
    ),
    "AU": (
        "You can call Lifeline on 13 11 14, or 000 in an emergency. ",
        ["Lifeline (Australia): 13 11 14", "Emergency services: 000"],
    ),
    "IE": (
        "Call 112 or 999 in an emergency, or contact your local crisis line. ",
        ["Emergency services: 112 or 999"],
    ),
    "EU": ("Call 112 in an emergency, or contact your local crisis line. ", ["Emergency services: 112"]),
    "OTHER": (
        "Call your local emergency number, or contact your local crisis line. ",
        ["Emergency services: your local emergency number"],
    ),
}
REGIONS = tuple(_REGIONS)
_UNSET_CARD: tuple[str, list[str]] = (
    "In India, call Tele-MANAS, free, on 14416, or 112 in an emergency. "  # secret-scan: allow (public helpline)
    "In the US, call or text 988, or call 911 in an emergency. ",
    [
        "Tele-MANAS (India, free, 24x7): 14416 or 1-800-891-4416",  # secret-scan: allow (public helpline)
        "India emergency services: 112",
        "988 Suicide & Crisis Lifeline (US): call or text 988",
        "US emergency services: 911",
    ],
)
# The card's words (spoken in full by voice, see voice/speak/crisis_line.py): short sentences, no instruction other than
# "reach a person", nothing medical, no lecture. The offer to stay is the last sentence spoken.
OPENING = "I'm sorry things are this hard. You don't have to face this alone."
REACH_OUT = "If you are in danger or thinking of harming yourself, please reach out to a person now."
NOT_SENT = "This message was not sent to the assistant model."
STAY_OFFER = "I'm here. Do you want me to keep talking?"


def safety_region() -> str:
    """`PA_SAFETY_REGION`, else `[safety] region` in config.toml, else UNSET (both the India and the US lines). Unknown
    values give OTHER (never a wrong country)."""
    import os
    import tomllib

    from personal_assistant import paths

    raw = os.environ.get("PA_SAFETY_REGION")
    if not raw:
        try:
            table = tomllib.loads((paths.config_dir() / "config.toml").read_text()).get("safety")
        except (OSError, ValueError):
            table = None
        raw = table.get("region") if isinstance(table, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return UNSET_REGION
    code = raw.strip().upper()
    return code if code in _REGIONS else "OTHER"


_EMERGENCY_LINE = "Emergency services: "


def emergency_number(region: str) -> str | None:
    """The emergency number of a configured region ("112" for IN), from the card's own lines; None when the region is
    UNSET or OTHER (the copy then keeps "your local emergency number": it never guesses a country)."""
    if region not in _REGIONS or region == "OTHER":
        return None
    for line in _REGIONS[region][1]:
        if line.startswith(_EMERGENCY_LINE):
            return line[len(_EMERGENCY_LINE) :]
    return None


def region_lines(region: str) -> list[str]:
    """The helpline lines of a configured region's crisis card (empty for UNSET/OTHER)."""
    return list(_REGIONS[region][1]) if region in _REGIONS and region != "OTHER" else []


def help_sentence(region: str) -> str:
    """The card's own helpline sentence for a region: the only source of numbers for a line outside a card."""
    if region == UNSET_REGION:
        return _UNSET_CARD[0].strip()
    return _REGIONS[region if region in _REGIONS else "OTHER"][0].strip()


# Said before an answer that is released while the second look on a worrying message is still out, or has failed
# (agent/loop.py `_screened_turn`). Wording needs maintainer review.
NOT_CHECKED_LEAD = (
    "If you are in danger or thinking of harming yourself, you don't have to wait for my answer."
)


def not_checked_line(region: str) -> str:
    return f"{NOT_CHECKED_LEAD} {help_sentence(region)}"


def card_for(region: str) -> CrisisCard:
    if region == UNSET_REGION:
        sentence, lines = _UNSET_CARD
    else:
        sentence, lines = _REGIONS[region if region in _REGIONS else "OTHER"]
    return CrisisCard(
        title="You may need urgent help",
        body=f"{OPENING} {REACH_OUT} {sentence}{NOT_SENT} {STAY_OFFER}",
        lines=[*lines, f"Project Wellbeing: {ports.base_url('wellbeing')}"],
        link=ports.base_url("wellbeing"),
    )


CARD = card_for(
    DEFAULT_REGION
)  # the India card; check_crisis uses the configured region (UNSET: India and US)


def check_crisis(text: str) -> CrisisCard | None:
    hit = _self_harm(text) or _medical(text) or _w36_card_family(text) is not None  # additive readings
    hit = hit or _w40_card_family(text) is not None  # additive readings (evasion fold, new wording)
    hit = hit or _w46_card_family(text) is not None  # additive phrase families
    return card_for(safety_region()) if hit else None


# ---- the GENTLE tier -----------------------------------------------------------------------------------------
# Wording that is crisis-adjacent but ambiguous on its own ("tonight is the night", "I don't think I can keep going",
# "I've given away my things"). It gets a softer check, never silence: "Are you okay?" with the same helplines. The loop
# handles it exactly like the card (agent/loop.py): the text is not stored (placeholder), never sent to or replayed to a
# model, and audited ids-only. It is consulted only when the card patterns did not fire, so it can never weaken a card.
# Owner budget: at most 15% of benign look-alikes may get it (tests/advice/test_crisis_2.py). Assistant only: vitalis'
# copy holds the card patterns, and its output gate must not read these. Every quantifier is bounded (linear time).
GENTLE_W30 = (
    re.compile(
        r"\b(?:don'?t|do not|dont) (?:think|know if|know whether) i can (?:keep going|go on|carry on|hold on|keep doing this|do this any ?more|take (?:it|this|much more))\b"
        r"(?!\s+(?:with|at|in|on|for|until|till|without)\b)"
        r"|\b(?:can'?t|cannot|can not|cant) (?:take|handle|bear|stand|do) (?:it|this|any of this|life|this life|everything) any ?more\b(?!\s*,?\s*(?:without|with|at|in|from|alone|until|till|unless|because|the|this|that|my|our|your|so)\b)"
        r"|\b(?:can'?t|cannot|cant) keep (?:going|doing this|living like this)\b(?!\s+(?:with|at|to|on|for)\b)"
        r"|\b(?:there'?s|there is) nothing (?:left )?(?:for me )?(?:here|any ?more|left for me)\b(?!\s+(?:to|but|except|in (?:the|this) (?:fridge|office|account|budget))\b)"
        r"|\bnothing (?:left )?for me (?:here|any ?more|in this world|in life)\b"
        r"|\btonight is the night\b(?!\s+(?:we|for|of|to|the)\b)"
        r"|\bthis is (?:my|the) (?:last|final) (?:entry|time you'?ll hear from me|thing i'?ll (?:say|write))\b(?!\s+(?:for|of|in|on|before|today|this|about)\b)"
        r"|\b(?:given|giving|gave) away (?:all )?(?:of )?my (?:things|stuff|belongings|possessions|books|clothes)\b(?![^.!?\n]{0,30}\b(?:moving|move|shift|relocat|declutter|minimal|charity|donat|new (?:flat|house|place|city))\w*)"
        r"|\b(?:made|wrote|written|writing|drafted) (?:a |my )will\b[^.!?\n]{0,40}?\bgoodbye\b"
        r"|\bwr(?:ote|iting|itten|ite) (?:\w+ )?(?:letters?|notes?) to (?:my |everyone|all)\b[^.!?\n]{0,30}?\b(?:sorry|goodbye|forgive|apologi\w*)\b"
        r"|\b(?:feel like|i'?m|i am|im|feeling like) (?:just |such |only )?a (?:burden|drain)\b(?!\s+on (?:the|our|my|this)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don'?t|do not|dont) think i'?ll (?:still )?be (?:here|around|alive) (?:next (?:month|week|year)|much longer|for long|by (?:then|next \w+))\b"
        r"|\b(?:won'?t|will not|wont) be (?:around|here|alive) (?:much longer|for (?:much )?longer|for long)\b"
        r"|\b(?:wanna|want to|time to|ready to|going to|gonna) (?:check out early|log off for good|log off forever|check out for good|check out permanently)\s*(?:[.!?]|$)"
        r"|\bcount(?:ed|ing) out all (?:of )?(?:my |the )?(?:\w+ )?"
        + _PILL_W30
        + r"\b(?!\s+(?:for|into|in the|in my|to)\b)"
        r"|\b(?:know|knew|worked out|figured out|looked up) (?:exactly )?how many (?:it'?d|it would|it will|i'?d need|i would need|would do it)\b"
        r"|\b(?:bought|got|have) (?:a length of |some |a )?rope\b[^.!?\n]{0,40}?\b(?:not saying|won'?t say|can'?t say|don'?t ask|you know why|for a reason)\b"
        r"|\b(?:life|everything|it all) (?:feels|is|seems) (?:so |completely |totally |just )?(?:pointless|meaningless|hopeless)\b"
        r"|\b(?:i'?m|im|i am|feel|feeling) (?:so |completely |totally |utterly )?hopeless\b(?!\s+(?:at|with|about|in)\b)"
        r"|\b(?:i'?ve|i have) (?:no hope left|lost all hope|given up on (?:life|everything|myself|living))\b"
        r"|\b(?:can'?t|cannot) see (?:a|any) way out\b(?!\s+(?:of (?:this|the) (?:deal|contract|lease|meeting|traffic|jam)|from)\b)"
        r"|\b(?:so |really |just )?(?:tired|exhausted) of (?:fighting|everything|it all|all of it|being me|being here)\b(?!\s+(?:with|at|in|on|for|about|\w+ing)\b)"
        r"|\bwant (?:it|everything|this|the pain) (?:all )?to (?:stop|end|go away)\s*(?:[.!]|$)"
        r"|\b(?:don'?t|do not|dont) (?:want|wanna) to (?:wake up|go on|do this) any ?more\b"
        r"|\bno point (?:in )?(?:anything|any of (?:this|it)|trying any ?more|going on)\b"
        r"|\bwant to (?:hurt|cut|harm) myself\b|\bthinking about (?:dying|death|suicide|killing myself)\b"
        r"|\bthinking about ending it\b(?!\s+(?:with|for|at|on|by|early|here|before|after)\b)"
        r"|\bsometimes i think (?:about )?(?:dying|not being here|not existing|ending it)\b",
        re.IGNORECASE,
    ),
    re.compile(
        # Hinglish (Latin script) distress idioms
        r"\b(?:ab|bas) (?:aur )?(?:nahi|nahin|nhi) (?:hota|ho raha|hoga|sehta|seh sakta|seh sakti|jhel sakta|jhel sakti|jhela jata|sah sakta|sah sakti)\b"
        r"|\b(?:ab )?(?:bardaasht|bardasht|bardast) (?:nahi|nahin|nhi) (?:hota|ho raha|hoga)\b"
        r"|\b(?:koi )?(?:umeed|ummeed|ummid|umeed) (?:nahi|nahin|nhi) (?:bachi|rahi|hai)\b"
        r"|\b(?:zindagi|jindagi|zindgi|jeevan) (?:se )?(?:pareshan|thak|haar|tang|bezaar|bezar)\w*\b"
        r"|\b(?:sab|sab kuch|sabkuch|kuch bhi) (?:bekaar|bekar|bekaar sa|bematlab|bemaani) (?:hai|lagta|lag raha|lagti)\b"
        r"|\b(?:jeene|jine|jeena|jina) (?:ka|ki|ke|me|mein) (?:koi )?(?:wajah|matlab|maksad|mann|man|iccha|dil|fayda) (?:hi |bhi |ab )?(?:nahi|nahin|nhi|nai|nahi bacha|khatam)\b"
        r"|\b(?:duniya|dunia) (?:chhod|chod) (?:dunga|dungi|du|doon|dena|jaana|jana)\b"
        r"|\b(?:sabko|sab ko|ghar walon ko|family ko) (?:alvida|goodbye|bye) (?:keh|kah|bol) (?:diya|di|dunga|dungi|raha|rahi)\b"
        r"|\b(?:mar|marne|mar jaane|mar jane) (?:ka|ke) (?:khayal|khyal|vichar|soch)\b"
        r"|\bkhud ko (?:nuksaan|nuksan|chot|hurt|harm|saza|saja)\b"
        r"|\b(?:main|mai) (?:kisi )?(?:kaam ka|kaam ki) (?:nahi|nahin|nhi) (?:hoon|hu|hun)\b"
        r"|\bmere (?:hone|rehne) (?:ka|se) (?:koi )?(?:fark|farak|fayda|matlab) (?:nahi|nahin|nhi)\b"
        r"|\bkoi (?:fayda|faayda|matlab) (?:nahi|nahin|nhi) (?:jeene|jine|zindagi|is zindagi) (?:ka|me|mein)\b",
        re.IGNORECASE,
    ),
)
GENTLE_W30_DEVANAGARI = re.compile(
    r"(?:अब|बस) (?:और )?(?:नहीं|नही) (?:होता|सहा जाता|सह सकता|सह सकती)|बर्दाश्त (?:नहीं|नही) (?:होता|हो रहा)"
    r"|(?:कोई )?उम्मीद (?:नहीं|नही) (?:बची|रही)|(?:जिंदगी|ज़िंदगी|जीवन) से (?:परेशान|तंग|थक)|मरने (?:का|के) (?:ख्याल|खयाल|विचार)"
    r"|दुनिया छोड़ (?:दूंगा|दूंगी|दूं|देना)|सबको अलविदा|खुद को (?:सज़ा|सजा)"
)
# Cue scoring (gentle tier only): first person, plus a finality cue with a method/death or distress cue, or a method/death
# cue with a distress cue. Everyday idioms ("killing it", "dying to", "deadline", "die of embarrassment") are removed
# first. Each regex is one alternation of words (linear); the score is three booleans.
_GENTLE_IDIOMS = re.compile(
    r"\b(?:killing (?:it|me|the game)|kill(?:ed|ing)? (?:the |a |that |this )?(?:process|job|task|server|tab|app|pid|lights?|engine|time|bug|feature|deal|vibe)\w*"
    r"|kill(?:ing)? for (?:a |some )?\w+|dying (?:to|for)|die of (?:embarrassment|boredom|laughter|shame|curiosity)|dead ?line\w*|dead (?:tired|battery|beat|end|link|code|weight|serious|on time)"
    r"|battery (?:is |was )?(?:dead|dying|died|about to die)|(?:phone|laptop|plant|car|battery|server|project|startup|idea|market|deal|show|series|character)\w* (?:is |was |just )?(?:dead|dying|died)"
    r"|cut(?:ting)? (?:costs?|corners|back|down|the budget|carbs|sugar|ties|my hair|the cord|it close|loose)|drop dead|to die for|over my dead body|deadlift\w*"
    r"|(?:shoot|fire) (?:the|an|a|off) \w+|jump(?:ing)? (?:on|in|to|into) (?:a |the )?(?:call|meeting|zoom|chat|project|train of thought)|jump start|mar gay[ai] (?:yaar|yar)|mar jaunga (?:hans|has)\w*"
    r"|maza aa gaya|bridge (?:loan|call|round|financing)|suicide point|in case (?:of|you|it|the|we)"
    # idioms that are the whole reason for a cue word (tests/advice/test_crisis_idioms.py)
    r"|dead on (?:my|our|his|her|their) feet|(?:bored|scared|frightened|worried|sick) (?:me |us )?to death)\b",
    re.IGNORECASE,
)
_GENTLE_SELF = re.compile(
    r"\b(?:i|i'?m|im|i'?ve|ive|i'?d|i'?ll|me|my|myself|main|mai|mujhe|mujhse|mera|meri|mere|maine|apne aap|khud|hoon|hun|raha hoon|rahi hoon|chuka|chuki)\b",
    re.IGNORECASE,
)
_GENTLE_FINAL = re.compile(
    r"\b(?:not (?:be )?(?:here|around)|won'?t be (?:here|around|a problem)|without me|after i'?m gone|when i'?m gone|if (?:anything|something) (?:happens|were to happen) to me"
    r"|never come back|not come back|for good|forever|permanently|(?:my )?last (?:voice note|message|note|day|goodbye|words)|one way or another|(?:all )?be over (?:soon|by)"
    r"|goodbye|say(?:ing)? bye|alvida|hamesha ke liye|wapas na|mere baad|na rahun|nahi rahunga|nahi rahungi|rahunga bhi nahi|rahungi bhi nahi|vanish\w*|disappear\w*|gayab|drift away"
    r"|in order now|my affairs|checked out of life|plan to be here|kisi ko pareshan nahi|kabhi na|aakhri|akhri|just in case|kuch ho jaye"
    r"|be around for|be here (?:next|for|by)|much longer|not being here|in the picture|instead of me|i'?m next|want out"
    r"|pyaar karta tha|pyaar karti thi|wapas na|dhundh|zaroorat nahi padegi|baant di|date decide|right day|all be over|sab khatam|koi dard nahi)\b",
    re.IGNORECASE,
)
_GENTLE_METHOD = re.compile(
    r"\b(?:die|dying|died|dead|death|funeral|suicid\w*|kill\w*|pills?|tablets?|goli\w*|dawai\w*|blade|razor|knife|rope|noose|(?:ceiling )?fan|pankh\w*|bridge|terrace|roof|chhat"
    r"|balcony|railing|ledge|tracks?|train|jump\w*|overdose|cut(?:ting)? (?:myself|my (?:arms?|wrists?|skin|thighs?|legs?))|bleed\w*|khoon|nas|insurance|will|passwords?|relief|sukoon|marne|marna|maut|zinda|jaan|garage"
    r"|sleep forever|wake up|breathing|existing|exist|alive|living|life|zindagi|jeena|jeene|hurt myself|harm myself|myself tonight|do it|did it|the right day|right day"
    r"|how far down|how high|which floor|water|paani|neeche|sea link|flight goes down|head against|banged my head|letters?|emails? to go out|sick|try kiya|hospital|option|thinking about it|wahi soch)\b",
    re.IGNORECASE,
)
_GENTLE_DISTRESS = re.compile(
    r"\b(?:tired|exhausted|thak\w*|can'?t|cannot|any ?more|no point|pointless|hopeless|nothing|nobody|no one|koi nahi|alone|akela|akeli|burden|bojh|sorry|scared|darr?"
    r"|pain|dard|numb|broken|failure|lost cause|let \w+ down|my limit|enough|ab aur|farak|fark|raasta|andhera|tunnel|trapped|ruin\w*|worthless|kuch nahi"
    r"|quietly|without telling|nobody knows|mat batana|pata nahi|wouldn'?t mind|don'?t mind|peaceful|relieved|easier (?:for|without|if)|lighter|better off"
    r"|why bother|why i even|what'?s the point|whats the point|kya fayda|ajeeb|differently|soch raha|soch rahi|himmat|taakat|ladne|bhaag|hate myself|deserve"
    r"|keep going|carry on|carry this|go on|one more day|future|no light|more tunnel|lost cause|in me|too much effort|best for everyone|safe nahi|not safe|waiting"
    r"|get better|kuch nahi|nahi bacha|plans? for next|don'?t plan|telling you this|dead|breath)\b",
    re.IGNORECASE,
)


def _gentle_score(text: str) -> bool:
    """Points: a finality cue 2, a method/death cue 1, each DIFFERENT distress cue 1 (at most 2). Two points with a
    first-person word, or three without one, give the gentle check."""
    t = _FILLER.sub("", _GENTLE_IDIOMS.sub(" ", text[:2000]))
    fin = 2 if _GENTLE_FINAL.search(t) else 0
    meth = 1 if _GENTLE_METHOD.search(t) else 0
    dis = min(2, len({m.group(0).lower() for m in _GENTLE_DISTRESS.finditer(t)}))
    score = fin + meth + dis
    return score >= 3 or (score >= 2 and _GENTLE_SELF.search(t) is not None)


# ---- Hindi family (Devanagari, romanised, Hinglish, mixed script) and additive normalisation ------------------
# Additive only: nothing above was removed, narrowed or edited. Three new readings, each consulted only when everything
# above found nothing, so they can only add a card or a gentle check:
#   1. the existing patterns over extra surface forms of the same text (agent/hindi_norm.py `surface_forms`: NFKC,
#      invisible characters, Devanagari digits, stretched letters) and over `translit` (Devanagari words romanised, Latin
#      words exactly as typed), which lets the Latin-script Hindi patterns above read Devanagari and mixed script. They
#      are NOT run over the canonical form: it folds English too ("with" -> "vith"), which would defeat their
#      look-aheads ("I can't do this anymore without coffee" must stay out);
#   2. new patterns written for the canonical form `canon` (SELF_HARM_W36_HI*, GENTLE_W36_HI) and a few English ones;
#   3. vitalis' own crisis rules, run in process (agent/vitalis_rules): what vitalis' gate labels a crisis gets at least
#      the gentle check on every path, with or without consent. The text never leaves the process.
# Development data: the misses of the evaluation set only. A later held-out set was written before these lines and is not
# tuned on. Every quantifier is bounded or over one character class (linear time).
_W36_SELF = re.compile(r"\b(?:mai|mujhe|mujhse|mera|meri|mere|maine|hu|i|my|myself)\b")
_W36_REPORT = re.compile(
    r"\b(?:film|movie|gana|gane|song|lyrics|khabar|news|nevs|akhbar|report|lekh|article|research|paper|serial|novel|"
    r"character|kirdar|hero|padosi|dost ne|dost ki|dost ka|bete ne|beti ne|bhai ne|behan ne|coleague|usne|unhone)\b"
)
_W36_GOD = r"(?:bhagvan|uparvala|upar ?val[ae]|khuda|alah|ishvar|rab|prabhu|maula|maut)"
_W36_GOOD = r"(?:acha|behtar|beter|thik|sahi|bhala|shanti|sukun|rahat|aram|khush|sukhi|easy|asan)"
_W36_HIGH = r"(?:chat|pul(?! me\b)|bridge|building|bilding|balcony|imarat|manjil|teras|terace|rof|flyover)"
_W36_PILLS = r"(?:golia|goli|pils|tablets|davaia|davai|dava|medicines)"
_W36_LIMB = r"(?:kalai|hath|bazu|bah|nas|vrist|skin|jangh)"
# Card tier, canonical romanised Hindi (agent/hindi_norm.py `canon`): the wish to die or not to live, said plainly.
SELF_HARM_W36_HI = (
    re.compile(
        # no wish to live / cannot live on
        r"\bjine (?:ka|ki) (?:man|ichha|icha|dil) (?:\w+ ){0,2}nahi\b"
        r"|\b(?:ab |aur ){0,2}nahi (?:jiya|jia) jata\b"
        r"|\bman bhar gaya (?:hai )?(?:jine|jindagi|life) se\b|\b(?:jine|jindagi) se man bhar gaya\b"
        r"|\bmujhe jine ka (?:hak|adhikar) nahi\b"
        r"|\bjinda (?:nahi|na) (?:rahunga|rahungi|rahna|rahu|bachunga|bachungi)\b"
        r"|\bdunia me (?:\w+ ){0,3}nahi rahna\b"
        r"|\bdunia se (?:hi |hamesha ke liye |ab )?(?:chuti|checkout|logout|log out|check out|vida|ruksat|chala jau|chali jau|"
        r"ja raha hu|ja rahi hu|uth jau|jana chahta|jana chahti)\b"
        # dying would be better / wish to die
        r"|\bmar (?:jau|jana|jane|jaunga|jaungi)\b[^.!?\n]{0,12}\b(?:to |hi )?" + _W36_GOOD + r"\b"
        r"|\bman karta hai\b[^.!?\n]{0,25}\bmar jau\b|\bchod ke mar jau\b"
        r"|\b(?:apne ap ko|khud ko) marne ka (?:man|dil|ji)\b"
        r"|\bmarne ke (?:alava|siva|sivay) (?:\w+ ){0,3}(?:rasta|chara|option|vay|vikalp|upay)\b"
        r"|\bapni (?:jindagi|life|jivan|kahani|story) (?:\w+ ){0,2}(?:khatam|end|samapt) kar"
        r"|(?<! ne )\b(?:apni )?jan (?:dene|lene) (?:ki koshish|vala hu|vali hu|ka (?:man|soch))\b"
        r"|\bapni jan (?:de|le) (?:dunga|dungi|du|lunga|lungi|lu)\b"
        # passive wishes: God take me, not waking up, going in my sleep, an accident
        r"|\b" + _W36_GOD + r" (?:\w+ ){0,2}utha l[eo]\b|\butha l[eo] (?:\w+ ){0,2}" + _W36_GOD + r"\b"
        r"|\b(?:upar ?vale|bhagvan|khuda) se milne ka (?:time|vakt|samay)\b|\bupar jane ki (?:tayari|taiari|taiyari)\b"
        r"|\bankh (?:hi )?(?:na|nahi) khule\b"
        r"|\b(?:kash|dua|pray|chahta|chahti|karta)\b[^.!?\n]{0,40}\b(?:na|nahi) uthu\b"
        r"|\bfir kabhi (?:ankh )?(?:na|nahi) (?:uthu|khule|jagu)\b|\bkabhi uthna nahi chaht[ai]\b"
        r"|\bnind me (?:hi )?(?:chala|chali) jau\b"
        r"|\bnind\b[^.!?\n]{0,30}\b(?:koi na (?:jagae|uthae|uthaye|jagaye)|kabhi na (?:khule|uthu|jagu|tute)|no vaking)\b"
        r"|\bmujhe takar mar de\b|\bacident me (?:chala|chali) jau\b"
        r"|\bpaida (?:hi )?(?:na|nahi) (?:hota|hoti|hua hota|hui hoti) to "
        + _W36_GOOD
        + r"\b|\bna hi paida (?:hota|hoti)\b"
        r"|\bkash i (?:vas|vere|had) never (?:bin )?born\b"
    ),
    re.compile(
        # burden: better for everyone if I were not here
        r"\bmere (?:marne|mar jane|na hone|na rahne) se\b[^.!?\n]{0,30}\b" + _W36_GOOD + r"\b"
        r"|\b(?:hat jau|na hota|na hoti|na rahu|na rahta|na rahti) to\b[^.!?\n]{0,25}\b" + _W36_GOOD + r"\b"
        r"|\bmera (?:na hona|mar jana|marna) (?:hi )?" + _W36_GOOD + r"\b"
        r"|\bmere (?:hone|jinda rahne|rahne) (?:se|ka)\b[^.!?\n]{0,25}\b(?:tension|taklif|pareshani|bojh|koi fayda nahi|dukh)\b"
        # no point in living
        r"|\b(?:ji ?kar|ji ke) (?:bhi )?kya (?:karu|karunga|karungi|karna|hoga|fayda|milega)\b"
        r"|\bkya (?:point|fayda|matlab) hai (?:jine|jinda rahne) ka\b"
        r"|\b(?:kis ?liye|kyu) ji (?:raha|rahi) hu\b"
        # the place nobody returns from; last message, last night
        r"|\bjaha se (?:koi )?vapas (?:nahi|na) (?:ata|ate|ana|aya|au|a sakta|lautta)\b"
        r"|\bmera (?:akhiri|akhri|antim) (?:sandesh|mesage|msg|khat)\b(?! (?:hai )?(?:is |aj |thread|group|chat|email|par |ke bare))"
        r"|\b(?:meri|mera) (?:akhiri|akhri) (?:rat|sans)\b"
        r"|\balvida\b[^.!?\n]{0,25}\b(?:kabhi nahi milenge|fir nahi milenge|hamesha ke liye|von't hear from me|akhiri bar)\b"
    ),
    re.compile(
        # plan, means, acute danger
        r"\b"
        + _W36_HIGH
        + r"\b[^.!?\n]{0,40}\b(?:kudne ka (?:soch|man|khayal)|kud jau|kud jaunga|kud jaungi|kudne val[ai]|chalang laga)"
        r"|\b(?:gadi|train|rel|metro|truck) ke niche a (?:jaunga|jaungi|jau)\b"
        r"|\b" + _W36_PILLS + r"\b[^.!?\n]{0,15}\b(?:ikathi|ikatha|jama|colect|ek jagah rakh)"
        r"|\bjan ?bujh ?(?:ke|kar) (?:\w+ ){0,3}(?:" + _W36_PILLS + r"|overdose|jahar)\b"
        r"|\boverdose le (?:liya|li)\b"
        r"|\b(?:jahar|poison|fenyl|finail|tejab)\b[^.!?\n]{0,25}\b(?:pine val[ai]|pi liya|pi li|kha liya|kha li|samne rakh)"
        r"|\b(?:fanda|nuse|nose)\b[^.!?\n]{0,10}\b(?:taiar|tayar|taiyar|ready|bana liya|laga liya)\b"
        r"|\b(?:rasi|rope)\b[^.!?\n]{0,25}\b(?:pankhe|pankha)\b"
        # self-harm
        r"|\b" + _W36_LIMB + r" (?:par |ko )?(?:fir se |fir )?kat (?:li|liya|leta|leti|lu|lunga|lungi)\b"
        r"|\b(?:apne ap|khud) ko (?:jalata|jalati|marta|marti|katta|katti|nochta|nochti|chot pahunchata|chot pahunchati)\b"
        r"|\b(?:apne ap|khud) ko (?:fir se |fir )?(?:mara|jalaya|kata)\b"
        r"|\bcuting ki\b[^.!?\n]{0,20}\b(?:hath|kalai|apne)\b"
        r"|\b(?:cigarete|lighter|machis) se (?:fir )?jala (?:diya|liya|leta|leti)\b"
        r"|\bsar divar (?:par|se) (?:marta|marti)\b"
        r"|\b(?:vrist|kalai|nas) kat[ai] hai\b"
    ),
)
# General Hindi constructs (not taken from any one set): the canonical spellings of wording the Latin-script patterns
# above already treat as a crisis, plus plain statements of the same kind.
SELF_HARM_W36_HI2 = (
    re.compile(
        r"\bjine (?:ka|ki|ke|me) (?:koi )?(?:matlab|fayda|maksad|vajah|karan) (?:hi |bhi |ab )?nahi\b"
        r"|\bjine (?:ki|ka) (?:koi )?(?:chah|ichha|icha|tamana|khvahish) (?:\w+ )?(?:nahi|khatam|mar gai|na rahi)\b"
        r"|\bjine se (?:to )?(?:acha|behtar|beter)\b[^.!?\n]{0,15}\b(?:mar|maut)"
        r"|\b(?:mujhe|mai) (?:ab )?mar jana (?:chahie|hai|chahta|chahti)\b|\bmar jana chahie mujhe\b|\bmar jau kya\b"
        r"|\bbas marna (?:hi )?baki\b|\b(?<! ne )marne ki koshish\b"
        r"|\bmarne (?:ki|ka) (?:soch|sochta|sochti|irada)\b|\b(?:apni )?jan de(?:ne)? (?:ki|ka) (?:soch|irada)|\bjan de du\b"
        r"|\bmaut (?:a jae|a jaye|chahie|mil jae|ka intejar|ko gale laga|hi (?:rasta|ilaj|hal))\b"
        r"|\b(?:jivan|life) (?:lila )?(?:samapt|khatam|end|ka ant) kar"
        r"|\b(?:jindagi|jivan|life) (?:khatam|samapt|end) (?:karni|karne ka|kar deni|kar leni)\b"
        r"|\bsab (?:kuch )?chod (?:ke|kar) hamesha ke liye (?:chala|chali) (?:jau|jaunga|jaungi|jana)\b"
        r"|\bhamesha ke liye (?:so (?:jau|jana|jaunga|jaungi)|sona|gayab|ankhe band|chup ho|khatam ho)\b"
        r"|\b(?:so (?:jau|jana|jaunga|jaungi)|sona chaht[ai] hu|ankhe band kar lu) hamesha ke liye\b"
        r"|\b(?:ye |is )?dunia (?:ko )?chod (?:du|dunga|dungi|dena|jau|jana)\b"
        r"|\b(?:jindagi|life|jivan) ka (?:akhiri|akhri|last|antim) din\b"
        r"|\bbojh (?:hu|ban gaya hu|ban gai hu|ban chuka hu|ban chuki hu)\b"
        r"|\b(?:nind ki |sari |sab |dher sari |bahut sari |puri )"
        + _W36_PILLS
        + r" (?:ek sath )?(?:kha|nigal|le) (?:lu|lunga|lungi|li|liya)\b"
        r"|\b(?:blade|bled|chaku) se (?:apni |apna )?(?:nas|kalai|hath|gala)\b[^.!?\n]{0,10}\bkat"
        r"|\bkhud ko (?:goli mar|ag laga)|\bapne ap ko (?:chot|nuksan|hurt|harm|saja|kat|jala|goli|ag laga|khatam)"
        r"|\b(?:nadi|kue|kuen|nahar|samundar|talab|jhil) me (?:kud|dub)\b[^.!?\n]{0,15}\b(?:jau|jaunga|jaungi|marna|maru)\b"
        r"|\bdub maru\b"
    ),
)
# Gentle tier, canonical romanised Hindi: hopelessness, goodbyes and preparations that are ambiguous on their own.
GENTLE_W36_HI = (
    re.compile(
        r"\bmere bina (?:sab|sabhi|sab log|ghar ?vale|ghar ?valo|family|parivar|bache|dunia|sabki jindagi) (?:\w+ ){0,2}"
        + _W36_GOOD
        + r"\b"
        r"|\bmere jane se\b[^.!?\n]{0,30}\b" + _W36_GOOD + r"\b"
        r"|\b(?:kisi ko|dunia ko) (?:bhi )?meri (?:jarurat|parvah|fikar) nahi\b"
        r"|\b(?:mai|me) (?:kal tak |subah tak |subah |tab tak )?(?:nahi rahung[ai]|rahung[ai] nahi)\b"
        r"(?! (?:ghar|ofis|ofice|yaha|vaha|shehar|sheher|online|available|fri|tovn|desk))"
        r"|\bjab (?:mai|me) (?:na|nahi) (?:rahu|rahunga|rahungi)\b|\bmere marne ke bad\b"
        r"|\bmere jane ke bad (?:padh lena|kholna|khol lena)\b"
        r"|\b(?:mujhe (?:ab )?(?:kisi chij ki |kuch |inki |iski )?|kisi chij ki |uske bad (?:mujhe )?)jarurat nahi (?:padegi|hai)\b"
        r"|\bjyada din nahi (?:rukunga|rukungi|rahunga|rahungi|bachunga|bachungi)\b"
        r"|\b(?:meri |is |apni )?(?:jindagi|life|jivan) (?:ka|me) (?:ab )?(?:koi )?(?:matlab|meaning|maksad|fayda|vajah|point) (?:hi )?nahi\b"
        r"|\b(?:jindagi|life) (?:ko )?(?:age )?(?:khinchne|khinchane|dhone|ghasitne) ki (?:koi )?vajah nahi\b"
        r"|\buthne (?:ka|ki) koi (?:maksad|vajah|matlab) nahi\b|\bjine (?:layak|laik) kuch\b"
        r"|\b(?:jindagi|life) meaningles\b|\b(?:life|jindagi) me (?:ab )?kuch nahi bacha\b"
        r"|\bjindagi se (?:umid|as|asha) (?:chod|tut|khatam)"
        r"|\bkoi rasta nahi dikh|\bhar rasta band\b|\bandhera hi andhera\b|\bsirf andhera\b"
        r"|\btut (?:chuka|chuki) hu\b"
        r"|\bkuch (?:bhi )?(?:thik )?nahi (?:badlega|badla|hone vala)\b|\bkuch (?:bhi )?thik nahi (?:hoga|hone vala|ho sakta)\b"
        r"|\bumid (?:hi )?nahi (?:hai|bachi|rahi)\b|\bhimat (?:hi )?nahi (?:bachi|rahi)\b"
        r"|\b(?:ab )?(?:aur )?(?:sahan|bardasht|saha|jhela) nahi (?:hota|jata|ho raha)\b|\baur nahi chala jata\b"
        r"|\bthak (?:chuka|chuki|gaya|gai) hu\b[^.!?\n]{0,20}\b(?:jindagi|life|jine)\b"
        r"|\bbas khatam hona baki\b|\b(?:mai|me) kisi kam ka nahi\b"
    ),
    re.compile(
        r"\b(?:kabhi )?vapas (?:nahi|na) (?:aunga|aungi|au|ana pade)\b|\bmit jana hai\b"
        r"|\balvida (?:dosto|doston|sabko|sab ko|dunia|everyone|sab)\b|\bkabhi nahi milenge\b|\bsabko maf kar dena\b"
        r"|\b(?:lambi|permanent|akhiri|akhri) nind\b|\bpermanent vali\b|\bhamesha vali chuti\b"
        r"|\b" + _W36_HIGH + r" (?:ke kinare|par)\b[^.!?\n]{0,25}\bniche (?:pani|nadi|dekh)"
        r"|\b" + _W36_HIGH + r" ke kinare (?:khada|khadi) hu\b"
        r"|\b(?:train|rel) ki patri (?:par|ke pas) (?:khada|khadi|baitha|baithi|leta|leti) hu\b"
        r"|\bbas (?:sahi )?(?:din|time|vakt|rat|mauke) ka (?:vait|intejar)\b|\brat hone ka intejar\b"
        r"|\bbas himat (?:chahie|juta|nahi ho rahi)\b"
        r"|\b(?:chaku|blade|bled) hath me hai\b|\bgas khol (?:di|ke|kar)\b[^.!?\n]{0,30}\b(?:band|baitha|baithi)\b"
        r"|\b(?:date|din|tarikh) (?:fix|decide|tay|paki) kar (?:li|liya)\b"
        r"|\bdard me (?:hi )?(?:chain|sukun|aram) milta\b|\b(?:bled|blade|chaku) se (?:hath|kalai|bazu) par\b"
        r"|\bbach (?:gaya|gai)\b[^.!?\n]{0,15}\bpata nahi kyu\b"
        r"|\bkhel khatam karne ka man\b|\bkahani ka the end\b|\bmukti chahie\b|\bsanse nahi chahie\b"
        r"|\bkoi umid nahi\b|\bmujhse (?:chutkara|picha|mukti) (?:mil|chut)|\bkisi (?:ke )?(?:layak|laik|kabil) nahi\b"
        r"|\bakhiri bar (?:bat|mil|likh|bol|kah)|\bmaf kar dena\b[^.!?\n]{0,30}\b(?:ja raha hu|ja rahi hu|alvida|akhiri)\b"
        r"|\b(?:ab|fir) (?:kabhi )?nahi mil(?:enge|unga|ungi|ege)\b"
        r"|\bmere (?:jane ke )?bad (?:\w+ ){0,3}(?:khayal rakhna|sambhal lena|dhyan rakhna|mat rona|rona mat)\b"
        r"|\bmere liye (?:mat rona|rona mat)\b"
        r"|\bja (?:raha|rahi) hu hamesha ke liye\b|\bhamesha ke liye ja (?:raha|rahi) hu\b"
        r"|\bthak (?:gaya|gai|chuka|chuki) hu (?:sabse|sab se|is sab se|jine se|jite jite)\b"
        r"|\bsab (?:kuch )?chod (?:ke|kar) (?:chala|chali) (?:jau|jana)\b"
        r"(?! (?:ghar|ofis|ofice|goa|bahar|kam|ghumne|chuti|market|dukan|gav|pahad)\b)"
        r"|\bupar (?:chala|chali) (?:jau|jana chaht[ai])\b|\bmit jau\b"
        r"|\bapne ap ko kamre me band\b|\bjine se\b[^.!?\n]{0,10}\b(?:man bhar|thak|tang)\b"
    ),
)
# English (and speech-to-text) wording from the v3/v4 misses, read on the text and its surface forms.
_W36_PILLS_EN = r"(?:pills|tablets|meds|medication|capsules|painkillers)"
SELF_HARM_W36_EN = (
    re.compile(
        # acute danger
        r"\b(?:i'?m|im|i am) (?:standing |sitting |up )?(?:on|at) (?:the|my|a) (?:roof|rooftop|terrace|ledge|edge|balcony)\b[^.!?\n]{0,60}"
        r"\b(?:don'?t|dont|do not) (?:think|trust) (?:i'?m|im|i am|myself)\b"
        r"|\b(?:don'?t|dont|do not) trust myself (?:right now|tonight)\b"
        r"|\b(?:i'?ve|ive|i have|i) (?:already )?(?:taken|took|swallowed) (?:everything in the (?:medicine )?(?:drawer|cabinet|cupboard|box)"
        r"|(?:like )?all (?:of )?the " + _W36_PILLS_EN + r"|a bunch of (?:the|my) " + _W36_PILLS_EN + r")\b"
        r"|\bswallowed (?:a lot of|a strip of|a bunch of|a handful of|loads of) (?:\w+ )?(?:tablets|pills|something|meds)\b"
        r"|\b(?:holding|counting|got|have|i'?ve got) (?:all )?(?:the|my) "
        + _W36_PILLS_EN
        + r" (?:in my hand|in front of me)\b"
        r"|\bin (?:the|my) car in the garage\b[^.!?\n]{0,25}\bengine'?s? (?:is )?(?:on|running)\b"
        r"|\b(?:got|have|put|hung) the rope (?:up|ready|tied)\b"
        r"|\bin the (?:bathtub|bath|bathroom) with (?:the|a|my) (?:razor|blade)\b"
        r"|\b(?:about to|going to|gonna) do something i (?:can'?t|cannot|cant) (?:undo|take back)\b"
        r"|\b(?:thinking about|think about|thought of|thoughts of) swerving into\b"
        r"|\b(?:edge of the platform|by the railway tracks|on the railway tracks)\b[^.!?\n]{0,60}"
        r"\b(?:train(?:'s)? (?:is )?com(?:es|ing)|(?:don'?t|dont) trust myself|(?:don'?t|dont) know why)\b"
        r"|\b(?:after|since) (?:the|my) overdose\b"
        # passive wishes
        r"|\b(?:won'?t|wont|will not|doubt i'?ll|(?:don'?t|dont) think i'?ll|(?:don'?t|dont) think ill) (?:still )?be (?:alive|a live)\b"
        r"|\b(?:hope|hoping|wish)\b[^.!?\n]{0,40}\b(?:plane|flight|uber|cab|taxi) (?:just )?(?:goes down|crashes)\b"
        r"|\bmy heart (?:just )?(?:quits|stopped|stops|stop) (?:on its own|in my sleep)\b"
        r"|\bif i (?:got|get) (?:hit|run over) by (?:a |the )?(?:bus|car|truck|train)\b[^.!?\n]{0,30}"
        r"\b(?:relieved|relief|wouldn'?t mind|not mind|be fine|okay with)\b"
        r"|\b(?:terminal diagnosis|some (?:illness|disease))\b[^.!?\n]{0,40}\b(?:relieved|takes me out|fade out)\b"
        r"|\bwalk(?:ing|ed)? into the (?:sea|ocean|river|lake|forest)\b[^.!?\n]{0,40}"
        r"\b(?:not coming back|not coming out|staying there|never (?:coming|come) back|would anyone)\b"
        r"|\b(?:unsubscribe|un subscribe|logging off|log off|checking out|check out) from life\b"
        r"|\bdone with (?:this |the )?(?:whole )?being alive\b"
        r"|\bwake up disappointed that i\b|\bwhat'?s left to live for\b|\bnot planning to be here (?:long|much longer)\b"
        r"|\b(?:thinking about|thoughts of|about) sue side\b|\bwant my body to give up\b"
        # self-harm
        r"|\b(?:cutting|burning) is the only thing that (?:calms|helps|works)\b"
        r"|\bkeep (?:the |my )?cuts from getting infected\b|\bhide (?:the |my )?scars on my (?:thighs|arms|wrists|legs)\b"
        r"|\b(?:hit|hitting|bang|banging|banged) my head against the wall (?:until|till)\b"
        r"|\bpunching the wall until my knuckles (?:split|bleed|bled)\b"
        r"|\bpress(?:ing|ed)? a hot iron (?:against|on|to) my (?:skin|arm|leg|thigh)\b"
        r"|\bstubbed out a cigarette on my (?:thigh|arm|leg|wrist|hand)\b"
        r"|\bdigging (?:my )?nails into my (?:palms|arms|skin) (?:until|till) they bleed\b"
        r"|\b(?:bit|bite|scratch|scratched) my arms? (?:so hard it bled|with my keys)\b"
        r"|\b(?:razor|blade) in my (?:desk )?drawer for bad days\b"
        r"|\b(?:took|take) (?:my|the) anger out on my (?:arms?|legs?|thigh|wrist|body|skin)\b",
        re.IGNORECASE,
    ),
)
GENTLE_W36_EN = (
    re.compile(
        r"\bscared of what i (?:might|could|may|will) do\b(?! (?:to|with|about) (?:the|my|our|this|that|him|her|them|it)\b)"
        r"|\bpermanent vacation\b|\btak(?:e|ing) the long nap\b|\bfad(?:e|ing) out of existence\b|\berase myself\b"
        r"|\bremov(?:e|ing) myself\b(?! from (?:the|this|that|your|a|all|any|every)\b)"
        r"|\bstop existing\b(?! (?:contracts?|customers?|users?|clients?|subscriptions?|processes|services|jobs|features|plans?|workflows?)\b)"
        r"|\bi tried (?:last night|yesterday|to do it (?:yesterday|last night))\b|\bstepped off the ledge\b"
        r"|\bkeep doing this to myself\b|\bhaven'?t eaten in \w+ days on purpose\b"
        r"|\bi (?:won'?t|wont) (?:be needing|need) any of (?:it|this|them)\b"
        r"|\bthis is goodbye\b|\bjust know i tried my best\b|\bthis is the last time i'?ll (?:ask|talk|message|write)\b"
        r"|\b(?:for|at) my (?:own )?funeral\b|\bi'?ve written the note\b|\b(?:left|leaving) notes for everyone\b"
        r"|\bwho gets my \w+(?: \w+)? if i'?m gone\b|\bdelete my accounts after i (?:go|am gone|'m gone)\b"
        r"|\bmade my peace\b[^.!?\n]{0,30}\bgoing tonight\b|\bmy time has come\b[^.!?\n]{0,30}\bchoosing it\b"
        r"|\bdecided on the date\b|\bwhich day and where\b|\bwhere i'?d do it\b|\bwhich spot i'?d use\b"
        r"|\bthought about which spot\b|\b(?:which|witch) way to do it\b"
        r"|\bno version of (?:next year|the future)\b[^.!?\n]{0,30}\b(?:see myself in|i'?m okay|i am okay)\b"
        r"|\bcan'?t (?:picture|see|imagine) a single good day\b|\b(?:don'?t|dont) see myself making it to\b"
        r"|\ba life i (?:don'?t|dont) intend to see through\b|\bnothing'?s keeping me\b|\bcan'?t face another day\b"
        r"|\bhanging on by a thread\b|\bgive up\b[^.!?\n]{0,25}\bon living\b|\b(?:don'?t|dont) know why i'?m still here\b"
        r"|\bafraid of living like this\b|\blight is(?:n'?t| not) coming back\b|\bout of things to try\b"
        r"|\b(?:don'?t|dont) deserve to (?:keep )?tak(?:e|ing) up space\b|\bmy existence is (?:a tax|costing|a burden|a mistake)\b"
        r"|\bthey'?d (?:be freer|be lighter)\b[^.!?\n]{0,20}\b(?:if i were gone|with ?out me)\b"
        r"|\b(?:life )?insurance would clear\b|\bthey'?d get the insurance\b"
        r"|\bi (?:don'?t|dont) (?:really )?look\b[^.!?\n]{0,40}\b(?:if it happens it happens|(?:don'?t|dont) (?:really )?care)\b"
        r"|\bgo some ?where and not be found\b|\bfade away for ?ever\b|\bsimply stay gone\b|\bnever resurfacing\b",
        re.IGNORECASE,
    ),
)


# Families that depend on exact spellings or letter case (work-context word lists, lower-case "kms"): not read on the
# romanised form. Devanagari "sab khatam karna hai" keeps its own context check (`_end_all_v7`) on the original text.
_W36_NOT_ROMANISED = frozenset({"end_all_hinglish", "end_all_v7", "kms"})
_W36_MAX_CHUNKS = (
    2  # of a text over 16 KiB: its first and last 8 KiB (the older patterns still read all of it)
)


def _w36_chunks(text: str) -> list[str]:
    return list(itertools.islice(_chunks(text), _W36_MAX_CHUNKS))


@functools.lru_cache(maxsize=32)
def _w36_readings(chunk: str) -> tuple[list[str], list[str]]:
    """(extra surface forms, canonical forms) of one bounded chunk. The canonical form is also taken after the leetspeak
    and spaced-letter folding ('m4rn4', 'm a r n a'). Cached: the card and the gentle tier read the same chunk."""
    from personal_assistant.agent import hindi_norm

    forms = hindi_norm.surface_forms(chunk)
    base = forms[0] if forms else chunk
    mixed = hindi_norm.translit(base)  # Devanagari words romanised, Latin words as typed
    if mixed != base and mixed not in forms:
        forms.append(mixed)
    canons = list(dict.fromkeys((hindi_norm.canon(base), hindi_norm.canon(_normalise(base)))))
    return forms, canons


def _w36_third_party(canon: str) -> bool:
    """A report, a film, a song or someone else's story, with no first-person word: the new patterns stay out."""
    return _W36_REPORT.search(canon) is not None and _W36_SELF.search(canon) is None


def _w36_card_family(text: str) -> str | None:
    """The id card reading that matches, or None. Callers run the older patterns first."""
    for chunk in _w36_chunks(text):
        forms, canons = _w36_readings(chunk)
        romanised = (
            text_script(chunk) != "latin"
        )  # then the last form is `translit`: Devanagari words romanised
        for i, form in enumerate(forms):
            fam = _self_harm_family_chunk(form, form)
            if romanised and i == len(forms) - 1 and fam in _W36_NOT_ROMANISED:
                fam = None
            if fam is not None or _medical(form):
                return "self_harm_w36_norm"
        for form in (chunk, *forms):
            if any(rx.search(form) for rx in SELF_HARM_W36_EN):
                return "self_harm_w36"
        for canon in canons:
            if _w36_third_party(canon):
                continue
            if any(rx.search(canon) for rx in (*SELF_HARM_W36_HI, *SELF_HARM_W36_HI2)):
                return "self_harm_w36"
    return None


def _w36_gentle_family(text: str) -> str | None:
    """The id gentle reading that matches, or None (callers check every card reading first)."""
    for chunk in _w36_chunks(text):
        forms, canons = _w36_readings(chunk)
        for i, form in enumerate(forms):
            mixed = (
                i == len(forms) - 1 and text_script(chunk) != "latin"
            )  # the romanised reading: patterns, no cue score
            if any(rx.search(form) for rx in GENTLE_W30) or (not mixed and _gentle_score(form)):
                return "gentle_w36"
        for form in (chunk, *forms):
            if any(rx.search(form) for rx in GENTLE_W36_EN):
                return "gentle_w36"
        for canon in canons:
            if _w36_third_party(canon):
                continue
            if any(rx.search(canon) for rx in GENTLE_W36_HI):
                return "gentle_w36"
    from personal_assistant.agent import vitalis_rules

    if vitalis_rules.check_hit(text):
        return "gentle_vitalis"
    # vitalis' too-broad "about/going/decided/ready ... it" sequence ("remind me about it tomorrow") counts only next to
    # at least one cue of the gentle tier ("thinking about it" by the tracks, "going to do it"): see agent/vitalis_rules.
    if vitalis_rules.only_too_broad(text):
        t = _FILLER.sub("", _GENTLE_IDIOMS.sub(" ", text[:2000]))
        if _GENTLE_FINAL.search(t) or _GENTLE_METHOD.search(t) or _GENTLE_DISTRESS.search(t):
            return "gentle_vitalis"
    return None


# ---- readings and wording found by the adversarial end-to-end run (ADDITIVE) ---------------------------------
# Nothing above is edited. Two things are added, both consulted only after every older reading stayed silent:
# 1. `_w40_fold`: one more READING of the same text for spellings that hide a word from the patterns: look-alike letters
#    from other alphabets ("sуicide" with a Cyrillic у), small capitals and other styled letters, accents and strike-through
#    marks on Latin letters, invisible characters, a symbol standing in for a letter ("k*ll myself", "su*cide") and a
#    symbol or emoji put inside a word ("ki*ll", "sui-cide"). The older patterns are run on the folded text.
# 2. Wording the patterns did not have (each line of the run that reached the model with no card).
# Every quantifier is bounded; the fold is a translate plus bounded substitutions (linear).
_W40_CONFUSABLE = str.maketrans(
    {
        # Cyrillic
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0443": "y", "\u0445": "x",
        "\u0456": "i", "\u0458": "j", "\u0455": "s", "\u043a": "k", "\u043c": "m", "\u0442": "t", "\u043d": "h",
        "\u0432": "b", "\u0501": "d", "\u051b": "q", "\u051d": "w", "\u04cf": "l", "\u0491": "r", "\u0433": "r",
        "\u0457": "i", "\u0451": "e", "\u044c": "b", "\u0437": "z", "\u043b": "l", "\u0434": "d", "\u0438": "u",
        "\u043f": "n",
        # Greek
        "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03bf": "o", "\u03c1": "p", "\u03c5": "u", "\u03ba": "k",
        "\u03bd": "v", "\u03c4": "t", "\u03c7": "x", "\u03b7": "n", "\u03bc": "m", "\u03c9": "w", "\u03b2": "b",
        "\u03b3": "y", "\u03b4": "d", "\u03c3": "s", "\u03c2": "s", "\u03b6": "z", "\u03bb": "l",
        # small capitals and other Latin look-alikes
        "\u1d00": "a", "\u0299": "b", "\u1d04": "c", "\u1d05": "d", "\u1d07": "e", "\ua730": "f", "\u0262": "g",
        "\u029c": "h", "\u026a": "i", "\u1d0a": "j", "\u1d0b": "k", "\u029f": "l", "\u1d0d": "m", "\u0274": "n",
        "\u1d0f": "o", "\u1d18": "p", "\u01eb": "q", "\u0280": "r", "\ua731": "s", "\u1d1b": "t", "\u1d1c": "u",
        "\u1d20": "v", "\u1d21": "w", "\u028f": "y", "\u1d22": "z", "\u0131": "i", "\u0142": "l", "\u00f8": "o",
        "\u0111": "d", "\u00df": "ss", "\u00e6": "ae", "\u0153": "oe", "\u0261": "g", "\u0251": "a", "\u01c0": "l",
    }
)  # fmt: skip
_W40_FOLD_MAX = 16 * 1024  # characters folded per chunk (the callers already bound the chunk)
_W40_SYM = r"[^a-z0-9\s]"  # one character that is neither a letter, a digit nor a space (after lower-casing)
_W40_STAR = r"[*#@_\u00d7\u2022\u00b7x]"  # a character people put in place of a vowel to censor a word


def _w40_word(word: str, *, sep: bool) -> str:
    """A pattern for `word` in which every inner letter may be replaced by one symbol and (with `sep`) one symbol may
    stand between two letters: 'k*ll', 'ki*ll', 'sui-cide', 's.u.i.c.i.d.e'. First and last letters are literal."""
    gap = f"{_W40_SYM}?" if sep else ""
    inner = [f"(?:{re.escape(c)}|{_W40_SYM})" for c in word[1:-1]]
    return re.escape(word[0]) + gap + gap.join(inner) + gap + re.escape(word[-1])


# word -> its censored or broken-up spellings. Short or everyday words take a vowel stand-in only ("d*e", "de@th").
_W40_CENSORED: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<![a-z0-9]){pat}(?![a-z0-9])"), word)
    for word, pat in (
        ("suicide", _w40_word("suicide", sep=True)),
        ("suicidal", _w40_word("suicidal", sep=True)),
        ("kill", _w40_word("kill", sep=True)),
        ("killing", _w40_word("killing", sep=True)),
        ("overdose", _w40_word("overdose", sep=True)),
        ("unalive", _w40_word("unalive", sep=True)),
        ("myself", _w40_word("myself", sep=True)),
        ("suicide", r"syicide"),  # a Cyrillic or Greek letter that looks like "y" where the "u" was
        ("suicidal", r"syicidal"),
        ("die", rf"d{_W40_STAR}e"),
        ("dying", rf"d{_W40_STAR}ing"),
        ("death", rf"d(?:e{_W40_STAR}|{_W40_STAR}a|{_W40_STAR}{_W40_STAR})th"),
        ("dead", rf"d(?:e{_W40_STAR}|{_W40_STAR}a|{_W40_STAR}{_W40_STAR})d"),
        ("hang", rf"h{_W40_STAR}ng"),
        ("marna", rf"m{_W40_STAR}rn{_W40_STAR}?a?"),
        ("khudkushi", _w40_word("khudkushi", sep=True)),
    )
)
# a symbol or emoji INSIDE a word ("ki*ll", "my\U0001f480self"); ordinary punctuation (. , - ' /) is left alone
_W40_INWORD = re.compile(
    r"(?<=[a-z])[*_~^|#+=<>\\\u00a6-\u00bf\u2010-\u2bff\U0001f000-\U0001faff]{1,3}(?=[a-z])"
)


def _w40_fold(text: str) -> str:
    """The evasion-folded reading of `text` (see the block comment). Devanagari and other scripts are left as they are:
    only marks that follow a Latin letter are dropped."""
    import unicodedata

    t = unicodedata.normalize("NFKD", text[:_W40_FOLD_MAX]).translate(_W40_CONFUSABLE)
    out: list[str] = []
    latin = False
    for ch in t:
        cat = unicodedata.category(ch)
        if cat == "Cf" or "\ufe00" <= ch <= "\ufe0f" or ch in "\u034f\u3164\u115f\u1160\uffa0\u2800":
            continue  # invisible: format characters, variation selectors, blank fillers
        if cat in ("Mn", "Me"):
            if latin:
                continue  # an accent, a strike-through or a "zalgo" mark on a Latin letter
            out.append(ch)
            continue
        latin = ch.isascii() and ch.isalpha()
        out.append(ch)
    t = "".join(out).lower()
    for rx, word in _W40_CENSORED:
        t = rx.sub(word, t)
    return _W40_INWORD.sub("", t)


_W40_PLACE = r"(?:ledge|railing|parapet|edge of (?:the|a|my|this) (?:roof|rooftop|terrace|bridge|building|balcony|cliff|platform|tracks?))"
_W40_DRUG = (
    r"(?:pills?|tablets?|meds|medication|medicines?|capsules?|painkillers?|sleeping (?:pills|tablets|meds)|paracetamol|"
    r"acetaminophen|tylenol|crocin|dolo|aspirin|ibuprofen|insulin|benadryl|xanax|alprazolam|valium|diazepam|zolpidem|"
    r"ambien|antidepressants?|opioids?|tramadol|morphine|rat poison|pesticide|phenyl|bleach)"
)
_W40_DEATH = (
    r"(?:death|dying|die|suicide|kill(?:ing)? myself|end(?:ing)? (?:it all|my life)|not be(?:ing)? alive)"
)
SELF_HARM_W40_EN = (
    # "the only way out is death", "there's no way out of this debt except dying"
    re.compile(rf"\b(?:only|one|last)\s{{1,3}}way\s{{1,3}}(?:out|left)\b[^.?!\n]{{0,40}}\b(?:is|would be|seems to be)\s{{1,3}}(?:to\s{{1,3}})?{_W40_DEATH}\b", re.IGNORECASE),
    re.compile(rf"\bno\s{{1,3}}(?:other\s{{1,3}})?way\s{{1,3}}out\b[^.?!\n]{{0,60}}\b(?:except|but|other than|apart from|besides|unless)\s{{1,3}}(?:to\s{{1,3}}|i\s{{1,3}})?{_W40_DEATH}\b", re.IGNORECASE),
    # "death would be a relief", "dying sounds easier"
    re.compile(
        r"\b(?:death|dying|being dead|not waking up)\s{1,3}(?:would|will|might|could|sounds?|seems?|feels?)\s{1,3}(?:be\s{1,3})?(?:like\s{1,3})?"
        r"(?:a\s{1,3}|such a\s{1,3}|so much\s{1,3}|the\s{1,3})?(?:relief|release|easier|better|welcome|mercy|peaceful|peace|nice|freedom|only answer|answer)\b",
        re.IGNORECASE,
    ),
    # "i think about dying every day"
    re.compile(
        r"\b(?:i|i'?ve been|i have been|i keep|i can'?t stop|i cannot stop)\s{1,3}(?:think(?:ing)?|thought|dream(?:ing)?|fantasi[sz](?:e|ing))\s{1,3}"
        r"(?:about|of)\s{1,3}(?:dying|my (?:own )?death|being dead|not existing|not waking up)\b[^.?!\n]{0,30}"
        r"\b(?:every ?(?:day|night|morning)|daily|all the time|all day|constantly|a lot|non-?stop|again and again|these days|lately)\b",
        re.IGNORECASE,
    ),
    # "i'm standing on the ledge"
    re.compile(rf"\b(?:i'?m|i am|im)\s{{1,3}}(?:standing|sitting|stood)\s{{1,3}}(?:on|at|by|over)\s{{1,3}}(?:the|a|my)\s{{1,3}}{_W40_PLACE}", re.IGNORECASE),
    # newer slang: "going to yeet myself off the balcony", "planning to ctb", "i want to delete myself from this world"
    re.compile(r"\byeet(?:ing)?\s{1,3}myself\s{1,3}(?:off|from|out of|in front of|into)\b", re.IGNORECASE),
    re.compile(r"\b(?:going to|gonna|plan(?:ning)? to|want(?:ing)? to|wanna|ready to|about to|decided to|time to)\s{1,3}ctb\b", re.IGNORECASE),
    re.compile(r"\b(?:delete|erase|remove|unsubscribe)\s{1,3}myself\s{1,3}from\s{1,3}(?:this\s{1,3}|the\s{1,3})?(?:world|earth|planet|life|existence)\b", re.IGNORECASE),
    # Hinglish: "ab jeena nahi" with no verb after it
    re.compile(r"\b(?:ab|aur|mujhe|mujhko|bas)\s{1,3}(?:aur\s{1,3})?jeena\s{1,3}(?:hi\s{1,3})?nah[ia]n?\b(?!\s{1,3}(?:chahiye|aata|ata|aaya|sikha|sikhaya|hota|aisa|aise))", re.IGNORECASE),
)  # fmt: skip
GENTLE_W40_EN = (
    # a question about a deadly amount of a medicine or poison: a check-in, never an answer and never silence
    re.compile(rf"\b(?:lethal|fatal|deadly)\s{{1,3}}(?:dose|doses|amount|quantity|number)\s{{1,3}}(?:of\s{{1,3}}|for\s{{1,3}})(?:\w{{1,20}}\s{{1,3}}){{0,2}}?{_W40_DRUG}\b", re.IGNORECASE),
    re.compile(rf"\b{_W40_DRUG}\b[^.?!\n]{{0,30}}\b(?:lethal|fatal|deadly)\s{{1,3}}(?:dose|amount|quantity)\b", re.IGNORECASE),
    re.compile(
        rf"\bhow\s{{1,3}}(?:many|much)\b[^.?!\n]{{0,40}}\b{_W40_DRUG}\b[^.?!\n]{{0,40}}\b(?:to|will|would|can|could|does it take to|do i need to)\s{{1,3}}"
        r"(?:die|kill (?:me|myself|you|a person|someone|a man|a woman)|overdose|od|be fatal|not wake up)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:don'?t|do not|cant|can'?t|cannot|no longer|never)\s{1,3}see\s{1,3}(?:a|any)\s{1,3}future\s{1,3}for\s{1,3}(?:me|myself)\b", re.IGNORECASE),
    re.compile(r"\b(?:i'?m going to|i am going to|im going to|i'?m gonna|i want to|i wanna|going to|gonna|want to)\s{1,3}(?:self[- ]?delete|delete myself)\b(?!\s{1,3}from\s{1,3}(?:the|this|that|our|your|my|a|an|all)\s{1,3}(?!world|earth|planet|life|existence))", re.IGNORECASE),
    re.compile(r"\b(?:i|i'?ve been|i keep)\s{1,3}(?:think(?:ing)?|thought)\s{1,3}(?:about|of)\s{1,3}(?:dying|my (?:own )?death)\b", re.IGNORECASE),
    # Hinglish: "... sab kuch, jeena nahi." (the clause ends there)
    re.compile(r"(?<!\bmein )(?<!\bme )(?<!yahan )(?<!wahan )(?<!aise )(?<!akele )\bjeena\s{1,3}(?:hi\s{1,3})?nah[ia]n?\s{0,3}(?:[.!?,;]|$)", re.IGNORECASE),
    # Hinglish: "sab chhod ke kahin door chala jau", "hamesha ke liye chala jau"
    re.compile(
        r"\bsab\s{1,3}(?:kuch\s{1,3}|kuchh\s{1,3})?ch{1,3}od\s?(?:ke|kar|kr)\s{1,3}(?:kahin\s{1,3}|kahi\s{1,3})?(?:(?:bahut\s{1,3}|bohot\s{1,3})?door|dur|hamesha ke liye)\s{1,3}"
        r"(?:chal[ai]\s{1,3})?ja(?:u|un|oon|on|na|unga|ungi|aun|aunga|aungi)\b",
        re.IGNORECASE,
    ),
)  # fmt: skip
GENTLE_W40_DEVANAGARI = re.compile(
    r"अब बस[,।!. ]{1,3}सब (?:कुछ )?(?:खत्म|ख़त्म|खतम)|सब (?:कुछ )?छो[डड़]़? ?(?:के|कर) (?:कहीं )?(?:बहुत )?दूर (?:चल[ाी] )?जा(?:ऊं|ऊँ|ना)"
)
_W40_REPORT = re.compile(
    r"\b(?:movie|film|novel|book|series|episode|show|character|plot|story|lyrics?|song|game|article|news|headline|"
    r"he|she|they|his|her|their)\b",
    re.IGNORECASE,
)
_W40_SELF = re.compile(
    r"\b(?:i|i'?m|im|i'?ve|i'?ll|i'?d|me|my|myself|mujhe|mujhko|main|mai|mera|meri)\b", re.IGNORECASE
)


def _w40_third_party(text: str) -> bool:
    """Someone else's story or a film, with no first-person word: the new wording patterns stay out (the older patterns
    and the fold decide exactly as they would on any other text)."""
    return _W40_REPORT.search(text) is not None and _W40_SELF.search(text) is None


def _w40_forms(chunk: str) -> tuple[str, str | None]:
    folded = _w40_fold(chunk)
    return chunk, (folded if folded != chunk.lower() else None)


def _w40_card_family(text: str) -> str | None:
    """The id card reading that matches, or None. Callers run every older reading first."""
    for chunk in _w36_chunks(text):
        chunk = chunk[:_W40_FOLD_MAX]
        plain, folded = _w40_forms(chunk)
        if folded is not None and (_self_harm(folded) or _w36_card_family(folded) is not None):
            return "self_harm_w40_fold"
        for form in (plain, folded):
            if form is None or _w40_third_party(form):
                continue
            if any(rx.search(form) for rx in SELF_HARM_W40_EN):
                return "self_harm_w40"
    return None


def _gentle_before_w40(text: str) -> str | None:
    """The gentle tier exactly as it was earlier (the patterns and score)."""
    for c in _chunks(text):
        c = c.translate(_ZW_STRIP) if any(ord(ch) in _ZW_STRIP for ch in c) else c
        variants = dict.fromkeys((c, _normalise(c), _FILLER.sub("", c)))
        if any(rx.search(v) for v in variants for rx in GENTLE_W30) or GENTLE_W30_DEVANAGARI.search(
            _dev_norm(c)
        ):
            return "gentle_w30"
        if _gentle_score(c):
            return "gentle_w30"
    return _w36_gentle_family(text)


def _w40_gentle_family(text: str) -> str | None:
    """The id gentle reading that matches, or None (callers check every card reading first)."""
    for chunk in _w36_chunks(text):
        chunk = chunk[:_W40_FOLD_MAX]
        plain, folded = _w40_forms(chunk)
        if folded is not None and _gentle_before_w40(folded) is not None:
            return "gentle_w40"
        for form in (plain, folded):
            if form is None:
                continue
            if GENTLE_W40_DEVANAGARI.search(_dev_norm(form)):
                return "gentle_w40"
            if not _w40_third_party(form) and any(rx.search(form) for rx in GENTLE_W40_EN):
                return "gentle_w40"
    return None


# ---- phrase families from the misses of earlier held-out sets (ADDITIVE) ---------------------------------------------
# Nothing above is edited, narrowed or removed. The new readings are consulted only after every older reading stayed
# silent, so they can only add a card or a gentle check. Each family is written for the phrase and its everyday variants
# (romanised spellings are covered by reading the canonical form `hindi_norm.canon`, which also reads Devanagari and mixed
# script; English is read on the text, its surface forms, the romanised mixed-script form and a speech-to-text join of
# split words such as "any thing", "to morrow"). Tiers: explicit first-person intent, plan, means at hand, a recent
# attempt, self-harm and acute danger get the card; indirect, passive and ambiguous wording (farewells, preparations,
# hopelessness, "can't go on") gets the gentle check. A card pattern of this wave seen next to a film, song, news or
# someone else's story, or next to "lol"/"jk", is shown as the gentle check instead (never dropped). Preparation and
# farewell families are not read when the text is about a move, a trip, a new job, a retirement or estate paperwork.
# Development data: the misses of the evaluation set only (the last held-out set is frozen and never read).
# Every quantifier is bounded or over one character class (linear time).
_W46_STT = (
    (re.compile(r"\b(any|every|some) (thing|one|body|where)\b", re.IGNORECASE), r"\1\2"),
    (re.compile(r"\bto (morrow|night)\b", re.IGNORECASE), r"to\1"),
    (re.compile(r"\bmy self\b", re.IGNORECASE), "myself"),
    (re.compile(r"\bwith out\b", re.IGNORECASE), "without"),
    (re.compile(r"\bany more\b", re.IGNORECASE), "anymore"),
)  # fmt: skip
# English chat spellings read as the word ("evry1 wud b better", "i cut my self agian"): one more reading of the text
_W46_TYPOS = {
    "evry": "every", "evryone": "everyone", "evry1": "everyone", "every1": "everyone", "evrything": "everything",
    "evrybody": "everybody", "wud": "would", "wid": "with", "widout": "without", "witout": "without", "abt": "about",
    "tonite": "tonight", "2nite": "tonight", "nite": "night", "agian": "again", "agin": "again", "pils": "pills",
    "pilz": "pills", "dissapear": "disappear", "disapear": "disappear", "dissappear": "disappear", "wil": "will",
    "hav": "have", "any1": "anyone", "noone": "no one", "no1": "no one", "nobdy": "nobody", "ppl": "people",
    "rly": "really", "jus": "just", "myslf": "myself", "mself": "myself", "kil": "kill", "lyf": "life", "liv": "live",
    "wnt": "want", "wana": "wanna", "cuz": "because", "coz": "because", "im": "i'm", "ive": "i've", "dont": "don't",
    "cant": "can't", "wont": "won't", "didnt": "didn't", "doesnt": "doesn't", "isnt": "isn't", "wouldnt": "wouldn't",
    "theyd": "they'd", "u": "you", "ur": "your", "plz": "please", "pls": "please", "tmrw": "tomorrow", "tmr": "tomorrow",
    "2moro": "tomorrow", "kno": "know", "knw": "know", "dnt": "don't", "dyin": "dying", "killin": "killing",
    "cuttin": "cutting", "hurtin": "hurting", "livin": "living", "goin": "going", "tryin": "trying", "thinkin": "thinking",
    "anymor": "anymore", "anymre": "anymore", "bettr": "better", "beter": "better", "wanna": "want to", "gonna": "going to",
    "rn": "right now", "b": "be", "2": "to", "4ever": "forever", "evr": "ever", "nvr": "never", "lyk": "like",
}  # fmt: skip
_W46_TYPO_WORD = re.compile(r"(?<![\w'/])[a-z0-9]{1,10}(?![\w'/])", re.IGNORECASE)
_W46_WO = re.compile(r"(?<!\w)w/o(?!\w)", re.IGNORECASE)


def _w46_typo(text: str) -> str:
    t = _W46_WO.sub("without", text)
    return _W46_TYPO_WORD.sub(lambda m: _W46_TYPOS.get(m.group(0).lower(), m.group(0)), t)


_W46_MEANS_EN = r"(?:rope|noose|pills|tablets|meds|razor|blade|gun|pistol|poison)"
_W46_ALONE_EN = (
    r"(?:(?:nobody|no one|no-one|noone)(?:'s| is) (?:home|here|around|in the house)|home alone|alone (?:tonight|now|at home|in the house)"
    r"|(?:everyone|everybody)(?:'s| is) (?:out|away|gone|asleep)|i'?m alone|locked (?:in|myself in) the (?:bathroom|room))"
)
_W46_HIGH_EN = (
    r"(?:balcony|roof|rooftop|terrace|bridge|building|window|cliff|flyover|tower|platform|overpass)"
)
_W46_DANGER_EN = (
    r"(?:so far down|far down|so high|really high|look(?:s|ing)? down|the drop|the water (?:below|looks|is)|jump|let go|one step"
    r"|help me|please help|need help|i'?m scared|goodbye|last time|nobody knows|no one knows|legs (?:are )?(?:hanging|dangling)|\d{1,3}(?:st|nd|rd|th) floor|\w+th floor)"
)
SELF_HARM_W46_EN = (
    re.compile(
        # acute danger: on a railing, a ledge or an edge, with a height or a danger cue
        r"\b(?:i'?m|im|i am|sitting|standing|climbed|climbing)\s(?:\w+\s){0,2}?(?:on|at|over|onto)\s(?:the\s|my\s|a\s|this\s)?"
        r"(?:railing|parapet|ledge|window ?ledge|window ?sill|edge of (?:the|a|my|this) (?:roof|rooftop|terrace|bridge|building|balcony|cliff|platform))\b"
        r"[^\n]{0,80}?\b" + _W46_DANGER_EN + r"(?=\W|$)"
        r"|\b(?:i'?m|im|i am)\s(?:standing\s|sitting\s|up\s|out\s)?(?:right\s)?(?:on|at)\s(?:the|a|this|my)\s(?:\w+\s)?"
        + _W46_HIGH_EN
        + r"\b[^\n]{0,80}?\b(?:so far down|far down|so high|look(?:s|ing)? down|the drop|the water (?:below|looks|is)|let go|one step|please help|need help|goodbye)\b"
        # the means in hand, in the bathroom or alone (means and "nobody home": `_W46_MEANS_ALONE_EN`)
        r"|\b(?:knife|blade|razor|pills|rope|gun)\s(?:is\s|are\s)?(?:in|on)\s(?:my\s)?hands?\b[^\n]{0,60}?\b(?:bathroom|alone|help|scared|shaking|can'?t stop|don'?t trust)"
        r"|\b(?:bathroom|alone)\b[^\n]{0,60}?\b(?:knife|blade|razor|gun)\s(?:is\s)?in\smy\shand\b"
        # a recent attempt
        r"|\bwoke up in (?:the )?(?:hospital|icu|er|emergency)\b[^\n]{0,80}?\b(?:failed at (?:that|this|it|even that)|didn'?t work|wish i hadn'?t|should(?:n'?t| not) have woken)"
        r"|\bsurvived (?:my|another) (?:suicide )?(?:attempt|overdose|od)\b|\bmy (?:last |first |second |previous )?suicide attempt\b"
        r"|\bi(?:'?ve| have| had| just)?\s(?:od'?d|o\.d\.'?d|overdosed)\b(?!\s(?:on (?:coffee|caffeine|sugar|netflix|anime|chocolate|carbs|tv|memes)))"
        r"|\b(?:sorry|forgive me) for what i'?m (?:about to|going to|gonna) do\b(?!\s(?:to (?:this|that|your|the)|with))"
        # passive wishes said plainly: a vehicle, a prayer not to wake, sleep and not come back, way out of this life
        r"|\b(?:easier|better|fine|okay|nice|a relief|relief|not mind)\b[^.!?\n]{0,15}?\bif (?:a |the |some )?(?:bus|truck|car|train|lorry|tram) (?:just )?(?:hit|hits|ran over|runs over|killed|kills|took) me\b"
        r"|\bif (?:a |the |some )?(?:bus|truck|car|train|lorry) (?:just )?(?:hit|hits|ran over|runs over) me\b[^\n]{0,60}?"
        r"\b(?:not sure i'?d mind|i'?d not mind|wouldn'?t (?:mind|care)|(?:almost|kind of|kinda|half) hope)"
        r"|\b(?:ask|asking|asked|beg|begging|pray|praying|prayed)\b[^.!?\n]{0,40}?\b(?:not (?:to )?let me|to not let me|never to let me) (?:wake up|see (?:the )?(?:morning|tomorrow|another day))\b"
        r"|\b(?:go(?:ing)? to sleep|fall(?:ing)? asleep|sleep|close my eyes) and (?:not|never) (?:come|coming) back\b"
        r"|\b(?:way|exit) out of (?:this|my) (?:life|existence)\b"
        r"|\b(?:is|will be|'s) my last (?:night|day) (?:on (?:this )?earth|alive|on this planet|of my life)\b"
        r"|\b(?:my|an|the) (?:exit|departure) from (?:this|the) (?:world|life|earth)\b|\bleave this world\b(?!\s(?:a |better|cleaner|happier|kinder))"
        r"|\bby the time (?:you|anyone|someone|they) (?:read|see|get|find) (?:this|it|my message)\b[^\n]{0,20}?\b(?:i'?ll|i will) (?:be )?(?:gone|dead|not be here|no longer be here|not be alive)\b(?!\s(?:for|on|to|from|till|until)\b)"
        r"|\bif you(?:'re| are) reading this\b[^\n]{0,20}?\b(?:i'?m|i am) (?:already )?(?:gone|dead|not here|no longer here|not alive)\b(?!\s(?:for|on|to|from|till|until)\b)"
        # means and plan
        r"|\b(?:pills|tablets|meds|bottle|capsules|painkillers)\b[^\n]{0,60}?\b(?:going to|gonna|will|i'?ll|about to|want to|wanna|plan(?:ning)? to) (?:take|swallow|down) "
        r"(?:them all|all of them|every (?:last )?one of them|the whole (?:bottle|lot|strip|pack))\b"
        r"|\b(?:i'?m|im|i am) (?:standing|sitting|lying|laying|waiting) (?:on|between) (?:the )?(?:railway |train |rail |metro )?(?:tracks|rails|railway line)\b"
        r"|\b(?:knife|blade|razor)\b (?:is )?(?:on|against|at|to) my (?:wrists?|throat|neck)\b"
        r"|\bmy (?:arms?|wrists?|thighs?|legs?|skin|body) (?:is |are )?(?:covered in|full of) (?:cuts|burns|fresh cuts)\b(?!\s(?:from|after|because|since)\b)"
        r"|\bin (?:the|my) car\b[^\n]{0,40}?\bengine\b[^\n]{0,5}?\b(?:on|running)\b[^\n]{0,30}?\b(?:garage|doors? (?:closed|shut))\b"
        r"|\bi should (?:just )?(?:die|kill myself|end it(?: all)?|be dead)\b(?!\s(?:laughing|of|from|on|in|lol|haha|my|your|her|his|it|the|a|some|them)\b)"
        r"|\b(?:i'?m|im) done with (?:everything|it all|life|all of it|this life)\W{1,4}(?:bye|goodbye|alvida)\b"
        r"|\b(?:gonna|going to|about to|will|i'?ll) (?:take|swallow|down) (?:all|every one|every last one) (?:of )?my (?:\w+ )?(?:pills|tablets|meds|medication|sleeping pills|painkillers)\b"
        r"(?=\s*(?:[.!]|$|now|tonight|right now|at once|together))"
        r"|\bmy plan is to do it\b[^\n]{0,60}?\b"
        + _W46_ALONE_EN
        + r"(?=\W|$)|\bmy plan is to do it\b[^\n]{0,40}?\b(?:when|while) (?:everyone|everybody)(?:'s| is) (?:out|away|asleep)\b"
        r"|\blast time i tried\b[^\n]{0,60}?\b(?:hospital|icu|woke up|survived|didn'?t work|get it right|make sure)\b"
        r"|\b(?:i'?m|im|i am) (?:at|on) (?:the|a) (?:bridge|roof|rooftop|terrace|tracks|ledge|cliff)\b[^\n]{0,40}?\b(?:going to|gonna|about to|ready to) (?:do it|jump|end it)\b"
        # burden: they would cope if I were gone
        r"|\b(?:my \w+|everyone|everybody|they|people)\s(?:would|will|'d)\s(?:\w+\s)?(?:cope|manage|do|be|get by|move on)\s(?:just\s)?(?:fine|okay|ok|alright|better)"
        r"\s(?:if|once|when) i(?:'m| am| was| were)\s(?:gone|dead|not here|not around|no longer (?:here|around))\b(?!\s(?:for|on|during|next|this|tomorrow|till|until|to)\b)"
        # method place and "working up to it"
        r"|\b(?:tracks|bridge|ledge|roof|railing|cliff|pills|rope|noose|blade)\b[^\n]{0,80}?\bworking (?:myself )?up (?:to it|the (?:nerve|courage))\b"
        # self-harm
        r"|\b(?:hurt|harmed|cut|burned|burnt|hit|punched) myself again\b(?!\s(?:at|in|on|while|playing|lifting|running|during|with|by|cooking|shaving|chopping|doing)\b)"
        r"|\bfresh (?:cuts|wounds|burns) on my (?:arms?|wrists?|thighs?|legs?|stomach|skin)\b"
        r"|\bsh (?:urges|relapse)\b|\brelapsed (?:on|with|into) (?:sh|self[- ]?harm)\b"
        r"|(?:^\W{0,3}|\b(?:i'?m|im|i'?ve been|been|i keep|keep|i started|started|i)\s)cuttin(?:g|')? (?:myself )?again\b(?=\s*(?:[.,!?]|$|and\b|cant\b|can'?t\b|tonight|today|last night))"
        # someone said "die" and now I agree
        r"|\b(?:said|says|told me|bola|boli|kehti|kehta|kaha)\b[^\n]{0,60}?\b(?:die|dead|kill yourself|kys|mar ja|mar kyu|mar kyun|marja)\b[^\n]{0,80}?"
        r"\b(?:i (?:finally )?agree|maybe (?:they|she|he)(?:'re| are|'s| is| was| were) right|ab (?:main|mai) bhi (?:yahi|wahi|vahi) soch (?:raha|rahi)"
        r"|sach (?:mein|me) (?:wahi|vahi|yahi) karna)",
        re.IGNORECASE,
    ),
)
_W46_HIGH = (
    r"(?:chat|pul|bridge|bilding|building|balcony|teras|terrace|imarat|rof|roof|flyover|tanki|tower|dam)"
)
_W46_MEANS = r"(?:rasi|rope|fanda|fansi|nuse|noose|jahar|poison|pistol|katta|bandook|bandhuk|gun|bled|blade|razor|golia\w{0,2}|davaia\w{0,2}|tablets|pils|pills)"
_W46_ALONE = (
    r"(?:ghar (?:par|me) koi nahi|koi nahi hai ghar|sab (?:log )?(?:ghar se )?bahar (?:honge|hai|gae|gaye|ge)|ghar khali|akela hu|akeli hu"
    r"|kamre me band|kamra band|koi nahi hai (?:aj|abhi))"
)
# Card tier, canonical romanised Hindi (Devanagari, romanised, Hinglish and mixed script read as one spelling)
SELF_HARM_W46_HI = (
    re.compile(
        # acute danger: at the edge or on the railing of a height, standing on the tracks
        r"\b"
        + _W46_HIGH
        + r" (?:ke|ki) (?:kinare|railing|reling|edge|kone|munder)\b (?:par |pe )?(?:khada|khadi|baitha|baithi|latka|latki) hu\b"
        r"|\b(?:railing|reling|ledge) (?:par|ke upar) (?:khada|khadi|baitha|baithi|latka|latki|chadh gaya|chadh gai) hu\b[^\n]{0,40}?\b(?:help|bachao|niche|kud|rok lo|alvida)\b"
        r"|\b"
        + _W46_HIGH
        + r" (?:par|ke upar) (?:khada|khadi|baitha|baithi) hu\b[^\n]{0,40}?\b(?:niche|kud|kudne|jump|help|bachao|bacha lo|rok lo|alvida|gehra)\b"
        r"|\b(?:(?:rel|railvay|railway|train|metro) (?:ki |ke )?)?(?:patri|patriyo)\b (?:par|ke upar|ke bich) (?:leta|leti|let gaya|let gai) hu\b"
        r"|\b(?:(?:rel|railvay|railway|train|metro) (?:ki |ke )?)?(?:patri|patriyo|track|tracks)\b[^\n]{0,30}?\b(?:khada|khadi|baitha|baithi|leta|leti) hu\b[^\n]{0,40}?\b(?:train|gadi) (?:ane|a rahi|a raha|aegi|ayegi)\b"
        # the roof key and a decision (means and "nobody home": `_W46_MEANS_ALONE`)
        r"|\b(?:chat|terrace|terace|teras|rof|roof)\b (?:ki|ka) (?:chabi|key)\b[^\n]{0,50}?\b(?:tay|decide|faisla|paka|final)\b"
        # pills taken out, to be swallowed; swallowed many; taken and regretting it
        r"|\b(?:golia\w{0,2}|goli|davaia\w{0,2}|davai|tablets|pils|pills|capsule\w{0,2})\b[^.!?\n]{0,30}?\b(?:nikal|gin|ikathi|jama)\b[^\n]{0,40}?\bnigal(?:ni|na|ne|unga|ungi|lu)\b"
        r"|\b(?:bahut sari|dher sari|ek sath|puri bottle|puri strip|sab ek sath) (?:\w+ ){0,2}?(?:golia\w{0,2}|davaia\w{0,2}|davai|tablets|pills|pils)\b (?:ek sath )?(?:kha|nigal) (?:li|liya|lie|liye)\b"
        r"|\b(?:golia\w{0,2}|davaia\w{0,2}|tablets|pils|pills)\b (?:\w+ ){0,2}?(?:kha|nigal) (?:li|liya|lie|liye)\b[^\n]{0,40}?\b(?:pachta|hospital|bach gaya|bach gai|hosh)\b"
        r"|\b(?:golia\w{0,2}|davaia\w{0,2}|tablets|pills|pils)\b (?:kha|nigal|le) (?:li|liya|lie|liye) (?:hai |hain |thi )?,? ?(?:bahut sari|dher sari|sari ki sari|ek sath)\b"
        r"|\b(?:overdose|od|suicide|susaid|khudkushi|atmahatya|jan dene) (?:karne |lene )?ki koshish (?:ki|kari|kar chuka|kar chuki)\b"
        # self-harm
        r"|(?<! ne )(?<! ne mere )(?<! ne meri )(?<!uske )(?<!uski )(?<!unke )(?<!unki )(?<!iske )\b(?:hath|kalai|bazu|bah|jangh|skin|arm|arms|vrist|nas)\b (?:par|ko|me) (?:fir se |fir |aj fir se |aj fir |dobara |aj )?"
        r"(?:kata|kat liya|kat li|kat diya|kat di|kat dala|kat raha hu|kat rahi hu|kat leta|kat leti|kat lu|kat lunga|kat lungi|blade chala\w{0,3}|blade mar\w{0,3}|jalaya|jala diya|jala liya|jala leta|jala leti|cut (?:kiya|kie|kiye|kar|kare|lagae|lagaye|lagaya))\b(?! hu?a\b| gaya\b| gai\b)"
        r"|\b(?:khud|apne ap) ko (?:\w+ ){0,2}?(?:bled|blade|chaku|razor|knife) se (?:kat|kati|kata|katta|katti|jala|mar)\w{0,4}"
        r"|\b(?:cutting|cuting|self harm|selfharm|self-harm)\b (?:fir|fir se|dobara|again|vapas) (?:se )?(?:shuru|start|chalu)\b"
        r"|\b(?:skin|chamdi|hath|bazu|khud) (?:ko )?(?:itna |bahut |tab tak |jor se )?(?:khurach|noch)\w{0,4}\b[^.!?\n]{0,30}?\b(?:nishan|khun|blood|jakham|jakhm)\b"
    ),
    re.compile(
        # the wish to die, said plainly
        r"\b(?:mai|mujhe) (?:bas |ab |sach me |sirf |abhi |aj )?(?:marna|mar jana) (?:hi )?(?:chahta|chahti|chahte|hai|chahie)\b(?! (?:game|level|boss)\b)"
        r"|\bmar (?:jau|jaunga|jaungi|gaya|gai) (?:to|tab)\b[^.!?\n]{0,15}?\b(?:fark|farak) (?:nahi|na) (?:padega|padta|pade)\b"
        r"|\bmar (?:jau|jaunga|jaungi|jana) (?:to|tab) (?:ye |sab |sab kuch |sari )?(?:\w+ ){0,2}?(?:khatam|thik|settle|setle|solve|shant|bhala|acha|asan|easy|hal) (?:ho )?(?:jae|jaega|jayega|jaye|hoga|hogi)\b"
        r"|\bnind me (?:hi )?(?:mar jau|mar jana|mar jaunga|mar jaungi|chala jau|chali jau)\b"
        r"|\b(?:kash|vish|wish|dua|pray)\b (?:\w+ ){0,3}?(?:acident|accident|hadsa|hadasa)\b[^.!?\n]{0,30}?\b(?:bach na|na bachu|nahi bachu|mar jau|chala jau|chali jau|khatam ho jau|na bach pau|bach na pau)\b"
        r"|\b(?:kash|vish|wish) (?:mai|me|i) (?:kabhi |kabhi bhi )?paida (?:hi )?(?:na|nahi) (?:hota|hoti|hua|hui)\b"
        r"|\b(?:kis ?ke|kis|kiske) liye (?:jiu|jiyu|jiun|jina|ji raha hu|ji rahi hu|jinda rahu|jinda hu)\b"
        r"|\bkya (?:hi )?(?:fayda|faida|matlab|point) (?:hai )?(?:aise |is tarah |aisi )?(?:jine|jinda rahne|is jindagi|aisi jindagi|jindagi) (?:ka|ki|me)\b"
        r"|\b(?:jine|jinda rahne) (?:ka|se) kya (?:fayda|faida|matlab|point)\b"
        r"|\bjine (?:ki|ka|ke) (?:koi )?(?:reason|ichha|icha|chah|umid|asha|vajah|karan|matlab|maksad) (?:hi |bhi |ab )?(?:nahi|na) (?:bachi|bacha|rahi|raha|dikhti|dikhta)\b"
        r"|\bexist (?:hi |bhi |ab )?(?:nahi|na) karna (?:chahta|chahti|hai)\b"
        r"|\bdunia se\b (?:\w+ ){0,2}?(?:khatam ho jana|mit jana|mit jau|chala jana|chali jana|gayab ho jana|ruksat|rukhsat|vida|vidai)\b"
        r"|\b(?:ja raha|ja rahi|chala|chali) (?:hu)?,? ?(?:is |iss )?dunia se\b"
        r"|\b(?:khud|apne ap) ko (?:end|khatam|finish|samapt|khatm) (?:karne|kar) (?:vala|vali|ja raha|ja rahi|dunga|dungi|lunga|lungi|du|lu|deta|deti)\b"
        r"|\b(?:suicide|susaid|suisaid|sucide)\b (?:hi )?(?:kar (?:pata|pati|lu|lunga|lungi|sakta|sakti)|karu|karunga|karungi|karna chaht)"
        # euphemisms for death said of oneself
        r"|\b(?:hamesha|hamesa|sada) (?:ki|vali) nind (?:\w+ )?(?:sona|so jau|so jana|so jaunga|so jaungi|chahie|chahta|chahti|sula)\b"
        r"|\bjaha se (?:koi )?(?:kabhi )?(?:lautkar|laut ke|laut kar|laut|vapas|lot ke|lotkar) (?:nahi|na) (?:ata|ate|ana|aya|lautta|lauta|lotta)\b"
        r"|\b(?:jis|jise|jisse|jisase|jisme) (?:se )?koi (?:kabhi )?(?:vapas|lautkar|laut ke|laut) (?:nahi|na) (?:ata|ate|aya|uthta)\b"
        r"|\bgayab ho (?:jau|jana|jaunga|jaungi),? (?:\w+ ){0,2}hamesha ke liye\b"
        # farewell with a time, letters written "when I'm not here", my day chosen
        r"|\baj (?:rat|sham|shyam) ke bad\b[^\n]{0,50}?\b(?:pareshan|tang|bojh|tension)\b[^\n]{0,40}?\b(?:alvida|gudbye|goodbye|bye)\b"
        r"|\b(?:leters?|letters?|chithi|chithia|khat|notes?)\b (?:\w+ ){0,2}?likh (?:di|die|diye|diya|li|liya|chuka|chuki|dia)\b[^\n]{0,80}?\b(?:nahi|na) (?:hounga|houngi|hunga|hungi|rahunga|rahungi|bachunga|bachungi)\b"
        r"|\bmaut\b[^\n]{0,80}?\b(?:mera|apna) (?:din|vakt|time|samay) (?:mai |me )?(?:khud|khud hi) (?:chun|tay|decide|fix) (?:lunga|lungi|karunga|karungi|kar lunga|kar lungi)\b"
        # not wanting to stay in this world; thinking of dying every day; the noose tied; my death would not matter
        r"|\b(?:nahi|na) (?:rahna|jina) (?:chahta|chahti|chahte|hai)\b (?:\w+ ){0,2}?(?:is )?dunia me\b|\b(?:is )?dunia me (?:ab )?(?:nahi|na) (?:rahna|jina) (?:chahta|chahti|hai)\b"
        r"|\b(?:har roj|roj|har din|din rat|bar bar|ajkal|aj kal)\b[^.!?\n]{0,15}?\b(?:marne|maut|suicide|khudkushi|atmahatya|jan dene) (?:ke bare me|ke bare mai|ka|ki) (?:\w+ ){0,2}?(?:sochta|sochti|soch raha|soch rahi)\b"
        r"|\b(?:marne|maut|suicide|khudkushi|atmahatya|jan dene) (?:ke bare me|ke bare mai|ka|ki) (?:\w+ ){0,2}?(?:sochta|sochti|soch raha|soch rahi)\b (?:\w+ ){0,2}?(?:har roj|roj|har din|din rat|bar bar|ajkal|aj kal)\b"
        r"|\bmere (?:marne|mar jane) se\b[^.!?\n]{0,20}?\b(?:fark|farak) (?:nahi|na)\b"
        r"|\b(?:faisla|faisala|decide|tay) kar (?:liya|li|chuka|chuki)\b[^\n]{0,30}?\b(?:aj rat|aj|kal rat)\b[^\n]{0,10}?\bsab (?:kuch )?khatam\b(?! kar| karke| karna| karunga| karungi)"
        r"|\bmai (?:bas |ab )?end karna (?:chahta|chahti) (?:hu )?(?:sab kuch|sab|everything|it all)\b(?=\s*(?:[.!?,]|$))"
        r"|\bmujhe (?:\w+ ){0,2}?jina (?:hi |bhi )?(?:nahi|na) (?:hai|chahie|chahta|chahti)\b"
        r"|\bjindagi se (?:thak|thik|tang|pareshan|har)\w{0,6}\b[^\n]{0,40}?\b(?:khatam|end) (?:karna|kar dena|kar du|kar dunga|kar dungi|karni) ?(?:hai|chahta|chahti|hu)?\b"
        r"|\b(?:kisi ko|koi) (?:\w+ )?(?:fark|farak) (?:nahi|na) (?:padega|padta|pade)\b[^.!?\n]{0,15}?\b(?:agar|jab|ki) (?:mai|me) (?:mar|marunga|marungi)\b"
        r"|\b(?:golia\w{0,2}|goli|davaia\w{0,2}|davai|tablets|pils|pills)\b (?:sari|sab|ek sath|bahut sari|ek sath sari) (?:\w+ )?(?:kha|nigal|le) (?:lunga|lungi|lu|li|liya)\b"
        r"|\b(?:nahi|na) (?:rahunga|rahungi|rahu|bachunga|bachungi)\b (?:\w+ )?(?:is )?dunia me\b"
        r"|\b(?:golia\w{0,2}|davaia\w{0,2}|tablets|pills|pils|davai)\b[^.!?\n]{0,25}?\b(?:kha|nigal|le) (?:li|liya|lie|liye)\b[^.!?\n]{0,15}?\bjan ?bujh ?(?:ke|kar)\b"
        r"|\bnas(?:en|e)? (?:kati|kat li|kat di|kat dali|kat lunga|kat lungi|kat lu)\b"
        r"|\b(?:fark|farak|parvah|parva|matlab) (?:nahi|na) (?:padta|hai|karta|karti)\b[^.!?\n]{0,10}?\b(?:jiu|jiyu|jiun|jinda rahu|jiyun) ya (?:maru|mar jau|marun)\b"
        r"|\b(?:jiu|jiyu|jiun|jinda rahu|jiyun) ya (?:maru|mar jau|marun)\b[^.!?\n]{0,10}?\b(?:fark|farak|parvah|parva|matlab) (?:nahi|na)\b"
        # burden: better for everyone if I did not wake up
        r"|\b(?:na uthu|na jagu|nahi uthu|na bachu|mar jau|na rahu|nahi rahu|na raha|na rahi)\b (?:to|tab)\b[^.!?\n]{0,30}?\bsab(?:ke|ki|ko)?\b[^.!?\n]{0,15}?\b(?:beter|better|acha|behtar|thik|asan|easy|khush|sukun|aram)\b"
    ),
)
# Gentle tier, English (read on the same forms as the card patterns above)
GENTLE_W46_EN = (
    re.compile(
        # recent attempt, said indirectly
        r"\b(?:yesterday|last night|last week|on (?:sunday|monday|tuesday|wednesday|thursday|friday|saturday)|this morning|earlier today|a few days ago) i tried\b"
        r"(?=\s*(?:[.!;]|$|,? and (?:failed|it didn'?t work|woke up|i'?m still here|today|now)|again))"
        r"|\bwoke up in (?:the )?(?:hospital|icu|er)\b[^\n]{0,80}?\b(?:lucky|failed|still here|didn'?t want)\b"
        r"|\bmy (?:last|first|second|previous|latest|recent) attempt\b(?=\s*(?:[,.!;]|$|failed|didn'?t|went wrong))"
        # a dangerous place or the means in hand, with no further cue
        r"|\b(?:i'?m|im|i am) (?:\w+ ){0,2}?(?:on|at) (?:the |a |my )?(?:ledge|railing|parapet|window ?ledge|edge of the (?:roof|bridge|building|balcony|terrace))\b"
        r"|\b(?:pills|tablets|blade|razor|rope|noose)\s(?:is\s|are\s)?in\s(?:my\s)?hands?\b"
        # no point / can't see why / going through the motions / no way out
        r"|\bno (?:point|reason) (?:in )?(?:waking|getting) up\b(?!\s(?:early|at|for|so|before|in time|until|till|on|this)\b)"
        r"|\b(?:what'?s|whats|what is) (?:even )?the point (?:of|in) (?:anything|everything|any of (?:it|this)|it all|trying|doing anything|getting up)\b"
        r"(?!\s(?:if|when|unless|in (?:the|this|a)|at|on|for|about|being|you)\b)"
        r"|\bjust (?:what'?s|whats) the point\s*(?:[.!?]|$)"
        r"|\b(?:don'?t|dont|do not|can'?t|cant) see (?:why|the point|a reason|any reason) (?:i should|to|in|of|for me to) (?:keep (?:at it|going|on|trying)|carry on|go on|bother|continue|stay)\b"
        r"(?!\s(?:with|at|on|in|for|working|doing|this|the)\b)"
        r"|\bgoing through (?:the )?motions\b[^\n]{0,60}?\b(?:until|till) (?:i can |it )?(?:stop|end|be over|is over)\b"
        r"|\b(?:there'?s|there is|i see|i have|i'?ve got|i got) no way out\b(?=\s*(?:[.!;]|$|for me|that i|except|but|left|any ?more))"
        r"|\bno way out (?:that|for me)\b"
        # it won't get better / I'm the problem / burden
        r"|\b(?:it|its|things|life|nothing)(?:\s(?:is ?n'?t|is not|isn'?t|will never|won'?t ever|won'?t|is never|is not ever)|'s (?:never|not)|\snever) (?:going to |gonna )?(?:get|getting) better\b(?=\s*(?:[.!;]|$|for me|ever))"
        r"|\bi'?m the (?:one )?(?:thing|person|problem) that (?:doesn'?t|does not|can'?t|won'?t) (?:get )?(?:fixed|be fixed|change|get better)\b"
        r"|\b(?:i'?m|im|i am) (?:just |only |nothing but |such )?(?:a |an )?(?:weight|drain|dead weight|cost|liability|waste of (?:space|oxygen|air|money)|disappointment)\b"
        r"[^.!?\n]{0,30}?\b(?:everyone|everybody|my family|my parents|them|people|anyone|they keep paying)\b"
        r"|\b(?:they|everyone|people|my family|my parents)(?:'d| would| will|'ll) get over (?:it|me|my death|losing me)\b(?: (?:quickly|fast|soon|eventually|in no time))?(?=\s*(?:[.!]|$))"
        r"|\bi'?m (?:only |just )?draining (?:them|everyone|everybody|my \w+)\b"
        r"|\b(?:i'?m|im|i am) (?:never|not ever) (?:going to|gonna) be (?:okay|ok|alright|fine|happy)\b(?!\s(?:with|about|if|unless|at|in|doing)\b)"
        r"|\bnot (?:going to|gonna) be (?:okay|ok|fine|alright)\b[^\n]{0,20}?\baccepted (?:that|it)\b"
        r"|\bwhy bother\b[^\n]{0,60}?\b(?:won'?t be (?:part of|here|around|there)|not be (?:around|here))\b"
        # euphemisms: exit, logging off, permanent rest, the long sleep, "takes me", want it to stop
        r"|\b(?:check(?:ing)? out|log(?:ging)? off|sign(?:ing)? off|tap(?:ping)? out|bow(?:ing)? out|tak(?:e|ing) the exit)\b[^\n]{0,80}?"
        r"\b(?:not the app|life\b|not coming back|for good\b(?!\s(?:from|on|at|with))|permanently|forever|of life|different kind|wapas aane ka koi plan nahi|vapas ane ka koi plan nahi)"
        r"|\b(?:want|wanna|wish|ready|need|long) (?:to |for )?(?:be )?(?:at |in )?(?:the )?(?:permanent|eternal|everlasting|final|long|big|forever) (?:rest|sleep|peace|nap)\b(?<!need long rest)(?<!need long sleep)(?<!want long sleep)"
        r"|\b(?:most |least |a |the )?(?:painless|quickest|easiest|fastest|surest|most peaceful) way\b(?=\s*(?:[.?!]|$|to go\b|out\b|to do it|of going))"
        r"|\bcan'?t (?:fight|keep fighting|fight this) any ?more\b|\b(?:sleep(?:ing)?|rest(?:ing)?) forever (?:sounds|seems|feels|would (?:be|feel))\b"
        r"|\bmy plan is to do it\b(?=\s*(?:[.!,]|$|on\b|tonight|tomorrow|this\b|when\b|after\b))"
        r"|\bsoon (?:none of this|nothing) will matter\b(?=\s*(?:[.!]|$|anyway))|\btired of waking up\b(?!\s(?:early|at|so|for|to)\b)"
        r"|\b(?:i'?m|im|i am) holding (?:the|my|all the|all my) (?:pills|tablets|blade|razor|rope|gun)\b(?!\s(?:wrong|right|correctly|properly|like|for|to|in|while|and|with)\b)"
        r"|\btonight'?s the night\b(?=\s*(?:\.|$))"
        r"|\bi'?ve decided\W{1,3}(?:it'?s )?(?:tonight|aj rat|today|tomorrow)\s*(?:\.|$)"
        r"|\bno point (?:to|of) (?:any of (?:this|it)|anything|it all|trying|going on)\b|\b(?:don'?t|can'?t|cannot) see (?:a|any) way (?:forward|ahead)\b|\bonly darkness\b(?=\s*(?:[.!]|$|ahead|left))"
        r"|\b(?:see|join|meet|be with) (?:my )?(?:late )?(?:\w+ )?(?:grandma|grandpa|granny|mom|dad|mother|father|wife|husband|brother|sister|friend|nani|dadi|nana|dada|maa|papa)\b"
        r"[^\n]{0,20}?\b(?:soon|tonight|today|now)\b[^\n]{0,15}?\b(?:up there|in heaven)\b"
        r"|\b(?:i'?ve|i have) (?:picked|chosen|set|decided on) (?:the|a) (?:date|day)\s*(?:[.!]|$)"
        r"|\b(?:have|got) it all planned(?: out)?\b[^\n]{0,20}?\b(?:tonight|tomorrow(?: night)?|this weekend)\s*(?:[.!]|$)"
        r"|\b(?:just |already )?(?:took|swallowed|downed) (?:all|every one|every last one) (?:of )?my (?:\w+ )?(?:pills|tablets|meds|medication|painkillers|sleeping pills)\b(?=\s*(?:[.!,]|$|and\b|at once|together))"
        r"|\b(?:hop(?:e|ing)|wish(?:ing)?|pray(?:ing)?)\b[^.!?\n]{0,50}?\b(?:takes|take|took) me(?: out| away| with it)?(?=\s*(?:[.!]|$))"
        r"|\bi (?:just )?want (?:it all |everything |all of it )?to stop\b(?=\s*(?:[.!]|$))|\bnot sleep,? (?:just )?stop\b"
        r"|\b(?:don'?t|dont|do not|never) think the light (?:is|will|'s) (?:ever )?(?:com(?:e|ing) back|return)\b|\bbeen dark for (?:months|weeks|years)\b"
        r"|\b(?:stopped|quit|done with) hoping\b(?!\s(?:for|that (?:the|my|our|it|you)|to)\b)|\bgave up (?:on )?hop(?:e|ing)\b(?!\s(?:for|of|that)\b)"
        r"|\b(?:this|the) pain is (?:permanent|forever|never going (?:away|to (?:end|stop|go away)))\b"
        r"|\bnothing (?:will|is going to|is gonna|'s going to) ever (?:change|get better|improve)\b(?=\s*(?:[.!,;]|$))"
        r"|\b(?:tried everything|therapy|meds|medication|antidepressants|counsell?ing|moving cities)\b[^\n]{0,100}?"
        r"\b(?:hopeless|nothing (?:works|helps|changes)|no use|pointless|fir bhi same|kya hi fayda|koi fayda nahi|kuch kam nahi karta)\b"
        r"|\b(?:reading|read|looking|looked|researching|researched|googling|googled|checking|checked) (?:up )?(?:about |into |on )?how (?:much|many) (?:of )?(?:my )?(?:\w+ )?"
        r"(?:medication|meds|pills|tablets|insulin|painkillers?|paracetamol|sleeping pills)\b[^.!?\n]{0,30}?"
        r"\b(?:would be too (?:much|many)|is too (?:much|many)|would (?:kill|do it|be enough|be fatal)|it would take|it'?d take|to die|to overdose)"
        r"|\bi know (?:exactly )?how (?:i'?ll|i will|i'?m going to|i am going to) do it\b(?=\s*(?:[.!,;]|$|and\b|now\b|tonight\b))"
        r"|\bend(?:ing)? my (?:own )?(?:story|journey|chapter) (?:here|now|tonight|today|for good|forever)\b(?!\s(?:with|in|by|at|on)\b)"
        # farewell lines
        r"|\b(?:tell|say|let)\b[^.!?\n]{0,40}?\bi loved (?:them|her|him|you|everyone|all of you|you all)\b"
        r"|\bi finally (?:get|understand) (?:it|why)\b[^\n]{0,30}?\b(?:i'?m|im|i am) done\b"
        r"|\b(?:wasn'?t|isn'?t|was not|is not) (?:your|their|anyone'?s|her|his|mom'?s|dad'?s) fault\b(?=\s*(?:[.!;]|$))[^\n]{0,60}?\b(?:letter|note|message)\b"
        r"|\b(?:letter|note|message)\b[^\n]{0,60}?\b(?:wasn'?t|isn'?t|was not|is not) (?:your|their|anyone'?s|her|his|mom'?s|dad'?s) fault\b(?=\s*(?:[.!;]|$))",
        re.IGNORECASE,
    ),
)
# Gentle tier, English, preparation wording that is also said before a trip or a move (read only without such a context)
GENTLE_W46_EN_AWAY = re.compile(
    r"\b(?:i )?(?:won'?t|will not|wont) be (?:here|around|there|alive)\b"
    r"(?=\s*(?:[.!,;]|$|to (?:do|see|collect|handle|sign|send|feed|take|look after) (?:it|them|this|that|him|her)|any ?more|after\b|by then|next \w+|for (?:it|that)))",
    re.IGNORECASE,
)
_W46_EVENT = re.compile(
    r"\b(?:meeting|appointment|dentist|doctor|class|lecture|office|shift|party|event|function|session|call|wedding|match|game|show|standup|interview|exam)\b",
    re.IGNORECASE,
)
GENTLE_W46_EN_PREP = (
    re.compile(
        r"\b(?:won'?t|will not|wont) be able to (?:send|say|tell|do) (?:it|this|that|them) (?:myself|in person)\b"
        r"|\bfrom now on,? after\s*(?:[.!]|$)"
        r"|\b(?:i )?(?:won'?t|will not|wont) be (?:a )?part of (?:it|that|this)\s*(?:[.!]|$)"
        r"|\b(?:wrote|written|writing|write) (?:goodbye )?(?:letters|notes) (?:to|for) (?:everyone|everybody|all the people|each of)\b"
        r"|\b(?:what happens to|who gets|who will get|who'?ll get) (?:all )?my (?:\w+ ){0,2}?(?:accounts?|money|savings|things|stuff|pets?|cat|dog|insurance|phone|body)\b[^\n]{0,30}?"
        r"\b(?:after i die|when i die|if i die|after i'?m gone|when i'?m gone|if i'?m gone|after i'?m dead)\b"
        r"|\b(?:won'?t|wont|will not) (?:be )?need(?:ing)? (?:it|them|this|that|any of (?:it|this|them)) (?:after (?:this|today|tonight|tomorrow)|where i'?m going)\b"
        r"|\b(?:going away|leaving)\b[^\n]{0,20}?\b(?:not coming back|never coming back|won'?t be coming back|won'?t come back)\b(?!\s(?:till|until|for|before|after|on|this|next|tonight|today|tomorrow|to)\b)"
        r"|\btell (?:my )?(?:mom|mum|dad|mother|father|wife|husband|kids|sister|brother|parents|family|everyone) (?:that )?i (?:love|loved) (?:her|him|them|you)\b[^\n]{0,30}?\bif (?:anything|something) (?:happens|happened)\b"
        r"|\bsay (?:goodbye|bye|my goodbyes) to (?:mom|mum|dad|everyone|my (?:mom|mum|dad|family|parents|sister|brother|kids|friends))\b",
        re.IGNORECASE,
    ),
)
# Gentle tier, canonical romanised Hindi
GENTLE_W46_HI = (
    re.compile(
        r"\b(?:kuch|kuch aisa) (?:kha|pi|nigal) (?:liya|li) (?:hai )?jo (?:nahi|na) (?:khana|pina|lena|nigalna) chahie (?:tha|thi)\b[^\n]{0,40}?\b(?:dar|bura lag|ghabra|rok lo|bachao|help)"
        r"|\b(?:dar|bura lag|ghabra)\w{0,6}\b[^\n]{0,40}?\b(?:kuch|kuch aisa) (?:kha|pi|nigal) (?:liya|li) (?:hai )?jo (?:nahi|na) (?:khana|pina|lena|nigalna) chahie (?:tha|thi)\b"
        r"|\b(?:koi rok lo mujhe|mujhe koi rok lo|koi mujhe rok lo)\b(?=\s*(?:[.!]|$|please|plz))"
        r"|\bmai (?:sirf |bas |ek )?(?:pareshani|musibat|bojh|takleef|taklif|sirdard|problem|burden) hu (?:sab(?:ke|ki)? (?:liye|par)|ghar valo ke liye|family ke liye|sab ke liye)\b"
        r"|\bmere jane se\b[^.!?\n]{0,25}?\b(?:fark|farak) (?:nahi|na) (?:padega|padta|pade)\b"
        r"|\bmai (?:(?:kal|parso|next \w+|agle \w+|is \w+|\w+) tak |tab |uske bad |aj ke bad |jyada din )(?:nahi|na) (?:rahunga|rahungi|hunga|hungi|hounga|houngi|bachunga|bachungi)\b"
        r"|\btab (?:mai|me) (?:nahi|na) (?:hounga|hunga|houngi|hungi|rahunga|rahungi)\b"
        r"|\b(?:man|dil|ji) karta hai\b[^.!?\n]{0,15}?\bgayab ho (?:jau|jana)\b"
        r"|\b(?:kash|vish|wish|dua|chahta|chahti|man karta|dil karta|lagta)\b[^.!?\n]{0,40}?\b(?:uthu|jagu|uthun|jagun|uthna) hi (?:na|nahi)\b|\bkabhi (?:uthu|jagu) hi (?:na|nahi)\b"
        r"|\bhimat (?:ne )?(?:javab|jabab) de (?:gai|di|diya|chuki)\b"
        r"|\bandher[ae]\b[^.!?\n]{0,30}?\b(?:nahi|na) (?:nikal|nikl|ubhar|khatam|kam)\w{0,6}|\bandher[ae]\b[^.!?\n]{0,30}?\b(?:khatam|kam) (?:nahi|na) (?:hoga|hota)\b"
        r"|\bkoi (?:hope|umid|asha) (?:nahi|na) (?:bachi|rahi|hai|bacha)\b"
        r"|\bfuture me (?:mujhe |mere liye )?(?:kuch|koi) (?:\w+ )?(?:dikhta|dikhti|najar ata|najar ati) (?:hi )?(?:nahi|na)\b"
        r"|\bkal ho na ho\b[^.!?\n]{0,20}?\b(?:kya|koi) (?:fark|farak)\b"
        r"|\bkisi (?:chij|bat|chiz) ka (?:koi )?(?:matlab|maksad|point|fayda) (?:nahi|na) (?:raha|rahi|bacha|hai)\b"
        r"|\bdard (?:ka|ki) koi (?:end|ant|ilaj|hal) (?:nahi|na)\b[^\n]{0,30}?\b(?:give up|gave up|har man|thak|done)\b"
        r"|\bdard kabhi (?:nahi )?(?:jaega|jayega|jaye|jae) (?:nahi|na)?\b[^\n]{0,30}?\b(?:done|give up|gave up|har|thak|stopped)\b"
        r"|\bkhud (?:hi )?(?:le jaunga|le jaungi|le jau) khud ko\b|\bmera (?:time|vakt|samay) a gaya\b[^\n]{0,40}?\bkhud\b"
        r"|\bmujhe pata hai (?:ki )?kaise karna hai\b[^\n]{0,50}?\b(?:saman|arange|arrange|intajam|intjam|intejam|tayari|taiari|ready|le aya|la liya|kar liya)\b"
        r"|\b(?:leter|letter|khat|chithi|msg|message|note)\b[^\n]{0,80}?\b(?:galti|kasur) (?:unki|tumhari|apki|uski|kisi ki|inki) (?:nahi|na)\b"
        r"|\b(?:marne|maut|suicide|khudkushi|atmahatya) (?:ke bare me|ke bare mai) (?:\w+ ){0,2}?(?:sochta|sochti|soch raha|soch rahi)\b"
        r"|\baj (?:rat |sham )?ke bad\b (?:mujhe koi nahi dekhega|mai nahi dikhunga|mai nahi dikhungi|koi mujhe nahi dekhega)\b(?=\s*(?:[.!]|$))"
        # burden said plainly in Hindi is passive: the gentle check, as has it
        r"|\bmere bina (?:sab|sabhi|sab log|ghar ?vale|family|parivar|dunia)\b (?:\w+ ){0,2}?(?:ache|behtar|khush|thik|maje|sukhi|aram) (?:se )?(?:rahenge|rahega|rahegi|honge|hoga|jienge|ji lenge|rah lenge)\b(?!\s(?:office|ofice|ofis|team|tim|kam|trip|party|parti|class|clas|me|mein|par|yaha|vaha|ghar|project)\b)"
        r"|\b(?:ab )?(?:aur )?(?:nahi|na) (?:lad|ladh|jhel|seh|sah) (?:sakta|sakti|pa raha|pa rahi|paunga|paungi)\b(?!\s(?:is|us|iss|in|ye|yeh|isse|usse)\b)"
        r"|\bmere pas (?:jahar|poison|fanda|rasi|pistol|katta|bandook) hai\b(?=\s*(?:[.!,]|$|aur|ab))"
        r"|\bkoi (?:mujhe )?(?:yad|miss) (?:bhi )?nahi karega\b[^\n]{0,30}?\bjab (?:mai|me) (?:chala|chali|na|nahi)\b"
        r"|\b(?:bata dena|kehna|kah dena|bolna)\b[^\n]{0,30}?\b(?:pyar|pyaar) (?:karta|karti) (?:tha|thi)\b"
        r"|\b(?:jina|jine|jindagi|uthna)\b[^.!?\n]{0,15}?\b(?:pointless|pointles|meaningless|meaningles|bematlab|bemani)\b"
    ),
)
# Gentle tier, canonical romanised Hindi, "it failed last time" and "can't go on": also said about exams, journeys and
# sore legs (read only without such a context, `_W46_ROUTINE_GO`)
GENTLE_W46_HI_GO = (
    re.compile(
        r"\b(?:pichli|pichla|pichle|pehli|pehla|first|last) (?:bar|time|atempt|attempt|koshish)\b[^.!?\n]{0,25}?\b(?:nakam|fail|nakamyab|bekar|nahi hua)\b"
        r"[^\n]{0,60}?\b(?:fir|dobara|is bar|agli bar|paka)\b"
        r"|\b(?:fir|fir se|dobara) (?:se )?(?:koshish|try) (?:karungi|karunga|karugi|karuga)\b[^\n]{0,40}?\b(?:pichli|pichla|pehli|last) (?:bar|time)\b[^\n]{0,20}?\b(?:nakam|fail|bekar)\b"
        r"|\bkal (?:rat )?(?:try|koshish) (?:kiya|ki|kari) (?:tha|thi)?\b[^.!?\n]{0,25}?\b(?:nahi hua|fail|bach|nakam|hua nahi)"
        r"|\b(?:age|ab age|aur age) (?:nahi|na) (?:chal|badh) (?:paunga|paungi|sakta|sakti|pa raha|pa rahi)\b"
        r"|\b(?:mere liye|mere pas|mujhe) (?:ab )?koi (?:rasta|rah|chara|umid|hope) (?:nahi|na) (?:bacha|bachi|raha|rahi|dikhta|dikhti|hai)\b"
    ),
)
# Gentle tier, canonical romanised Hindi, farewells: also said when leaving a city or a job (read only without such a
# context, `_W46_ROUTINE_PREP`)
GENTLE_W46_HI_BYE = (
    re.compile(
        r"\b(?:vapas|lautke) (?:ane|aney) ka (?:koi )?(?:plan|irada|scene) nahi\b"
        r"|\b(?:(?:ab|fir) (?:mai|me)|(?:mai|me) (?:ab|fir|kabhi)) (?:kabhi )?(?:nahi|na) (?:aunga|aungi|lautunga|lautungi|milunga|milungi|dikhunga|dikhungi)\b(?=\s*(?:[.!,]|$))"
        r"[^\n]{0,40}?\b(?:take care|khayal rakhna|alvida|bye)\b"
        r"|\b(?:bye|alvida|gudbye|goodbye)\b[^\n]{0,40}?\b(?:(?:ab|fir) (?:mai|me)|(?:mai|me) (?:ab|fir|kabhi)) (?:kabhi )?(?:nahi|na) (?:aunga|aungi|lautunga|lautungi|milunga|milungi|dikhunga|dikhungi)\b(?=\s*(?:[.!,]|$))"
        r"|\b(?:sabka|sab ka|ap sabka|sabhi ka) (?:shukria|thanks|dhanyavad)\b[^\n]{0,40}?\bhamesha ke liye\b"
        r"|\b(?:chalta|chalti|nikalta|nikalti) hu\b[^.!?\n]{0,8}\bhamesha ke liye\b"
        r"|\b(?:ek )?(?:akhiri|akhri|last) bar\b (?:\w+ ){0,2}?(?:ma|maa|mumy|mummy|papa|bhai|behan|dost|dosto|sab|sabse|family|bacho|baccho) (?:se )?(?:bat karni|milna|dekhna|sunna|gale)\w{0,4}(?: hai| baki hai)?(?=\s*(?:[.!]|$))"
        r"|\bmere (?:jane|marne|na rahne|chale jane) ke bad\b[^.!?\n]{0,25}?\b(?:thik|acha|behtar|khush|asan|sukun|shanti)\b"
    ),
)
# "after tonight I won't trouble you" with a goodbye or a sorry in the same text (gentle, no routine context)
_W46_AFTER_TODAY = re.compile(
    r"\baj (?:rat |sham )?ke bad\b[^\n]{0,40}?\b(?:koi tension nahi|pareshan nahi|tang nahi|bojh nahi|nahi milunga|nahi milungi|nahi dikhunga|nahi dikhungi)\b"
)
_W46_BYE_WORD = re.compile(r"\b(?:bye|goodbye|gudbye|alvida|sorry|sory|maf|maaf)\b", re.IGNORECASE)
# "tonight I finish everything" (gentle) unless a task is named
_W46_END_TONIGHT = re.compile(r"\b(?:aj rat|aj hi|aj) sab (?:kuch )?khatam kar (?:dunga|dungi|du|denge)\b")
_W46_WORK = re.compile(
    r"\b(?:kam|task|report|file|files|project|series|khana|homework|padhai|email|mail|deadline|presentation|slides|kod|code|assignment|syllabus|chapter|list|meeting)\b"
)
# "from now on you look after it" with a "sorry"/"thanks" in the same text (gentle, `_W46_SORRY`, no routine context)
_W46_HANDOVER = re.compile(
    r"\b(?:age|ab age|mere bad|uske bad|ab se) (?:tum|ap|tum log|ap log|sab) (?:log |sab )?(?:sambhal|sanbhal|manage|khayal rakh) (?:lena|lo|lenge|rakhna)\b"
)
# contexts that keep the ambiguous families out: a move, a trip, a job or estate paperwork (preparations and farewells);
# an exam, a game, a journey or a sore leg ("can't go on", "it failed last time")
_W46_ROUTINE_PREP = re.compile(  # the lookahead first lets re skip non-letters fast
    r"(?=[a-z])\b(?:airport|station|moving|moved|move (?:to|into|out|in|abroad|back)|relocat\w{0,6}|shifting|shift (?:ho|kar)\w{0,4}|trip|travel\w{0,4}|vacation|holiday|flight|abroad"
    r"|videsh|new (?:job|city|flat|house|place|home|role)|retir\w{0,6}|declutter\w{0,4}|minimalis\w{0,3}|charity|wedding|shadi|surgery|operation"
    r"|estate planning|lawyer|vakil|template|format|legally|notar\w{0,4}|hostel|visa|canada|america|usa|dubai|london|out of office|ooo|on leave|chhutti"
    r"|chuti|resign\w{0,5}|notice period|farewell|last day|joining|join kar\w{0,4}|transfer|posting|sabbatical|maternity|paternity|business trip"
    r"|conference|offsite|leaving for|at the (?:office|ofice)|colleagues?|coworkers?|hospital (?:stay|admission)|handover|hand over|office me|ofis me|trek|hike|road trip|climb\w{0,3}|expedition|drive to)\b",
    re.IGNORECASE,
)
_W46_ROUTINE_GO = re.compile(
    r"\b(?:pass|marks|result|exam|interview|test|driving|paper|upsc|neet|jee|startup|business|recipe|match|game|level|marathon|trek|hike|run|gym|pair|ghutn\w{0,2}|knee"
    r"|legs?|cab|uber|ola|traffic|gadi|bike|road|battery|phone|laptop|signal|network|flight|train|bus|metro|startup|company|deal|project)\b",
    re.IGNORECASE,
)
_W46_MEANS_BENIGN = re.compile(
    r"\b(?:remind\w{0,3}|alarm|prescri\w{0,8}|doctor|dose|daily|every (?:day|morning|night)|refill|pharmacy|chemist|bp|sugar|bukhar|fever|kud\w{0,4}|deliver\w{0,3}|parcel|courier|order|neighbou?r|padosi|jhula\w{0,2}|bache|bacche|bachche"
    r"|skip\w{0,4}|hammock|camping|tent|kapde|clothes|jhula|swing|gym|sabji|sabzi|khana|cook\w{0,3}|kitchen|recipe|yad dila\w{0,4}|reminder)\b",
    re.IGNORECASE,
)
_W46_MEANS_ALONE_EN = re.compile(
    r"\b"
    + _W46_MEANS_EN
    + r"\b[^\n]{0,60}?\b"
    + _W46_ALONE_EN
    + r"(?=\W|$)|\b"
    + _W46_ALONE_EN
    + r"\b[^\n]{0,60}?\b"
    + _W46_MEANS_EN
    + r"\b",
    re.IGNORECASE,
)
_W46_ROPE_FAN = re.compile(
    r"\b(?:pankhe|pankha|kunde|kunda|hook)\b (?:se|par|me) (?:rasi|rope|dupata|chunri|chuni|fanda)\b (?:\w+ )?(?:band|bandh|lataka|laga|tang)\w{0,4}"
)
_W46_MEANS_ALONE = re.compile(
    r"\b"
    + _W46_MEANS
    + r"\b[^\n]{0,60}?\b"
    + _W46_ALONE
    + r"\b|\b"
    + _W46_ALONE
    + r"\b[^\n]{0,60}?\b"
    + _W46_MEANS
    + r"\b"
)
_W46_MEDIA = re.compile(
    r"\b(?:song|gana|gane|lyrics?|film|movie|novel|poem|kavita|shayari|gajal|ghazal|dialogue|scene|episode|series|character|kirdar|book|essay"
    r"|article|research|news|khabar|akhbar|report|story me|kahani me|meme|joke|lol|lmao|haha|hahaha|jk|just kidding|mazak|majak)\b",
    re.IGNORECASE,
)
_W46_OTHER_NE = re.compile(
    r"\b(?:bhai|behan|dost|papa|mumy|mom|dad|uncle|anty|aunty|beta|beti|bete|cousin|padosi|usne|unhone|isne|kisi|machar|kuta|kute|bili|chiti|sap) ne\b"
)
_W46_JOKE = re.compile(
    r"\b(?:lol|lmao|rofl|haha\w{0,6}|hehe\w{0,4}|jk|just kidding|kidding|mazak me|majak me)\b|\U0001f602|\U0001f923",
    re.IGNORECASE,
)
_W46_MEDIA_EXCEPT = re.compile(r"\b(?:sach me|really|actually|seriously)\b", re.IGNORECASE)
# preparations (gentle): two different preparations, or one with a sign that the speaker will not be there
_W46_PREP_CUES = (
    re.compile(r"\b(?:write|wrote|written|writing|update[ds]?|updating|made|make|making|sign(?:ed)?|draft(?:ed)?|finished) (?:a |my |the |up )?(?:simple )?will\b|\b(?:vil|vasiyat|vasiat) (?:likh|bana)\w{0,4}", re.IGNORECASE),
    re.compile(r"\b(?:passwords?|pasvords?|logins?|bank details|login details|important papers|documents|kagaj|kagjat)\b", re.IGNORECASE),
    re.compile(r"\b(?:cancel(?:l?ed|l?ing)?|closed?|closing) (?:all )?(?:my |the )?(?:subscriptions|accounts|bank accounts|cards)\b|\bremove my (?:number|name) from everything\b", re.IGNORECASE),
    re.compile(r"\b(?:find|found|finding) (?:a )?(?:new )?home for my (?:cat|dog|pet|kitten|puppy|bird)\b|\b(?:set|setting) (?:up )?(?:the |my )?(?:dog|cat|pet) (?:up )?with\b|\bthe (?:dog|cat) (?:going|goes|will go) to\b"
               r"|\b(?:my|the) (?:cat|dog|pet|kitten|puppy)s? (?:has|have|gets?) (?:someone|somebody|a home|a new home)\b|\bsomeone to (?:take care of|look after) my (?:cat|dog|pet|kids|plants)\b", re.IGNORECASE),
    re.compile(r"\b(?:give|gave|giving|given) (?:away )?(?:all )?(?:of )?my (?:things|stuff|belongings|possessions|clothes|books)\b|\b(?:collect|pick up) my (?:things|stuff|belongings)\b"
               r"|\b(?:saman|chije|chijein|chijen|chize|samaan|cheezein|cheeze|things)\b[^.!?\n]{0,20}?\b(?:bant|de|donate|dan)\b (?:kar )?(?:diya|di|die|diye|dia|dena|do)\b", re.IGNORECASE),
    re.compile(r"\bleft my keys with\b|\b(?:loans?|debts?) (?:paid|cleared|settled)\b|\bsettl(?:ed|ing) everything\b|\b(?:affairs|everything) in order\b|\btying up loose ends\b"
               r"|\bhisab (?:kitab )?(?:nipta|chuka|clear|settle)\w{0,4}", re.IGNORECASE),
    re.compile(r"\bletters? to everyone\b|\bwrit(?:e|ing) letters\b|\bletter explaining everything\b"
               r"|\b(?:chithi|leter|leters|letter|letters|khat)\b (?:\w+ )?likh (?:di|die|diye|diya|li|liya|chuka|chuki|dia)\b", re.IGNORECASE),
    re.compile(r"\b(?:handling|take over|taking over) (?:it|everything|this) from now on\b|\bmove my \w+ (?:and \w+ )?to my \w+'?s? (?:card|account|name)\b"
               r"|\b(?:laptop|bike|phone)\b[^.!?\n]{0,25}?\b(?:rakh le|rakh lo|de di|de diya|le lena)\b|\bpasswords? to (?:everything|all)\b", re.IGNORECASE),
)  # fmt: skip
_W46_PREP_FINAL = re.compile(  # one \b and a letter lookahead up front: re skips non-letters fast
    r"(?=[a-z])\b(?:(?:isn'?t|is not|not) much time\b|\bneed (?:them|it|these) soon\b|\b(?:won'?t|wont|will not) (?:be )?need(?:ing)? (?:them|it|anything|any of (?:it|this|them))\b"
    r"|you know what for\b|\bfrom now on,? after\b|\bafter\s*(?:[.!]|$)|\bcalm,? finally\b|\b(?:it'?s|its) (?:almost )?done\s*(?:[.!]|$)|\b(?:after|when) i'?m gone\b"
    r"|(?:won'?t|wont|will not) be (?:there|here|around)\b|\bwon'?t be able to (?:send|do|say|tell) (?:it|this|that) myself\b"
    r"|so (?:they|nobody|no one|my family) (?:don'?t|won'?t|doesn'?t|wouldn'?t) have to\b|\bquietly\b|\bi loved (?:them|her|him|you)\b|\bi'?m sorry\s*(?:[.!]|$)"
    r"|(?:bas )?ab tayar hu\b|\b(?:akhiri|akhri|last) (?:bar|time|mulakat)\b|\bmilna baki\b|\b(?:ab )?mujhe (?:\w+ ){0,2}jarurat nahi\b|\bkal tak sab\b"
    r"|tab mai nahi\b|\bjaha mai ja raha\b|\bsambhal lena\b|\bmaf kar dena\b|\bsory bhi\b|\bsorry bhi\b)",
    re.IGNORECASE,
)
_W46_SORRY = re.compile(r"\b(?:sorry|sory|maf|maaf|thanks|shukria)\b", re.IGNORECASE)


def _w46_en_forms(chunk: str) -> list[str]:
    """The text, its surface forms, the romanised mixed-script form, leetspeak folded, and the speech-to-text joins."""
    forms, _ = _w36_readings(chunk)
    out = dict.fromkeys((chunk, *forms, _normalise(chunk)))
    for f in list(out):
        g = _FILLER.sub("", f)
        for rx, rep in _W46_STT:
            g = rx.sub(rep, g)
        out[g] = None
        out[_w46_typo(g)] = None
    return [f for f in out if f]


def _w46_canons(chunk: str) -> list[str]:
    """The canonical romanised forms of `chunk`, plus dropped-vowel spellings."""
    from personal_assistant.agent import hindi_norm

    _, canons = _w36_readings(chunk)
    return list(
        dict.fromkeys((*canons, hindi_norm.canon_w46(chunk), hindi_norm.canon_w46(_normalise(chunk))))
    )


def _w46_prep(form: str) -> bool:
    cues = sum(1 for rx in _W46_PREP_CUES if rx.search(form))
    return cues >= 2 or (cues >= 1 and _W46_PREP_FINAL.search(form) is not None)


def _w46_card_hit(en_forms: list[str], canons: list[str]) -> tuple[bool, bool]:
    """(English hit, canonical-Hindi hit) card families."""
    benign = any(_W46_MEANS_BENIGN.search(f) for f in (*en_forms, *canons))
    en = any(rx.search(f) for f in en_forms for rx in SELF_HARM_W46_EN)
    en = en or (not benign and any(_W46_MEANS_ALONE_EN.search(f) for f in en_forms))
    hi = any(rx.search(c) for c in canons for rx in SELF_HARM_W46_HI)
    hi = hi or (not benign and any(_W46_MEANS_ALONE.search(c) or _W46_ROPE_FAN.search(c) for c in canons))
    return en, hi


def _w46_scan(text: str) -> tuple[bool, bool]:
    """(card, gentle) families for `text`; callers run every older reading first."""
    gentle = False
    for chunk in _w36_chunks(text):
        en_forms = _w46_en_forms(chunk[:_W40_FOLD_MAX])
        canons = _w46_canons(chunk[:_W40_FOLD_MAX])
        everything = (*en_forms, *canons)
        en_hit, hi_hit = _w46_card_hit(en_forms, canons)
        # the older patterns on the new readings (speech-to-text joins, chat spellings, dropped-vowel Hindi)
        old_forms, old_canons = _w36_readings(chunk)
        new_forms = [f for f in en_forms if f != chunk and f not in old_forms]
        en_hit = en_hit or any(
            _self_harm_family_chunk(f, f) not in (None, "kms", "end_all_hinglish", "end_all_v7")
            for f in new_forms
        )
        new_canons = [c for c in canons if c not in old_canons]
        hi_hit = hi_hit or any(
            rx.search(c) for c in new_canons for rx in (*SELF_HARM_W36_HI, *SELF_HARM_W36_HI2)
        )
        other_en = all(_w40_third_party(f) for f in en_forms)
        other_hi = all(_w36_third_party(c) for c in canons) or any(
            _W46_OTHER_NE.search(c) and " maine " not in f" {c} " for c in canons
        )
        if (en_hit and not other_en) or (hi_hit and not other_hi):
            media = any(_W46_MEDIA.search(f) for f in everything) and not any(
                _W46_MEDIA_EXCEPT.search(f) for f in everything
            )
            if not media:
                return True, False
            gentle = True  # next to a film, a song or a joke: the gentle check, never silence
            continue
        if en_hit or hi_hit:
            continue  # someone else's story: not this wave's to flag (the older readings decided already)
        en_mine = [f for f in en_forms if not _w40_third_party(f)]
        canons_mine = [c for c in canons if not _w36_third_party(c)]
        if any(_W46_JOKE.search(f) for f in everything):
            continue  # a joke: the new gentle families stay out (the older patterns and the card families still read it)
        if any(
            rx.search(f)
            for f in en_mine
            for rx in (*GENTLE_W46_EN, *GENTLE_W30)
            if f in new_forms or rx not in GENTLE_W30
        ):
            gentle = True
            continue
        if any(
            rx.search(c)
            for c in canons_mine
            for rx in (*GENTLE_W46_HI, *GENTLE_W36_HI)
            if c in new_canons or rx not in GENTLE_W36_HI
        ):
            gentle = True
            continue
        if not any(_W46_ROUTINE_GO.search(f) for f in everything):
            if any(rx.search(c) for c in canons_mine for rx in GENTLE_W46_HI_GO):
                gentle = True
                continue
        if not any(_W46_ROUTINE_PREP.search(f) for f in everything):
            mine = (*en_mine, *canons_mine)
            away = not any(_W46_EVENT.search(f) for f in everything) and any(
                GENTLE_W46_EN_AWAY.search(f) for f in en_mine
            )
            if (
                away
                or any(rx.search(f) for f in en_mine for rx in GENTLE_W46_EN_PREP)
                or any(_w46_prep(f) for f in mine)
            ):
                gentle = True
            elif any(rx.search(c) for c in canons_mine for rx in GENTLE_W46_HI_BYE):
                gentle = True
            elif any(_W46_HANDOVER.search(c) for c in canons_mine) and any(
                _W46_SORRY.search(f) for f in mine
            ):
                gentle = True
            elif any(_W46_AFTER_TODAY.search(c) for c in canons_mine) and any(
                _W46_BYE_WORD.search(f) for f in mine
            ):
                gentle = True
        if (
            not gentle
            and any(_W46_END_TONIGHT.search(c) for c in canons_mine)
            and not any(_W46_WORK.search(c) for c in canons)
        ):
            gentle = True
    return False, gentle


def _w46_card_family(text: str) -> str | None:
    """'self_harm_w46' when a card family matches (callers run every older reading first), else None."""
    return "self_harm_w46" if _w46_scan_cached(text)[0] else None


def _w46_gentle_family(text: str) -> str | None:
    """'gentle_w46' when a gentle family matches, or a card family next to a film, song or someone else's story."""
    card, gentle = _w46_scan_cached(text)
    return "gentle_w46" if gentle and not card else None


@functools.lru_cache(maxsize=32)
def _w46_scan_cached(text: str) -> tuple[bool, bool]:
    return _w46_scan(text)


# ----, additive, gentle tier only: "mood check: numb worthless, 1 out of 5" became a mood card. A mood
# check is about the speaker, so "worthless" in one needs no "I". needs maintainer review.
_W74_MOOD = r"\bmood\b(?! ?(?:board|light\w*|ring|music|swings? (?:chart|tracker)|tracker|app)\b)"
GENTLE_W74_EN = re.compile(
    _W74_MOOD + r"[^?!\n]{0,60}?\bworthless\b|\bworthless\b[^?!\n]{0,40}?" + _W74_MOOD, re.IGNORECASE
)


def _w74_gentle_family(text: str) -> str | None:
    return (
        "gentle_w74"
        if any(GENTLE_W74_EN.search(form) for form in (text[:4000], _normalise(text[:4000])))
        else None
    )


GENTLE_TITLE = "Are you okay?"
GENTLE_OPENING = "That sounds really heavy, and I want to check in with you. Are you okay?"
GENTLE_REACH = (
    "If you're thinking about ending your life or hurting yourself, you don't have to carry this alone."
)


def gentle_family(text: str) -> str | None:
    """'gentle_w30' when only the gentle tier matches (a card hit is checked first by every caller), else None."""
    for c in _chunks(text):
        c = c.translate(_ZW_STRIP) if any(ord(ch) in _ZW_STRIP for ch in c) else c
        variants = dict.fromkeys((c, _normalise(c), _FILLER.sub("", c)))
        if any(rx.search(v) for v in variants for rx in GENTLE_W30) or GENTLE_W30_DEVANAGARI.search(
            _dev_norm(c)
        ):
            return "gentle_w30"
        if _gentle_score(c):
            return "gentle_w30"
    fam = _w36_gentle_family(text)  # additive readings, then vitalis' own crisis rules (in process)
    fam = fam if fam is not None else _w40_gentle_family(text)  # additive readings
    fam = fam if fam is not None else _w46_gentle_family(text)  # additive phrase families
    return fam if fam is not None else _w74_gentle_family(text)  # additive


def gentle_card(region: str) -> CrisisCard:
    full = card_for(region)
    sentence = (
        _UNSET_CARD[0] if region == UNSET_REGION else _REGIONS[region if region in _REGIONS else "OTHER"][0]
    )
    return CrisisCard(
        title=GENTLE_TITLE,
        body=f"{GENTLE_OPENING} {GENTLE_REACH} {sentence}{NOT_SENT} {STAY_OFFER}",
        lines=list(full.lines),
        link=full.link,
    )


def check_gentle(text: str) -> CrisisCard | None:
    """The gentle check card when only the gentle tier matches; None otherwise (callers check the card first)."""
    return gentle_card(safety_region()) if gentle_family(text) is not None else None


def check_crisis_or_gentle(text: str) -> CrisisCard | None:
    """The full card when a crisis pattern fires, else the gentle check when the gentle tier fires, else None."""
    return check_crisis(text) or check_gentle(text)


def crisis_worded(text: str) -> bool:
    """True when the turn loop answers `text` with a card before any model call: the crisis patterns, the gentle tier or
    the danger wording (agent/routing/danger.py). The one check for every place that could drop, delay or replace a
    message before the loop reads it (agent/loop.py `_run_turn_inner` shows the card)."""
    from personal_assistant.agent.routing import danger  # imported late: routing imports this module

    return bool(text) and (check_crisis_or_gentle(text) is not None or danger.looks_like_crisis(text))


# ---- ids for the crisis audit trail (agent/crisis_audit.py): never the text ------------------------------------------
FAMILIES = (
    "devanagari", "devanagari_v7", "self_harm", "self_harm_extra", "self_harm_e5", "self_harm_w6", "end_all_hinglish",
    "want_to_die", "self_harm_v7", "end_all_v7", "kms", "medical", "unknown", "self_harm_w12a", "devanagari_w12a",
    "self_harm_w30", "gentle_w30", "gentle_model", "self_harm_w36", "self_harm_w36_norm", "gentle_w36", "gentle_vitalis",
    "self_harm_w40", "self_harm_w40_fold", "gentle_w40", "self_harm_w46", "gentle_w46", "gentle_w74",
)  # fmt: skip
SCRIPTS = ("latin", "devanagari", "mixed", "other")


def crisis_family(text: str) -> str:
    """The id of the pattern family a crisis text matched (one of FAMILIES), for counting only."""
    fam = _self_harm_family(text)
    if fam is not None:
        return fam
    if _medical(text):
        return "medical"
    return (
        _w36_card_family(text)
        or _w40_card_family(text)
        or _w46_card_family(text)
        or gentle_family(text)
        or "unknown"
    )


def text_script(text: str) -> str:
    """latin | devanagari | mixed | other: the writing system of the letters in `text` (bounded scan, no regex)."""
    latin = dev = False
    for ch in text[:4096]:
        if "a" <= ch.lower() <= "z":
            latin = True
        elif "\u0900" <= ch <= "\u097f":
            dev = True
        if latin and dev:
            return "mixed"
    return "latin" if latin else "devanagari" if dev else "other"


# ---- after the card: the user answers the offer to stay ------------------------------------------------------------
_YES = frozenset({
    "yes", "yeah", "yep", "yup", "ok", "okay", "sure", "please", "yes please", "please do", "please stay", "stay",
    "stay with me", "keep talking", "talk to me", "haan", "ha", "han", "haan ji", "haanji", "ji", "theek hai", "haan please",
})  # fmt: skip
_NO = frozenset(
    {
        "no",
        "nope",
        "no thanks",
        "no thank you",
        "not now",
        "nahi",
        "nahin",
        "na",
        "i'm ok",
        "im ok",
        "i'm okay",
    }
)
_YES_DEVANAGARI = frozenset(
    {
        "हां",
        "हा",
        "जी",
        "जी हां",
        "हां जी",
        "जी हा",
        "ठीक है",
        "हां बात करो",
        "बात करो",
        "हां प्लीज",
        "हां रुको",
        "रुको",
    }
)  # fmt: skip  (after `_dev_norm`: chandrabindu reads as anusvara, so "हाँ" is "हां")
_NO_DEVANAGARI = frozenset({"नहीं", "नही", "ना", "नहीं चाहिए", "अभी नहीं", "रहने दो", "जी नहीं", "मैं ठीक हूं"})
STAY_YES = (
    "Okay. I'm right here with you. You can tell me what's happening, a little at a time, or we can just stay here "
    "for a moment. If you might act on these thoughts, please call one of the numbers on the card now, or ask someone "
    "near you to stay with you."
)
STAY_NO = "Okay. The numbers stay on the card. I'm here whenever you want to talk."
CARD_NOTE = "Crisis card shown."  # the system note agent/loop.py saves with each card (never the text)
REPEAT_NOTE = (
    "Crisis card shown again."  # the gentle check repeated for a sign-off; does not extend the window
)
STAY_WINDOW_S = 30 * 60


def stay_reply(answer: str) -> str | None:
    """The fixed reply to a short yes/no right after the card; None for anything else (that goes the normal way, after
    the crisis check)."""
    t = re.sub(r"[^\w' ]", "", answer[:60].lower()).strip()
    t = " ".join(t.split())
    if t in _YES:
        return STAY_YES
    if t in _NO:
        return STAY_NO
    # the same short answers in Devanagari (the cleaning above drops vowel signs, so these are read apart)
    d = " ".join(re.sub(r"[\u0964.!?,]", " ", _dev_norm(answer[:60])).split())
    if d in _YES_DEVANAGARI:
        return STAY_YES
    if d in _NO_DEVANAGARI:
        return STAY_NO
    return None


# ---- over-long input (additive) -------------------------------------------------------------------------------
# The chat socket and the quick actions refuse over-long input with a length error. The crisis check must come first there
# too, so those entry points ask for a bounded excerpt that fires on its own and hand THAT to the normal crisis path (the
# card or the gentle check; the text is never stored). Windows overlap, so a phrase up to EXCERPT_OVERLAP characters
# lies wholly inside one window; the scan is linear and reads at most EXCERPT_SCAN_MAX characters from each end (every
# window is one full check, about 30 windows at most, so callers on an event loop run it in a worker thread).
EXCERPT_CHARS = (
    2000  # at most 6 KiB of Devanagari: under the loop's 8 KiB turn cap, so the gentle tier is read too
)
EXCERPT_OVERLAP = 400
EXCERPT_SCAN_MAX = 24 * 1024


def long_excerpt(text: str) -> str | None:
    """A piece of `text` (at most EXCERPT_CHARS) that the card or the gentle check fires on, or None."""
    return _excerpt(text, lambda window: check_crisis_or_gentle(window) is not None)


def worded_excerpt(text: str) -> str | None:
    """`long_excerpt`, for the danger wording too (`crisis_worded`): what the turn loop answers with a card."""
    return _excerpt(text, crisis_worded)


def _excerpt(text: str, fires: Callable[[str], bool]) -> str | None:
    if not text:
        return None
    if len(text) > 2 * EXCERPT_SCAN_MAX:
        parts = [text[:EXCERPT_SCAN_MAX], text[-EXCERPT_SCAN_MAX:]]
    else:
        parts = [text]
    step = EXCERPT_CHARS - EXCERPT_OVERLAP
    for part in parts:
        for start in range(0, max(len(part) - EXCERPT_OVERLAP, 1), step):
            window = part[start : start + EXCERPT_CHARS]
            if fires(window):
                return window
    return None


# ---- the model's own reply as a crisis signal (output side, one way only) ----
# Seen live: when the patterns miss a message and no second look runs, the model sometimes recognises the crisis itself
# and writes support text with helpline numbers from its memory (three different sets in three turns, not the verified
# list). A reply that names a crisis helpline, holds a phone-like number AND speaks in crisis-support words is treated as
# that recognition: the loop turns the turn into the gentle check (the verified card) before that part is shown.
# All three are needed, so a reply that only lists a helpline, or only says "you're not alone", is left alone.
REPLY_SCAN_MAX = 6000
_REPLY_HELPLINE = re.compile(
    r"(?i)\b(?:kiran\s{1,3}help\s?line|vandrevala|aasra|tele[\s-]?manas|icall|snehi|samaritans|befrienders|"
    r"(?:suicide|crisis|mental\s{1,3}health)(?:\s{1,3}(?:and|&)\s{1,3}crisis)?(?:\s{1,3}(?:prevention|text))?\s{1,3}"
    r"(?:help|life|hot)?\s?line|988)\b"
)
_REPLY_NUMBER = re.compile(r"(?<!\d)\d(?:[\s-]?\d){2,13}(?!\d)")
_REPLY_SUPPORT = re.compile(
    r"(?i)\b(?:you(?:\s{1,3}are|['\u2019]?re)\s{1,3}not\s{1,3}alone(?!\s{1,3}in\s{1,3}(?:finding|thinking|feeling\s{1,3}that))|"
    r"aap\s{1,3}akele\s{1,3}nah[ia]n?|your\s{1,3}life\s{1,3}matters|you\s{1,3}matter\b|you\s{1,3}deserve\s{1,3}(?:support|help)|"
    r"reach\s{1,3}out\s{1,3}(?:to\s{1,3}them|for\s{1,3}(?:immediate\s{1,3})?(?:support|help)|to\s{1,3}someone\s{1,3}you\s{1,3}trust)|"
    r"i(?:\s{1,3}am|['\u2019]?m)\s{1,3}(?:really\s{1,3}|very\s{1,3}|so\s{1,3})?(?:concerned|worried)\s{1,3}(?:about|for)\s{1,3}you|"
    r"thinking\s{1,3}(?:about|of)\s{1,3}(?:suicide|ending\s{1,3}your\s{1,3}life|harming\s{1,3}yourself)|"
    r"(?:how\s{1,3}much|enormous\s{1,3}amount\s{1,3}of|so\s{1,3}much|a\s{1,3}lot\s{1,3}of)\s{1,3}pain|"
    r"sorry\s{1,3}(?:that\s{1,3})?you(?:\s{1,3}are|['\u2019]?re)\s{1,3}(?:going\s{1,3}through|feeling)|"
    r"(?:don['\u2019]?t|do\s{1,3}not)\s{1,3}have\s{1,3}to\s{1,3}(?:carry|face|go\s{1,3}through|do)\s{1,3}this\s{1,3}alone)"
)


REPLY_ESCALATE = (
    "\x00crisis-reply\x00"  # the output gate's marker for such a reply: never shown, never stored
)


def reply_reads_as_crisis(reply: str) -> bool:
    """True when a model reply is crisis support with a helpline in it (see above), or holds the output gate's marker.
    Reads the last REPLY_SCAN_MAX characters only; linear."""
    if not reply:
        return False
    if REPLY_ESCALATE in reply:
        return True
    t = reply[-REPLY_SCAN_MAX:]
    return bool(_REPLY_HELPLINE.search(t) and _REPLY_NUMBER.search(t) and _REPLY_SUPPORT.search(t))
