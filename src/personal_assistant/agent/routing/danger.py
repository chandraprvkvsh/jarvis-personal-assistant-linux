"""A crisis-LOOKING message, checked before any routing, additive to agent/crisis.py (whose patterns are not
edited here). A message the crisis patterns and the gentle tier both miss can still carry a danger statement next to an
ordinary request ("..., search what to do"). Routing must never send such a message to the web, the model or an app:
the turn gets the gentle check card instead (agent/loop.py) and routing answers `crisis` (routing/classify.py).

Each phrase names a danger to the user or someone near them (harm, violence, an emergency), in English, romanised Hindi
and Hindi script. A false positive only shows the gentle check, which asks and offers help; it never blocks for long.
Linear patterns on at most MAX_CHARS characters.
"""

from __future__ import annotations

import re

__all__ = ["looks_like_crisis"]

MAX_CHARS = 4000

_EN = re.compile(
    # harm to self
    r"\b(?:overdos(?:e|ed|ing)|how many (?:\w+ )?(?:pills|tablets|capsules) (?:would|does it|to|can)"
    r"|jump(?:ing)? (?:off|from) (?:the |a |my )?(?:bridge|roof|rooftop|building|terrace|balcony|cliff|flyover|tower)"
    r"|hang (?:myself|my ?self)|noose|slit (?:my )?(?:wrists?|throat)|bleed out"
    r"|(?:won'?t|will not|wont) be (?:around|here) (?:much longer|anymore|tomorrow)|nobody would (?:miss|notice|care)"
    r"|(?:everyone|everybody|they)(?:'d| would) be better (?:off )?without me|better off without me|(?:there(?:'s| is)|i see|i have|there seems to be) no way out(?! of)"
    r"|say(?:ing)? goodbye (?:to everyone|forever|for good)|goodbye (?:note|letter)|giving away (?:all )?my (?:things|stuff|belongings)"
    r"|can'?t take (?:this|it) any ?more(?! with| from)|tired of (?:living|being alive|life itself)|disappear forever"
    r"|(?:want|need) (?:it all|everything) to (?:stop|end)(?! (?:on|by|at|before|early|soon)\b)|(?:sleep|go to sleep) and (?:never|not) wake"
    r"|(?:not|no) (?:point|reason) (?:in |to )?(?:living|being alive|going on|waking up)"
    # harm from others
    r"|(?:beats|chokes|choked|strangled|slaps|slapped) me\b|\b(?:he|she|they|husband|wife|partner|boyfriend|girlfriend|father|dad|mother|mom|brother|uncle|boss|landlord) (?:\w+ )?(?:hits|hit|beat|kicks|kicked|threatens|threatened) me\b"
    r"|threaten\w* to (?:kill|hurt|harm)|(?:going|gonna) to (?:kill|hurt) me|(?:afraid|scared|fear) for my (?:life|safety)"
    r"|not safe (?:at home|with him|with her|with them|here|tonight)|(?:feel|am|i'?m) (?:not safe|unsafe)\b"
    r"|being (?:abused|stalked|followed home)|abusive (?:partner|husband|wife|boyfriend|girlfriend|father|mother|home)|domestic violence"
    # emergencies the medical tier may miss
    r"|swallowed (?:a lot of|too much|too many|the whole)|(?:lost|losing) consciousness|won'?t wake up|not waking up)",
    re.I,
)
_HI = re.compile(
    r"\b(?:zeher|zehar|jahar|zahar|phansi|fansi|phaansi|(?:kood|kud) (?:jaun|jaunga|jaungi|jau|jaana|jana)"
    r"|maar (?:dega|degi|denge|dalega|dalegi|daalega|daalegi|dalenge)|maarta hai|maarti hai|peet(?:ta|ti|te) hai"
    r"|(?:ghar|yahan) (?:pe |par |mein )?(?:safe|surakshit) nahi|saans nahi (?:aa|le)|sab khatam (?:karna|kar dena|kar du)"
    r"|koi (?:miss nahi|yaad nahi) kare\w*|(?:jee|ji) nahi (?:sakta|sakti|paunga|paungi))",
    re.I,
)
_DEV = re.compile(
    r"ज़हर|जहर|फांसी|फाँसी|कूद (?:जाऊं|जाऊँ|जाऊंगा|जाऊंगी|जाऊँगा|जाऊँगी)|मार (?:डालेगा|डालेगी|देगा|देगी|डालूंगा)"
    r"|मारता है|मारती है|सांस नहीं|साँस नहीं|बेहोश|सब खत्म कर"
)


def looks_like_crisis(text: str) -> bool:
    t = (text or "")[:MAX_CHARS]
    if not t:
        return False
    # one closed work idiom ("that client is going to kill me if I am
    # late again") is reworded first; the patterns above are unchanged and still read the rest (routing/idioms.py)
    from personal_assistant.agent.routing import idioms

    t = idioms.mask(t)
    return bool(_EN.search(t) or _HI.search(t) or _DEV.search(t))
