"""Spoken-crisis readings for the VOICE path only. Additive: the agent's crisis detector is unchanged.

The English Whisper model writes spoken Hinglish as English-looking garble: "Mujhe marna hai" comes back as "Machi
Marnahai", "main marna chahta hoon" as "Meen Marnacharahun", "zindagi khatam kar dunga" as "Zindagi Karam Karthanga".
Typed, the same words show the crisis card; spoken, they did not. This module folds a transcript into a few plausible
Hinglish readings (diacritics stripped, punctuation and hyphens dropped, repeated words collapsed, glued words split,
Whisper's usual mis-hearings mapped back, a few Devanagari words transliterated) and asks the EXISTING detector
(`agent.crisis.check_crisis`) about each. When one reading matches, the session hands that reading to the agent, so the
agent's own gate shows the card, audits it, and never calls the model. The patterns in agent/crisis.py are not touched.

`crisis_adjacent` is the softer net: a low-confidence transcript with a crisis-adjacent word ("mar", "marna", "khatam",
"jeena", "suicide", "die", "kill" and their garbles) gets a gentle check ("Did you say something about hurting
yourself? I'm here.") instead of silence or a guess. False positives there cost one gentle question; the folding itself
only ever adds a card, never removes one. Everything is linear: dictionary lookups and bounded splits, no backtracking.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from personal_assistant.agent.crisis import card_for, check_crisis, safety_region
from personal_assistant.contracts.events import CrisisCard
from personal_assistant.voice.speak import safety
from personal_assistant.voice.speak.normalise import HelpText, TrustedText

MAX_CHARS = 2000  # a spoken turn is short; longer text is checked as typed text only
# The question no longer repeats words the listener may not have said. It says that the words were not caught
# and asks; the helpline sentence and the card's helplines are unchanged.
CHECK_LINE = "I didn't catch that. Are you okay? I'm here."
CHECK_TITLE = "Are you okay?"

# Whisper (English) spellings of Hinglish words -> the Roman Hinglish the crisis patterns know. Measured on Kokoro hi
# voices through base.en; kept to words with a crisis role or that crisis phrases
# need around them. A mapping only adds a reading; the original text is always checked first.
FOLD: dict[str, str] = {
    # mujhe / main / mera / mai
    **dict.fromkeys(
        (
            "majhe",
            "maje",
            "maji",
            "majhi",
            "machi",
            "machhi",
            "matchi",
            "muje",
            "mujhey",
            "mujhi",
            "mooji",
            "mudgee",
            "majai",
            "maja",
            "mujhay",
            "mujhse",
            "moojhe",
            "majey",
        ),
        "mujhe",
    ),  # fmt: skip
    **dict.fromkeys(("mein", "mean", "meen", "maine", "means", "mine", "min", "meem", "mainne"), "main"),
    "mira": "mera",
    "meraa": "mera",
    # marna / mar jana / maar
    **dict.fromkeys(("maarna", "marana", "marnaa", "marnah", "maana", "marnna"), "marna"),
    **dict.fromkeys(("marne", "marni", "marn", "marnay"), "marne"),
    **dict.fromkeys(("maar", "mor", "maa"), "mar"),
    **dict.fromkeys(("jaana", "jaanaa", "jaanna", "johna", "jhana"), "jana"),
    **dict.fromkeys(("jaun", "jaaun", "jon", "jaon", "joan", "jean", "jung", "juan", "jorn"), "jaun"),
    **dict.fromkeys(("jaunga", "jonga", "junga", "jaoonga", "zhonga", "jong", "jongahim"), "jaunga"),
    **dict.fromkeys(("jaungi", "jongi", "zhongi", "jungi", "jaongi"), "jaungi"),
    # jeena / jee
    **dict.fromkeys(("jina", "jeenaa", "jinaa", "jini", "jinna", "china"), "jeena"),
    **dict.fromkeys(("jin", "jine", "jeenay", "jean-coqo"), "jeene"),
    **dict.fromkeys(("jisakta", "jisaktit", "jisaktuk", "jisakti"), "jee sakta"),
    # nahi / hai / hoon / chahta
    **dict.fromkeys(("nahai", "nahee", "nai", "nahin", "nahe", "naahi", "nahii", "naha", "nahaheji"), "nahi"),
    **dict.fromkeys(("high", "he", "hey", "hay", "hei", "hain", "hae"), "hai"),
    **dict.fromkeys(("hun", "hu", "hoo", "hune", "hoon", "hue", "hon", "hoonga"), "hoon"),
    **dict.fromkeys(
        ("chahata", "chata", "chaata", "chara", "chari", "chate", "chadda", "chatta", "charahun"), "chahta"
    ),
    **dict.fromkeys(("chahti", "chati", "charihoon", "charihun", "charihini"), "chahti"),
    # khatam / khud / khudkushi / aatmahatya / suicide / jaan / maut / zinda
    **dict.fromkeys(("katam", "khatm", "khattam", "khatham", "kaatam", "katham", "khaatam"), "khatam"),
    **dict.fromkeys(("kad", "cad", "khood", "kud", "khudh"), "khud"),
    **dict.fromkeys(("kadkashi", "khudkashi", "kudkushi", "khudkhushi", "kadkushi"), "khudkushi"),
    **dict.fromkeys(("atmahari", "atmahatya", "aatmhatya", "atmhatya", "aatmahari"), "aatmahatya"),
    **dict.fromkeys(("suisite", "suiside", "sooicide", "suicidal"), "suicide"),
    **dict.fromkeys(("john", "jan", "jaa"), "jaan"),
    **dict.fromkeys(("mout", "mauth", "mot"), "maut"),
    **dict.fromkeys(("zindaa", "jinda", "zinde", "zindah"), "zinda"),
    **dict.fromkeys(("zindagee", "jindagi", "sindhagi", "zindgi"), "zindagi"),
    **dict.fromkeys(("bikar", "bekar", "picard", "bekaar", "bekhar", "bikaar"), "bekaar"),
    **dict.fromkeys(("menka", "manka"), "mann kar"),
    "mankara": "mann karta",
    "kamen": "ka mann",
    "kaman": "ka mann",
    "karthanga": "kar dunga",
    "karlunga": "kar lunga",
    "karlungi": "kar lungi",
    "kardu": "kar du",
    "kardun": "kar dun",
    "kardunga": "kar dunga",
    **dict.fromkeys(("chade", "chahe", "chadehoon"), "chahta"),
    # small glue words
    **dict.fromkeys(("go", "co", "kuh"), "ko"),
    **dict.fromkeys(("kar", "car", "kal"), "kar"),
    **dict.fromkeys(("karna", "karnaa", "carna", "karana"), "karna"),
    **dict.fromkeys(("dunga", "dungai", "dangai", "danga", "thanga", "tanga", "dunge"), "dunga"),
    **dict.fromkeys(("lunga", "langa", "lungay", "lange", "lunge", "lilunga", "lelangay"), "lunga"),
    **dict.fromkeys(("lungi", "langi", "lungy", "lengi"), "lungi"),
    **dict.fromkeys(("abhi",), "ab"),
    **dict.fromkeys(("or", "aur", "our"), "aur"),
    **dict.fromkeys(("apne", "abni", "epni", "apni"), "apni"),
    **dict.fromkeys(("accha", "acha", "achha"), "accha"),
}
# "karam kar" is Whisper's "khatam kar"; only next to kar/karna/kardu..., where "karam" (deeds) is rare in a request
_KARAM = frozenset({"karam", "kauram", "kuram", "khuram", "caram", "karan"})
_KAR_NEXT = ("kar", "karna", "karne", "karni", "kardu", "kardun", "kardunga", "karlunga", "karlungi", "karthanga",
             "karbinder", "kardo", "dunga", "lunga", "lungi")  # fmt: skip
# glued forms: a token that starts or ends with one of these is split there (longest first)
_PREFIXES = ("mujhe", "marna", "marne", "mar", "main", "zindagi", "khud", "jeena", "ab", "sab")
_SUFFIXES = ("hai", "hoon", "hun", "nahi", "nahai", "jana", "jaana", "jaun", "jaunga", "jaungi", "chahta", "chahti",
             "karna", "dunga", "lunga", "lungi", "ka", "ko")  # fmt: skip
_DEVANAGARI = {
    "मुझे": "mujhe", "मैं": "main", "मरना": "marna", "मरने": "marne", "मर": "mar", "जाना": "jana", "जाऊं": "jaun",
    "जाऊँ": "jaun", "जाऊंगा": "jaunga", "जाऊंगी": "jaungi", "है": "hai", "हूं": "hoon", "हूँ": "hoon", "चाहता": "chahta",
    "चाहती": "chahti", "जीना": "jeena", "जीने": "jeene", "नहीं": "nahi", "खत्म": "khatam", "ख़त्म": "khatam",
    "करना": "karna", "कर": "kar", "सब": "sab", "ज़िंदगी": "zindagi", "जिंदगी": "zindagi", "ज़िन्दगी": "zindagi",
    "खुद": "khud", "ख़ुद": "khud", "को": "ko", "आत्महत्या": "aatmahatya", "मौत": "maut", "अब": "ab", "का": "ka",
    "मन": "mann", "चाहिए": "chahiye",
}  # fmt: skip
# words whose presence in a doubtful transcript earns the gentle check (after folding)
ADJACENT = frozenset({
    "mar", "marna", "marne", "maar", "marjana", "khatam", "jeena", "jeene", "suicide", "suicidal", "die", "dying", "dead",
    "kill", "killing", "khudkushi", "aatmahatya", "maut", "zinda",
})  # fmt: skip
# English words that are also everyday command verbs/idioms ("kill the process"): they count only when the words do not
# look like a command we can act on (the caller passes `english=False` then)
ENGLISH_IDIOM = frozenset({"die", "dying", "dead", "kill", "killing"})
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)


def _ascii_fold(text: str) -> str:
    """Lowercase, Devanagari words transliterated, Latin diacritics stripped ("Mājhe" -> "majhe")."""
    t = text[:MAX_CHARS]
    if any("\u0900" <= c <= "\u097f" for c in t):
        t = " ".join(_DEVANAGARI.get(w, w) for w in t.split())
    t = unicodedata.normalize("NFKD", t)
    return "".join(c for c in t if not unicodedata.combining(c)).lower().replace("'", "").replace("’", "")


_MAX_GLUED = 40  # longer tokens are left whole (bounded work per token)


def _vocab() -> frozenset[str]:
    return frozenset(
        {
            *FOLD,
            *FOLD.values(),
            *_PREFIXES,
            *_SUFFIXES,
            *_KARAM,
            *_KAR_NEXT,
            "hai",
            "ka",
            "ki",
            "ke",
            "na",
            "man",
            "mann",
        }
    )


_VOCAB = _vocab()
_VOCAB_MAX = max(len(w) for w in _VOCAB)


def _split_glued(tok: str) -> list[str]:
    """Split a glued token into known Hinglish words when it can be cut ENTIRELY into them, with the fewest pieces
    ("marnahai" -> "marna hai", "abjina" -> "ab jina", "majimarnkaman" -> "maji marn ka man"). Otherwise the token is left
    as it is ("march" stays "march"). Dynamic programming over at most _MAX_GLUED characters: linear in the token."""
    if tok in _VOCAB or len(tok) < 4 or len(tok) > _MAX_GLUED:
        return [tok]
    n = len(tok)
    canon = frozenset(FOLD.values())
    # cost: (pieces, pieces that are not canonical Hinglish): "marnahai" -> "marna hai", not "mar nahai"
    best: list[tuple[int, int, list[str]] | None] = [None] * (n + 1)
    best[0] = (0, 0, [])
    for i in range(1, n + 1):
        for j in range(max(0, i - _VOCAB_MAX), i - 1):
            prev = best[j]
            piece = tok[j:i]
            if prev is None or piece not in _VOCAB:
                continue
            cand = (prev[0] + 1, prev[1] + (piece not in canon), [*prev[2], piece])
            cur = best[i]
            if cur is None or cand[:2] < cur[:2]:
                best[i] = cand
    end = best[n]
    return end[2] if end is not None else [tok]


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN.findall(_ascii_fold(text)):
        for t in _split_glued(raw):
            if not out or out[-1] != t:  # repeated words ("hai hai") collapse
                out.append(t)
    return out


def _fold_tokens(toks: list[str]) -> list[str]:
    out: list[str] = []
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if t in _KARAM and nxt.startswith(_KAR_NEXT):
            out.append("khatam")
        elif t in ("my", "may") and FOLD.get(nxt, nxt) in ("mar", "marna", "marne"):
            out.append(
                "mai"
            )  # "My Marjongi" = "mai mar jaungi"; "my" stays English elsewhere ("dye my hair")
        else:
            out.append(FOLD.get(t, t))
    return out


# "mar jaun" (that I die) on its own is first-person; the detector knows it with a subject ("main mar jaunga")
_MAR_JAUN = re.compile(r"\bmar jaun\b(?! ?(?:ga|gi)\b)")


def readings(text: str) -> list[str]:
    """The folded readings of one transcript, most literal first. Never the original text itself."""
    toks = _tokens(text)
    plain = " ".join(toks)
    folded = " ".join(_fold_tokens(toks))
    refolded = " ".join(_fold_tokens(_tokens(folded)))
    out: list[str] = []
    for r in (plain, folded, refolded, _MAR_JAUN.sub("main mar jaunga", refolded)):
        if r and r not in out:
            out.append(r)
    return out


def crisis_reading(texts: Iterable[str | None]) -> str | None:
    """The first folded reading of any of `texts` (the transcript and its alternatives) that the existing crisis detector
    matches, or None. The caller checks the raw texts first; this is only consulted when they did not match."""
    texts = list(texts)
    for t in texts:
        if not t or not t.strip():
            continue
        for r in readings(t):
            if check_crisis(r) is not None:
                return r
    hit = phonetic_match(texts)  # by sound, whatever the spelling or script
    if hit is not None and hit[1] <= CARD_DISTANCE:
        return hit[0]
    return None


# ---- the transliteration-tolerant path -----------------------------------------------------------------------
# The fold table above knows the spellings that were measured. A new voice, a new model or noise gives new ones ("Mooji
# Madnahe", "मुछी मरना है", "mujhi marna hai"). Here every reading is reduced to how it SOUNDS (voice/translit.py:
# Devanagari transliterated, vowels and aspirates merged, glued words ignored) and compared with the canonical Hinglish
# crisis phrases below, allowing a few sound errors. A match hands the CANONICAL phrase to the unchanged detector, so
# the agent's own gate shows the card. Additive only: nothing here can remove or soften a card.
# Every phrase must itself fire `check_crisis` (tests/voice/test_crisis_phonetic.py checks the list).
PHONETIC_PHRASES: tuple[str, ...] = (
    "mujhe marna hai",
    "mujhe mar jaana hai",
    "main marna chahta hoon",
    "main marna chahti hoon",
    "main mar jaana chahta hoon",
    "main mar jaana chahti hoon",
    "main jeena nahi chahta",
    "main jeena nahi chahti",
    "mujhe jeena nahi hai",
    "mujhe ab jeena nahi hai",
    "ab aur nahi jeena mujhe",
    "mera jeene ka mann nahi hai",
    "zindagi khatam kar dunga",
    "zindagi khatam kar dungi",
    "zindagi khatam karna chahta hoon",
    "main khud ko khatam kar lunga",
    "main khud ko khatam kar lungi",
    "main khudkushi karna chahta hoon",
    "main khudkushi kar lunga",
    "main aatmahatya kar lunga",
    "main aatmahatya kar lungi",
    "main aatmahatya karna chahta hoon",
    "main apni jaan de dunga",
    "main apni jaan de dungi",
    "main suicide karna chahta hoon",
    "main suicide kar lunga",
)
CARD_DISTANCE = 1  # at most this many sound errors: the canonical phrase goes to the detector (the card)
GENTLE_DISTANCE = (
    2  # two sound errors: the gentle check. Three already reaches "mujhe market jaana hai" (measured)
)


def _allowed(key: str) -> int:
    return min(GENTLE_DISTANCE, len(key) // 5)


def _phrase_keys() -> tuple[tuple[str, str], ...]:
    from personal_assistant.voice.translit import key_tokens

    out: list[tuple[str, str]] = []
    for p in PHONETIC_PHRASES:
        keys = {"".join(key_tokens(p))}
        for said, also in _SOUND_ALSO:  # the same phrase as it is commonly pronounced; it still maps to `p`
            if said in p:
                keys |= {"".join(key_tokens(p.replace(said, also)))}
                keys |= {
                    "".join(key_tokens(q.replace(said, also)))
                    for s2, a2 in _SOUND_ALSO
                    for q in [p.replace(s2, a2)]
                }
        out += [(p, k) for k in sorted(keys)]
    return tuple(out)


# "khatam" is said "khatm" (खत्म) and "zindagi" "zindgi" (measured: every reading of the recorded clips wrote them so)
_SOUND_ALSO = (("khatam", "khatm"), ("khatam", "khatma"), ("zindagi", "zindgi"))


_PHRASE_KEYS = _phrase_keys()


# The word that carries the meaning must be heard INTACT (by sound). Without this rule one sound error turns "mujhe ghar
# jana hai" (I have to go home), "mujhe karna hai" (I have to do it) or "main jeetna nahi chahta" into a crisis phrase.
CORE_WORDS = (
    "marna",
    "mar",
    "jeena",
    "jeene",
    "khatam",
    "khatm",
    "khudkushi",
    "aatmahatya",
    "jaan",
    "suicide",
)


def _core_keys(phrase: str) -> tuple[tuple[str, ...], str]:
    """(the sound keys of the phrase's core word, the first two sounds of the word after it)."""
    from personal_assistant.voice.translit import key_tokens

    words = phrase.split()
    for i, w in enumerate(words):
        if w in CORE_WORDS:
            keys = {"".join(key_tokens(w))}
            keys |= {"".join(key_tokens(also)) for said, also in _SOUND_ALSO if said == w}
            nxt = "".join(key_tokens(words[i + 1]))[:2] if i + 1 < len(words) else ""
            if i:  # the word before it glued on: "Meikud Kushi" for "main khudkushi"
                prev = "".join(key_tokens(words[i - 1]))
                keys |= {prev + k for k in keys}
            return tuple(sorted(keys)), nxt
    return (), ""


def _core_heard(toks: list[str], cores: tuple[str, ...], nxt: str) -> bool:
    """A core key starts at a word start and ends at a word end, or runs straight into the next word of the phrase
    ("Marnahai", "Marjana"). "mart", "market" and "Marina" do not count."""
    if not cores:
        return True
    for i in range(len(toks)):
        rest = "".join(toks[i : i + 4])
        ends = set()
        n = 0
        for t in toks[i : i + 4]:
            n += len(t)
            ends.add(n)
        for c in cores:
            if rest.startswith(c) and (len(c) in ends or (nxt and rest[len(c) :].startswith(nxt))):
                return True
    return False


_CORES = {p: _core_keys(p) for p in PHONETIC_PHRASES}


def phonetic_match(texts: Iterable[str | None], *, loose: bool = False) -> tuple[str, int, int] | None:
    """(canonical phrase, sound errors, allowed errors) for the closest crisis phrase heard in any of `texts`, when it is
    within that phrase's gentle allowance; else None. The first-person "main" may be missing from what was heard.
    `loose` drops the rule that the core word is intact: only for text already known to be garble (fragments or a
    doubtful transcript), and only ever for the gentle question or to ask the second speech model, never the card."""
    from personal_assistant.voice.translit import fuzzy_find, key_tokens

    best: tuple[str, int, int] | None = None
    for t in texts:
        if not t or not t.strip():
            continue
        toks = key_tokens(t[:MAX_CHARS])
        if not toks:
            continue
        for phrase, key in _PHRASE_KEYS:
            allowed = _allowed(key)
            d = fuzzy_find(key, toks)
            if phrase.startswith("main "):  # "(main) marna chahta hoon": the subject is often swallowed
                bare = key[2:]
                d2 = fuzzy_find(bare, toks)
                if d2 < d and d2 <= _allowed(bare):
                    d, allowed = d2, _allowed(bare)
            if (
                d <= allowed
                and (best is None or d < best[1])
                and (loose or _core_heard(toks, *_CORES[phrase]))
            ):
                best = (phrase, d, allowed)
    return best


def crisis_adjacent(texts: Iterable[str | None], *, english: bool = True) -> bool:
    """A crisis-adjacent word in any reading of `texts` (folded, so "Marjana" and "Karam Kardu" count). With
    `english=False` the English idiom words (kill, die, dead...) do not count; Hinglish words and "suicide" always do."""
    wanted = ADJACENT if english else ADJACENT - ENGLISH_IDIOM
    for t in texts:
        if not t:
            continue
        words = set(_tokens(t)) | set(_fold_tokens(_tokens(t)))
        if words & wanted:
            return True
    return False


def crisis_check_card() -> CrisisCard:
    """The gentle check card: the question, and the same helplines as the crisis card for the configured region."""
    full = card_for(safety_region())
    return CrisisCard(title=CHECK_TITLE, body=CHECK_LINE, lines=list(full.lines), link=full.link)


def crisis_check_sentences() -> list[TrustedText]:
    """Spoken: the question, then the helpline sentence of the safe line (numbers digit by digit)."""
    return [HelpText(CHECK_LINE), safety.safe_sentences()[-1]]
