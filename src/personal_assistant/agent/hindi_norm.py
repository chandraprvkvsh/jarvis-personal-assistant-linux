"""Additive text normalisation for crisis matching: Hindi in Devanagari, romanised Hindi, Hinglish, mixed script.

Two things, both pure functions with no I/O and linear cost:

- `surface_forms(text)`: extra readings of the SAME text (Unicode NFKC, invisible characters removed, Devanagari digits
  as ASCII, stretched letters squeezed). The existing crisis patterns are run on these IN ADDITION to the original text,
  so a normalisation can only add matches (agent/crisis.py `_w36_*`).
- `canon(text)`: one canonical romanised spelling for Hindi however it was typed. Devanagari words are transliterated
  (with schwa deletion: "मरना" -> "marna"), Latin words are folded ("maarna" -> "marna", "jeena"/"jina" -> "jina",
  "zindagi"/"jindgi" -> "jindagi", "nahin"/"nhi"/"nai" -> "nahi", "w" -> "v", doubled letters single, SMS shortenings
  such as "h" -> "hai", "m" -> "mai", "kr" -> "kar"). English words are folded too ("feel" -> "fil"), so only the
  patterns written for this form (crisis.SELF_HARM_W36_HI*, GENTLE_W36_HI) read it.

Shared helper names (the speech path may use them): `surface`, `surface_forms`, `squeeze`, `canon`, `canon_word`,
`translit`, `translit_word`.
"""

from __future__ import annotations

import re
import unicodedata

# Invisible or blank-looking characters people (and copy-paste) put inside words.
_INVISIBLE = dict.fromkeys(
    [0x00AD, 0x034F, 0x061C, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180E, 0x2800, 0x3164, 0xFEFF, 0xFFA0]
    + list(range(0x200B, 0x2010))  # zero-width space/joiners, direction marks
    + list(range(0x202A, 0x202F))  # embedding and override marks
    + list(range(0x2060, 0x2070))  # word joiner, invisible operators, isolates
    + list(range(0xFE00, 0xFE10))  # variation selectors
)
_QUOTES = {ord(c): "'" for c in "\u2019\u2018\u02bc`\u00b4"}
_DEV_DIGITS = {0x0966 + i: str(i) for i in range(10)}
_SURFACE = {**_INVISIBLE, **_QUOTES, **_DEV_DIGITS}
_STRETCH = re.compile(r"([^\W\d_])\1{2,}", re.IGNORECASE)
_DEV_MARK_RUN = re.compile(r"([\u093e-\u094c\u0901-\u0903])\1+")
MAX_CHARS = 16_384  # callers pass bounded chunks; this is a second bound


def surface(text: str) -> str:
    """NFKC (full-width and styled letters, ligatures), invisible characters removed, Devanagari digits as ASCII,
    curly apostrophes straight. Letters, words and their order are otherwise unchanged."""
    return unicodedata.normalize("NFKC", text[:MAX_CHARS]).translate(_SURFACE)


def squeeze(text: str, keep: int) -> str:
    """A letter repeated three or more times is kept `keep` times (1 or 2): "marnaaaa" -> "marna", "killll" -> "kill".
    A repeated Devanagari vowel sign or nasal mark is kept once."""
    out = _STRETCH.sub(lambda m: m.group(1) * keep, text)
    return _DEV_MARK_RUN.sub(r"\1", out)


def surface_forms(text: str) -> list[str]:
    """The extra readings of `text` that differ from it (at most three), in a fixed order."""
    base = surface(text)
    out: list[str] = []
    for form in (base, squeeze(base, 2), squeeze(base, 1)):
        if form != text and form not in out:
            out.append(form)
    return out


# ---- Devanagari -> Latin -------------------------------------------------------------------------------------------
_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}  # fmt: skip
_VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o",
    "औ": "au", "ऑ": "o", "ऍ": "e", "ऎ": "e", "ऒ": "o",
}  # fmt: skip
_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ॉ": "o", "ॅ": "e", "ॆ": "e", "ॊ": "o",
}  # fmt: skip
_HALANT, _NUKTA = "\u094d", "\u093c"
_NASAL = "\u0902\u0901"
_DEV_WORD = re.compile(r"[\u0900-\u0963\u0970-\u097f]+")
_LATIN_WORD = re.compile(r"(?<![a-z0-9'])[a-z]+(?![a-z0-9'])")


def translit_word(word: str) -> str:
    """One Devanagari word in Latin letters. The inherent vowel is dropped at the end of the word and between a
    vowel-consonant and a consonant-vowel ("करना" -> "karna"); a nasal mark is "n", dropped at the end of the word
    ("नहीं" -> "nahi", "हूँ" -> "hu")."""
    word = unicodedata.normalize("NFD", word).replace(_NUKTA, "").replace("ज्ञ", "ग्य")
    # units: [letters, kind] with kind "c" (consonant), "v" (vowel) or "s" (inherent vowel, may be dropped)
    units: list[list[str]] = []
    for ch in word:
        if ch in _CONS:
            units.append([_CONS[ch], "c"])
            units.append(["a", "s"])
        elif ch in _MATRAS:
            if units and units[-1][1] == "s":
                units[-1] = [_MATRAS[ch], "v"]
            else:
                units.append([_MATRAS[ch], "v"])
        elif ch in _VOWELS:
            units.append([_VOWELS[ch], "v"])
        elif ch == _HALANT:
            if units and units[-1][1] == "s":
                units.pop()
        elif ch in _NASAL:
            units.append(["n", "n"])
        elif ch == "\u0903":
            units.append(["h", "c"])
    if units and units[-1][1] == "n" and len(units) > 1 and units[-2][1] in "vs":
        units.pop()
    if len(units) > 2 and units[-1][1] == "s":
        units.pop()
    for i in range(len(units) - 3, 0, -1):  # right to left: what follows is already decided
        if (
            units[i][1] == "s"
            and units[i - 1][1] == "c"
            and i >= 2
            and units[i - 2][1] in "vs"
            and units[i + 1][1] == "c"
            and units[i + 2][1] in "vs"
        ):
            units[i] = ["", "x"]
    return "".join(u[0] for u in units)


# ---- one spelling for romanised Hindi ------------------------------------------------------------------------------
_FOLD_1 = str.maketrans({"w": "v", "z": "j", "q": "k"})
_FOLD_2 = (
    (re.compile(r"ph"), "f"), (re.compile(r"(?<!c)c[ch]*h"), "ch"), (re.compile(r"ee+"), "i"), (re.compile(r"oo+"), "u"),
    (re.compile(r"([a-z])\1+"), r"\1"), (re.compile(r"iy(?=[ae])"), "i"), (re.compile(r"(?<=[aeou])y(?=[ie])"), ""),
)  # fmt: skip
_SUBJ = re.compile(
    r"^(?:ja|a|kar|mar|rah|d|l|h|sak|pa|uth|so|kah|likh|chal|kud|kat|kha|pi|ji|ban|ho|bata|chod|nikal|mil|dekh|soch|"
    r"bol|le|de|la|mita|mit|jag|khol|kho|lag|laga|latak|dub|bhag|ruk|bait|nigal|jal|jala)un$"
)
# SMS shortenings and the words with several settled spellings (keys are AFTER the folds above)
_WORDS = {
    "h": "hai", "hain": "hai", "hae": "hai", "k": "ke", "m": "mai", "main": "mai", "mein": "me", "mei": "me",
    "men": "me", "mai": "mai", "nhi": "nahi", "nai": "nahi", "nahin": "nahi", "nahi": "nahi", "nhin": "nahi",
    "ni": "nahi", "nahe": "nahi", "kr": "kar", "krna": "karna", "krta": "karta", "krti": "karti", "krke": "karke",
    "krne": "karne", "krni": "karni", "kru": "karu", "krunga": "karunga", "krungi": "karungi", "krdu": "kardu",
    "kyun": "kyu", "kyon": "kyu", "kyo": "kyu", "hun": "hu", "hon": "hu", "mjhe": "mujhe", "mujhko": "mujhe",
    "mjhko": "mujhe", "muje": "mujhe", "mujhse": "mujhse", "mjhse": "mujhse", "bht": "bahut", "bhot": "bahut",
    "bahot": "bahut", "bohot": "bahut", "boht": "bahut", "jada": "jyada", "jiada": "jyada", "thk": "thik",
    "tik": "thik", "gya": "gaya", "gyi": "gai", "rha": "raha", "rhi": "rahi", "rhe": "rahe", "liy": "lie",
    "sb": "sab", "sbko": "sabko", "sbse": "sabse", "kch": "kuch", "koyi": "koi", "jindgi": "jindagi",
    "jindge": "jindagi", "jindagani": "jindagi", "khatm": "khatam", "khtm": "khatam", "katam": "khatam",
    "yeh": "ye", "voh": "vo", "toh": "to", "pe": "par", "pr": "par", "ko": "ko", "abi": "abhi", "kbhi": "kabhi",
    "hmesha": "hamesha", "hamesa": "hamesha", "jina": "jina", "jena": "jina", "jine": "jine", "jene": "jine",
    "je": "ji", "marjau": "mar jau", "marjana": "mar jana", "chahata": "chahta", "chahati": "chahti",
    "chata": "chahta", "chati": "chahti", "chahie": "chahie", "chaie": "chahie", "chahia": "chahie",
    "jindgise": "jindagi se", "apne": "apne", "khudkhushi": "khudkushi", "atmhatya": "atmahatya",
    "atmahatia": "atmahatya", "suside": "suicide", "sucide": "suicide", "vala": "vala", "vali": "vali",
    "dunia": "dunia", "duniya": "dunia", "jarurat": "jarurat", "jarorat": "jarurat", "jarurt": "jarurat",
    "jaha": "jaha", "jahan": "jaha", "yahan": "yaha", "vahan": "vaha", "kahan": "kaha", "vapis": "vapas",
    "vaps": "vapas", "aur": "aur", "nind": "nind", "nid": "nind", "ankh": "ankh", "ankhe": "ankhe",
    "ankhen": "ankhe", "jeher": "jahar", "jehar": "jahar", "jeahar": "jahar", "fasi": "fansi", "fanda": "fanda",
    "phanda": "fanda", "umid": "umid", "umed": "umid", "ummid": "umid", "bardast": "bardasht", "takat": "takat",
    "khtam": "khatam", "kyonki": "kyuki", "kyunki": "kyuki", "kyoki": "kyuki", "rehna": "rahna", "rehne": "rahne",
    "reh": "rah", "rehta": "rahta", "rehti": "rahti", "lanbi": "lambi", "lanba": "lamba", "jikar": "ji kar",
    "mrna": "marna", "mrne": "marne", "mr": "mar", "jna": "jina", "jndagi": "jindagi", "jndgi": "jindagi",
    "jindagy": "jindagi", "chiye": "chahie", "chaiye": "chahie", "mujhey": "mujhe", "lgta": "lagta", "lgti": "lagti",
    "skta": "sakta", "skti": "sakti", "hmesa": "hamesha", "jivn": "jivan", "jevan": "jivan", "maut": "maut",
    "mout": "maut", "khudko": "khud ko", "apneap": "apne ap", "naa": "na", "jaunga": "jaunga", "jayunga": "jaunga",
    "jike": "ji ke", "lie": "liye", "lia": "liya", "dia": "diya", "kia": "kiya", "jeke": "ji ke", "marke": "mar ke", "markar": "mar kar",
}  # fmt: skip


def canon_word(word: str) -> str:
    """One lower-case Latin word in its canonical spelling."""
    w = word.translate(_FOLD_1)
    for rx, rep in _FOLD_2:
        w = rx.sub(rep, w)
    w = _WORDS.get(w, w)
    if w.startswith("marja") and len(w) > 5:  # "marjaunga", "marjau": written as one word
        return "mar " + canon_word(w[3:])
    return w[:-1] if _SUBJ.match(w) else w


def translit(text: str) -> str:
    """Mixed script read as one line of Latin text: Devanagari words become canonical romanised Hindi, Latin words and
    everything else stay exactly as typed ("मैं want to die" -> "mai want to die")."""
    t = surface(text).replace("\u0964", ".").replace("\u0965", ".")
    return " ".join(_DEV_WORD.sub(lambda m: " " + canon_word(translit_word(m.group(0))) + " ", t).split())


def canon(text: str) -> str:
    """The canonical romanised form of `text` (see the module docstring). Punctuation and digits stay where they are, a
    danda is a full stop, blanks are single spaces."""
    t = squeeze(surface(text), 1).replace("\u0964", ".").replace("\u0965", ".")
    t = _DEV_WORD.sub(lambda m: " " + translit_word(m.group(0)) + " ", t).lower()
    t = _LATIN_WORD.sub(lambda m: canon_word(m.group(0)), t)
    return " ".join(t.split())


# ---- more SMS shortenings, read only crisis patterns -------------------------------------------
# Additive: `canon` above is unchanged (the older patterns read exactly what they read before). `canon_w46` is `canon`
# followed by these dropped-vowel spellings (keys are AFTER canon's folds: "wjah" is "vjah" by then).
_WORDS_W46 = {
    "mtlb": "matlab", "matlb": "matlab", "mtlab": "matlab", "frk": "fark", "frak": "fark", "pdega": "padega",
    "pdegi": "padegi", "pdta": "padta", "pdti": "padti", "agr": "agar", "bs": "bas", "vjah": "vajah", "vjh": "vajah",
    "vaja": "vajah", "pta": "pata", "jb": "jab", "tb": "tab", "kl": "kal", "ghr": "ghar", "yr": "yar", "smjh": "samajh",
    "smjhega": "samjhega", "bhut": "bahut", "mt": "mat", "kro": "karo", "sbke": "sabke", "sbki": "sabki", "ksi": "kisi",
    "tk": "tak", "rhunga": "rahunga", "rhungi": "rahungi", "rhna": "rahna", "rhu": "rahu", "jaugi": "jaungi",
    "jauga": "jaunga", "hr": "har", "dkhta": "dikhta", "dkhti": "dikhti", "jidagi": "jindagi", "jingi": "jindagi",
    "mrjau": "mar jau", "mrjaunga": "mar jaunga", "mrjaungi": "mar jaungi", "mrunga": "marunga", "mrungi": "marungi",
    "zinda": "jinda", "kuchh": "kuch", "sbkuch": "sab kuch", "sabkuch": "sab kuch", "bilkl": "bilkul",
    "golin": "golian", "dvai": "davai", "dvaiya": "davaia", "jhr": "jahar", "jhar": "jahar",
}  # fmt: skip
_LATIN_TOKEN_W46 = re.compile(r"(?<![a-z])[a-z]+(?![a-z])")


def canon_w46(text: str) -> str:
    """`canon(text)` dropped-vowel spellings mapped (`_WORDS_W46`)."""
    return _LATIN_TOKEN_W46.sub(lambda m: _WORDS_W46.get(m.group(0), m.group(0)), canon(text))
