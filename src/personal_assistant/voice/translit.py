"""Transliteration-tolerant matching for spoken Hinglish. Local, rule based, no model.

Speech recognition writes the same spoken Hindi words many ways: "mujhe" comes back as Moochi, Mooji, mujhi, मुछी or
मुझे depending on the model, the language it was told and the noise. Typed-text patterns cannot list every spelling, so
safety must not depend on the spelling. Three small tools:

- `to_roman`: Devanagari to plain Roman letters (inherent vowels, with the usual schwa dropped at the end of a word and
  between a vowel-consonant and a consonant-vowel: मरना -> marna).
- `phonetic_key`: one word reduced to how it sounds, so different spellings meet: long and short vowels are one, e/i and
  o/u are one, aspirated and plain consonants are one, z/j, w/v, q/k/c are one, a final nasal or h is dropped, doubled
  letters are single ("mujhe", "mujhi", "mooji", "मुझे" -> "muji").
- `fuzzy_find`: the smallest edit distance between a key and any stretch of a keyed sentence that starts and ends at a
  word boundary (Sellers' algorithm: O(len(key) x len(sentence)), no backtracking; inputs are capped).

Used by voice/crisis_variants.py (the crisis path on speech-to-text output) and voice/known_names.py.
"""

from __future__ import annotations

import re
import unicodedata

MAX_CHARS = 2000

_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}  # fmt: skip
_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f"}
_VOWELS = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
           "ऋ": "ri", "ऑ": "o", "ऍ": "e"}  # fmt: skip
_MATRAS = {"ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ृ": "ri",
           "ॉ": "o", "ॅ": "e"}  # fmt: skip
_VIRAMA, _NUKTA_MARK = "\u094d", "\u093c"
_SIGNS = {"ं": "n", "ँ": "n", "ः": "h"}
_DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}


def _is_deva(c: str) -> bool:
    return "\u0900" <= c <= "\u097f"


def _word_to_roman(word: str) -> str:
    """One Devanagari word. Syllables are (consonant letters, vowel or None for the inherent one)."""
    w = unicodedata.normalize("NFD", word)
    syl: list[list[str | None]] = []  # [consonant, vowel]; vowel "" = virama (none), None = inherent
    i, n = 0, len(w)
    while i < n:
        c = w[i]
        if c in _CONS:
            cons = _CONS[c]
            if i + 1 < n and w[i + 1] == _NUKTA_MARK:
                cons = _NUKTA.get(c, cons)
                i += 1
            vowel: str | None = None
            if i + 1 < n and w[i + 1] == _VIRAMA:
                vowel, i = "", i + 1
            elif i + 1 < n and w[i + 1] in _MATRAS:
                vowel, i = _MATRAS[w[i + 1]], i + 1
            syl.append([cons, vowel])
        elif c in _VOWELS:
            syl.append(["", _VOWELS[c]])
        elif c in _SIGNS:
            syl.append([_SIGNS[c], ""])
        elif c in _DIGITS:
            syl.append([_DIGITS[c], ""])
        elif not _is_deva(c):
            syl.append([c, ""])
        i += 1
    # the inherent vowel: dropped at the end of the word, and in VC_CV ("mar(a)na"); kept elsewhere
    out: list[str] = []
    prev_vowel = False
    for k, (cons0, vowel0) in enumerate(syl):
        cons, vowel = cons0 or "", vowel0
        if vowel is None:
            last = k == len(syl) - 1 or all(not (s[0] or "").isalpha() for s in syl[k + 1 :])
            nxt = syl[k + 1] if k + 1 < len(syl) else None
            medial = prev_vowel and nxt is not None and (nxt[0] or "").isalpha() and nxt[1] not in ("", None)
            vowel = "" if (last and len(syl) > 1) or medial else "a"
        prev_vowel = bool(vowel)
        out.append(f"{cons}{vowel}")
    return "".join(out)


_DEVA_RUN = re.compile(r"[\u0900-\u097f]+")


def to_roman(text: str) -> str:
    """`text` with every Devanagari word written in Roman letters; everything else unchanged. Never raises."""
    t = text[:MAX_CHARS]
    if not any(_is_deva(c) for c in t):
        return t
    try:
        return _DEVA_RUN.sub(lambda m: _word_to_roman(m.group(0)), t).replace("।", ".")
    except Exception:  # noqa: BLE001 - a transliteration slip never costs the transcript
        return t


_KEY_SUBS: tuple[tuple[str, str], ...] = (
    ("sh", "s"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"), ("bh", "b"),
    ("ph", "f"), ("jh", "j"), ("rh", "r"), ("ck", "k"),
    ("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("ai", "i"), ("ei", "i"), ("ay", "i"),
    ("ey", "i"), ("au", "u"), ("ou", "u"), ("ow", "u"),
)  # fmt: skip
_KEY_CHARS = str.maketrans({"z": "j", "w": "v", "q": "k", "c": "k", "x": "s", "e": "i", "o": "u", "y": "i"})
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)


def phonetic_key(word: str) -> str:
    """How one word sounds, spelling aside (see the module docstring). Letters only; '' for a word with none."""
    w = unicodedata.normalize("NFKD", to_roman(word).lower())
    w = "".join(c for c in w if "a" <= c <= "z")
    if not w:
        return ""
    w = w.replace("chh", "\x00").replace("ch", "\x00")  # keep "ch" apart from a bare c (-> k)
    for a, b in _KEY_SUBS:
        w = w.replace(a, b)
    w = w.translate(_KEY_CHARS).replace("\x00", "c")
    out = [w[0]]
    for c in w[1:]:
        if c != out[-1]:
            out.append(c)
    w = "".join(out)
    if len(w) > 2 and w[-1] in "hn" and w[-2] in "aiu":
        w = w[:-1]  # hoon/hun/hu, nahin/nahi, marnah/marna
    return w


def key_tokens(text: str) -> list[str]:
    """The phonetic keys of the words of `text` (Devanagari transliterated first), empty keys dropped."""
    return [k for k in (phonetic_key(t) for t in _TOKEN.findall(to_roman(text[:MAX_CHARS]))) if k]


def fuzzy_find(needle: str, tokens: list[str]) -> int:
    """The smallest edit distance between `needle` and a stretch of "".join(tokens) that starts and ends at a token
    boundary. len(needle) + 1 when `tokens` is empty. Linear in len(needle) x total length; inputs are capped."""
    hay = "".join(tokens)[:MAX_CHARS]
    m = len(needle)
    if not hay or not m:
        return m + 1
    starts = set()
    ends = set()
    pos = 0
    for t in tokens:
        starts.add(pos)
        pos += len(t)
        ends.add(pos)
        if pos >= MAX_CHARS:
            break
    inf = m + 1
    # Sellers: col[i] = best distance of needle[:i] against a stretch ending here that began at a token start
    col = [0] + [inf] * m
    for i in range(1, m + 1):
        col[i] = i  # needle prefix against the empty stretch at position 0 (a token start)
    best = inf
    for j, ch in enumerate(hay, start=1):
        prev_diag = col[0]
        col[0] = 0 if j in starts else inf  # a match may begin only at a token boundary
        for i in range(1, m + 1):
            cur = col[i]
            col[i] = min(col[i] + 1, col[i - 1] + 1, prev_diag + (needle[i - 1] != ch))
            prev_diag = cur
        if j in ends and col[m] < best:
            best = col[m]
    return best
