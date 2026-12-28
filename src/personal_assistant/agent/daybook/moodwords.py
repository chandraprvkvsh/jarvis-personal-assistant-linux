"""A feeling said in plain words inside a day log: "felt calm", "aaj thaka hua tha", "bura lag raha tha".

. The life logger's own rules know about two dozen mood words; a clause with any other word ("calm") came
back unread, and with the structuring purpose off (the default) the read-back said "I could not read 1 part". This is
the closed word list for those clauses: English, Hinglish and common spellings, each with a 1-5 rating. Pure functions,
no model, linear time (token tuples only).

a rating the user said, 1-5 on a 5 scale ("mood as 2 out of 5", "energy 3/5"), beside
the word mood or energy, is read as that rating. Never another scale, never a number outside 1-5, never two ratings,
never a rating that disagrees with a feeling word in the same clause, and never without the word mood or energy.

What it will not read (the clause then goes on as before: to the model if allowed, else "could not read"):
- a negation ("not calm", "khush nahi"), a question, or a clause that says more than the feeling;
- a clause that names another day (the date is the log's business, not a guess here);
- two different mood words or two different energy words in one clause;
- a word that is also an everyday word ("good", "fine", "low", "off") unless the clause says it is a feeling
  ("felt", "feeling", "mood", "energy", "lag raha").
Crisis language never reaches this module: the crisis check runs first, and no crisis word is in the list.

A mood or energy entry is health data: the caller's draft goes through the same daybook validation and the same
physical approval as every other health entry (adapters/daybook.clean_entry forces that from the type)."""

from __future__ import annotations

import re
from typing import Final

__all__ = ["FEELING_TOKENS", "read", "read_check"]

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# any "N out of M" / "N/M" (to refuse other scales and second ratings) and the one form that is read
_ANY_RATED = re.compile(
    r"(?<!\d)\d{1,9} ?(?:/ ?|out of |outta )\d{1,9}"
)  # bounded: linear on a long run of digits
_RATED = re.compile(r"^([1-5]) ?(?:/ ?5|out of 5|outta 5)$")
_RATED_TOKEN = "zzrated"  # stands in for the rating so the word rules below see one token
MAX_TOKENS = 14

# rating: 1 very low .. 5 very good (the life logger's scale). Longest phrase wins.
_MOOD: Final[dict[str, int]] = {
    # 5
    "great": 5, "amazing": 5, "fantastic": 5, "awesome": 5, "wonderful": 5, "excellent": 5, "thrilled": 5,
    "elated": 5, "ecstatic": 5, "overjoyed": 5, "on top of the world": 5, "ekdum mast": 5, "mast": 5,
    "zabardast": 5, "badhiya": 5, "bahut accha": 5, "bahut achha": 5, "bahut acha": 5, "bahut khush": 5,
    "very happy": 5, "really happy": 5, "super happy": 5,
    # 4
    "good": 4, "pretty good": 4, "better": 4, "happy": 4, "calm": 4, "relaxed": 4, "peaceful": 4, "at peace": 4,
    "content": 4, "contented": 4, "cheerful": 4, "positive": 4, "hopeful": 4, "grateful": 4, "thankful": 4,
    "confident": 4, "proud": 4, "satisfied": 4, "at ease": 4, "relieved": 4, "motivated": 4, "upbeat": 4,
    "chill": 4, "chilled": 4, "settled": 4, "steady": 4, "light": 4, "optimistic": 4, "joyful": 4, "glad": 4,
    "shaant": 4, "shant": 4, "shaanti": 4, "shanti": 4, "sukoon": 4, "sukun": 4, "khush": 4, "accha": 4,
    "achha": 4, "acha": 4, "sahi": 4, "halka": 4, "mazaa": 4, "maza": 4,
    # 3
    "okay": 3, "ok": 3, "fine": 3, "meh": 3, "alright": 3, "all right": 3, "so so": 3, "neutral": 3,
    "normal": 3, "average": 3, "mixed": 3, "nothing special": 3, "theek": 3, "thik": 3, "theek thaak": 3,
    "thik thak": 3, "theek hi": 3, "chalta hai": 3,
    # 2
    "low": 2, "pretty low": 2, "sad": 2, "down": 2, "off": 2, "thoda off": 2, "upset": 2, "anxious": 2,
    "stressed": 2, "stressed out": 2, "worried": 2, "nervous": 2, "irritated": 2, "irritable": 2, "annoyed": 2,
    "frustrated": 2, "angry": 2, "lonely": 2, "bored": 2, "restless": 2, "overwhelmed": 2, "tense": 2,
    "moody": 2, "gloomy": 2, "unhappy": 2, "disappointed": 2, "guilty": 2, "uneasy": 2, "on edge": 2,
    "grumpy": 2, "cranky": 2, "numb": 2, "flat": 2, "heavy": 2, "homesick": 2, "insecure": 2, "jealous": 2,
    "bura": 2, "bura lag raha": 2, "bura lag rahi": 2, "bura laga": 2, "bura lagta": 2, "accha nahi lag raha": 2,
    "kharab": 2, "udaas": 2, "udas": 2, "pareshan": 2, "pareshaan": 2, "chidchida": 2, "chidchidi": 2,
    "gussa": 2, "tension": 2, "tension mein": 2, "akela": 2, "akeli": 2, "dukhi": 2, "bechain": 2, "bechaini": 2,
    "ghabrahat": 2, "mann nahi lag raha": 2, "man nahi lag raha": 2, "bore": 2, "chinta": 2,
    # 1
    "terrible": 1, "awful": 1, "horrible": 1, "miserable": 1, "very low": 1, "really low": 1, "very sad": 1,
    "bahut bura": 1, "bahut bura laga": 1, "bahut bura lag raha": 1, "bahut kharab": 1, "bahut udaas": 1, "bahut dukhi": 1,
}  # fmt: skip
_ENERGY: Final[dict[str, int]] = {
    "full of energy": 5, "pumped": 5, "super energetic": 5,
    "energetic": 4, "energised": 4, "energized": 4, "fresh": 4, "refreshed": 4, "active": 4, "strong": 4,
    "charged": 4, "rested": 4, "well rested": 4, "josh": 4, "taza": 4, "tarotaza": 4, "taro taza": 4,
    "chust": 4, "high": 4, "good": 4,
    "tired": 2, "sleepy": 2, "drowsy": 2, "drained": 2, "sluggish": 2, "lazy": 2, "lethargic": 2, "fatigued": 2,
    "worn out": 2, "low": 2, "low energy": 2, "thaka": 2, "thaki": 2, "thaka hua": 2, "thaki hui": 2,
    "thake hue": 2, "thakaan": 2, "thakan": 2, "thak gaya": 2, "thak gayi": 2, "sust": 2, "susti": 2,
    "neend aa rahi": 2, "crashed": 2,
    "exhausted": 1, "burnt out": 1, "burned out": 1, "wiped out": 1, "wiped": 1,
    "bahut thaka": 1, "bahut thaki": 1, "bahut thaka hua": 1, "bahut thaki hui": 1, "ekdum thaka": 1,
}  # fmt: skip
# also everyday words: read as a feeling only beside a cue ("felt good", "mood ok", "energy low")
_AMBIGUOUS: Final[frozenset[str]] = frozenset(
    """good better great fine ok okay alright light normal average mixed low down off high flat heavy active fresh
    strong steady settled positive content sahi accha achha acha theek thik halka bura kharab bore crashed wiped
    charged mast badhiya numb tension all right so so theek hi chalta hai""".split()
)
_CUE: Final[frozenset[str]] = frozenset(
    "felt feel feeling feels mood energy lag laga lagi lagta lagti mehsoos mehsus".split()
)
_ENERGY_CUE: Final[frozenset[str]] = frozenset({"energy"})
_NEG: Final[frozenset[str]] = frozenset(
    """not no never nahi nahin nahi' na mat without isn't wasn't don't didn't doesn't can't couldn't hardly barely
    bina less un""".split()
)
_OTHER_DAY: Final[frozenset[str]] = frozenset(
    """yesterday kal parso parson tomorrow monday tuesday wednesday thursday friday saturday sunday last week month
    ago pichhle pichle""".split()
)
_FILLER: Final[frozenset[str]] = frozenset(
    """i i'm im am was were is are been being have had got felt feel feeling feels mood energy today aaj abhi now
    tha thi the hu hoon hun hai hua hui hue raha rahi rahe ho gaya gayi lag laga lagi lagta lagti mehsoos mehsus
    very really quite pretty so just a bit little kinda sort of rather fairly mostly overall generally pure poora
    din whole all day thoda thodi kaafi kafi bahut ekdum bilkul main mai mein mujhe mujhko me my mera meri and or
    but aur par lekin it its that this then later also still again kind somewhat too super extremely totally
    mostly largely by in at on for as""".split()
)
# after the feeling, a short "why/when" tail is not part of it: "felt calm after the call"
_TAIL_START: Final[frozenset[str]] = frozenset(
    "after before during since because when while post with at in on by through until till ke baad".split()
)
MAX_TAIL = 6


def _phrases(table: dict[str, int]) -> list[tuple[tuple[str, ...], int, str]]:
    return sorted(((tuple(p.split()), r, p) for p, r in table.items()), key=lambda x: -len(x[0]))


_MOOD_P: Final = _phrases(_MOOD)
_ENERGY_P: Final = _phrases(_ENERGY)

# single words a clause about a feeling may hold (routing and the privacy category use these; cue-only words excluded)
FEELING_TOKENS: Final[frozenset[str]] = frozenset(
    p for p in (*_MOOD, *_ENERGY) if " " not in p and p not in _AMBIGUOUS
)


def _find(
    toks: list[str], used: list[bool], table: list[tuple[tuple[str, ...], int, str]]
) -> list[tuple[int, int, int, str]]:
    """Non-overlapping matches, longest phrases first: (start, end, rating, phrase)."""
    out: list[tuple[int, int, int, str]] = []
    for phrase, rating, text in table:
        n = len(phrase)
        for i in range(len(toks) - n + 1):
            if not any(used[i : i + n]) and tuple(toks[i : i + n]) == phrase:
                for j in range(i, i + n):
                    used[j] = True
                out.append((i, i + n, rating, text))
    return out


_CHECK = re.compile(r"^(?:my )?mood(?: check| log)?(?: ?[:,-] ?| )(.+)$")
_CHECK_WORDS = 3  # the user's own word or two beside the rating ("feeling focused")


def read_check(text: str) -> tuple[int, str] | None:
    """A whole message that says it is a mood check and rates it, "mood check: feeling
    focused, 4 out of 5": (rating). The rating is the user's own; the words beside it need not be on
    the list, but there are at most three, and a negation, another day, another scale, a second rating or a listed
    feeling that disagrees with the rating gives None (the message then goes on as before)."""
    if not isinstance(text, str) or "?" in text or len(text) > 120:
        return None
    m = _CHECK.match(" ".join(text.lower().split()).rstrip(" .!"))
    if m is None:
        return None
    body = m.group(1)
    ratings = _ANY_RATED.findall(body)
    hit = _RATED.match(ratings[0]) if len(ratings) == 1 else None
    if hit is None:
        return None
    n = int(hit.group(1))
    toks = _WORD.findall(body.replace(ratings[0], " ", 1))
    if set(toks) & (_NEG | _OTHER_DAY) or any(t.endswith("n't") or t.isdigit() for t in toks):
        return None
    said = [t for t in toks if t not in _FILLER]
    if len(said) > _CHECK_WORDS:
        return None
    felt = {r for kind, r, _w in read("feeling " + " ".join(said)) if kind == "mood"} if said else set()
    if felt - {n}:
        return None
    return n, " ".join(said) or ratings[0]


def read(clause: str) -> list[tuple[str, int, str]]:
    """[(type, rating, word)] for a clause that only states a feeling: at most one "mood" and one "energy".
    Empty when the clause is anything else (see the module text)."""
    if not isinstance(clause, str) or "?" in clause:
        return []
    low = " ".join(clause.lower()[:400].split())
    rated: tuple[str, int, str] | None = None
    ratings = _ANY_RATED.findall(low)
    if ratings:
        m = _RATED.match(ratings[0])
        words_ = set(_WORD.findall(low))
        if len(ratings) > 1 or m is None or ("mood" in words_) == ("energy" in words_):
            return []  # another scale, two ratings, or no single mood/energy word to say what is rated
        rated = ("mood" if "mood" in words_ else "energy", int(m.group(1)), ratings[0])
        low = low.replace(ratings[0], f" {_RATED_TOKEN} ", 1)
    toks = _WORD.findall(low)
    if not toks or len(toks) > MAX_TOKENS:
        return []
    tokset = set(toks)
    if tokset & _NEG or tokset & _OTHER_DAY or any(t.endswith("n't") for t in toks):
        return []
    cue = bool(tokset & _CUE)
    used = [False] * len(toks)
    energy_first = bool(tokset & _ENERGY_CUE)
    # an energy clause reads its everyday words ("low", "good") as energy; otherwise mood words are looked for first
    order = (
        (("energy", _ENERGY_P), ("mood", _MOOD_P))
        if energy_first
        else (("mood", _MOOD_P), ("energy", _ENERGY_P))
    )
    found: dict[str, list[tuple[int, int, int, str]]] = {}
    for kind, table in order:
        hits = _find(toks, used, table)
        hits = [h for h in hits if cue or h[3] not in _AMBIGUOUS]
        if hits:
            found[kind] = hits
    if not found and rated is None:
        return []
    out: list[tuple[str, int, str]] = []
    last = -1
    taken = [False] * len(toks)
    if rated is not None:
        kind_r, n_r, _said = rated
        if any(h[2] != n_r for h in found.get(kind_r, [])):
            return []  # "felt calm, mood 2 out of 5": two readings, so none
        i_r = toks.index(_RATED_TOKEN)
        taken[i_r] = True
        last = i_r + 1
        for a, b, _r, _t in found.pop(kind_r, []):  # the agreeing word is part of the same reading
            last = max(last, b)
            for j in range(a, b):
                taken[j] = True
    for kind in ("mood", "energy"):
        hits = found.get(kind, [])
        if len({h[2] for h in hits}) > 1:  # "happy but sad": two readings, so none
            return []
        if hits:
            first = min(hits)
            out.append((kind, first[2], first[3]))
            for a, b, _r, _t in hits:
                last = max(last, b)
                for j in range(a, b):
                    taken[j] = True
    if rated is not None:
        out.insert(0 if rated[0] == "mood" else len(out), rated)
    rest = [(i, t) for i, t in enumerate(toks) if not taken[i]]
    for i, t in rest:
        if t in _FILLER:
            continue
        if cue and i >= last and t in _TAIL_START and len(toks) - i <= MAX_TAIL:
            break  # a short "after the call" tail: not part of the feeling
        return []  # the clause says something else too
    return out
