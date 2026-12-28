"""The user's saved allergy, answered by code.

An allergy is a private memory: its words never reach a model, whatever the consent (memory/model_view.py), so the model
said "I don't have any allergy information", and once invented an allergy. "What am I allergic to?" is now answered from
the user's own Memory page and a plain "suggest a snack" from a fixed list without the saved allergens. No model is
called, no consent changes, and a spoken answer never says the note aloud (the life log's rule for health answers).

The food list and its wording: needs maintainer review."""

from __future__ import annotations

import re
from typing import Any
from uuid import UUID

from personal_assistant.contracts.events import TextDelta, TurnDone

MAX_CHARS = 160
_LEAD = r"^(?:(?:hey|ok|okay|so|and|jarvis|please|can you|could you|tell me|remind me|do you know|do you remember)[ ,]{1,2}){0,4}"
_TAIL = r"(?: (?:now|again|please|right now|currently|then))?$"
_ALLERGY_Q = re.compile(
    _LEAD
    + r"(?:what(?: all| foods?| things?| else)? (?:am i|i am|i'm) allergic to|what(?:'s| is| are) my (?:food )?allerg(?:y|ies)"
    r"|(?:what|which) (?:food )?allerg(?:y|ies) do i have|(?:do i have|have i got) (?:any|an) (?:food )?allerg(?:y|ies)"
    r"|(?:list|show)(?: me)? my allerg(?:y|ies)|my allerg(?:y|ies)|am i allergic to [^,;]{2,40}?"
    r"|(?:mujhe|mujhko) (?:kis|kiss?e|kis cheez|kis chee?z|kya|kya kya|kin cheezon)(?: se| ki)? allergy hai"
    r"|meri allergy kya hai)" + _TAIL
)
_FOOD_Q = re.compile(
    _LEAD + r"(?:(?:suggest|recommend|give me|pick)(?: me)?(?: an?| some| something)?|any ideas for an?"
    r"|what (?:should|can|could) i (?:eat|have|cook|make)(?: for)?(?: an?| my)?)"
    r"(?: (?:quick|healthy|light|good|easy|simple|nice|evening|small|idea for an?))*"
    r"(?: (?P<meal>snack|breakfast|lunch|dinner|meal|food|to eat))?s?"
    r"(?: (?:idea|option)s?)?(?: for (?:me|now|today|tonight))?" + _TAIL
)
_FOOD_HI = re.compile(
    r"^(?:kuch )?(?P<meal>snack|breakfast|lunch|dinner|khane ko|khane ka)(?: kuch)? (?:suggest karo|suggest kar do|batao|bata do)$"
)

# whose allergy a memory is about: the user's own words ("I am allergic to ...", "allergic to ...", "peanut allergy")
_OWN = re.compile(
    r"\b(?:i|i'm|im|my|me|mujhe|meri|user|owner)\b|^(?:severely )?allergic\b|^[a-z ,]{2,40} allergy$"
)
_NOT_ALLERGIC = re.compile(r"\b(?:not|no longer|never|isn't|aren't|don't|no|nahi)\b")
_WHAT = (
    re.compile(r"\ballergic to ([^.;!?\n]{2,120})"),
    re.compile(r"\ballerg(?:y|ies) (?:to|is|are|:) ?([^.;!?\n]{2,120})"),
    re.compile(r"\b(?:have|got|has) (?:an? |severe |bad |mild ){0,2}([^.;!?\n]{2,60}?) allerg(?:y|ies)\b"),
    re.compile(r"^(?:my |severe )?([a-z ,]{2,40}?) allergy$"),
    re.compile(r"\bmujhe ([^.;!?\n]{2,60}?) se allergy\b"),
)
_NON_FOOD = frozenset(
    "dust pollen penicillin cat cats dog dogs pet pets mould mold grass ibuprofen aspirin sulfa amoxicillin bee bees "
    "wasp wasps mosquito nickel perfume smoke".split()
)
# allergen word -> what to leave out. Broader than the word on purpose (one nut leaves out all nuts and pulses).
_GROUPS: dict[str, frozenset[str]] = {
    w: frozenset(g.split())
    for words, g in (
        ("peanut peanuts groundnut groundnuts moongfali mungfali", "nut pulse"),
        ("nut nuts almond almonds cashew cashews walnut walnuts pistachio pistachios hazelnut hazelnuts pecan pecans kaju badam akhrot", "nut"),
        ("milk dairy lactose curd yogurt yoghurt cheese paneer butter doodh", "milk"),
        ("egg eggs anda", "egg"),
        ("wheat gluten bread maida atta barley oat oats", "gluten"),
        ("soy soya soybean soybeans tofu", "pulse"),
        ("lentil lentils dal chickpea chickpeas chana pulses beans legume legumes", "pulse"),
        ("fish shellfish prawn prawns shrimp shrimps crab lobster seafood squid", "sea"),
        ("sesame til", "sesame"),
        ("banana bananas", "banana"),
        ("apple apples", "apple"),
        ("carrot carrots", "carrot"),
        ("cucumber cucumbers", "cucumber"),
        ("corn maize", "corn"),
        ("rice chawal", "rice"),
        ("potato potatoes aloo", "potato"),
        ("fruit fruits", "banana apple"),
    )
    for w in words.split()
}  # fmt: skip
_FILLER = frozenset(
    "and or all any the a an some raw food foods products product things stuff mild severe severely very also".split()
)
_SNACK = (
    ("a banana", "banana"), ("apple slices", "apple"), ("carrot sticks", "carrot"), ("cucumber with a little salt", "cucumber"),
    ("plain popcorn", "corn"), ("plain curd", "milk"), ("a boiled potato with salt and pepper", "potato"),
)  # fmt: skip
_BREAKFAST = (
    ("a bowl of fruit", "banana apple"), ("toast", "gluten milk egg soy pulse sesame nut"), ("curd with fruit", "milk banana apple"),
    ("boiled potatoes with salt and pepper", "potato"), ("plain rice porridge", "rice"),
)  # fmt: skip
_MEAL = (
    ("dal and rice", "pulse rice"), ("rice with cooked vegetables", "rice carrot"), ("curd rice", "milk rice"),
    ("a baked potato with vegetables", "potato carrot"), ("plain vegetable soup", "carrot potato"),
)  # fmt: skip

ON_SCREEN = "That is a health detail, so it is on your screen, not read aloud."
NONE_SAVED = (
    "I have no allergy of yours saved on the Memory page. I did not check your notes or Vitalis. To save one, say: "
    "remember that I'm allergic to, and then what it is."
)
NOT_OPENED = (
    "I could not open your saved memories just now, so I can't answer that. They are on the Memory page."
)
CHECK = "I left out what your saved allergy note names. This is a simple list, not medical advice: check labels and ingredients yourself."
CANT_MATCH = "You have a saved allergy note that I can't match to foods, so I won't suggest any. It is on the Memory page."


def _norm(text: str) -> str:
    low = text[: MAX_CHARS * 4].lower().replace("\u2019", "'")
    return " ".join(low.split()).strip(" .!?")


def allergy_question(text: str) -> bool:
    low = _norm(text)
    return len(low) <= MAX_CHARS and _ALLERGY_Q.match(low) is not None


def food_question(text: str) -> str | None:
    """'snack' | 'breakfast' | 'meal' for a plain "suggest a snack"; None for anything with more in it (a cuisine, a
    recipe, a place), which the usual paths answer with claim_guard's allergy line."""
    low = _norm(text)
    if len(low) > MAX_CHARS:
        return None
    m = _FOOD_Q.match(low) or _FOOD_HI.match(low)
    if m is None:
        return None
    meal = m.group("meal")
    if meal is None and not re.search(r"\bi (?:eat|cook)\b", low):
        return None  # "give me an idea", "what can i have"
    return meal if meal in ("snack", "breakfast") else "meal"


def is_own(memory: str) -> bool:
    low = _norm(memory)
    return "allerg" in low and _OWN.search(low) is not None


def allergens(memory: str) -> tuple[set[str], bool]:
    """(food groups to leave out, whether every named allergen was understood)."""
    low = _norm(memory)
    if _NOT_ALLERGIC.search(low):
        return set(), False
    out: set[str] = set()
    named = False
    for rx in _WHAT:
        m = rx.search(low)
        if m is None:
            continue
        for w in re.findall(r"[a-z]+", m.group(1)):
            if w in _FILLER:
                continue
            named = True
            if w in _GROUPS:
                out |= _GROUPS[w]
            elif w not in _NON_FOOD:
                return out, False
        break
    return out, named


async def _saved(a: Any) -> list[Any]:
    return [m for m in await a.memory.list_items() if m.text and "allerg" in m.text.lower()]


def _shown(m: Any) -> str:
    text = " ".join(m.text.split())
    return f'"{text}"' + ("" if m.origin == "user" else " (written by me, not checked by you)")


def _events(a: Any, turn_id: UUID, cid: str, text: str, *, private: bool, source: str) -> list[Any]:
    from personal_assistant.agent.loop import PRIVATE_NOTE_MARK

    spoken = private and source == "voice"
    mid = a._save(cid, "assistant", f"{ON_SCREEN} {text}" if spoken else text, source="router")
    if private:  # never replayed to a model, whatever the consent
        a._tag(mid, ["health", PRIVATE_NOTE_MARK])
    if not spoken:
        return [TextDelta(turn_id=turn_id, text=text), TurnDone(turn_id=turn_id, message_id=mid)]
    shown = " ".join(text.replace("[", "(").replace("]", ")").split())
    return [
        TextDelta(turn_id=turn_id, text=ON_SCREEN),
        # the form the voice session shows and never speaks (voice/session.py `_TOOL_STATUS`)
        TextDelta(turn_id=turn_id, text=f"\n[memory.allergy: {shown}]\n"),
        TurnDone(turn_id=turn_id, message_id=mid),
    ]


async def handle(a: Any, turn_id: UUID, cid: str, text: str, source: str) -> list[Any] | None:
    """The turn's events, or None when this is not such a question (or, for food, nothing of the user's is saved)."""
    asked = allergy_question(text)
    meal = None if asked else food_question(text)
    if (not asked and meal is None) or a.memory is None:
        return None
    try:
        saved = await _saved(a)
    except Exception:  # noqa: BLE001 - sealed or broken store: said plainly, never guessed around
        return _events(a, turn_id, cid, NOT_OPENED, private=False, source=source)
    own = [m for m in saved if is_own(m.text)]
    if asked:
        other = [m for m in saved if m not in own]
        if not saved:
            return _events(a, turn_id, cid, NONE_SAVED, private=False, source=source)
        lines = [f"You saved this: {'; '.join(_shown(m) for m in own)}." if own else NONE_SAVED]
        if other:
            lines.append(f"Other saved notes that mention an allergy: {'; '.join(_shown(m) for m in other)}.")
        lines.append("I only know what is saved here, so it may not be everything.")
        return _events(a, turn_id, cid, " ".join(lines), private=True, source=source)
    if not own:
        return None
    out: set[str] = set()
    for m in own:
        groups, understood = allergens(m.text)
        if not understood:
            return _events(a, turn_id, cid, CANT_MATCH, private=False, source=source)
        out |= groups
    foods = {"snack": _SNACK, "breakfast": _BREAKFAST}.get(str(meal), _MEAL)
    ok = [name for name, has in foods if not out & set(has.split())][:3]
    if not ok:
        return _events(a, turn_id, cid, CANT_MATCH, private=False, source=source)
    pick = ok[0] if len(ok) == 1 else ", ".join(ok[:-1]) + " or " + ok[-1]
    return _events(a, turn_id, cid, f"You could have {pick}. {CHECK}", private=False, source=source)
