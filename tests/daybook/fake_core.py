# mypy: ignore-errors
# (a test fake ported from daybook/, typed loosely on purpose)
"""Test helpers ported from daybook/the evaluation set: the oracle (tests/daybook/oracle.py) uses them to answer a structuring
request as a perfect model would, and the 21-day acceptance test uses `totals` to judge the REAL daybook's live
entries against the corpus. The tests run against the real daybook server; nothing here stands in for it.

It implements the parts of daybook/ the assistant relies on, simply: numbers and units from a verbatim
span, date words, the routing table and polarity, a small rules extractor and
the day totals / scorecard of daybook/the evaluation set. Synthetic data only. Linear-time patterns only.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

DAY_START_HOUR = 4
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

# ---------------------------------------------------------------- numbers
_EN = {
    "zero": 0, "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "couple": 2, "half": 0.5,
    "single": 1, "another": 1, "to": 2, "too": 2, "ate": 8, "for": 4,  # STT repairs, used only in a number slot
}  # fmt: skip
_HI = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "chhah": 6, "saat": 7,
    "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "baarah": 12, "aadha": 0.5, "adha": 0.5,
    "dedh": 1.5, "dhai": 2.5, "dhaai": 2.5,
}  # fmt: skip
_TENS = {20, 30, 40, 50, 60, 70, 80, 90}
_HOUR = {"hour", "hours", "hr", "hrs", "h", "ghanta", "ghante", "ghanton"}
_MIN = {"minute", "minutes", "min", "mins", "minat", "m"}
_KM = {"k", "km", "kms", "kay", "kilometre", "kilometres", "kilometer", "kilometers"}
_MILE = {"mile", "miles"}
_TOK = re.compile(r"\d+(?:\.\d+)?|[a-z]+")


def _toks(text: str) -> list[str]:
    t = text.lower().replace("-", " ").replace("ish", " ")
    out = []
    for m in _TOK.finditer(t):
        w = m.group(0)
        mm = re.fullmatch(r"(\d+(?:\.\d+)?)([a-z]+)", w)
        out.extend([mm.group(1), mm.group(2)] if mm else [w])
    return out


def _numval(tok: str):
    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
        return float(tok)
    return _EN.get(tok, _HI.get(tok))


def parse_number_seq(toks: list[str], i: int):
    """(value, next index) for a number starting at toks[i], or (None, i). Handles 'six and a half', 'thirty two',
    'saade gyarah', 'sava do', 'paune teen', 'an hour' (a/an only before a unit)."""
    if i >= len(toks):
        return None, i
    t = toks[i]
    if t in ("saade", "sava", "paune") and i + 1 < len(toks) and _numval(toks[i + 1]) is not None:
        base, j = parse_number_seq(toks, i + 1)
        if base is None:
            return None, i
        return base + {"saade": 0.5, "sava": 0.25, "paune": -0.25}[t], j
    v = _numval(t)
    if v is None:
        return None, i
    if t in ("a", "an", "to", "too", "for", "ate", "another", "single") and not (
        i + 1 < len(toks)
        and (toks[i + 1] in _HOUR | _MIN | _KM | {"half", "glass", "coffee", "beer", "drink", "cup"})
    ):
        if t not in ("another",):
            return None, i
    j = i + 1
    if (
        v in _TENS
        and j < len(toks)
        and (n := _numval(toks[j])) is not None
        and isinstance(n, int | float)
        and 0 < n < 10
    ):
        if toks[j] not in ("a", "an", "to", "too", "for", "ate", "half"):
            v, j = v + n, j + 1
    if j + 2 < len(toks) and toks[j] == "and" and toks[j + 1] in ("a", "an") and toks[j + 2] == "half":
        v, j = v + 0.5, j + 3
    elif j + 1 < len(toks) and toks[j] == "and" and toks[j + 1] == "half":
        v, j = v + 0.5, j + 2
    return v, j


def parse_clock(text: str):
    """(h, m) from 'eleven', 'two thirty', '10:30', 'saade gyarah baje', '9 pm', or None."""
    t = text.lower().strip()
    m = re.search(r"(\d{1,2})[:.](\d{2})", t)
    if m:
        return int(m.group(1)), int(m.group(2))
    toks = _toks(t)
    for i in range(len(toks)):
        v, j = parse_number_seq(toks, i)
        if v is None or toks[i] in ("a", "an"):
            continue
        h = int(v)
        mins = round((v - h) * 60)
        if j < len(toks) and _numval(toks[j]) is not None and toks[j] not in ("a", "an"):
            extra, _k = parse_number_seq(toks, j)
            if extra is not None and 0 < extra < 60 and extra == int(extra):
                mins = int(extra)
        if "pm" in toks and h < 12:
            h += 12
        if 0 <= h <= 24 and 0 <= mins < 60:
            return h % 24, mins
    return None


def parse_qty(text: str, typ: str):
    """(qty, unit, approx) from a verbatim quantity span for an entry of type `typ`. None qty when nothing parses."""
    low = text.lower()
    approx = bool(re.search(r"\b(about|around|maybe|like|roughly|almost|nearly)\b|ish\b|-ish", low))
    m = re.search(
        r"\b(\d{1,2})(?::(\d\d))?\s*(?:am|pm)?\s*(?:to|till|until|-)\s*(\d{1,2})(?::(\d\d))?\b", low
    )
    if m and typ.startswith(("work.", "rel.", "habit.")):
        a = int(m.group(1)) * 60 + int(m.group(2) or 0)
        b = int(m.group(3)) * 60 + int(m.group(4) or 0)
        if b <= a:
            b += 12 * 60
        return b - a, "min", approx
    toks = _toks(low)
    if (
        toks
        and toks[0] in ("no", "zero", "none", "nil")
        and default_unit(typ) in ("min", "drinks", "cups", "count")
    ):
        return 0, default_unit(typ), approx  # "no work", "zero work": an explicit zero
    i = 0
    while i < len(toks):
        v, j = parse_number_seq(toks, i)
        if v is None:
            i += 1
            continue
        unit = toks[j] if j < len(toks) else ""
        if unit in _HOUR:
            mins = v * 60
            k = j + 1
            if k < len(toks) and toks[k] == "and":
                k += 1
            if toks[k : k + 2] == ["a", "half"] or toks[k : k + 1] == ["half"]:
                return int(round(mins + 30)), "min", approx  # "an hour and a half"
            extra, k2 = parse_number_seq(toks, k)
            if extra is not None and extra >= 1 and k < len(toks) and toks[k] not in ("a", "an", "half"):
                mins += extra
            return int(round(mins)), "min", approx
        if unit in _MIN:
            return int(round(v)), "min", approx
        if unit in _KM:
            return v, "km", approx
        if unit in _MILE:
            return round(v * 1.609, 2), "km", approx
        if unit in ("steps",):
            return v, "steps", approx
        if unit in ("kg", "kgs", "kilo", "kilos"):
            return v, "kg", approx
        if unit in ("litre", "litres", "liter", "liters", "l"):
            return v, "l", approx
        if typ.startswith("exercise.run") and unit == "":
            return v, "km", approx
        timed = typ.startswith(("work.", "rel.")) or typ in (
            "habit.screen_time",
            "habit.reading",
            "habit.meditation",
        )
        if timed and unit in ("", "of", "them", "it") and v <= 16 and default_unit(typ) == "min":
            return int(round(v * 60)), "min", approx  # "maybe three of it deep", "four of them deep": hours
        if (
            timed
            and unit in ("", "of", "them", "it")
            and typ == "work.meeting"
            and v <= 16
            and j >= len(toks)
        ):
            return int(round(v * 60)), "min", approx
        return v, default_unit(typ), approx
    if typ in ("drink.alcohol", "drink.caffeine") and re.search(
        r"\b(glass|cup|beer|coffee|chai|tea|wine|peg)\b", low
    ):
        return 1, default_unit(typ), approx  # "glass of wine": one
    return None, None, approx


def default_unit(typ: str) -> str:
    return {
        "drink.alcohol": "drinks", "drink.caffeine": "cups", "drink.water": "glasses", "startup.action": "count",
        "work.meeting": "count", "habit.smoking": "count", "food.junk": "count", "food.sugar": "count",
        "exercise.run": "km", "spend": "inr", "mood": "rating", "energy": "rating",
    }.get(typ, "min")  # fmt: skip


# ---------------------------------------------------------------- dates
def logical_today(now: datetime) -> date:
    return now.date() - timedelta(days=1) if now.hour < DAY_START_HOUR else now.date()


def resolve_date(date_ref: str, typ: str, now: datetime):
    """(date, basis) or (None, 'ask'). Never a future date."""
    today = logical_today(now)
    if date_ref == "ask":
        return None, "ask"
    if typ in ("sleep.duration", "sleep.bedtime", "sleep.quality"):
        if date_ref in ("last_night", "yesterday"):
            return today - timedelta(days=1), "yesterday"
        if date_ref == "today":
            return (today - timedelta(days=1), "inferred_night") if now.hour < 15 else (today, "today")
    if date_ref in ("today", "last_night"):
        return (today - timedelta(days=1), "yesterday") if date_ref == "last_night" else (today, "today")
    if date_ref == "yesterday":
        return today - timedelta(days=1), "yesterday"
    if date_ref == "day_before":
        return today - timedelta(days=2), "day_before"
    if date_ref in WEEKDAYS:
        back = (today.weekday() - WEEKDAYS.index(date_ref)) % 7 or 7
        return today - timedelta(days=back), "weekday"
    return None, "ask"


# ---------------------------------------------------------------- routing
def category(t: str) -> str:
    head = t.split(".")[0]
    if head in ("food", "drink", "sleep", "mood", "energy", "health") or t == "habit.smoking":
        return "health"
    if head == "rel":
        return "relationship"
    if head == "spend":
        return "finance"
    return "general"


def target(t: str, attrs: dict) -> str:
    if t == "work.deep":
        return "planner_balance"
    if t == "exercise.gym":
        return "focus_shield"
    if t == "exercise.none":
        return "daybook"
    if t.startswith("exercise."):
        return "vitalis"
    if t in ("food.meal", "food.junk", "food.sugar", "drink.alcohol", "drink.caffeine"):
        return "vitalis"
    if t == "sleep.duration":
        return "planner_balance"
    if t in ("sleep.bedtime", "sleep.wake", "sleep.quality", "mood"):
        return "vitalis"
    if t in ("health.symptom", "health.weight", "health.measurement"):
        return "vitalis"
    if t == "rel.partner_time":
        return "focus_shield"
    if t in ("rel.family_time", "rel.friends_time"):
        return "planner_balance"
    if t == "habit.screen_time":
        return "focus_shield"
    if t == "startup.action" and attrs.get("contact"):
        return "business_hub"
    return "daybook"


def projection(t: str, tgt: str, d: date, today: date) -> str:
    if tgt == "daybook":
        return "none"
    if d != today and (tgt == "focus_shield" or t == "mood"):
        return "skip_no_backdate"
    if tgt == "planner_balance" and (today - d).days > 60:
        return "skip_too_old"
    return "write"


def _mins(at: str) -> int:
    h, m = at.split(":")
    return int(h) * 60 + int(m)


def polarity(t: str, d: date, qty, attrs: dict) -> str:
    if t == "exercise.none":
        return "bad"
    if t.startswith("exercise."):
        return "good"
    if t == "food.meal":
        return {"good": "good", "poor": "bad"}.get(attrs.get("quality", ""), "neutral")
    if t in ("food.skipped_meal", "food.junk", "food.sugar", "habit.smoking"):
        return "bad"
    if t == "drink.alcohol":
        return "bad" if d.weekday() < 5 else "neutral"
    if t == "drink.caffeine":
        return "bad" if attrs.get("at") and _mins(attrs["at"]) >= 16 * 60 else "neutral"
    if t == "sleep.duration":
        if qty is None:
            return "neutral"
        return "good" if qty >= 420 else "bad" if qty < 360 else "neutral"
    if t == "sleep.bedtime":
        at = attrs.get("at")
        if not at:
            return "neutral"
        m = _mins(at)
        return "bad" if (m > 23 * 60 + 30 or m < 5 * 60) else "good"
    if t == "habit.screen_time":
        return "neutral" if (qty is not None and qty < 30) else "bad"
    if t in ("habit.meditation", "habit.reading", "habit.journal", "startup.action"):
        return "good"
    if t in ("rel.partner_time", "rel.family_time", "rel.friends_time"):
        return "good"
    if t == "habit.custom":
        return "good"
    return "neutral"


BANDS = {  # plausible bands (design section 5): outside one, ask; never write
    ("exercise.run", "km"): (0.2, 60), ("exercise.gym", "min"): (5, 240), ("work.deep", "min"): (0, 1080),
    ("work.total", "min"): (0, 1080), ("work.meeting", "min"): (0, 1080), ("sleep.duration", "min"): (30, 960),
    ("drink.alcohol", "drinks"): (0, 12), ("drink.caffeine", "cups"): (0, 12), ("health.weight", "kg"): (30, 250),
}  # fmt: skip


# ---------------------------------------------------------------- the model-candidate normaliser
LEVEL = {"very_low": 1, "low": 2, "neutral": 3, "good": 4, "very_good": 5}


def normalise(cand: dict, utterance: str, now: datetime):
    """One validated model candidate -> (entry dict, None) or (None, reason)."""
    typ = cand["type"]
    d, basis = resolve_date(cand.get("date_ref") or "today", typ, now)
    if d is None:
        return None, "date"
    attrs: dict = {}
    qty = unit = None
    approx = bool(cand.get("approx"))
    if cand.get("qty_text"):
        qty, unit, a2 = parse_qty(cand["qty_text"], typ)
        approx = approx or a2
        if qty is None:
            return None, "quantity"
        if typ.startswith("exercise.") and typ != "exercise.run" and unit == "km" and typ != "exercise.walk":
            pass
        if typ == "exercise.run" and unit == "min":
            attrs["minutes"] = qty
            qty, unit = None, None
        band = BANDS.get((typ, unit))
        if band and not band[0] <= qty <= band[1]:
            return None, "implausible"
        if isinstance(qty, float) and qty.is_integer():
            qty = int(qty)
    if typ in ("mood", "energy"):
        lvl = cand.get("level")
        if lvl in LEVEL:
            qty, unit = LEVEL[lvl], "rating"
    if cand.get("at_text"):
        at = cand["at_text"].lower().strip()
        if at in ("now", "abhi", "right now"):
            hm = (now.hour, now.minute)
        else:
            hm = parse_clock(at)
        if hm is not None:
            h, m = hm
            if typ == "sleep.bedtime":
                if 5 <= h < 12:
                    h += 12
            elif typ != "sleep.wake" and h < 12:
                h = h + 12 if (h + 12) * 60 + m <= now.hour * 60 + now.minute else h
            attrs["at"] = f"{h % 24:02d}:{m:02d}"
    for k in ("slot", "part", "quality", "kind"):
        if cand.get(k):
            attrs[k] = cand[k]
    if cand.get("item_text"):
        attrs["item"] = cand["item_text"][:60]
    if cand.get("contact_text") and cand.get("type") == "startup.action":
        attrs["contact"] = cand["contact_text"][:40]
    if approx:
        attrs["approx"] = True
    if cand.get("cumulative"):
        attrs["cumulative"] = True
    return {
        "type": typ, "date": d.isoformat(), "qty": qty, "unit": unit if qty is not None else None, "attrs": attrs,
        "date_basis": basis, "revises": bool(cand.get("revises")), "add": bool(cand.get("add")), "source": "model",
    }, None  # fmt: skip


def derive_sleep(entries: list[dict]) -> list[dict]:
    """bedtime + wake in one batch, no duration: add the derived night (design section 4)."""
    bed = next((e for e in entries if e["type"] == "sleep.bedtime" and e["attrs"].get("at")), None)
    wake = next((e for e in entries if e["type"] == "sleep.wake" and e["attrs"].get("at")), None)
    if bed and wake and not any(e["type"] == "sleep.duration" for e in entries):
        mins = (_mins(wake["attrs"]["at"]) - _mins(bed["attrs"]["at"])) % (24 * 60)
        entries.append({"type": "sleep.duration", "date": bed["date"], "qty": mins, "unit": "min",
                        "attrs": {"derived": True}, "date_basis": bed.get("date_basis", "today"), "revises": False,
                        "add": False, "source": bed.get("source", "model")})  # fmt: skip
    return entries


# ---------------------------------------------------------------- a small rules extractor (consent OFF path)
_RULES = [
    (re.compile(r"\b(?:ran|run|jogged)\b[^,.]*?\b(\d+(?:\.\d+)?\s?(?:k|km)\b)", re.I), "exercise.run"),
    (
        re.compile(r"\bgym\b[^,.]*?\b(\d+\s?(?:min|mins|minutes)|an hour|\d+\s?hours?)\b", re.I),
        "exercise.gym",
    ),
    (
        re.compile(r"\b(\d+(?:\.\d+)?\s?(?:hours?|hrs?|minutes|mins))\s+(?:of\s+)?deep work\b", re.I),
        "work.deep",
    ),
    (re.compile(r"\bdeep work\s+(\d+(?:\.\d+)?\s?(?:hours?|hrs?|minutes|mins))\b", re.I), "work.deep"),
    (re.compile(r"\bslept\s+(?:about\s+)?(\d+(?:\.\d+)?\s?(?:hours?|hrs?))\b", re.I), "sleep.duration"),
    (re.compile(r"\bmeditated\s+(\d+\s?(?:min|mins|minutes))\b", re.I), "habit.meditation"),
]
_CLAUSE = re.compile(r"[^,.;]+")


def extract(text: str, now: datetime) -> dict:
    """Rules-first extraction: candidates with spans, plus the residue (clauses no rule claimed)."""
    cands, residue = [], []
    for m in _CLAUSE.finditer(text):
        clause = m.group(0)
        if not clause.strip():
            continue
        hit = None
        for rx, typ in _RULES:
            mm = rx.search(clause)
            if mm:
                hit = (typ, mm)
                break
        if hit is None:
            if re.search(r"[a-z]{3,}", clause, re.I):
                residue.append({"start": m.start(), "end": m.end(), "text": clause.strip()})
            continue
        typ, mm = hit
        qty, unit, approx = parse_qty(mm.group(1), typ)
        dref = "yesterday" if re.search(r"\byesterday\b", clause, re.I) else "today"
        d, basis = resolve_date(dref, typ, now)
        attrs = {"approx": True} if approx or re.search(r"\babout\b", clause, re.I) else {}
        cands.append({"type": typ, "date": d.isoformat(), "qty": int(qty) if float(qty).is_integer() else qty,
                      "unit": unit, "attrs": attrs, "date_basis": basis, "revises": False, "add": False,
                      "source": "rules", "span": [m.start(), m.end()]})  # fmt: skip
    return {"candidates": cands, "residue": residue, "clarify": None}


# ---------------------------------------------------------------- totals and scorecard
def _m(e):
    return e["qty"] if e["unit"] == "min" and e["qty"] is not None else 0


def totals(es: list[dict], d: str) -> dict:
    es = [e for e in es if e["date"] == d]

    def of(t):
        return [e for e in es if e["type"] == t]

    caf = of("drink.caffeine")
    cum = [e["qty"] for e in caf if e.get("attrs", {}).get("cumulative")]
    add = sum(e["qty"] or 0 for e in caf if not e.get("attrs", {}).get("cumulative"))
    deep = sum(_m(e) for e in of("work.deep"))
    meet = sum(_m(e) for e in of("work.meeting"))
    other = sum(_m(e) for e in of("work.other"))
    tot = of("work.total")
    junk = len(of("food.junk")) + len(of("food.sugar"))
    skipped = len(of("food.skipped_meal"))
    good = len([e for e in of("food.meal") if e.get("attrs", {}).get("quality") == "good"])
    poor = len([e for e in of("food.meal") if e.get("attrs", {}).get("quality") == "poor"])
    sleep = [e for e in of("sleep.duration") if not e.get("attrs", {}).get("nap")]
    bed = of("sleep.bedtime")
    return {
        "deep_work_min": deep, "meeting_min": meet,
        "worked_min": max(_m(e) for e in tot) if tot else deep + meet + other,
        "run_km": round(sum(e["qty"] or 0 for e in of("exercise.run") if e["unit"] == "km"), 2),
        "ran": bool(of("exercise.run")), "gym_sessions": len(of("exercise.gym")),
        "exercise_sessions": len([e for e in es if e["type"].startswith("exercise.") and e["type"] != "exercise.none"]),
        "alcohol_drinks": sum(e["qty"] or 0 for e in of("drink.alcohol")),
        "caffeine_cups": (max(cum) if cum else 0) + add,
        "sleep_min_night_of": sleep[-1]["qty"] if sleep else None,
        "bedtime_night_of": bed[-1]["attrs"].get("at") if bed else None,
        "screen_time_min": sum(_m(e) for e in of("habit.screen_time")),
        "partner_time_min": sum(_m(e) for e in of("rel.partner_time")),
        "junk_count": junk, "skipped_meals": skipped, "good_meals": good,
        "good_food_day": good > 0 and junk == 0 and skipped == 0 and poor == 0,
        "meditation_sessions": len(of("habit.meditation")), "entries_live": len(es),
    }  # fmt: skip


def dates_between(a: str, b: str) -> list[str]:
    x, y = date.fromisoformat(a), date.fromisoformat(b)
    return [(x + timedelta(days=i)).isoformat() for i in range((y - x).days + 1)]


def scorecard(es: list[dict], dates: list[str]) -> list[dict]:
    t = {d: totals(es, d) for d in dates}
    run_days = [d for d in dates if t[d]["ran"]]
    gym_days = [d for d in dates if t[d]["gym_sessions"]]
    wk = [d for d in dates if date.fromisoformat(d).weekday() < 5]
    deep_met = [d for d in wk if t[d]["deep_work_min"] >= 240]
    alc_wk = [d for d in wk if t[d]["alcohol_drinks"]]
    nights = {d: t[d]["sleep_min_night_of"] for d in dates if t[d]["sleep_min_night_of"] is not None}
    beds = {d: t[d]["bedtime_night_of"] for d in dates if t[d]["bedtime_night_of"]}

    def late(at):
        h, m = map(int, at.split(":"))
        return h * 60 + m > 23 * 60 + 30 or h < 5

    over = [d for d in dates if t[d]["screen_time_min"] >= 30]
    return [
        {"rule": "R1", "met": len(run_days) >= 3, "value": len(run_days), "target": 3, "unit": "days"},
        {"rule": "R2", "met": len(gym_days) >= 2, "value": len(gym_days), "target": 2, "unit": "days"},
        {"rule": "R3", "met": not alc_wk, "value": len(alc_wk), "target": 0, "unit": "weekdays with alcohol", "days": alc_wk},
        {"rule": "R4", "met": len(deep_met) == len(wk), "value": len(deep_met), "target": len(wk), "unit": "weekdays at 4 h or more", "days": deep_met},
        {"rule": "R5", "met": None if not nights else all(v >= 420 for v in nights.values()), "value": len([v for v in nights.values() if v >= 420]), "target": len(nights), "unit": "logged nights at 7 h or more", "not_logged": len(dates) - len(nights)},
        {"rule": "R6", "met": None if not beds else not any(late(v) for v in beds.values()), "value": len([v for v in beds.values() if not late(v)]), "target": len(beds), "unit": "logged bedtimes by 23:30", "not_logged": len(dates) - len(beds)},
        {"rule": "R7", "met": not over, "value": len(over), "target": 0, "unit": "days at 30 min or more", "days": over},
    ]  # fmt: skip
