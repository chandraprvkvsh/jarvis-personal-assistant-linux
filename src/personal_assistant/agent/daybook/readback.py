"""Read-backs, receipts and query answers for the life logger: templates only, rendered by code from validated fields
(never from model text). Wording follows daybook/ sections 6 and 9 (neutral, no judgement)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from typing import Any

__all__ = ["answer", "day_list", "entry_words", "hm", "preview", "receipt"]

VOICE_MAX_WORDS = 30
_KIND = {
    "call": "call",
    "outreach": "outreach message",
    "demo": "demo",
    "ship": "thing shipped",
    "lead": "lead",
}
_LEVEL = {1: "very low", 2: "low", 3: "okay", 4: "good", 5: "very good"}


def hm(minutes: float | int | None) -> str:
    if minutes is None:
        return ""
    m = int(round(minutes))
    if m < 60:
        return f"{m} min"
    h, r = divmod(m, 60)
    return f"{h} h {r} min" if r else f"{h} h"


def _n(q: Any) -> str:
    if q is None:
        return ""
    return str(int(q)) if float(q).is_integer() else str(q)


def _plain_word(v: Any) -> bool:
    """An activity name safe to read back: daybook's own lower-case word ("pilates", "hiit"), nothing else."""
    return (
        isinstance(v, str)
        and 2 <= len(v) <= 20
        and v.isascii()
        and v.replace(" ", "").isalpha()
        and v.islower()
    )


def entry_words(e: dict[str, Any], *, detail: bool = True) -> str:
    t, q, u, a = e["type"], e.get("qty"), e.get("unit"), e.get("attrs") or {}
    about = "about " if a.get("approx") else ""
    dur = about + hm(q) if u == "min" else ""
    item = f" ({a['item']})" if detail and a.get("item") else ""
    head = t.split(".")[0]
    if t == "work.deep":
        # timed study is kept as deep work with its topic: the read-back says what the user said
        s = f"{dur} of study (as deep work)" if a.get("topic") == "study" else f"{dur} of deep work"
    elif t == "work.meeting":
        s = f"{dur} of meetings" if u == "min" else f"{_n(q)} meetings" if q else "meetings"
    elif t == "work.other":
        s = f"{dur} of other work" if dur else "other work"
    elif t == "work.total":
        s = f"{dur} of work in all" if q else "no work"
    elif t == "exercise.none":
        s = "no exercise"
    elif head == "exercise":
        name = t.split(".")[1]
        if t == "exercise.sport" and _plain_word(a.get("activity")):
            name = str(a["activity"])  # "pilates 35 min", not "sport 35 min"
        s = f"{name} {about}{_n(q)} {u}" if u in ("km", "steps") and q else f"{name} {dur}".strip()
    elif t == "food.skipped_meal":
        s = f"skipped {a.get('slot') or 'a meal'}"
    elif t == "food.meal":
        s = f"{a.get('slot') or 'a meal'}{item}"
    elif t in ("food.junk", "food.sugar"):
        s = f"{'junk food' if t == 'food.junk' else 'sugar'}{item}"
    elif t == "drink.alcohol":
        s = f"{about}{_n(q)} drink{'s' if q != 1 else ''}" if q else "a drink"
    elif t == "drink.caffeine":
        if a.get("item") in ("chai", "tea"):  # tea was read back as "2 coffees"
            s = f"{about}{_n(q)} cup{'s' if q != 1 else ''} of {a['item']}" if q else str(a["item"])
        else:
            s = f"{about}{_n(q)} coffee{'s' if q != 1 else ''}" if q else "coffee"
        if a.get("cumulative"):
            s += " so far today"
    elif t == "drink.water":
        s = f"{_n(q)} {u or ''} of water".strip()
    elif t == "sleep.duration":
        s = f"slept {dur}" if q else "sleep"
    elif t == "sleep.bedtime":
        s = f"in bed at {a['at']}" if a.get("at") else "bedtime"
    elif t == "sleep.wake":
        s = f"up at {a['at']}" if a.get("at") else "wake time"
    elif t in ("mood", "energy"):
        s = f"{t} {_LEVEL.get(int(q), '') if q else ''}".strip()
    elif t == "health.symptom":
        s = "a symptom" + (
            f" ({a.get('symptom') or a.get('item')})"
            if detail and (a.get("symptom") or a.get("item"))
            else ""
        )
    elif t == "health.weight":
        s = f"weight {_n(q)} {u or 'kg'}" if detail and q else "weight"
    elif head == "rel":
        who = {
            "partner_time": "with your partner",
            "family_time": "with family",
            "friends_time": "with friends",
        }.get(t.split(".")[1], "together")
        s = f"{dur} {who}".strip() if dur else f"time {who}"
    elif t == "habit.screen_time":
        s = f"{dur} of screen time"
    elif t == "habit.custom":
        s = f"kept: {a.get('item') or a.get('name') or 'a habit'}"
    elif t == "habit.meditation" and a.get("activity") == "breathing":
        s = f"breathing practice {dur}".strip()
    elif head == "habit":
        s = f"{'journaling' if t == 'habit.journal' else t.split('.')[1]} {dur}".strip()
    elif t == "startup.action":
        k = _KIND.get(str(a.get("kind")), "startup action")
        s = f"{_n(q)} {k}s" if q and q != 1 else f"1 {k}" if q else k
        if detail and a.get("contact") and (not q or q == 1):
            s += f" with {a['contact']}"
    elif t == "spend":
        s = f"spent {_n(q)} {'rupees' if u == 'inr' else u or ''}".strip() + item
    elif t == "note":
        s = "a note" + (f" ({a['item']})" if detail and a.get("item") else "")
    else:
        s = t.replace(".", " ")
    sup = e.get("supersedes")
    if sup:
        s += f" (total, replaces {hm(sup['qty']) if sup.get('unit') == 'min' else _n(sup.get('qty'))})"
    return s


def _day_words(d: str, today: date) -> str:
    x = date.fromisoformat(d)
    rel = {0: "today", 1: "yesterday"}.get((today - x).days)
    wd = x.strftime("%A")
    return f"{rel}, {wd}" if rel else f"{wd} {x.day} {x.strftime('%b')}"


def _in_minutes(e: dict[str, Any]) -> str:
    """ " in 40 minutes" for a run kept by distance: a corrected length is shown before it is approved."""
    mins = (e.get("attrs") or {}).get("minutes")
    timed = (
        str(e["type"]).startswith("exercise.") and e.get("unit") != "min" and isinstance(mins, int | float)
    )
    return f" in {mins:g} minutes" if timed else ""


def preview(
    entries: list[dict[str, Any]],
    today: date,
    *,
    voice: bool,
    skipped: int = 0,
    dupes: int = 0,
    notes: Sequence[str] = (),
) -> str:
    """One read-back for the whole batch: the general part (one yes) and the health part (one tap)."""
    gen = [e for e in entries if e["approval"] == "A"]
    health = [e for e in entries if e["approval"] != "A"]
    copies_wait = [e for e in gen if e.get("target") == "vitalis" and e.get("projection") == "write"]
    dates = {e["date"] for e in entries}
    one_day = len(dates) == 1
    detail = not voice

    def words(e: dict[str, Any]) -> str:
        w = entry_words(e, detail=detail)
        if isinstance(e.get("was"), dict):  # a correction: the new value, and what it replaces
            w += _in_minutes(e) + f" (was {entry_words(e['was'], detail=False)}{_in_minutes(e['was'])})"
        return w

    def part(es: list[dict[str, Any]]) -> str:
        if one_day:
            return ", ".join(words(e) for e in es)
        return ", ".join(f"{words(e)} ({_day_words(e['date'], today)})" for e in es)

    lead = f"I'll log for {_day_words(next(iter(dates)), today)}: " if one_day else "I'll log: "
    bits = []
    if gen:
        bits.append(lead + part(gen) + ".")
    if health:
        pre = "Health, needs one tap" if gen else lead.rstrip(": ") + ", health, needs one tap"
        bits.append(f"{pre}: {part(health)}.")
    elif copies_wait:
        bits.append("The Vitalis copy waits for one tap on the screen.")
        if any(isinstance(e.get("was"), dict) for e in copies_wait):
            # "it was 6 km not 5 km": no card changes a row Vitalis already has, so say it
            bits[-1] = "If Vitalis already has the old one, change it there."
    if dupes:
        bits.append(f"{dupes} already logged, not added again.")
    if skipped:
        bits.append(f"Skipped {skipped} day{'s' if skipped != 1 else ''} already logged.")
    bits.extend(notes)
    bits.append("Say yes." if gen else "Approve it on the screen.")
    text = " ".join(bits)
    if voice and len(text.split()) > VOICE_MAX_WORDS:
        n = len(gen) + len(health)
        text = (
            f"I'll log {n} things" + (f" for {_day_words(next(iter(dates)), today)}" if one_day else "") + "."
        )
        if health:
            text += f" {len(health)} need one tap on the screen."
        text += " The list is on your screen." + (" Say yes." if gen else "")
    return text


def receipt(logged: int, copied: int, waiting: int, failed: int = 0) -> str:
    s = f"Logged {logged}."
    if copied:
        s += f" Copied {copied}."
    if waiting:
        s += f" {waiting} waiting for the other app."
    if failed:
        s += f" {failed} could not be copied; see the Log page."
    return s


PRIVATE_TYPES = ("food.", "drink.", "sleep.", "mood", "energy", "health.", "rel.", "habit.smoking")


def private_type(t: str | None) -> bool:
    return bool(t) and str(t).startswith(PRIVATE_TYPES)


_UNSAFE = re.compile(r"[\x00-\x1f\x7f<>`*_#\[\]]")
_BANNED = re.compile(r"\b(streak|failed|broke|only|again|should)\b|!", re.I)


NO_WATER_LOGGED = (
    "No water in your Life Log for that period. Water saved as a note is not counted there: "
    'say "search my notes for water".'
)


def answer(q: dict[str, Any], r: dict[str, Any]) -> str:
    """The assistant's template from the result's numbers and dates for the metrics it knows (multi: one per part);
    for another metric, daybook's own neutral sentence when it passes the wording check (daybook builds it from stored
    numbers and dates, never from utterance text)."""
    m = q.get("metric")
    if m == "multi" and isinstance(q.get("parts"), list) and isinstance(r.get("parts"), list):
        return " ".join(answer(pq, pr) for pq, pr in zip(q["parts"], r["parts"], strict=False)
                        if isinstance(pq, dict) and isinstance(pr, dict))  # fmt: skip
    if m not in ("scorecard", "days", "count_days", "sum", "avg", "last", "compare_sum"):
        txt = r.get("text")
        if isinstance(txt, str) and txt.strip():
            clean = " ".join(_UNSAFE.sub(" ", txt).split())[:400]
            if clean and not _BANNED.search(clean):
                return clean
        return "I could not answer that from the log."
    return _template(q, r)


def _template(q: dict[str, Any], r: dict[str, Any]) -> str:
    m, t = q.get("metric"), q.get("type", "")
    noun = {"exercise.run": "ran", "exercise.gym": "went to the gym", "habit.meditation": "meditated",
            "food.meal": "had a good-food day", "work.deep": "did the deep work"}.get(t, "logged it")  # fmt: skip
    if m == "scorecard":
        lines = []
        for s in r.get("scorecard") or []:
            state = "not logged" if s.get("met") is None else ("met" if s.get("met") else "not met")
            line = f"{s.get('rule')}: {s.get('value')} of {s.get('target')} {s.get('unit', '')} ({state})"
            if s.get("days"):
                line += " on " + ", ".join(_short(d) for d in s["days"])
            lines.append(line)
        return "Rules this week: " + "; ".join(lines) + "." if lines else "No rules are set yet."
    if m in ("days", "count_days"):
        ds = r.get("dates") or []
        if not ds:
            return f"No days logged where you {noun}."
        s = f"{len(ds)} day{'s' if len(ds) != 1 else ''}: " + ", ".join(_short(d) for d in ds)
        if r.get("total_km") is not None:
            s += f"; {_n(r['total_km'])} km in all"
        return s + "."
    if m == "sum":
        if "minutes" in r:
            return (
                (f"You slept {hm(r['minutes'])}." if t.startswith("sleep") else f"{hm(r['minutes'])} in all.")
                if r["minutes"]
                else "Nothing logged for that period."
            )
        if "km" in r:
            return f"{_n(r['km'])} km in all."
        total = r.get("value", r.get("total", 0))
        if not isinstance(total, int | float) or isinstance(total, bool) or not total:
            if t == "drink.water":  # FIT-14; wording needs maintainer review
                return NO_WATER_LOGGED
            return "Nothing logged for that period."
        return f"{_n(total)} {_UNIT_WORDS.get(str(r.get('unit') or q.get('unit')), '')}".strip() + " in all."
    if m == "avg":
        n = r.get("logged") or r.get("nights")
        avg = r.get("avg", r.get("minutes"))
        if not n or not isinstance(avg, int | float):
            return "Nothing logged for that period."
        shown = hm(int(round(avg))) if q.get("unit", "min") == "min" else _n(avg)
        return f"Average {shown} over {n} logged day{'s' if n != 1 else ''}."
    if m == "last":
        if not r.get("date"):
            return "Nothing logged for that yet."
        s = f"Last on {_short(r['date'])}"
        if r.get("drinks"):
            s += f": {_n(r['drinks'])} drink{'s' if r['drinks'] != 1 else ''}"
        elif isinstance(r.get("qty"), int | float) and not isinstance(r.get("qty"), bool) and r.get("qty"):
            unit = str(r.get("unit") or "")
            amount = hm(r["qty"]) if unit == "min" else f"{_n(r['qty'])} {_UNIT_WORDS.get(unit, '')}".strip()
            s += f": {amount}"
        return s + "."
    if m == "compare_sum":
        v = r.get("values") or [0, 0]
        more = {"first": "This week", "second": "Last week", "this week": "This week",
                "last week": "Last week"}.get(r.get("more", ""), "Neither week")  # fmt: skip
        return f"This week {_n(v[0])} km, last week {_n(v[1])} km. {more} had more."
    return "I could not answer that from the log."


_UNIT_WORDS = {"km": "km", "cups": "cups", "drinks": "drinks", "inr": "rupees", "steps": "steps", "count": "",
               "glasses": "glasses", "l": "l", "kg": "kg"}  # fmt: skip


def exercise_minutes(entries: list[dict[str, Any]], when: str) -> str:
    """The answer to "how many minutes of exercise this week?": minutes from the entries that say them (a run logged as
    5 km in 32 minutes counts its 32), and how many do not. Stored (live) entries only."""
    mine = [
        e
        for e in entries
        if e.get("status", "live") == "live"
        and str(e["type"]).startswith("exercise.")
        and e["type"] != "exercise.none"
    ]
    if not mine:
        return f"No exercise is logged for {when}."
    total, silent = 0.0, 0
    for e in mine:
        v = e.get("qty") if e.get("unit") == "min" else (e.get("attrs") or {}).get("minutes")
        if isinstance(v, int | float) and not isinstance(v, bool) and v > 0:
            total += v
        else:
            silent += 1
    n = len(mine)
    said = f"{'1 entry' if n == 1 else f'{n} entries'}"
    if not total:
        return f"Your saved log has {said} of exercise for {when}, with no minutes given."
    tail = f"; {silent} of them {'has' if silent == 1 else 'have'} no minutes" if silent else ""
    return f"You logged {total:g} minutes of exercise {when} ({said}{tail})."


def day_list(entries: list[dict[str, Any]], day: str, today: date, kind: str, slot: str | None) -> str:
    """The answer to "what did I eat on Monday" / "what did I log today": that day's stored entries, in words."""
    prefix = {"food": ("food.",), "drink": ("drink.",)}.get(kind)
    mine = [  # stored (live) entries only; a pending read-back's draft is never listed as logged
        e
        for e in entries
        if e.get("status", "live") == "live"
        and e.get("date") == day
        and (prefix is None or str(e["type"]).startswith(prefix))
    ]
    if slot:
        mine = [e for e in mine if (e.get("attrs") or {}).get("slot") == slot]
    when = _day_words(day, today)
    if not mine:
        what = {"food": "No food", "drink": "No drinks"}.get(kind, "Nothing")
        return f"{what} logged for {when}" + (f" ({slot})" if slot else "") + "."
    # was "Logged for ...", which read like the question had just approved a write
    return f"Your saved log for {when}: " + ", ".join(entry_words(e) for e in mine[:30]) + "."


SPAN_DAYS = 10  # a longer log names its newest days and counts the rest


def span_list(
    entries: list[dict[str, Any]], first: str, last: str, today: date, kind: str, slot: str | None
) -> str:
    """The stored entries of several days ("what did I log this month"), newest day first."""
    prefix = {"food": "food.", "drink": "drink."}.get(kind, "")
    days: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        if (
            e.get("status", "live") == "live"
            and first <= str(e.get("date")) <= last
            and str(e["type"]).startswith(prefix)
            and (not slot or (e.get("attrs") or {}).get("slot") == slot)
        ):
            days.setdefault(str(e["date"]), []).append(e)
    span = f"from {_day_words(first, today)} to {_day_words(last, today)}"
    if not days:
        what = {"food": "No food", "drink": "No drinks"}.get(kind, "Nothing")
        return f"{what} logged {span}."
    newest = sorted(days, reverse=True)
    said = "; ".join(
        f"{_day_words(d, today)}: " + ", ".join(entry_words(e) for e in days[d][:12])
        for d in newest[:SPAN_DAYS]
    )
    more = len(newest) - SPAN_DAYS
    return f"Your saved log {span}. {said[:1].upper()}{said[1:]}" + (
        f"; and {more} earlier days." if more > 0 else "."
    )


def _short(d: str) -> str:
    x = date.fromisoformat(d)
    return f"{x.strftime('%a')} {x.day} {x.strftime('%b')}"
