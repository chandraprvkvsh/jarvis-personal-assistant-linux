# mypy: ignore-errors
# (a test fake ported from daybook/, typed loosely on purpose)
"""The FAKE model for the days acceptance test: from the corpus' expected entries it writes the structuring answer a
perfect model would give (enums and verbatim spans only, found by searching the utterance), so the test measures the
plumbing: router, validator, daybook normaliser, batches, approvals, commits, projections, queries.

Also the corpus loader and the scoring helpers shared with the live runner."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from tests.daybook import fake_core as core

DATE_REFS = ("today", "yesterday", "last_night", "day_before", *core.WEEKDAYS)
LEVEL_OF = {1: "very_low", 2: "low", 3: "neutral", 4: "good", 5: "very_good"}
_W = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?")


def load_days(evals: Path) -> list[dict]:
    return [json.loads(line) for line in (evals / "days.jsonl").read_text().splitlines() if line.strip()]


def _windows(utt: str, maxn: int = 7):
    toks = list(_W.finditer(utt))
    for n in range(1, maxn + 1):
        for i in range(len(toks) - n + 1):
            s, e = toks[i].start(), toks[i + n - 1].end()
            yield s, utt[s:e]


def find_qty(utt: str, typ: str, qty, unit):
    """The shortest verbatim span that the normaliser reads as (qty, unit), preferring one that starts with a real
    number word over STT fillers ("another", "a")."""
    from personal_assistant.agent.daybook.structure import _NUMBERISH

    weak = ("another", "a", "an", "single", "to", "too", "for", "ate")
    fallback = None
    for s, w in _windows(utt):
        q, u, _a = core.parse_qty(w, typ)
        if q is None or not _NUMBERISH.search(w):
            continue
        if typ == "exercise.run" and u == "min":
            continue
        if u == unit and abs(float(q) - float(qty)) < 0.01:
            if w.lower().split()[0] not in weak:
                return s, w
            fallback = fallback or (s, w)
    return fallback


def find_at(utt: str, typ: str, at: str, now: datetime):
    for s, w in _windows(utt, 4):
        cand = {"type": typ, "date_ref": "today", "at_text": w}
        e, _why = core.normalise(cand, utt, now)
        if e and e["attrs"].get("at") == at:
            return s, w
    return None


def date_ref(typ: str, d: str, now: datetime) -> str | None:
    for ref in DATE_REFS:
        got, _b = core.resolve_date(ref, typ, now)
        if got is not None and got.isoformat() == d:
            return ref
    return None


def candidate(utt: str, e: dict, now: datetime, revises: bool = False) -> dict | None:
    a = e.get("attrs") or {}
    if a.get("derived"):
        return None  # daybook derives the night from bed + wake
    ref = date_ref(e["type"], e["date"], now)
    if ref is None:
        return None
    c: dict = {"type": e["type"], "date_ref": ref, "confidence": 0.9}
    if e["qty"] is not None and e["type"] not in ("mood", "energy"):
        hit = find_qty(utt, e["type"], e["qty"], e["unit"])
        if hit is None:
            return {"_miss": "qty", **c}
        c["qty_start"], c["qty_text"] = hit
    if e["type"] in ("mood", "energy") and e["qty"] is not None:
        c["level"] = LEVEL_OF[int(e["qty"])]
    if a.get("at"):
        hit = find_at(utt, e["type"], a["at"], now) if "now" not in utt.lower() or a["at"] != now.strftime("%H:%M") else (
            utt.lower().find("now"), utt[utt.lower().find("now"):utt.lower().find("now") + 3])  # fmt: skip
        if hit:
            c["at_start"], c["at_text"] = hit
    item = a.get("item")
    if item and item.lower() in utt.lower():
        i = utt.lower().find(item.lower())
        c["item_start"], c["item_text"] = i, utt[i : i + len(item)]
    who = a.get("contact")
    if who and who.lower() in utt.lower():
        i = utt.lower().find(who.lower())
        c["contact_start"], c["contact_text"] = i, utt[i : i + len(who)]
    for k in ("slot", "part", "quality", "kind"):
        if a.get(k):
            c[k] = a[k]
    if a.get("approx"):
        c["approx"] = True
    if a.get("cumulative"):
        c["cumulative"] = True
    if revises:
        c["revises"] = True
    return c


def answer_for(u: dict) -> dict:
    """The perfect structuring answer for one corpus utterance."""
    now = datetime.fromisoformat(u["now"])
    utt = u["utterance"]
    exp = u["expect"]
    ents = []
    for e in exp.get("entries") or []:
        c = candidate(utt, e, now)
        if c is not None and "_miss" not in c:
            ents.append(c)
    for op in exp.get("ops") or []:
        if op.get("op") == "supersede" and op.get("entry"):
            c = candidate(utt, op["entry"], now, revises=True)
            if c is not None and "_miss" not in c:
                ents.append(c)
    return {"entries": ents, "not_a_log": not ents, "needs_clarification": None}


def oracle(days: list[dict]):
    by_text = {u["utterance"]: u for d in days for u in d["utterances"]}

    def answer(utt: str):
        u = by_text.get(utt)
        if u is None:
            return {"entries": [], "not_a_log": True, "needs_clarification": None}
        return answer_for(u)

    return answer


def expected_live(u: dict) -> list[tuple]:
    """(type, date, qty, unit) of every entry the utterance should leave live (new entries and superseding ones)."""
    exp = u["expect"]
    out = [(e["type"], e["date"], e["qty"], e["unit"]) for e in exp.get("entries") or []]
    out += [(o["entry"]["type"], o["entry"]["date"], o["entry"]["qty"], o["entry"]["unit"])
            for o in exp.get("ops") or [] if o.get("entry")]  # fmt: skip
    return out


def week_dates(d: date) -> list[str]:
    mon = d - timedelta(days=d.weekday())
    return [(mon + timedelta(days=i)).isoformat() for i in range(7)]
