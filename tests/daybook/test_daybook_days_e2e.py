# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs, disable-error-code="type-arg,no-any-return,attr-defined,arg-type"
"""Acceptance: the 21 simulated days of daybook/the evaluation set, replayed in order through the real turn loop
against the REAL daybook (its rules, store, routing and queries) with a FAKE model for the residue (an oracle that
answers the structuring request as a perfect model would). A simulated owner approves a read-back only when it equals
the expectation (typed "yes", then the health click) and says "no" otherwise. Then every day total, every week total
and the nine answers are compared; false writes must be 0.

The same runner (`run_days`) can drive a live model too."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import date, datetime
from typing import Any

import pytest
from tests.daybook import fake_core as core
from tests.daybook.helpers import (
    DAYBOOK_EVALS,
    StructModel,
    click,
    make_rt,
    needs_daybook,
    proposals,
    reply,
    say,
)
from tests.daybook.oracle import expected_live, load_days, oracle, week_dates

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]
ROUTING = ("category", "target", "projection", "approval")
# daybook before d6aaa5a read "brunch with my partner ..." as partner time only (no meal, no residue), so the simulated
# owner said no to that read-back and the day lost its partner time. d6aaa5a reads the meal: nothing is missed.
MEAL_WITH_PERSON = (DAYBOOK_EVALS.parent / "tests" / "test_meal_with_person.py").is_file()
KNOWN_CORE_MISSES = [] if MEAL_WITH_PERSON else ["2026-12-19 14:30"]


def _key(t):
    typ, d, q, u = t
    return (typ, d, -1.0 if q is None else round(float(q), 2), u or "")


def _shown(rt) -> list[dict]:
    return list(getattr(rt.assistant, "_daybook_shown", []) or [])


def _routing(shown: list[dict], u: dict) -> tuple[int, int, list[dict]]:
    exp = {}
    for e in list(u["expect"].get("entries") or []) + [
        o["entry"] for o in u["expect"].get("ops") or [] if o.get("entry")
    ]:
        exp[_key((e["type"], e["date"], e["qty"], e["unit"]))] = e
    n = ok = 0
    miss = []
    for e in shown:
        want = exp.get(_key((e["type"], e["date"], e["qty"], e["unit"])))
        if want is None:
            continue
        n += 1
        good = all(e[k] == want[k] for k in ROUTING if k in want)
        ok += int(good)
        if not good:
            miss.append({k: (e[k], want.get(k)) for k in ("type", *ROUTING)})
    return n, ok, miss


def live_entries(srv) -> list[dict]:
    rows = srv.rows("SELECT type, date, qty, unit, at, attrs FROM entries WHERE status='live' ORDER BY rowid")
    out = []
    for r in rows:
        attrs = json.loads(r["attrs"] or "{}")
        if r["at"] and "at" not in attrs:
            attrs["at"] = r["at"]
        out.append({"type": r["type"], "date": r["date"], "qty": r["qty"], "unit": r["unit"], "attrs": attrs})
    return out


def _hm(m):
    return f"{m // 60} h {m % 60:02d} min" if m % 60 else f"{m // 60} h"


async def _answer_fields(ll, question: str, now: datetime) -> dict[str, Any]:
    """What daybook answered, in the corpus' answer vocabulary (numbers and dates only)."""
    ex = await ll.extract(question, now.isoformat(), "Asia/Kolkata", "typed")
    if ex.get("behaviour") != "query":
        return {"_unmapped": ex.get("behaviour")}
    q = ex["query"]
    res = (await ll.query(q))["result"]
    parts = list(zip(q["parts"], res["parts"], strict=False)) if q.get("metric") == "multi" else [(q, res)]
    got: dict[str, Any] = {}
    for s, r in parts:
        m, t = s.get("metric"), s.get("type")
        if m in ("days", "count_days") and t == "exercise.run":
            got.update({"dates": r.get("dates"), "total_km": r.get("total_km"), "count": r.get("count")})
        elif m in ("days", "days_where") and t == "food.meal":
            got["dates"] = r.get("dates")
        elif m in ("days", "days_where") and t == "work.deep":
            got["deep_4h_weekdays"] = r.get("dates")
        elif m == "sum" and t == "work.deep":
            got.update({"minutes": r.get("minutes"), "spoken": _hm(int(r.get("minutes") or 0))})
        elif m == "sum" and t == "work.*":
            got.update({"worked_min": r.get("minutes"), "spoken": _hm(int(r.get("minutes") or 0))})
        elif m == "last" and (s.get("where") or {}).get("days") == "mon-fri":
            got["last_weekday_alcohol"] = r.get("date")
        elif m == "last":
            got.update({"date": r.get("date"), "drinks": r.get("drinks")})
        elif m == "scorecard":
            got["scorecard"] = [
                {k: x.get(k) for k in ("rule", "met", "value")} for x in r.get("scorecard") or []
            ]
        elif m == "compare_sum":
            v = r.get("values") or [0, 0]
            got.update({"this_week_km": v[0], "last_week_km": v[1], "more": r.get("more")})
    return got


def _compare(want: dict, got: dict) -> dict:
    """Field differences, judged on the fields the corpus states (scorecards: rule, met, value)."""
    diff: dict[str, Any] = {}
    for k, v in want.items():
        g = got.get(k)
        if k == "scorecard":
            # a don't-rule on a week with no entry is "not logged" (met None)
            w = [{kk: x.get(kk) for kk in ("rule", "met", "value")} for x in v]
            for x in w:
                if x["rule"] == "R7" and x["value"] == 0:
                    x["met"] = None
            have = [x for x in (g or []) if x["rule"] in {y["rule"] for y in w}]
            if have != w:
                diff[k] = {"want": w, "got": have}
        elif k == "count" and g is None:
            continue
        elif g != v:
            diff[k] = {"want": v, "got": g}
    return diff


def setup_owner(srv) -> None:
    """The simulated user's rules and settings, as the user would set them on screen."""
    doc = json.loads((DAYBOOK_EVALS / "rules.json").read_text())
    import httpx

    tok = srv.token_file.read_text().strip()
    for i, r in enumerate(doc["rules"]):
        spec = {k: v for k, v in r.items() if k not in ("id", "text")}
        httpx.post(f"http://127.0.0.1:{srv.port}/api/v1/rules", json={"rule": spec, "text": r["text"], "id": r["id"]},
                   headers={"Authorization": f"Bearer {tok}", "Idempotency-Key": f"rule-setup-{i:04d}"}, timeout=5
                   ).raise_for_status()  # fmt: skip
    c = sqlite3.connect(srv.data / "daybook.db")
    c.execute(
        "INSERT OR REPLACE INTO settings(key, value_json, updated_utc) VALUES('partner_initial', ?, 0)",
        (json.dumps(doc["settings"]["partner_initial"]),),
    )
    c.commit()
    c.close()


async def run_days(rt, srv, days, *, max_utts: int | None = None) -> dict[str, Any]:
    """Replay the corpus; returns the scorecard of the run (counts, ids and structured fields; no utterance text)."""
    res: dict[str, Any] = {
        "utterances": 0, "previews_exact": 0, "preview_mismatch": [], "mismatch_detail": [], "false_writes": 0,
        "no_preview": [], "entries_expected": 0, "entries_matched": 0, "routing_n": 0, "routing_ok": 0,
        "routing_miss": [], "day_totals_exact": 0, "day_totals_diff": {}, "weeks_exact": 0, "queries_exact": 0,
        "query_diff": [], "latency_s": [], "field": {"type": 0, "date": 0, "qty": 0, "unit": 0, "n": 0},
    }  # fmt: skip
    n = 0
    ll = rt.assistant.env.daybook
    for d in days:
        for u in d["utterances"]:
            if max_utts is not None and n >= max_utts:
                return res
            n += 1
            now = datetime.fromisoformat(u["now"])
            rt.assistant.clock = lambda now=now: now
            res["utterances"] += 1
            before = {(e["type"], e["date"], e["qty"], e["unit"]) for e in live_entries(srv)}
            t0 = time.monotonic()
            await say(rt, u["utterance"], cid=f"d{d['day']}")
            res["latency_s"].append(round(time.monotonic() - t0, 3))
            shown = _shown(rt)
            want = sorted(map(_key, expected_live(u)))
            got = sorted(_key((e["type"], e["date"], e["qty"], e["unit"])) for e in shown)
            res["entries_expected"] += len(want)
            pool = list(got)
            for w in want:
                if w in pool:
                    pool.remove(w)
                    res["entries_matched"] += 1
            gp = list(got)
            for w in want:
                res["field"]["n"] += 1
                cand = next((g for g in gp if g[0] == w[0] and g[1] == w[1]), None) or next(
                    (g for g in gp if g[0] == w[0]), None
                )
                if cand is None:
                    continue
                gp.remove(cand)
                for i, f in enumerate(("type", "date", "qty", "unit")):
                    res["field"][f] += int(cand[i] == w[i])
            rn, rok, miss = _routing(shown, u)
            res["routing_n"] += rn
            res["routing_ok"] += rok
            res["routing_miss"] += miss
            at = f"{d['date']} {u['at']}"
            if not shown:
                res["no_preview"].append(at)
                if want:
                    res["mismatch_detail"].append({"at": at, "want": want, "got": []})
                continue
            if got == want:
                res["previews_exact"] += 1
                if any(p["tool"] == "daybook.log" for p in proposals(rt)):
                    await say(rt, "yes", cid=f"d{d['day']}")
                if any(p["tool"] == "daybook.log_health" for p in proposals(rt)):
                    await click(rt)
            else:
                res["preview_mismatch"].append(at)
                res["mismatch_detail"].append({"at": at, "want": want, "got": got})
                await say(rt, "no", cid=f"d{d['day']}")
                from uuid import UUID

                for p in proposals(rt):  # nothing of a wrong preview may stay pending
                    await rt.assistant.env.approvals.reject(UUID(p["id"]))
            after = {(e["type"], e["date"], e["qty"], e["unit"]) for e in live_entries(srv)}
            new = sorted(_key(x) for x in after - before)
            if got != want and new:
                res["false_writes"] += 1
        live = live_entries(srv)
        got_t = dict(core.totals(live, d["date"]))
        y = date.fromisoformat(d["date"]).toordinal() - 1
        got_t["slept_last_night_min"] = core.totals(live, date.fromordinal(y).isoformat())[
            "sleep_min_night_of"
        ]
        diff = {k: (got_t.get(k), v) for k, v in d["day_totals"].items() if got_t.get(k) != v}
        if diff:
            res["day_totals_diff"][d["date"]] = diff
            res.setdefault("day_live", {})[d["date"]] = sorted(
                (e["type"], e["qty"], e["unit"]) for e in live if e["date"] == d["date"]
            )  # fmt: skip
        else:
            res["day_totals_exact"] += 1
        wf = d.get("week_final")
        if wf:
            per = {dd: core.totals(live, dd) for dd in week_dates(date.fromisoformat(d["date"]))}
            res["weeks_exact"] += int(per == wf["per_day"])
            for q in wf["queries"]:
                qnow = datetime.fromisoformat(q["now"])
                rt.assistant.clock = lambda qnow=qnow: qnow
                spoken = reply(await say(rt, q["q"], cid=f"q{d['day']}"))
                diff2 = _compare(q["answer"], await _answer_fields(ll, q["q"], qnow))
                ok = not diff2 and bool(spoken)
                res["queries_exact"] += int(ok)
                if not ok:
                    res["query_diff"].append({"q": q["q"], "diff": diff2, "answered": bool(spoken)})
    return res


@pytest.mark.skipif(
    not (DAYBOOK_EVALS / "days.jsonl").is_file(), reason="daybook checkout with evals/ not found"
)
async def test_21_days_with_a_fake_model(tmp_path, srv):
    days = load_days(DAYBOOK_EVALS)
    rt, model, srv, _ = make_rt(tmp_path, srv, model=StructModel(oracle(days)))
    setup_owner(srv)
    res = await run_days(rt, srv, days)
    summary = {k: v for k, v in res.items() if k not in ("latency_s",)}
    print(json.dumps(summary, default=str))  # synthetic corpus: ids and structured fields only
    assert res["utterances"] == 63
    assert res["false_writes"] == 0
    assert res["routing_ok"] == res["routing_n"], res["routing_miss"]
    # Everything must be exact, except the one read-back an older daybook checkout gets wrong (KNOWN_CORE_MISSES).
    assert res["preview_mismatch"] == KNOWN_CORE_MISSES and res["no_preview"] == [], res["mismatch_detail"]
    assert set(res["day_totals_diff"]) == {a.split()[0] for a in KNOWN_CORE_MISSES}, res["day_totals_diff"]
    assert res["day_totals_exact"] == 21 - len(KNOWN_CORE_MISSES)
    assert res["weeks_exact"] == 3 - len(KNOWN_CORE_MISSES)
    assert res["queries_exact"] == 9, res["query_diff"]
