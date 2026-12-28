"""What Vitalis holds beyond the last week: medicines, lab results, measurements, notes, conditions, appointments, goals.

Read-only: `sqlite_ro.open_ro` (mode=ro, query_only) and the fixed SELECTs below, on the tables and columns of `ALLOWED`
and no others. Every value is given as the user entered it or the lab printed it, with its day; nothing is judged,
converted or compared. `Record.brief` is the form a model may see: "" for a medicine (never named to a model: an answer
that names one is refused, agent/health_gate.py) and for a note that names one or gives a dose, and a lab value or reading without a unit that reads as a dose."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any

from personal_assistant.adapters.sqlite_ro import SourceDb, Unavailable
from personal_assistant.agent.relevance import key_words
from personal_assistant.security.content_category import names_medicine

__all__ = ["ALLOWED", "TOPICS", "Record", "find", "read_all", "topics_in"]

MOST = 2000  # newest rows per table
CHARS = 240


@dataclass(frozen=True)
class Record:
    topic: str
    id: int
    text: str  # as recorded, for the user
    brief: str  # what may go into an advice prompt
    name: str  # what the row is about ("Vitamin D", "blood pressure")
    day: str  # YYYY-MM-DD, or "" when undated


Row = Mapping[str, Any]
_COLS: dict[str, tuple[str, str]] = {  # table -> (columns read, the order: newest first)
    "medications": (
        "id,name_as_stated,dose_as_stated,schedule_as_stated,prescriber_as_stated,purpose_as_stated,status",
        "status,id DESC",
    ),
    "med_events": ("id,medication_id,event,at_local", "at_local DESC,id DESC"),
    "lab_results": (
        "id,analyte_as_printed,value_as_printed,unit_as_printed,range_as_printed,flag_as_printed,collected_date",
        "collected_date DESC,id DESC",
    ),
    "measurements": (
        "id,kind,value_as_stated,unit_as_stated,measured_local,context_as_stated",
        "measured_local DESC,id DESC",
    ),
    "conditions": ("id,name_as_stated,since_text,status", "status,id DESC"),
    "diet_notes": ("id,kind,body", "id DESC"),
    "symptom_log": ("id,symptom_as_stated,severity,onset_local,notes", "id DESC"),
    "sleep_log": ("id,night_of,notes", "night_of DESC"),
    "mood_log": ("id,logged_local,notes", "logged_local DESC"),
    "activity_log": ("id,activity_as_stated,start_local,notes", "id DESC"),
    "goals": ("id,statement,why,status", "status,id DESC"),
    "habits": ("id,action,anchor,status", "status,id DESC"),
    "issues": ("id,title,description_as_stated,status", "id DESC"),
    "appointments": ("id,title,start_local,location_text,notes", "start_local DESC"),
    "clinician_questions": ("id,question,status,answer_note", "id DESC"),
    "care_team": ("id,name,role_as_stated,notes", "id"),
}
_NOT_DELETABLE = frozenset({"med_events", "appointments", "clinician_questions", "care_team"})
ALLOWED: dict[str, frozenset[str]] = {
    t: frozenset(c.split(",")) | (frozenset() if t in _NOT_DELETABLE else {"deleted_utc"})
    for t, (c, _o) in _COLS.items()
}
_KIND = {
    "bp": "blood pressure", "heart_rate": "heart rate", "temperature": "temperature", "glucose": "blood sugar",
    "weight": "weight", "spo2": "oxygen level", "other": "measurement",
}  # fmt: skip
_ALIASES = {  # other names a user uses for a measurement
    "blood pressure": "bp", "heart rate": "pulse", "blood sugar": "glucose sugar", "oxygen level": "spo2 oxygen saturation",
    "temperature": "fever", "weight": "weigh",
}  # fmt: skip
TOPICS: dict[str, re.Pattern[str]] = {
    k: re.compile(rf"\b(?:{v})\b", re.I)
    for k, v in {
        "medicines": r"medicines?|medications?|meds|tablets?|pills?|supplements?|prescriptions?|dawai|dawa",
        "labs": r"labs?|lab (?:results?|tests?|reports?)|blood (?:tests?|work|reports?)|test results?|reports?",
        "measurements": r"measurements?|vitals|readings?|blood pressure|bp|heart rate|pulse|blood sugar|sugar level|glucose|weight|weigh"
        r"|temperature|spo2|oxygen",
        "conditions": r"(?:health |medical )?conditions?|diagnos(?:is|es|ed)",
        "notes": r"(?:health|food|diet|sleep|mood|symptom|vitalis) notes?",
        "symptoms": r"symptoms?",
        "goals": r"health goals?|fitness goals?",
        "habits": r"(?:health )?habits?",
        "appointments": r"(?:doctor|dentist|medical|health|clinic|hospital)(?:'s)? (?:appointments?|visits?)|appointments?",
        "questions": r"questions? (?:for|to ask) (?:my |the )?(?:doctor|dr|physician)",
        "care team": r"care team|my doctors?",
    }.items()
}


def topics_in(text: str) -> frozenset[str]:
    return frozenset(t for t, rx in TOPICS.items() if rx.search(text[:2000]))


def _t(v: Any, n: int = CHARS) -> str:
    return " ".join(str(v or "").split())[:n]


def _join(*parts: str) -> str:
    return ", ".join(p for p in parts if p)


_DOSE_UNIT = re.compile(r"\s{0,3}\b(?:mg|mcg|ug|\u00b5g|\u03bcg|g|iu|units?)(?:/\w+)?\b", re.I)


def _on(day: str) -> str:
    return f" ({day})" if day else ""


def _medicine(r: Row, taken: Mapping[int, str]) -> Record:
    name = _t(r["name_as_stated"], 80)
    stopped = "" if r["status"] == "active" else "recorded as stopped"
    last = taken.get(int(r["id"]), "")
    text = _join(
        name, _t(r["dose_as_stated"], 80), _t(r["schedule_as_stated"], 80), _purpose(r), stopped,
        f"last marked taken {last}" if last else "",
    )  # fmt: skip
    return Record("medicines", r["id"], text, "", name, "")


def _purpose(r: Row) -> str:
    why, who = _t(r["purpose_as_stated"], 80), _t(r["prescriber_as_stated"], 60)
    return _join(f"for {why}" if why else "", f"prescribed by {who}" if who else "")


def _lab(r: Row) -> Record:
    name, day = _t(r["analyte_as_printed"], 80), _t(r["collected_date"], 10)
    value = " ".join(x for x in (_t(r["value_as_printed"], 40), _t(r["unit_as_printed"], 20)) if x)
    printed = _join(
        f"range printed on the report {_t(r['range_as_printed'], 40)}" if r["range_as_printed"] else "",
        f"flag printed on the report {_t(r['flag_as_printed'], 20)}" if r["flag_as_printed"] else "",
    )
    return Record(
        "labs", r["id"], f"{name}: {_join(value, printed)}{_on(day)}", f"Lab result on record: {name} {_DOSE_UNIT.sub('', value)}{_on(day)}", name, day,
    )  # fmt: skip


def _measure(r: Row) -> Record:
    name = _KIND.get(str(r["kind"]), "measurement")
    day = _t(r["measured_local"], 10)
    value, unit = _t(r["value_as_stated"], 40), _t(r["unit_as_stated"], 20)
    if unit and unit.lower() not in value.lower():
        value = f"{value} {unit}"
    text = _join(f"{name}: {value}", _t(r["context_as_stated"], 80)) + _on(
        _t(r["measured_local"], 16).replace("T", " ")
    )
    return Record("measurements", r["id"], text, f"Measured {_DOSE_UNIT.sub('', text)}", name, day)


def _plain(topic: str, name: str, text: str, r: Row, day: str = "") -> Record:
    full = text[:CHARS] + _on(day)
    label = {"questions": "question for the doctor", "care team": "care team"}.get(topic, topic.rstrip("s"))
    return Record(topic, r["id"], full, f"Health {label} on record: {full}", name, day)


def _active(r: Row) -> str:
    return "" if r["status"] in ("active", "open") else str(r["status"]).replace("_", " ")


def _note(col: str | None, day: str, what: str) -> Callable[[Row], Record | None]:
    def make(r: Row) -> Record | None:
        body = _t(r["notes"])
        if not body:
            return None
        about = f"{what} ({_t(r[col], 60)})" if col else what
        return _plain("notes", what, f"{about}: {body}", r, _t(r[day], 10))

    return make


def _symptom(r: Row) -> Record:
    how = f"{r['severity']} out of 10" if r["severity"] is not None else ""
    name = _t(r["symptom_as_stated"], 80)
    return _plain("symptoms", name, _join(name, how, _t(r["notes"])), r, _t(r["onset_local"], 10))


_MAKE: tuple[tuple[str, Callable[[Row], Record | None]], ...] = (
    ("lab_results", _lab),
    ("measurements", _measure),
    ("conditions", lambda r: _plain("conditions", _t(r["name_as_stated"], 80), _join(
        _t(r["name_as_stated"], 80), f"since {_t(r['since_text'], 40)}" if r["since_text"] else "", _active(r)), r)),
    ("diet_notes", lambda r: _plain("notes", "food", f"{str(r['kind']).replace('_as_stated', '')}: {_t(r['body'])}", r)),
    ("symptom_log", _symptom),
    ("sleep_log", _note(None, "night_of", "sleep")),
    ("mood_log", _note(None, "logged_local", "mood")),
    ("activity_log", _note("activity_as_stated", "start_local", "exercise")),
    ("goals", lambda r: _plain("goals", "goal", _join(_t(r["statement"]), _t(r["why"], 100), _active(r)), r)),
    ("habits", lambda r: _plain("habits", "habit", _join(_t(r["action"]), _t(r["anchor"], 80), _active(r)), r)),
    ("issues", lambda r: _plain("conditions", _t(r["title"], 80), _join(
        _t(r["title"], 80), _t(r["description_as_stated"], 140), _active(r)), r)),
    ("appointments", lambda r: _plain("appointments", "appointment", _join(
        _t(r["title"], 100), _t(r["location_text"], 60), _t(r["notes"], 100)), r, _t(r["start_local"], 16).replace("T", " "))),
    ("clinician_questions", lambda r: _plain("questions", "question", _join(
        _t(r["question"]), f"answer: {_t(r['answer_note'], 100)}" if r["answer_note"] else "", _active(r)), r)),
    ("care_team", lambda r: _plain("care team", _t(r["name"], 60), _join(
        _t(r["name"], 60), _t(r["role_as_stated"], 60), _t(r["notes"], 100)), r)),
)  # fmt: skip


def _rows(db: SourceDb, table: str) -> list[dict[str, Any]]:
    """The newest rows of one table; none when this Vitalis does not have it (an older or newer schema)."""
    cols, order = _COLS[table]
    try:
        db.require(table, ALLOWED[table])
    except Unavailable:
        return []
    live = "" if table in _NOT_DELETABLE else " WHERE deleted_utc IS NULL"
    return [dict(r) for r in db.rows(f"SELECT {cols} FROM {table}{live} ORDER BY {order} LIMIT {MOST}")]  # noqa: S608 - fixed names


_NAME_WORD = re.compile(r"[^\W\d_]{4,}")


def read_all(db: SourceDb) -> list[Record]:
    taken: dict[int, str] = {}
    for e in _rows(db, "med_events"):
        if e["event"] == "marked_taken":
            taken.setdefault(int(e["medication_id"]), _t(e["at_local"], 16).replace("T", " "))
    out = [_medicine(r, taken) for r in _rows(db, "medications")]
    own = {w for r in out for w in _NAME_WORD.findall(r.name.lower())}
    for table, make in _MAKE:
        for r in _rows(db, table):
            rec = make(r)
            if rec is None:
                continue
            if rec.topic not in ("labs", "measurements") and (
                names_medicine(rec.text) or own & {*_NAME_WORD.findall(rec.text.lower())}
            ):
                rec = replace(
                    rec, brief=""
                )  # a note must not carry to a model what the medicine list keeps from it
            out.append(rec)
    return out


_VITAMIN = re.compile(r"\bvitamin[ -]?([a-k]\d{0,2})\b", re.I)


def _named(rec: Record, words: set[str]) -> int:
    return len(words & key_words(f"{rec.name} {_ALIASES.get(rec.name, '')}"))


_ABOUT_TOPIC = frozenset(
    "medicin medication med tablet pill supplement prescription lab result test report blood read reading health medical note "
    "vital measurement level value record recorded log logged latest recent current currently active doctor vitali number condition".split()
)


def find(
    recs: list[Record], question: str, today: date, *, limit: int, only: frozenset[str] = frozenset()
) -> list[Record]:
    """The records the question is about: those it names ("vitamin d"), else those of the subject it names ("my
    medicines"). A measurement or lab value that was taken again is given once, the newest. `only`: these topics alone."""
    asked = topics_in(question)
    words = key_words(question) - _ABOUT_TOPIC
    pool = [r for r in recs if not only or r.topic in only]
    pool = [r for r in pool if in_span(r, question, today)]
    vitamin = _VITAMIN.search(question)
    if vitamin is not None:  # "vitamin B12" is never answered with another vitamin's value
        same = vitamin.group(1).lower()
        pool = [r for r in pool if (m := _VITAMIN.search(r.name)) is not None and m.group(1).lower() == same]
    named = [(n, r) for r in pool if (n := _named(r, words))]
    if named:
        best = max(n for n, _ in named)
        got = [r for n, r in named if n == best]
    else:
        body = [
            r
            for r in pool
            if r.topic not in ("labs", "measurements", "medicines") and words & key_words(r.text)
        ]
        got = body or [r for r in pool if r.topic in asked]
    if re.search(r"\bnext\b", question, re.I):
        got = sorted((r for r in got if r.day[:10] >= today.isoformat()), key=lambda r: r.day)
    out: list[Record] = []
    seen: set[tuple[str, str]] = set()
    several = re.search(r"\b(?:all|history|readings|results|over time|past)\b", question, re.I)
    for r in got:
        key = (r.topic, r.name.lower())
        if r.topic in ("labs", "measurements") and key in seen and not (several and named):
            continue
        seen.add(key)
        out.append(r)
    return out[:limit]


_SPANS: tuple[tuple[re.Pattern[str], int, int], ...] = tuple(
    (re.compile(rf"\b{w}\b", re.I), a, b)
    for w, a, b in (("today", 0, 0), ("yesterday", 1, 1), ("this week", 6, 0), ("last week", 13, 0), ("this month", 31, 0), ("last month", 61, 0))
)  # fmt: skip


def in_span(r: Record, question: str, today: date) -> bool:
    """Dated records outside the days the question names are left out ("yesterday"); undated ones and medicines stay."""
    if not r.day or r.topic in ("medicines", "appointments"):
        return True
    for rx, back, to in _SPANS:
        if rx.search(question):
            return (
                (today - timedelta(days=back)).isoformat()
                <= r.day[:10]
                <= (today - timedelta(days=to)).isoformat()
            )
    return True
